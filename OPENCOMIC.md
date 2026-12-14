# OpenComic 漫画修复

在 chaiNNer 的 Image 分类搜索 **OpenComic AI**。节点依次执行去压缩伪影、去网点和超分，每步都可以关闭。OpenComic 官方运行库 1.6.4 提供 14 个去伪影模型、12 个去网点模型、31 个超分模型和 2 个大网点掩膜。去伪影菜单新增 Fast 和 Balanced V4 Preview。

## 阅读时使用

- 打开随本机交付的 `ComicRead-OpenComic-修复与超分-2x.chn`，点击 **Run**。它用现有 ComicRead 连接，默认启用 Balanced V3 去伪影、Fast V4 Preview 去网点、保留大网点和 Fast V3 固定 2×。示例的输入面积上限为 0，表示所有尺寸都做超分。已经运行其他阅读工作流时，先保存并停止，再打开这个示例。
- 仓库和便携压缩包附通用模板 `ComicRead-OpenComic-2x.chn`，首次打开时在 Receive Image 填自己的令牌和成品缓存目录。本机交付的中文文件已填入现有连接设置。
- 在现有黑白／彩色工作流中，若想让自己的 PyTorch 模型负责超分，把 OpenComic AI 接在图片通往 Upscale Image 的连线上，OpenComic 节点的 Upscaling 选 Off。原图仍可直接供 Is Grayscale 判断，Request ID 仍直接连到 Return Image。
- **保留大网点**按页面高度和尺寸阈值检测应保留的网点，默认阈值 3%。阈值越大，越偏向保留较粗的网点。常规流程在 GPU 去网点的同时由 CPU 分析掩膜，再合成并放大。若已全图去伪影，直接使用清理过的图像。只开去网点时，官方会单独清理保留区域。V4 Preview 模型自身会抑制摩尔纹。
- 勾选「保留大网点」后，可以在 **Halftone Mask / 大网点掩膜** 中选择 Fast V4 或 Fast V3。原工作流继续默认使用 Fast V3。
- **超分**可选手动或自动倍率。手动倍率取该模型支持的最近值。自动倍率根据输入面积和 Max Input Megapixels 计算 2× 到 4× 的目标，再取模型支持的最近值。超过上限时，去伪影和去网点照常执行，只跳过超分。上限为 0 时解除限制，自动倍率仍用 2 MP 作为参考。Waifu2x 支持多次 2× 推理。Real-CUGAN 和 Waifu2x 会显示降噪级别。
- 三步都支持自定义兼容 Upscayl 的 NCNN 权重。将同名 `.param` 和 `.bin` 放在一起，选择对应步骤的 Custom NCNN，然后选择 `.param`。自定义超分模型另填原生倍率。高级选项有分块大小、TTA 和强制 FP32，应用于已启用的步骤。
- **保留大网点 + 合并推理**可在 Windows x64 的 Vulkan 后端加速。开启去伪影、去网点和超分三个步骤，选兼容的内置模型，在高级设置中指定切块大小（例如 512），关闭 TTA 和强制 FP32。GPU 对整页掩膜统计直方图，按连通区域筛选并扩展选区，在读取超分图块时回填像素。掩膜全程保存在显存里，跨块的网点按同一个区域计数。四个模型复用同一个进程，各自沿用原来的分块边界。只开启「保留大网点」、模型组合不兼容或显存不足时，节点使用常规网点处理流程。
- 单独开启**合并推理**时，兼容的内置 OpenComic NCNN 模型可以串成一张 Vulkan 推理图。各阶段使用相同精度并保留 8 位取整，TTA 需要关闭。此模式采用共同的分块对齐，接缝附近的像素可能与逐段处理略有差异。停止工作流后会清理合并产生的临时权重。
- 使用合并推理的 Vulkan 后端时，若标准 RGB 输出只连至 Return Image，或只经 Conditional 选择后返回，服务会校验 PNG 格式、尺寸和校验和，跳过整页解码与浮点转换。需要后处理、恢复透明度或分支读取像素时，仍然使用像素数据。原有 PNG 缓存可以继续读取。
- Fast V4 Preview 去伪影单独使用 FP32。此模型在随库提供的 Vulkan 后端上以默认低精度运行时，实测可能返回黑图。
- 用在普通图片时，也可以连接 Load Image 和 Save Image。节点按 8 位 RGB 将像素传给官方后端，灰度图返回灰度。透明度单独保留，放大时线性缩放。修改图参数或模型后，停止并重新运行阅读工作流。

**Test-Time Augmentation（TTA）** 默认为关闭。在高级设置勾选后，原生模型会从 8 个方向处理图像，并将结果对齐取平均。阅读工作流需要停止再运行，改动才会生效。同一设置下可以持续复用模型。升级到 1.6.4 后，OpenComic 工作流首次处理时会使用新的缓存键，应用改进后的分块对齐和掩膜处理。

## 运行库与文件

便携版的 `resources/opencomic-runtime` 包含 Node、Sharp 和官方原生 Vulkan 程序。每次工作流执行共享一个通过私有管道连接的进程，官方库复用已加载的 GPU 模型，按自己的空闲策略释放。停止工作流后释放进程。该节点与现有 ComicRead 服务共用相同的接收和返回图片节点。

权重保存在便携根目录的 `models/opencomic`，其中包含各类型的子目录。启动处理前核对所选模型及辅助模型的文件，首次缺失时从固定版本的官方模型仓库下载，校验长度和 Git 对象摘要后再放入模型目录。下载中断可重试。临时 PNG 在 `runtime-temp/opencomic`，任务结束后清理。ComicRead 的成品缓存继续使用 Receive Image 节点里配置的目录。

Vulkan 加速程序会在 `runtime-temp/opencomic/ncnn-v1.cache` 复用编译过的计算管线，减少工作流重启后的首次加载时间。此文件不含漫画图片或模型权重。缓存损坏或设备、驱动不匹配时会重新编译。停止工作流后可以单独删除此文件。

## 维护与重建

安装脚本会调整固定版 `opencomic-ai-bin@1.6.4` 的运行顺序，让掩膜分析和去网点推理重叠。脚本也会将 `-x` 移入原生进程启动参数和守护进程的复用键。升级依赖时请核对上游的掩膜流程以及 `spawnDaemon`，并运行 `node --test backend/tests/test_opencomic_daemon.cjs`（将 `CHAINNER_OPENCOMIC_RUNTIME` 指向已准备的运行库）。

适配代码位于 `backend/src/nodes/impl/opencomic`。在 Windows x64 开发机上安装 Node 和 npm 后，将脚本的 Destination 指向便携版的 `resources/opencomic-runtime`，或源码检出的 `backend/opencomic-runtime`。安装脚本在此专用目录执行 npm ci，版本以随附的 lockfile 为准。加上 `-BuildHalftone` 会构建并安装 GPU 网点回填程序，需要 Visual Studio C++ x64 工具链、Git、CMake 3.24 或更新版本及 Vulkan SDK。

```powershell
.\backend\src\nodes\impl\opencomic\install-windows.ps1 -Destination 'F:\chaiNNer-GFISRv2\resources\opencomic-runtime' -BuildHalftone
```

可用 `CHAINNER_OPENCOMIC_RUNTIME` 和 `CHAINNER_OPENCOMIC_MODELS` 指定其他目录。升级时核对 OpenComic 阅读器的步骤顺序、掩膜与自动倍率逻辑，同步 package.json、lockfile 和 update-catalog.cjs 的模型仓库版本。将 NODE_PATH 指向运行库的 node_modules 后运行 `node update-catalog.cjs` 重新生成目录。GitHub API 限流时，可以用 `gh api` 获取对应版本的递归 Git tree JSON，并将文件路径传给生成脚本。更新 pipeline.py 的缓存版本并运行 `pytest backend/tests/test_opencomic.py`。

OpenComic AI 模型作者为 Oleguer Llopart Mora，官方权重采用 CC BY 4.0。模型文件按上游原样使用。第三方模型分别适用其作者的条款。官方运行库附带其代码和模型许可，原生 Upscayl 后端的许可和源码来自作者维护的仓库，Node 与 npm 依赖的许可随运行库保留。[原生后端源码与构建说明](https://github.com/ollm/upscayl-ncnn) · [官方 AI 指南](https://www.opencomic.ollm.dev/docs/guides/ai/) · [官方运行库](https://github.com/ollm/opencomic-ai-bin) · [1.6.4 的权重及来源](https://github.com/ollm/opencomic-ai-models/tree/d4b4d4e37c7733427a1a8b826d16394703f9a262) · [阅读器的处理顺序](https://github.com/ollm/OpenComic/blob/34d5e3112a53cd10107cf924525ba20c2376c0a4/scripts/reading/render/ai.js#L97-L166)
