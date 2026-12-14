// Native OpenComic RGB pipeline, including whole-page halftone selection.
#include <windows.h>
#include <wincodec.h>
#include <wrl/client.h>
#include "net.h"
#include "gpu.h"
#include "command.h"
#include "pipeline.h"
#include "pipelinecache.h"
#include "rgb-png.h"
#include "fused-block.h"
#include "channel-norm.h"
#include "padded-convolution.h"
#if NCNN_BATCH
#include "vulkan/slice_vulkan.h"
#endif
#include <algorithm>
#include <array>
#include <climits>
#include <cstdio>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

using Microsoft::WRL::ComPtr;
using Path = std::filesystem::path;

static const uint32_t gatherShader[] = {
#include "gather.spv.h"
};
static const uint32_t scatterShader[] = {
#include "scatter.spv.h"
};
static const uint32_t maskShader[] = {
#include "mask.spv.h"
};
static const uint32_t histogramShader[] = {
#include "histogram.spv.h"
};
static const uint32_t componentsShader[] = {
#include "components.spv.h"
};

static void require(bool value, const char* message) {
    if (!value) throw std::runtime_error(message);
}
static void checkSize(int w, int h, int scale) {
    require(w > 0 && h > 0 && scale >= 1 && scale <= 4 &&
            uint64_t(w) * h <= unsigned(INT_MAX) / (4 * scale * scale),
            "image exceeds the native buffer limit");
}

class PngIO {
    ComPtr<IWICImagingFactory> factory;
public:
    PngIO() {
        require(SUCCEEDED(CoCreateInstance(CLSID_WICImagingFactory1, nullptr, CLSCTX_INPROC_SERVER,
                                           IID_PPV_ARGS(&factory))), "Windows Imaging Component unavailable");
    }
    ncnn::Mat read(const Path& name) const {
        ComPtr<IWICBitmapDecoder> decoder;
        ComPtr<IWICBitmapFrameDecode> frame;
        ComPtr<IWICFormatConverter> converter;
        UINT w = 0, h = 0;
        require(SUCCEEDED(factory->CreateDecoderFromFilename(name.c_str(), nullptr, GENERIC_READ,
                    WICDecodeMetadataCacheOnDemand, &decoder)) && SUCCEEDED(decoder->GetFrame(0, &frame)) &&
                SUCCEEDED(frame->GetSize(&w, &h)) && SUCCEEDED(factory->CreateFormatConverter(&converter)) &&
                SUCCEEDED(converter->Initialize(frame.Get(), GUID_WICPixelFormat32bppRGBA,
                    WICBitmapDitherTypeNone, nullptr, 0, WICBitmapPaletteTypeCustom)), "cannot decode RGB source");
        checkSize(w, h, 1);
        ncnn::Mat data(w, h, size_t(4), 1);
        require(!data.empty() && SUCCEEDED(converter->CopyPixels(nullptr, w*4, w*h*4, (BYTE*)data.data)),
                "cannot read RGB pixels");
        return data;
    }
    void write(const Path& name, const ncnn::Mat& data) const {
        if (writeFastRgbPng(name, static_cast<const uint8_t*>(data.data), data.w, data.h)) return;
        const uint32_t* rgb = (const uint32_t*)data.data;
        size_t count = size_t(data.w) * data.h;
        std::vector<BYTE> bgr(count * 3);
        for (size_t i = 0; i < count; i++) {
            bgr[3*i] = BYTE(rgb[i] >> 16);
            bgr[3*i+1] = BYTE(rgb[i] >> 8);
            bgr[3*i+2] = BYTE(rgb[i]);
        }
        ComPtr<IWICStream> stream;
        ComPtr<IWICBitmapEncoder> encoder;
        ComPtr<IWICBitmapFrameEncode> frame;
        WICPixelFormatGUID format = GUID_WICPixelFormat24bppBGR;
        require(SUCCEEDED(factory->CreateStream(&stream)) &&
                SUCCEEDED(stream->InitializeFromFilename(name.c_str(), GENERIC_WRITE)) &&
                SUCCEEDED(factory->CreateEncoder(GUID_ContainerFormatPng, nullptr, &encoder)) &&
                SUCCEEDED(encoder->Initialize(stream.Get(), WICBitmapEncoderNoCache)) &&
                SUCCEEDED(encoder->CreateNewFrame(&frame, nullptr)) && SUCCEEDED(frame->Initialize(nullptr)) &&
                SUCCEEDED(frame->SetSize(data.w, data.h)) && SUCCEEDED(frame->SetPixelFormat(&format)) &&
                IsEqualGUID(format, GUID_WICPixelFormat24bppBGR) &&
                SUCCEEDED(frame->WritePixels(data.h, data.w*3, UINT(bgr.size()), bgr.data())) &&
                SUCCEEDED(frame->Commit()) && SUCCEEDED(encoder->Commit()), "cannot write output PNG");
    }
};

class Device {
    // The dummy image must release its allocation before its pool is destroyed.
    std::unique_ptr<ncnn::VkBlobAllocator> pagePool;
    size_t poolBlockBytes = 0;
public:
    struct SpatialKernels {
        BlockPipelines blocks;
        PaddedWinograd winograd;
        std::optional<ChannelNormPipelines> channelNorm;
        SpatialKernels(const ncnn::VulkanDevice* gpu, bool separateStages)
            : blocks(gpu, separateStages), winograd(gpu, separateStages) {
            if (separateStages) channelNorm.emplace(gpu);
        }
    };
    const ncnn::VulkanDevice* gpu;
    // The four networks share many of the same specialized compute pipelines.
    // Device outlives every Stage, including the last extractor.
    ncnn::PipelineCache pipelines;
    ncnn::Option options;
    ncnn::VkMat dummy;
    std::optional<SpatialKernels> kernels;
    ncnn::Pipeline gather, scatter, maskChannel, histogram, components;
    Device(const ncnn::VulkanDevice* device, bool separateStages)
        : gpu(device), pipelines(device), gather(device), scatter(device), maskChannel(device), histogram(device), components(device) {
        require(gpu->info.support_fp16_storage() && gpu->info.support_int8_storage(),
                "GPU does not support the required storage formats");
        gather.set_optimal_local_size_xyz(16, 16, 1);
        scatter.set_optimal_local_size_xyz(16, 16, 1);
        maskChannel.set_optimal_local_size_xyz(16, 16, 1);
        // Shared histogram bins and horizontal run labels use exactly 16 x 8 lanes.
        histogram.set_local_size_xyz(16, 8, 1);
        components.set_local_size_xyz(16, 8, 1);
        require(gather.create(gatherShader, sizeof(gatherShader), {}) == 0 &&
                scatter.create(scatterShader, sizeof(scatterShader), {}) == 0 &&
                maskChannel.create(maskShader, sizeof(maskShader), {}) == 0 &&
                histogram.create(histogramShader, sizeof(histogramShader), {}) == 0 &&
                components.create(componentsShader, sizeof(componentsShader), {}) == 0, "cannot create Vulkan pipelines");
        require(gather.shader_info().push_constant_count == 8 && scatter.shader_info().push_constant_count == 9 &&
                maskChannel.shader_info().push_constant_count == 9 && histogram.shader_info().push_constant_count == 3 &&
                components.shader_info().push_constant_count == 5, "incompatible Vulkan shader layout");
        // These workgroups and FP16 rounding boundaries are qualified on the RTX 4070 Ti.
        if (gpu->info.vendor_id() == 0x10de && gpu->info.device_id() == 0x2782)
            kernels.emplace(gpu, separateStages);
        options.staging_vkallocator = gpu->acquire_staging_allocator();
    }
    ~Device() {
        gpu->reclaim_staging_allocator(options.staging_vkallocator);
    }
    void preparePagePool(uint64_t largestTransformBytes) {
        // Small tiles use NCNN's default block size. Larger slabs avoid retaining
        // many unusable gaps between the Winograd temporaries and feature maps.
        constexpr size_t MiB = 1024 * 1024;
        size_t wanted = 16 * MiB;
        while (wanted < largestTransformBytes && wanted < 256 * MiB) wanted *= 2;
        if (wanted == poolBlockBytes || wanted == poolBlockBytes / 2) return;
        // Only called between completed requests. No extractors or page images
        // are live; uploads and the last tile have reached their completion fences.
        dummy.release();
        pagePool = std::make_unique<ncnn::VkBlobAllocator>(gpu, wanted);
        poolBlockBytes = wanted;
        options.blob_vkallocator = pagePool.get();
        options.workspace_vkallocator = pagePool.get();
        ncnn::Mat zero(1, 1, size_t(4), 1);
        require(!zero.empty(), "could not allocate the empty mask");
        zero.fill(0);
        dummy = upload(zero);
    }
    ncnn::VkMat upload(const ncnn::Mat& src) const {
        ncnn::VkMat dest;
        ncnn::VkCompute cmd(gpu);
        cmd.record_clone(src, dest, options);
        require(!dest.empty() && cmd.submit_and_wait() == 0, "image upload failed");
        return dest;
    }
    ncnn::Mat download(const ncnn::VkMat& src) const {
        ncnn::Mat dest;
        ncnn::VkCompute cmd(gpu);
        cmd.record_clone(src, dest, options);
        require(!dest.empty() && cmd.submit_and_wait() == 0, "image download failed");
        return dest;
    }
};

static std::vector<ncnn::vk_constant_type> constants(std::initializer_list<int> values) {
    std::vector<ncnn::vk_constant_type> out;
    for (int v : values) { ncnn::vk_constant_type u; u.i = v; out.push_back(u); }
    return out;
}

static ncnn::VkMat selectHalftones(Device& dev, const ncnn::VkMat& prediction, int cutoff, int minPixels) {
    const int w = prediction.w, h = prediction.h;
    const auto& limits = dev.gpu->info.physicalDeviceProperties().limits;
    constexpr size_t runBytes = 3 * sizeof(uint32_t);
    require(uint64_t(w) * h * runBytes <= limits.maxStorageBufferRange &&
            (unsigned(w) + 15) / 16 <= limits.maxComputeWorkGroupCount[0] &&
            (unsigned(h) + 7) / 8 <= limits.maxComputeWorkGroupCount[1], "page exceeds GPU mask analysis limits");
    auto alloc = dev.options.blob_vkallocator;
    ncnn::VkMat bins(256, 1, sizeof(uint32_t), 1, alloc);
    ncnn::VkMat selection(w, h, size_t(1), 1, alloc), runs(w, h, runBytes, 1, alloc);
    require(!bins.empty() && !selection.empty() && !runs.empty() && runs.buffer_capacity() <= limits.maxStorageBufferRange,
            "insufficient GPU buffer space for mask analysis");

    ncnn::VkMat group;
    group.w = 16; group.h = 8; group.c = 1;
    ncnn::VkCompute cmd(dev.gpu);
    const std::vector<ncnn::VkMat> histogramBuffers = {prediction, bins};
    // Clear, accumulate the whole page, then turn the 256 bins into a color map.
    for (int pass = 0; pass < 3; pass++)
        cmd.record_pipeline(&dev.histogram, histogramBuffers, constants({w, h, pass}), pass == 1 ? prediction : group);
    const std::vector<ncnn::VkMat> componentBuffers = {prediction, bins, selection, runs};
    // Label horizontal runs, join their neighbors, count each component, expand the selected pixels.
    for (int pass = 0; pass < 4; pass++)
        cmd.record_pipeline(&dev.components, componentBuffers, constants({w, h, pass, cutoff, minPixels}), prediction);
    require(cmd.submit_and_wait() == 0, "Vulkan mask analysis failed");
    return selection;
}

#if NCNN_BATCH
// The pinned NCNN revision exposes offset-aware Vulkan buffer views. Share
// ownership so extractors also see aliases when deciding on in-place edits.
class ChannelSlice final : public ncnn::Slice_vulkan {
public:
    int forward(const std::vector<ncnn::VkMat>& bottom, std::vector<ncnn::VkMat>& top,
                ncnn::VkCompute& cmd, const ncnn::Option& opt) const override {
        const auto& input = bottom[0];
        if (input.dims != 3 || input.n != 1 || !input.refcount || axis != 0 ||
            !indices.empty() || slices.w != static_cast<int>(top.size()))
            return Slice_vulkan::forward(bottom, top, cmd, opt);

        const int* widths = slices;
        const auto alignment = vkdev->info.buffer_offset_alignment();
        const size_t channelBytes = input.cstep * input.elemsize;
        int used = 0;
        for (size_t i = 0; i < top.size(); ++i) {
            const int width = widths[i];
            const int outputPack = width % 4 == 0 ? 4 : 1;
            if (width <= 0 || outputPack != input.elempack || width / outputPack > input.c - used ||
                (input.buffer_offset() + used * channelBytes) % alignment != 0)
                return Slice_vulkan::forward(bottom, top, cmd, opt);
            used += width / outputPack;
        }
        if (used != input.c) return Slice_vulkan::forward(bottom, top, cmd, opt);

        used = 0;
        for (size_t i = 0; i < top.size(); ++i) {
            auto& view = top[i];
            view = input;
            view.c = widths[i] / input.elempack;
            view.offset += used * channelBytes;
            view.nstep = view.cstep * view.c; // exact descriptor range, including for nested slices
            used += view.c;
        }
        return 0;
    }
};
#endif

class Stage {
    Device& device;
    ncnn::Net net;
    int tile, alignment, scale;
    int transformChannels = 0;
public:
    Stage(Device& device, const std::wstring& base, int tile, int alignment, int scale)
        : device(device), tile(tile), alignment(alignment), scale(scale) {
        require(tile >= 32 && tile <= 8192 && alignment >= 1 && alignment <= 4096 &&
                scale >= 1 && scale <= 4, "unsupported stage dimensions");
        auto& opt = net.opt;
        opt.use_vulkan_compute = true;
        opt.pipeline_cache = &device.pipelines;
        opt.use_fp16_packed = true;
        opt.use_fp16_storage = true;
        opt.use_fp16_arithmetic = false;
        opt.use_int8_storage = true;
        opt.use_int8_arithmetic = false;
        net.set_vulkan_device(device.gpu);
        if (device.kernels) {
            device.kernels->blocks.registerLayers(net);
            device.kernels->winograd.registerLayers(net);
            if (device.kernels->channelNorm) device.kernels->channelNorm->registerLayers(net);
        }
#if NCNN_BATCH
        require(net.register_custom_layer("Slice", [](void*) -> ncnn::Layer* { return new ChannelSlice; }) == 0,
                "could not register Vulkan channel slices");
#endif
        // Preparing many small weight tensors costs more with an OpenMP
        // barrier per layer. Restore the normal thread count for inference.
        const int threads = opt.num_threads;
        opt.num_threads = 1;
        require(net.load_param((base + L".param").c_str()) == 0 &&
                net.load_model((base + L".bin").c_str()) == 0, "could not load OpenComic weights");
        opt.num_threads = threads;
        require(net.opt.use_vulkan_compute && net.opt.use_fp16_storage, "unsupported network precision");
        if (device.kernels) {
            device.kernels->blocks.connect(net);
            if (device.kernels->channelNorm) device.kernels->channelNorm->connect(net);
            transformChannels = device.kernels->winograd.maxTransformChannels(net);
        }
    }

    uint64_t largestTransformBytes(int width, int height) const {
        auto blocks = [&](int length) {
            const int extent = (std::min(length, tile + 20) + alignment - 1) / alignment * alignment;
            return (extent + 3) / 4;
        };
        // F(4,3) stores 36 FP16 values per channel per 4x4 spatial block.
        return uint64_t(blocks(width)) * blocks(height) * transformChannels * 36 * 2;
    }

    enum class Pass { Clean, Mask, Descreen, Upscale, Combined };
    ncnn::VkMat run(const ncnn::VkMat& page, const ncnn::VkMat& cleaned, const ncnn::VkMat& mask,
                    Pass pass) const {
        const int w = page.w, h = page.h;
        checkSize(w, h, scale);
        const bool maskOnly = pass == Pass::Mask;
        ncnn::VkMat output(w*scale, h*scale, size_t(maskOnly ? 1 : 4), 1, device.options.blob_vkallocator);
        require(!output.empty(), "insufficient GPU memory for output");
        // Generic Upscayl tiling uses ten context pixels plus right/bottom alignment.
        auto aligned = [&](int n) { return (n + alignment - 1) / alignment * alignment; };
        for (int y = 0; y < h; y += tile) {
            const int height = std::min(tile, h-y), top = std::min(10, y);
            const int th = aligned(height + top + std::min(10, h-y-height));
            const int stripHeight = std::min(th, h-y+top);
            // The legacy merged graph's input shader mirrors the strip only once.
            if (pass == Pass::Combined)
                require(th <= 2 * stripHeight - 1, "merged graph needs legacy strip padding");
            for (int x = 0; x < w; x += tile) {
                const int width = std::min(tile, w-x), left = std::min(10, x);
                const int tw = aligned(width + left + std::min(10, w-x-width));
                if (pass == Pass::Combined)
                    require(x - left + tw <= 2 * w - 1, "merged graph needs legacy tile padding");
                ncnn::VkCompute cmd(device.gpu);
                ncnn::VkMat input(tw, th, 3, size_t(2), 1, device.options.blob_vkallocator);
                require(!input.empty(), "insufficient GPU memory for tile");
                ncnn::VkMat dispatch;
                dispatch.w = tw; dispatch.h = th; dispatch.c = 1;
                cmd.record_pipeline(&device.gather, {page, cleaned, mask, input},
                    constants({w, y-top, stripHeight, x-left, tw, th, int(input.cstep),
                               int(pass == Pass::Upscale)}), dispatch);
                auto ex = net.create_extractor();
                ex.set_blob_vkallocator(device.options.blob_vkallocator);
                ex.set_workspace_vkallocator(device.options.workspace_vkallocator);
                ex.set_staging_vkallocator(device.options.staging_vkallocator);
                ncnn::VkMat result;
                require(ex.input("in0", input) == 0 && ex.extract("out0", result, cmd) == 0 &&
                        result.w == tw*scale && result.h == th*scale && result.c == 3 &&
                        result.elempack == 1 && result.elemsize == 2, "unexpected OpenComic layer output");
                dispatch.w = width*scale; dispatch.h = height*scale;
                cmd.record_pipeline(maskOnly ? &device.maskChannel : &device.scatter, {result, output},
                    constants({result.w, int(result.cstep), output.w, x*scale, y*scale,
                               dispatch.w, dispatch.h, left*scale, top*scale}), dispatch);
                require(cmd.submit_and_wait() == 0, "Vulkan inference failed");
            }
            const float progress = float(y+height)/h;
            std::cout << "progress " << (pass == Pass::Combined ? progress : (int(pass) + progress)/4) << std::endl;
        }
        return output;
    }
};

// Optional, per-installation shader cache. NCNN validates the device, driver,
// shader sources and checksums before using any cached Vulkan data.
constexpr size_t maxCacheBytes = 32 * 1024 * 1024;

static Path pipelineCachePath() {
    wchar_t path[MAX_PATH];
    const auto length = GetEnvironmentVariableW(L"CHAINNER_OPENCOMIC_PIPELINE_CACHE", path, MAX_PATH);
    return length && length < MAX_PATH ? Path(path) : Path();
}

static std::vector<unsigned char> restorePipelines(ncnn::PipelineCache& cache, const Path& file) {
    if (file.empty()) return {};
    std::error_code ec;
    const auto size = std::filesystem::file_size(file, ec);
    if (ec || !size || size > maxCacheBytes) return {};
    std::vector<unsigned char> data(size);
    std::ifstream stream(file, std::ios::binary);
    if (!stream.read(reinterpret_cast<char*>(data.data()), size) || cache.load_cache(data) != 0) return {};
    return data;
}

static void savePipelines(ncnn::PipelineCache& cache, const Path& file, const Path& scratch,
                          std::vector<unsigned char> previous) {
    if (file.empty()) return;
    std::vector<unsigned char> data;
    if (cache.save_cache(data) != 0 || data.empty() || data.size() > maxCacheBytes || data == previous) return;
    // Each helper gets a private directory on the cache volume. Only publish a
    // complete file. A competing writer or read-only cache must not stop a page.
    const auto temp = scratch / L"pipelines.tmp";
    std::ofstream stream(temp, std::ios::binary);
    stream.write(reinterpret_cast<const char*>(data.data()), data.size());
    stream.close();
    if (stream) MoveFileExW(temp.c_str(), file.c_str(), MOVEFILE_REPLACE_EXISTING);
}

static void run(int argc, wchar_t** argv) {
    const bool combined = argc == 7 && std::wstring_view(argv[2]) == L"--combined";
    require(combined || argc == 18, "expected one combined model or four halftone stages");
    int gpuId = ncnn::get_default_gpu_index();
    require(gpuId >= 0 && gpuId < ncnn::get_gpu_count(), "no Vulkan GPU");
    auto gpu = ncnn::get_gpu_device(gpuId);
    require(gpu && gpu->is_valid(), "cannot open Vulkan GPU");
    Device dev(gpu, !combined);
    require(!combined || dev.kernels.has_value(), "combined Vulkan kernels are unavailable on this GPU");
    PngIO images;
    std::array<std::unique_ptr<Stage>, 4> stages;
    const int stageCount = combined ? 1 : 4;
    const Path cacheFile = pipelineCachePath();
    auto previous = restorePipelines(dev.pipelines, cacheFile);
    for (int i = 0; i < stageCount; i++) {
        wchar_t** config = argv + (combined ? 3 : 2) + i*4;
        stages[i] = std::make_unique<Stage>(dev, config[0], std::stoi(config[1]),
                                            std::stoi(config[2]), std::stoi(config[3]));
    }
    savePipelines(dev.pipelines, cacheFile, Path(argv[1]), std::move(previous));
    std::cout << (combined ? "ready combined" : "ready gpu-mask") << std::endl;
    std::string source, dest;
    while (std::getline(std::cin, source)) {
        require(bool(std::getline(std::cin, dest)), "missing output path");
        int cutoff = 0, minPixels = 0;
        if (!combined) {
            std::string limits;
            require(bool(std::getline(std::cin, limits)), "missing mask thresholds");
            std::istringstream params(limits);
            require((params >> cutoff >> minPixels) && cutoff >= -1 && cutoff <= 255 && minPixels > 0,
                    "invalid mask thresholds");
        }
        auto pixels = images.read(std::filesystem::u8path(source));
        uint64_t largestTransform = 0;
        for (int i = 0; i < stageCount; i++)
            largestTransform = std::max(largestTransform, stages[i]->largestTransformBytes(pixels.w, pixels.h));
        dev.preparePagePool(largestTransform);
        const auto& dummy = dev.dummy;
        auto input = dev.upload(pixels);
        pixels.release();
        ncnn::VkMat output;
        if (combined) {
            // Run the existing merged graph, including its intermediate quantizers and shared tile halo.
            output = stages[0]->run(input, dummy, dummy, Stage::Pass::Combined);
        } else {
            auto clean = stages[0]->run(input, dummy, dummy, Stage::Pass::Clean);
            input.release();
            auto selection = selectHalftones(dev, stages[1]->run(clean, dummy, dummy, Stage::Pass::Mask), cutoff, minPixels);
            auto screened = stages[2]->run(clean, dummy, dummy, Stage::Pass::Descreen);
            output = stages[3]->run(screened, clean, selection, Stage::Pass::Upscale);
        }
        input.release();
        images.write(std::filesystem::u8path(dest), dev.download(output));
        std::cout << "done" << std::endl;
    }
}

int wmain(int argc, wchar_t** argv) {
    if (FAILED(CoInitializeEx(nullptr, COINIT_MULTITHREADED))) return 1;
    if (ncnn::create_gpu_instance() != 0) { CoUninitialize(); return 1; }
    int status = 0;
    try { run(argc, argv); }
    catch (const std::exception& e) { std::cerr << "OpenComic Vulkan: " << e.what() << std::endl; status = 1; }
    ncnn::destroy_gpu_instance();
    CoUninitialize();
    return status;
}
