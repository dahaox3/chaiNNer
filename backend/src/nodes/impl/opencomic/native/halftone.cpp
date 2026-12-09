// Native OpenComic RGB pipeline. Image-sized intermediates stay on Vulkan;
// the CPU receives only the mask model's green channel for global selection.
#include <windows.h>
#include <wincodec.h>
#include <wrl/client.h>
#include "net.h"
#include "gpu.h"
#include "command.h"
#include "pipeline.h"
#include <algorithm>
#include <array>
#include <climits>
#include <cstdio>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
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
public:
    const ncnn::VulkanDevice* gpu;
    ncnn::Option options;
    ncnn::Pipeline gather, scatter, maskChannel;
    explicit Device(const ncnn::VulkanDevice* device)
        : gpu(device), gather(device), scatter(device), maskChannel(device) {
        require(gpu->info.support_fp16_storage() && gpu->info.support_int8_storage(),
                "GPU does not support the required storage formats");
        gather.set_optimal_local_size_xyz(16, 16, 1);
        scatter.set_optimal_local_size_xyz(16, 16, 1);
        maskChannel.set_optimal_local_size_xyz(16, 16, 1);
        require(gather.create(gatherShader, sizeof(gatherShader), {}) == 0 &&
                scatter.create(scatterShader, sizeof(scatterShader), {}) == 0 &&
                maskChannel.create(maskShader, sizeof(maskShader), {}) == 0, "cannot create Vulkan pipelines");
        require(gather.shader_info().push_constant_count == 8 && scatter.shader_info().push_constant_count == 9 &&
                maskChannel.shader_info().push_constant_count == 9, "incompatible Vulkan shader layout");
        options.blob_vkallocator = gpu->acquire_blob_allocator();
        options.workspace_vkallocator = options.blob_vkallocator;
        options.staging_vkallocator = gpu->acquire_staging_allocator();
    }
    ~Device() {
        gpu->reclaim_staging_allocator(options.staging_vkallocator);
        gpu->reclaim_blob_allocator(options.blob_vkallocator);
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

class Stage {
    Device& device;
    ncnn::Net net;
    int tile, alignment, scale;
public:
    Stage(Device& device, const std::wstring& base, int tile, int alignment, int scale)
        : device(device), tile(tile), alignment(alignment), scale(scale) {
        require(tile >= 32 && tile <= 8192 && alignment >= 1 && alignment <= 4096 &&
                scale >= 1 && scale <= 4, "unsupported stage dimensions");
        auto& opt = net.opt;
        opt.use_vulkan_compute = true;
        opt.use_fp16_packed = true;
        opt.use_fp16_storage = true;
        opt.use_fp16_arithmetic = false;
        opt.use_int8_storage = true;
        opt.use_int8_arithmetic = false;
        net.set_vulkan_device(device.gpu);
        require(net.load_param((base + L".param").c_str()) == 0 &&
                net.load_model((base + L".bin").c_str()) == 0, "could not load OpenComic weights");
        require(net.opt.use_vulkan_compute && net.opt.use_fp16_storage, "unsupported network precision");
    }

    enum class Pass { Clean, Mask, Descreen, Upscale };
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
            for (int x = 0; x < w; x += tile) {
                const int width = std::min(tile, w-x), left = std::min(10, x);
                const int tw = aligned(width + left + std::min(10, w-x-width));
                ncnn::VkCompute cmd(device.gpu);
                ncnn::VkMat input(tw, th, 3, size_t(2), 1, device.options.blob_vkallocator);
                require(!input.empty(), "insufficient GPU memory for tile");
                ncnn::VkMat dispatch;
                dispatch.w = tw; dispatch.h = th; dispatch.c = 1;
                cmd.record_pipeline(&device.gather, {page, cleaned, mask, input},
                    constants({w, y-top, std::min(th, h-y+top), x-left, tw, th, int(input.cstep),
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
            std::cout << "progress " << (int(pass) + float(y+height)/h)/4 << std::endl;
        }
        return output;
    }
};

static void run(int argc, wchar_t** argv) {
    require(argc == 18, "expected scratch directory and four model configurations");
    int gpuId = ncnn::get_default_gpu_index();
    require(gpuId >= 0 && gpuId < ncnn::get_gpu_count(), "no Vulkan GPU");
    auto gpu = ncnn::get_gpu_device(gpuId);
    require(gpu && gpu->is_valid(), "cannot open Vulkan GPU");
    Device dev(gpu);
    PngIO images;
    Path folder(argv[1]);
    std::array<std::unique_ptr<Stage>, 4> stages;
    for (int i = 0; i < 4; i++) {
        wchar_t** config = argv + 2 + i*4;
        stages[i] = std::make_unique<Stage>(dev, config[0], std::stoi(config[1]),
                                            std::stoi(config[2]), std::stoi(config[3]));
    }
    ncnn::Mat zero(1, 1, size_t(4), 1);
    zero.fill(0);
    const auto dummy = dev.upload(zero);
    std::cout << "ready" << std::endl;
    std::string source, dest;
    while (std::getline(std::cin, source)) {
        require(bool(std::getline(std::cin, dest)), "missing output path");
        auto input = dev.upload(images.read(std::filesystem::u8path(source)));
        auto clean = stages[0]->run(input, dummy, dummy, Stage::Pass::Clean);
        input.release();
        auto prediction = dev.download(stages[1]->run(clean, dummy, dummy, Stage::Pass::Mask));
        const int w = clean.w, h = clean.h;
        {
            std::ofstream out(folder / L"prediction.raw", std::ios::binary);
            out.write((const char*)prediction.data, size_t(w)*h);
            out.close();
            require(bool(out), "cannot write mask prediction");
        }
        prediction.release();
        std::cout << "mask " << w << ' ' << h << std::endl;
        auto screened = stages[2]->run(clean, dummy, dummy, Stage::Pass::Descreen);
        std::string ack;
        require(std::getline(std::cin, ack) && ack == "apply", "missing selection acknowledgment");
        ncnn::Mat selected(w, h, size_t(1), 1);
        require(!selected.empty(), "insufficient memory for halftone selection");
        std::ifstream file(folder / L"selection.raw", std::ios::binary);
        require(bool(file.read((char*)selected.data, size_t(w)*h)) && file.peek() == EOF, "invalid selection mask");
        auto selection = dev.upload(selected);
        auto output = stages[3]->run(screened, clean, selection, Stage::Pass::Upscale);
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
