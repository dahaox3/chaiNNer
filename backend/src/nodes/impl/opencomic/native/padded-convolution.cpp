// Winograd F(4,3) dispatch follows NCNN's Convolution_vulkan::forward.
// Copyright 2019 Tencent. SPDX-License-Identifier: BSD-3-Clause
#include "padded-convolution.h"
#include "command.h"
#include "vulkan/convolution_vulkan.h"
#include <algorithm>
#include <stdexcept>

namespace {
const uint32_t inputShader[] = {
#include "winograd-input.spv.h"
};
const uint32_t windowInputShader[] = {
#include "winograd-input-window.spv.h"
};
const uint32_t windowOutputShader[] = {
#include "winograd-output-window.spv.h"
};

// Limit both transformed buffers together, so they can stay in L2 between
// the input transform, matrix product and inverse transform.
constexpr size_t windowBytes = 16 * 1024 * 1024;

ncnn::VkMat grid(int w, int h, int c) {
    ncnn::VkMat result;
    result.w = w;
    result.h = h;
    result.c = c;
    return result;
}
std::vector<ncnn::vk_constant_type> integers(std::initializer_list<int> values) {
    std::vector<ncnn::vk_constant_type> result;
    result.reserve(values.size());
    for (int i : values) {
        ncnn::vk_constant_type v;
        v.i = i;
        result.push_back(v);
    }
    return result;
}
class SameConvolution final : public ncnn::Convolution_vulkan {
public:
    SameConvolution(const ncnn::Pipeline& input, const ncnn::Pipeline* windowInput,
                    const ncnn::Pipeline* windowOutput, const ncnn::Pipeline* windowMishOutput)
        : transform(input), windowTransform(windowInput), windowOutput(windowOutput), windowMishOutput(windowMishOutput) {}
    bool hasPaddedTransform() const {
        return kernel_w == 3 && kernel_h == 3 && stride_w == 1 && stride_h == 1 &&
               dilation_w == 1 && dilation_h == 1 && pad_left == 1 && pad_right == 1 &&
               pad_top == 1 && pad_bottom == 1 && pad_value == 0 && !dynamic_weight && !int8_scale_term &&
               use_cooperative_matrix && num_output >= 16 && num_output % 4 == 0 &&
               pipeline_convolution_3x3s1d1_winograd43_gemm && pipeline_convolution_3x3s1d1_winograd43_transform_output;
    }
    int forward(const ncnn::VkMat& x, ncnn::VkMat& out, ncnn::VkCompute& cmd,
                const ncnn::Option& opt) const override {
        // Only intercept the original cooperative F(4,3) path with constant zero padding.
        // Smaller spatial shapes can select F(2,3); let NCNN choose those itself.
        if (x.dims != 3 || x.n != 1 || x.w <= 24 || x.h <= 24 || x.elempack != 4 || x.elemsize != 8 ||
            !opt.use_winograd_convolution || !opt.use_winograd43_convolution ||
            !opt.use_fp16_storage || opt.use_fp16_arithmetic || x.c * 4 < 16 || !hasPaddedTransform())
            return Convolution_vulkan::forward(x, out, cmd, opt);

        const int nx = (x.w + 3) / 4, ny = (x.h + 3) / 4;
        const int blocks = nx * ny, outPacks = num_output / 4;
        int window = windowSize(x, blocks, outPacks);
        if (window > 0) return forwardWindow(x, out, cmd, opt, nx, blocks, outPacks, window);
        ncnn::VkMat product;
        {
            ncnn::VkMat transformed(blocks, 1, x.c * 36, x.elemsize, 4, opt.workspace_vkallocator);
            if (transformed.empty()) return -100;
            cmd.record_pipeline(&transform, {x, transformed},
                integers({x.w, x.h, int(x.cstep), int(transformed.cstep), nx, ny, x.c}), grid(nx, ny, x.c));
            // Allocate in execution order so the pool can reuse larger contiguous ranges.
            product.create(blocks, 1, outPacks * 36, x.elemsize, 4, opt.workspace_vkallocator);
            if (product.empty()) return -100;
            recordGemm(cmd, transformed, product, blocks);
        }
        out.create(x.w, x.h, outPacks, x.elemsize, 4, opt.blob_vkallocator);
        if (out.empty()) return -100;
        cmd.record_pipeline(pipeline_convolution_3x3s1d1_winograd43_transform_output,
            {product, out, bias_data_gpu}, integers({int(product.cstep), nx, ny, out.w, out.h, int(out.cstep)}),
            grid(nx, ny, outPacks));
        return 0;
    }
private:
    const ncnn::Pipeline& transform;
    const ncnn::Pipeline* windowTransform;
    const ncnn::Pipeline* windowOutput;
    const ncnn::Pipeline* windowMishOutput;

    int gemmRows() const { return coopmat_M * UNROLL_SG_M * UNROLL_WG_M; }

    int windowSize(const ncnn::VkMat& x, int blocks, int outPacks) const {
        const int from = x.c * 4;
        const bool commonShape = (from == 64 && num_output == 192) || (from == 96 && num_output == 64);
        // A static output shape specializes NCNN's GEMM dimensions. The
        // window path needs those dimensions to come from each dispatch.
        if (!windowTransform || !commonShape || !bias_term || (activation_type != 0 && activation_type != 5) ||
            (!top_shapes.empty() && top_shapes[0].dims == 3)) return 0;
        const size_t bytesPerBlock = size_t(x.c + outPacks) * x.elemsize * 36;
        const int rowsPerGroup = gemmRows();
        const int window = int(windowBytes / bytesPerBlock / rowsPerGroup) * rowsPerGroup;
        return blocks > window * 2 ? window : 0;
    }

    void recordGemm(ncnn::VkCompute& cmd, const ncnn::VkMat& transformed,
                    const ncnn::VkMat& product, int blocks) const {
        const int m = gemmRows(), n = coopmat_N * UNROLL_SG_N * UNROLL_WG_N;
        const int groups = ((blocks + m - 1) / m) * ((num_output + n - 1) / n);
        const int groupSize = coopmat_subgroup_size * UNROLL_WG_M * UNROLL_WG_N;
        cmd.record_pipeline(pipeline_convolution_3x3s1d1_winograd43_gemm,
            {transformed, product, weight_data_gpu_tm_winograd43},
            integers({blocks, int(transformed.cstep), int(product.cstep)}),
            grid(groups * groupSize, 1, 36));
    }

    int forwardWindow(const ncnn::VkMat& x, ncnn::VkMat& out, ncnn::VkCompute& cmd,
                      const ncnn::Option& opt, int nx, int blocks, int outPacks, int window) const {
        out.create(x.w, x.h, outPacks, x.elemsize, 4, opt.blob_vkallocator);
        if (out.empty()) return -100;
        ncnn::VkMat transformed(window, 1, x.c * 36, x.elemsize, 4, opt.workspace_vkallocator);
        ncnn::VkMat product(window, 1, outPacks * 36, x.elemsize, 4, opt.workspace_vkallocator);
        if (transformed.empty() || product.empty()) return -100;
        const auto* output = activation_type == 5 ? windowMishOutput : windowOutput;
        // Keep the original GEMM group boundaries. Only scratch space is
        // reused, and the transform still reads the whole source tile.
        for (int first = 0; first < blocks; first += window) {
            const int count = std::min(window, blocks - first);
            cmd.record_pipeline(windowTransform, {x, transformed},
                integers({x.w, x.h, int(x.cstep), int(transformed.cstep), nx, (x.h + 3) / 4, x.c, first, count}),
                grid(count, 1, x.c));
            recordGemm(cmd, transformed, product, count);
            cmd.record_pipeline(output, {product, out, bias_data_gpu},
                integers({int(product.cstep), nx, out.w, out.h, int(out.cstep), outPacks, first, count}),
                grid(count, 1, outPacks));
        }
        return 0;
    }
};
}

PaddedWinograd::PaddedWinograd(const ncnn::VulkanDevice* gpu, bool enableWindows)
    : input(gpu), windowInput(gpu), windowOutput(gpu), windowMishOutput(gpu) {
    if (!gpu->info.support_cooperative_matrix()) return;
    input.set_local_size_xyz(8, 4, 1);
    available = input.create(inputShader, sizeof(inputShader), {}) == 0 &&
                input.shader_info().push_constant_count == 7 && input.shader_info().binding_count == 2;
    if (!available || !enableWindows) return;
    windowInput.set_local_size_xyz(32, 1, 1);
    windowOutput.set_local_size_xyz(32, 1, 1);
    windowMishOutput.set_local_size_xyz(32, 1, 1);
    std::vector<ncnn::vk_specialization_type> specialization(1);
    specialization[0].i = 0;
    windowsAvailable = windowInput.create(windowInputShader, sizeof(windowInputShader), {}) == 0 &&
                       windowInput.shader_info().push_constant_count == 9 && windowInput.shader_info().binding_count == 2 &&
                       windowOutput.create(windowOutputShader, sizeof(windowOutputShader), specialization) == 0;
    specialization[0].i = 1;
    windowsAvailable = windowsAvailable &&
                       windowMishOutput.create(windowOutputShader, sizeof(windowOutputShader), specialization) == 0 &&
                       windowOutput.shader_info().push_constant_count == 8 && windowOutput.shader_info().binding_count == 3 &&
                       windowMishOutput.shader_info().push_constant_count == 8 && windowMishOutput.shader_info().binding_count == 3;
}

void PaddedWinograd::registerLayers(ncnn::Net& net) {
    if (!available) return;
    auto create = [](void* data) -> ncnn::Layer* {
        auto& pipes = *static_cast<const PaddedWinograd*>(data);
        return new SameConvolution(pipes.input, pipes.windowsAvailable ? &pipes.windowInput : nullptr,
                                   &pipes.windowOutput, &pipes.windowMishOutput);
    };
    if (net.register_custom_layer("Convolution", create, nullptr, this) != 0)
        throw std::runtime_error("cannot register padded Winograd convolution");
}

int PaddedWinograd::maxTransformChannels(const ncnn::Net& net) const {
    if (!available) return 0;
    int channels = 0;
    for (const auto* layer : net.layers()) {
        if (layer->type != "Convolution" || !layer->support_vulkan || layer->featmask) continue;
        const auto& conv = *static_cast<const SameConvolution*>(layer);
        if (conv.hasPaddedTransform())
            channels = std::max({channels, conv.num_output, conv.weight_data_size / 9 / conv.num_output});
    }
    return channels;
}
