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
    explicit SameConvolution(const ncnn::Pipeline& input) : transform(input) {}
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
        ncnn::VkMat product;
        {
            ncnn::VkMat transformed(blocks, 1, x.c * 36, x.elemsize, 4, opt.workspace_vkallocator);
            if (transformed.empty()) return -100;
            cmd.record_pipeline(&transform, {x, transformed},
                integers({x.w, x.h, int(x.cstep), int(transformed.cstep), nx, ny, x.c}), grid(nx, ny, x.c));
            // Allocate in execution order so the pool can reuse larger contiguous ranges.
            product.create(blocks, 1, outPacks * 36, x.elemsize, 4, opt.workspace_vkallocator);
            if (product.empty()) return -100;
            const int m = coopmat_M * UNROLL_SG_M * UNROLL_WG_M;
            const int n = coopmat_N * UNROLL_SG_N * UNROLL_WG_N;
            const int groups = ((blocks + m - 1) / m) * ((num_output + n - 1) / n);
            cmd.record_pipeline(pipeline_convolution_3x3s1d1_winograd43_gemm,
                {transformed, product, weight_data_gpu_tm_winograd43},
                integers({blocks, int(transformed.cstep), int(product.cstep)}),
                grid(groups * coopmat_subgroup_size * UNROLL_WG_M * UNROLL_WG_N, 1, 36));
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
};
}

PaddedWinograd::PaddedWinograd(const ncnn::VulkanDevice* gpu) : input(gpu) {
    if (!gpu->info.support_cooperative_matrix()) return;
    input.set_local_size_xyz(8, 4, 1);
    available = input.create(inputShader, sizeof(inputShader), {}) == 0 &&
                input.shader_info().push_constant_count == 7 && input.shader_info().binding_count == 2;
}

void PaddedWinograd::registerLayers(ncnn::Net& net) {
    if (!available) return;
    auto create = [](void* data) -> ncnn::Layer* {
        return new SameConvolution(*static_cast<const ncnn::Pipeline*>(data));
    };
    if (net.register_custom_layer("Convolution", create, nullptr, &input) != 0)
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
