#include "fused-block.h"
#include "command.h"
#include "gpu.h"
#include "vulkan/binaryop_vulkan.h"
#include "vulkan/concat_vulkan.h"
#include "vulkan/convolutiondepthwise_vulkan.h"
#include <stdexcept>

namespace {
const uint32_t gateShader[] = {
#include "gate.spv.h"
};
const uint32_t residualShader[] = {
#include "residual.spv.h"
};
const uint32_t depthwiseGateShader[] = {
#include "depthwise-gate.spv.h"
};

const ncnn::ConvolutionDepthWise_vulkan* longDepthwise(const ncnn::Layer* layer, bool alongX) {
    const auto* conv = dynamic_cast<const ncnn::ConvolutionDepthWise_vulkan*>(layer);
    if (!conv || conv->group != 8 || conv->num_output != 8 || conv->weight_data_size != 88 ||
        conv->dynamic_weight || conv->int8_scale_term || !conv->bias_term || conv->activation_type != 0 ||
        conv->stride_w != 1 || conv->stride_h != 1 || conv->dilation_w != 1 || conv->dilation_h != 1 ||
        conv->pad_value != 0 || conv->weight_data_gpu.elembits() != 16 || conv->bias_data_gpu.elembits() != 16)
        return nullptr;
    const int width = alongX ? 11 : 1, height = alongX ? 1 : 11;
    const int xPad = alongX ? 5 : 0, yPad = alongX ? 0 : 5;
    return conv->kernel_w == width && conv->kernel_h == height &&
           conv->pad_left == xPad && conv->pad_right == xPad &&
           conv->pad_top == yPad && conv->pad_bottom == yPad ? conv : nullptr;
}

class BlockOp final : public ncnn::BinaryOp_vulkan {
public:
    explicit BlockOp(const BlockPipelines& pipelines) : pipes(pipelines) {}
    const BlockPipelines& pipes;
    const ncnn::Layer* mish = nullptr;
    const ncnn::Layer* inner = nullptr;
    const ncnn::Layer* outer = nullptr;
    const ncnn::Layer* scale = nullptr;
    const ncnn::ConvolutionDepthWise_vulkan* depthwiseX = nullptr;
    const ncnn::ConvolutionDepthWise_vulkan* depthwiseY = nullptr;

    int forward(const std::vector<ncnn::VkMat>& in, std::vector<ncnn::VkMat>& out,
                ncnn::VkCompute& cmd, const ncnn::Option& opt) const override {
        if (!mish && !scale) return BinaryOp_vulkan::forward(in, out, cmd, opt);
        if (!canFuse(in, opt) || (depthwiseX && (in[4].c != 2 || in[5].c != 2)))
            return separate(in, out, cmd, opt);

        const auto& x = in[0];
        auto& dst = out[0];
        dst.create(x.w, x.h, x.c, x.elemsize, x.elempack, opt.blob_vkallocator);
        if (dst.empty()) return -100;
        std::vector<ncnn::VkMat> buffers = in;
        buffers.push_back(dst);
        const auto* pipeline = scale ? &pipes.residual : &pipes.gate;
        if (depthwiseX) {
            buffers.push_back(depthwiseX->weight_data_gpu);
            buffers.push_back(depthwiseX->bias_data_gpu);
            buffers.push_back(depthwiseY->weight_data_gpu);
            buffers.push_back(depthwiseY->bias_data_gpu);
            pipeline = &pipes.depthwiseGate;
        }
        std::vector<ncnn::vk_constant_type> params(scale ? 5 : 8);
        params[0].i = x.w;
        params[1].i = x.h;
        params[2].i = int(dst.cstep);
        params[3].i = x.c;
        if (scale) {
            params[4].i = int(in[1].cstep);
        } else {
            int channels = 0;
            for (int i = 1; i <= 4; ++i) {
                channels += in[i].c;
                params[3 + i].i = channels;
            }
        }
        cmd.record_pipeline(pipeline, buffers, params, dst);
        return 0;
    }

private:
    bool canFuse(const std::vector<ncnn::VkMat>& in, const ncnn::Option& opt) const {
        if (!opt.use_fp16_storage || opt.use_fp16_arithmetic) return false;
        const auto& x = in[0];
        if (x.cstep != ncnn::alignSize(size_t(x.w) * x.h * 8, 16) / 8) return false;
        int64_t joinedChannels = 0;
        for (size_t i = 0; i < in.size(); ++i) {
            const auto& b = in[i];
            if (b.dims != 3 || b.n != 1 || b.elempack != 4 || b.elemsize != 8) return false;
            if (scale && i == 1) {
                if (b.w != 1 || b.h != 1 || b.c != x.c) return false;
            } else if (b.w != x.w || b.h != x.h || b.cstep != x.cstep) {
                return false;
            }
            if (i) joinedChannels += b.c;
        }
        return scale ? in[2].c == x.c : joinedChannels == x.c;
    }

    int separate(const std::vector<ncnn::VkMat>& in, std::vector<ncnn::VkMat>& out,
                 ncnn::VkCompute& cmd, const ncnn::Option& opt) const {
        std::vector<ncnn::VkMat> first(1);
        if (scale) {
            int rc = scale->forward({in[0], in[1]}, first, cmd, opt);
            return rc ? rc : BinaryOp_vulkan::forward({first[0], in[2]}, out, cmd, opt);
        }
        ncnn::VkMat activated;
        int rc = mish->forward(in[0], activated, cmd, opt);
        if (rc) return rc;
        std::vector<ncnn::VkMat> pieces = {in[2], in[3], in[4], in[5]};
        if (depthwiseX) {
            pieces[2].release();
            pieces[3].release();
            rc = depthwiseX->forward(in[4], pieces[2], cmd, opt);
            if (rc) return rc;
            rc = depthwiseY->forward(in[5], pieces[3], cmd, opt);
            if (rc) return rc;
        }
        rc = inner->forward(pieces, first, cmd, opt);
        if (rc) return rc;
        std::vector<ncnn::VkMat> joined(1);
        rc = outer->forward({in[1], first[0]}, joined, cmd, opt);
        return rc ? rc : BinaryOp_vulkan::forward({activated, joined[0]}, out, cmd, opt);
    }
};

ncnn::Layer* makeBlockOp(void* data) {
    return new BlockOp(*static_cast<const BlockPipelines*>(data));
}
}

BlockPipelines::BlockPipelines(const ncnn::VulkanDevice* device, bool enableDepthwiseGate)
    : gate(device), residual(device), depthwiseGate(device) {
    const auto& limits = device->info.physicalDeviceProperties().limits;
    if (limits.maxPerStageDescriptorStorageBuffers < 7 || limits.maxDescriptorSetStorageBuffers < 7) return;
    gate.set_local_size_xyz(32, 4, 1);
    residual.set_local_size_xyz(32, 4, 1);
    available = gate.create(gateShader, sizeof(gateShader), {}) == 0 &&
                residual.create(residualShader, sizeof(residualShader), {}) == 0 &&
                gate.shader_info().push_constant_count == 8 && gate.shader_info().binding_count == 7 &&
                residual.shader_info().push_constant_count == 5 && residual.shader_info().binding_count == 4;
    if (!available || !enableDepthwiseGate ||
        limits.maxPerStageDescriptorStorageBuffers < 11 || limits.maxDescriptorSetStorageBuffers < 11) return;
    depthwiseGate.set_local_size_xyz(32, 4, 1);
    depthwiseAvailable = depthwiseGate.create(depthwiseGateShader, sizeof(depthwiseGateShader), {}) == 0 &&
                         depthwiseGate.shader_info().push_constant_count == 8 &&
                         depthwiseGate.shader_info().binding_count == 11;
}

void BlockPipelines::registerLayers(ncnn::Net& net) {
    if (available && net.register_custom_layer("BinaryOp", makeBlockOp, nullptr, this) != 0)
        throw std::runtime_error("cannot register OpenComic block operations");
}

void BlockPipelines::connect(ncnn::Net& net) const {
    if (!available) return;
    const auto& layers = net.layers();
    const auto& blobs = net.blobs();
    std::vector<int> consumers(blobs.size());
    for (const auto* layer : layers)
        for (int blob : layer->bottoms) ++consumers[blob];

    // Bypass only intermediates with a single consumer. All NCNN layers and
    // weights stay owned by the net for the original layout fallback.
    auto producer = [&](int blob, const char* type, size_t inputs) -> const ncnn::Layer* {
        const int index = blobs[blob].producer;
        if (index < 0 || consumers[blob] != 1) return nullptr;
        const auto* layer = layers[index];
        return layer->type == type && layer->support_vulkan && !layer->featmask &&
               layer->bottoms.size() == inputs && layer->tops.size() == 1 ? layer : nullptr;
    };
    for (auto* layer : layers) {
        if (layer->type != "BinaryOp" || !layer->support_vulkan || layer->featmask || layer->bottoms.size() != 2) continue;
        auto& op = *static_cast<BlockOp*>(layer);
        if (op.with_scalar) continue;
        const auto& b = op.bottoms;
        if (op.op_type == ncnn::BinaryOp::Operation_MUL) {
            auto* mish = producer(b[0], "Mish", 1);
            auto* outer = static_cast<const ncnn::Concat*>(producer(b[1], "Concat", 2));
            if (!mish || !outer || outer->axis != 0) continue;
            auto* inner = static_cast<const ncnn::Concat*>(producer(outer->bottoms[1], "Concat", 4));
            if (!inner || inner->axis != 0) continue;
            op.mish = mish;
            op.inner = inner;
            op.outer = outer;
            op.bottoms = {mish->bottoms[0], outer->bottoms[0], inner->bottoms[0],
                          inner->bottoms[1], inner->bottoms[2], inner->bottoms[3]};
            if (depthwiseAvailable) {
                const auto* x = longDepthwise(producer(inner->bottoms[2], "ConvolutionDepthWise", 1), true);
                const auto* y = longDepthwise(producer(inner->bottoms[3], "ConvolutionDepthWise", 1), false);
                if (x && y) {
                    op.depthwiseX = x;
                    op.depthwiseY = y;
                    op.bottoms[4] = x->bottoms[0];
                    op.bottoms[5] = y->bottoms[0];
                }
            }
        } else if (op.op_type == ncnn::BinaryOp::Operation_ADD) {
            auto* scale = static_cast<const BlockOp*>(producer(b[0], "BinaryOp", 2));
            if (!scale || scale->with_scalar || scale->op_type != ncnn::BinaryOp::Operation_MUL ||
                !producer(scale->bottoms[1], "MemoryData", 0)) continue;
            op.scale = scale;
            op.bottoms = {scale->bottoms[0], scale->bottoms[1], b[1]};
        }
    }
}
