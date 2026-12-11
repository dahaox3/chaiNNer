#include "channel-norm.h"
#include "command.h"
#include "gpu.h"
#include "vulkan/layernorm_vulkan.h"
#include "vulkan/permute_vulkan.h"
#include <stdexcept>

namespace {
constexpr int subgroupSize = 32;
constexpr int pointsPerGroup = 8;

const uint32_t shader[] = {
#include "channel-norm.spv.h"
};

class ChannelNorm final : public ncnn::Permute_vulkan {
public:
    explicit ChannelNorm(const ChannelNormPipelines& pipelines) : pipelines(pipelines) {}
    const ncnn::Layer* toChannels = nullptr;
    const ncnn::LayerNorm_vulkan* normalization = nullptr;

    int forward(const ncnn::Mat& input, ncnn::Mat& output, const ncnn::Option& opt) const override {
        if (!normalization) return Permute_vulkan::forward(input, output, opt);
        ncnn::Mat channels;
        int rc = toChannels->forward(input, channels, opt);
        if (rc) return rc;
        rc = normalization->forward_inplace(channels, opt);
        return rc ? rc : Permute_vulkan::forward(channels, output, opt);
    }

    int forward(const ncnn::VkMat& input, ncnn::VkMat& output, ncnn::VkCompute& cmd,
                const ncnn::Option& opt) const override {
        if (!normalization) return Permute_vulkan::forward(input, output, cmd, opt);

        const int channels = input.c * input.elempack;
        const auto* pipeline = pipelines.forChannels(channels);
        const auto& gamma = normalization->gamma_data_gpu;
        const auto& beta = normalization->beta_data_gpu;
        if (!pipeline || input.dims != 3 || input.n != 1 || input.elempack != 4 || input.elemsize != 8 ||
            normalization->affine_size != channels || !opt.use_subgroup_ops ||
            !opt.use_fp16_storage || opt.use_fp16_arithmetic ||
            gamma.dims != 1 || gamma.w != channels || gamma.elemsize != 2 ||
            beta.dims != 1 || beta.w != channels || beta.elemsize != 2) {
            ncnn::VkMat reordered;
            int rc = toChannels->forward(input, reordered, cmd, opt);
            if (rc) return rc;
            rc = normalization->forward_inplace(reordered, cmd, opt);
            return rc ? rc : Permute_vulkan::forward(reordered, output, cmd, opt);
        }

        output.create(input.w, input.h, input.c, input.elemsize, input.elempack, opt.blob_vkallocator);
        if (output.empty()) return -100;
        std::vector<ncnn::vk_constant_type> constants(5);
        constants[0].i = input.w;
        constants[1].i = input.h;
        constants[2].i = int(input.cstep);
        constants[3].i = int(output.cstep);
        constants[4].f = normalization->eps;

        ncnn::VkMat grid;
        grid.w = (input.w + pointsPerGroup - 1) / pointsPerGroup * pipeline->local_size_x();
        grid.h = input.h;
        grid.c = 1;
        cmd.record_pipeline(pipeline, {input, gamma, beta, output}, constants, grid);
        return 0;
    }

private:
    const ChannelNormPipelines& pipelines;
};
}

ChannelNormPipelines::ChannelNormPipelines(const ncnn::VulkanDevice* device) {
    constexpr uint32_t subgroupOps = VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_ARITHMETIC_BIT;
    if (device->info.subgroup_size() != subgroupSize ||
        (device->info.support_subgroup_ops() & subgroupOps) != subgroupOps) return;
    for (size_t i = 0; i < channelCounts.size(); ++i) {
        auto pipeline = std::make_unique<ncnn::Pipeline>(device);
        pipeline->set_subgroup_size(subgroupSize);
        pipeline->set_local_size_xyz(subgroupSize * pointsPerGroup, 1, 1);
        std::vector<ncnn::vk_specialization_type> constants(1);
        constants[0].i = channelCounts[i];
        if (pipeline->create(shader, sizeof(shader), constants) != 0 ||
            pipeline->shader_info().push_constant_count != 5 || pipeline->shader_info().binding_count != 4) continue;
        pipelines[i] = std::move(pipeline);
        available = true;
    }
}

const ncnn::Pipeline* ChannelNormPipelines::forChannels(int channels) const {
    for (size_t i = 0; i < channelCounts.size(); ++i)
        if (channelCounts[i] == channels) return pipelines[i].get();
    return nullptr;
}

void ChannelNormPipelines::registerLayers(ncnn::Net& net) {
    if (!available) return;
    const auto create = [](void* data) -> ncnn::Layer* {
        return new ChannelNorm(*static_cast<const ChannelNormPipelines*>(data));
    };
    if (net.register_custom_layer("Permute", create, nullptr, this) != 0)
        throw std::runtime_error("cannot register channel normalization");
}

void ChannelNormPipelines::connect(ncnn::Net& net) const {
    if (!available) return;
    const auto& layers = net.layers();
    const auto& blobs = net.blobs();
    std::vector<int> consumers(blobs.size());
    for (const auto* layer : layers)
        for (int blob : layer->bottoms) ++consumers[blob];

    auto producer = [&](int blob, const char* type) -> const ncnn::Layer* {
        const int index = blobs[blob].producer;
        if (index < 0 || consumers[blob] != 1) return nullptr;
        const auto* layer = layers[index];
        return layer->type == type && layer->support_vulkan && !layer->featmask &&
               layer->bottoms.size() == 1 && layer->tops.size() == 1 ? layer : nullptr;
    };
    for (auto* layer : layers) {
        if (layer->type != "Permute" || !layer->support_vulkan || layer->featmask ||
            layer->bottoms.size() != 1 || layer->tops.size() != 1) continue;
        auto& transpose = *static_cast<ChannelNorm*>(layer);
        if (transpose.order_type != 4) continue;
        const auto* norm = static_cast<const ncnn::LayerNorm_vulkan*>(producer(layer->bottoms[0], "LayerNorm"));
        if (!norm || norm->affine != 1 || !forChannels(norm->affine_size) ||
            !norm->pipeline_layernorm_reduce_subgroup || !norm->pipeline_layernorm_reduce_subgroup_pack4) continue;
        const auto* first = static_cast<const ncnn::Permute*>(producer(norm->bottoms[0], "Permute"));
        if (!first || first->order_type != 3) continue;
        transpose.toChannels = first;
        transpose.normalization = norm;
        transpose.bottoms[0] = first->bottoms[0];
    }
}
