#pragma once

#include "net.h"
#include "pipeline.h"
#include <array>
#include <memory>

class ChannelNormPipelines {
public:
    explicit ChannelNormPipelines(const ncnn::VulkanDevice* device);
    void registerLayers(ncnn::Net& net);
    void connect(ncnn::Net& net) const;
    const ncnn::Pipeline* forChannels(int channels) const;

private:
    // Power-of-two counts preserve the stock reduction and division rounding.
    static constexpr std::array<int, 5> channelCounts{8, 16, 32, 64, 128};
    std::array<std::unique_ptr<ncnn::Pipeline>, channelCounts.size()> pipelines;
    bool available = false;
};
