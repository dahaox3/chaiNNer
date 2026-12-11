#pragma once

#include "pipeline.h"
#include "net.h"

class BlockPipelines {
public:
    BlockPipelines(const ncnn::VulkanDevice* device, bool enableDepthwiseGate);
    void registerLayers(ncnn::Net& net);
    void connect(ncnn::Net& net) const;

    ncnn::Pipeline gate, residual, depthwiseGate;
    bool available = false;

private:
    bool depthwiseAvailable = false;
};
