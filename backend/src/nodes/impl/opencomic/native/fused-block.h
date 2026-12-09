#pragma once

#include "pipeline.h"
#include "net.h"

class BlockPipelines {
public:
    explicit BlockPipelines(const ncnn::VulkanDevice* device);
    void registerLayers(ncnn::Net& net);
    void connect(ncnn::Net& net) const;

    ncnn::Pipeline gate, residual;
    bool available = false;
};
