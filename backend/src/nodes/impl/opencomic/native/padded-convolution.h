#pragma once
#include "net.h"
#include "pipeline.h"

class PaddedWinograd {
public:
    explicit PaddedWinograd(const ncnn::VulkanDevice* gpu);
    void registerLayers(ncnn::Net& net);
    int maxTransformChannels(const ncnn::Net& net) const;

private:
    ncnn::Pipeline input;
    bool available = false;
};
