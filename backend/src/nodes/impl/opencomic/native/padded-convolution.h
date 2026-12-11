#pragma once
#include "net.h"
#include "pipeline.h"

class PaddedWinograd {
public:
    PaddedWinograd(const ncnn::VulkanDevice* gpu, bool enableWindows);
    void registerLayers(ncnn::Net& net);
    int maxTransformChannels(const ncnn::Net& net) const;

private:
    ncnn::Pipeline input;
    ncnn::Pipeline windowInput;
    ncnn::Pipeline windowOutput;
    ncnn::Pipeline windowMishOutput;
    bool available = false;
    bool windowsAvailable = false;
};
