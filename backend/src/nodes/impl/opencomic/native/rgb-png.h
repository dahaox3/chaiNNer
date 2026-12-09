#pragma once

#include <cstdint>
#include <filesystem>

// Returns false when the whole-image compressor would exceed its scratch budget.
bool writeFastRgbPng(const std::filesystem::path& path, const uint8_t* rgba, int width, int height);
