#include "rgb-png.h"
#include <libdeflate.h>
#include <array>
#include <fstream>
#include <memory>

namespace {
using Bytes4 = std::array<uint8_t, 4>;

Bytes4 bigEndian(uint32_t value) {
    return {uint8_t(value >> 24), uint8_t(value >> 16), uint8_t(value >> 8), uint8_t(value)};
}

void writeChunk(std::ofstream& file, const char (&kind)[5], const uint8_t* data, size_t size) {
    const auto length = bigEndian(static_cast<uint32_t>(size));
    uint32_t crc = libdeflate_crc32(0, kind, 4);
    file.write(reinterpret_cast<const char*>(length.data()), 4);
    file.write(kind, 4);
    if (size) {
        file.write(reinterpret_cast<const char*>(data), size);
        crc = libdeflate_crc32(crc, data, size);
    }
    const auto checksum = bigEndian(crc);
    file.write(reinterpret_cast<const char*>(checksum.data()), 4);
}
}

bool writeFastRgbPng(const std::filesystem::path& path, const uint8_t* rgba, int width, int height) {
    const size_t stride = size_t(width) * 3 + 1;
    const size_t size = stride * height;
    // libdeflate needs a full input and output buffer. Keep the streaming WIC
    // encoder for larger pages and on allocation failure.
    if (size > 64 * 1024 * 1024) return false;
    using Compressor = std::unique_ptr<libdeflate_compressor, decltype(&libdeflate_free_compressor)>;
    Compressor compressor(libdeflate_alloc_compressor(2), libdeflate_free_compressor);
    if (!compressor) return false;
    const size_t bound = libdeflate_zlib_compress_bound(compressor.get(), size);
    std::unique_ptr<uint8_t[]> filtered(new (std::nothrow) uint8_t[size]);
    std::unique_ptr<uint8_t[]> compressed(new (std::nothrow) uint8_t[bound]);
    if (!filtered || !compressed) return false;

    // Apply the PNG Up filter while dropping the unused alpha byte.
    const size_t rgbaStride = size_t(width) * 4;
    for (int y = 0; y < height; ++y) {
        const auto* row = rgba + rgbaStride * y;
        auto* out = filtered.get() + stride * y;
        *out++ = y == 0 ? 0 : 2;
        for (int x = 0; x < width; ++x) {
            for (int c = 0; c < 3; ++c) {
                *out++ = y == 0 ? row[c] : uint8_t(row[c] - (row - rgbaStride)[c]);
            }
            row += 4;
        }
    }
    const size_t encoded = libdeflate_zlib_compress(compressor.get(), filtered.get(), size, compressed.get(), bound);
    if (!encoded) return false;

    std::ofstream file(path, std::ios::binary);
    file.exceptions(std::ios::badbit | std::ios::failbit);
    file.write("\x89PNG\r\n\x1a\n", 8);
    const auto w = bigEndian(width), h = bigEndian(height);
    const uint8_t header[] = {w[0], w[1], w[2], w[3], h[0], h[1], h[2], h[3], 8, 2, 0, 0, 0};
    const uint8_t perceptual = 0;
    const auto gamma = bigEndian(45455);
    writeChunk(file, "IHDR", header, sizeof(header));
    writeChunk(file, "sRGB", &perceptual, 1);
    writeChunk(file, "gAMA", gamma.data(), gamma.size());
    writeChunk(file, "IDAT", compressed.get(), encoded);
    writeChunk(file, "IEND", nullptr, 0);
    file.close();
    return true;
}
