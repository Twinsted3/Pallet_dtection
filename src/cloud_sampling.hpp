#pragma once

#include <array>
#include <cmath>
#include <cstdint>
#include <cstddef>
#include <cstring>
#include <vector>

namespace detection {
struct Bounds {
    float xmin, xmax, ymin, ymax, zmin, zmax;
};

struct Samples {
    size_t zeros = 0;
    size_t invalid = 0;
};

// Caller validates the FLOAT32 fields and buffer extent. Pixel indices refer to
// the sampled image, so compacting the cloud never changes template geometry.
template<class Message, class Points>
Samples sample(const Message &msg, std::array<uint32_t, 3> offsets, uint32_t step,
               Bounds roi, Points &points, std::vector<size_t> &pixels)
{
    const uint32_t width = msg.width / step, height = msg.height / step;
    const size_t count = size_t(width) * height;
    points.clear();
    pixels.clear();
    points.reserve(count);
    pixels.reserve(count);
    const uint16_t one = 1;
    const bool swap = bool(msg.is_bigendian) != (*reinterpret_cast<const unsigned char *>(&one) == 0);
    auto read = [swap](const uint8_t *src) {
        float value;
        if (swap) {
            const uint8_t reversed[] = {src[3], src[2], src[1], src[0]};
            std::memcpy(&value, reversed, 4);
        } else {
            std::memcpy(&value, src, 4);
        }
        return value;
    };
    Samples stats;
    for (uint32_t row = 0; row < height; ++row) {
        const auto *line = msg.data.data() + size_t(row) * step * msg.row_step;
        for (uint32_t col = 0; col < width; ++col) {
            const auto *p = line + size_t(col) * step * msg.point_step;
            const float x = read(p + offsets[0]), y = read(p + offsets[1]), z = read(p + offsets[2]);
            if (x == 0 && y == 0 && z == 0) {
                ++stats.zeros;
                continue;
            }
            if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z) || z <= 0) {
                ++stats.invalid;
                continue;
            }
            if (z < roi.zmin || z > roi.zmax || x < roi.xmin || x > roi.xmax ||
                y < roi.ymin || y > roi.ymax) continue;
            points.emplace_back(x, y, z);
            pixels.push_back(size_t(row) * width + col);
        }
    }
    return stats;
}

// Keep the first row on equal depth and emit columns from left to right.
template<class Points, class Output>
void frontEdge(const Points &points, const std::vector<size_t> &pixels, uint32_t width,
               Output &edge)
{
    std::vector<size_t> nearest(width, SIZE_MAX);
    for (size_t i = 0; i < pixels.size(); ++i) {
        auto &best = nearest[pixels[i] % width];
        if (best == SIZE_MAX || points[i].z < points[best].z) best = i;
    }
    edge.clear();
    edge.reserve(width);
    for (size_t i : nearest)
        if (i != SIZE_MAX) edge.push_back(points[i]);
}
} // namespace detection
