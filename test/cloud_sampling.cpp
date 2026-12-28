#include "../src/cloud_sampling.hpp"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <stdexcept>

struct Frame {
    uint32_t width, height, point_step, row_step;
    bool is_bigendian;
    std::vector<uint8_t> data;
    void put(size_t row, size_t col, float x, float y, float z) {
        auto *p = data.data() + row * row_step + col * point_step;
        for (float f : {z, x, y}) {
            std::memcpy(p, &f, 4);
            if (is_bigendian) std::reverse(p, p + 4);
            p += 4;
        }
    }
};
struct alignas(16) Point {
    float x, y, z;
    Point(float a, float b, float c) : x(a), y(b), z(c) {}
};

int main() {
    std::vector<Point> points;
    std::vector<size_t> pixels;
    const detection::Bounds bounds{-1, 1, 0, 1, 0, 3};
    for (bool big : {false, true}) {
        Frame msg{7, 5, 16, 120, big, std::vector<uint8_t>(600)};
        msg.put(0, 0, 0, 0, 3);
        msg.put(0, 1, 0, 1, 1);
        msg.put(0, 4, NAN, 0, 1);
        msg.put(2, 0, -1, 1, 1);
        msg.put(2, 2, 2, 0, 1);
        msg.put(2, 4, 1, 1, 0);
        auto stats = detection::sample(msg, {4, 8, 0}, 2, bounds, points, pixels);
        if (stats.zeros != 1 || stats.invalid != 2 || pixels != std::vector<size_t>{0, 3} ||
            points.size() != 2 || points[0].z != 3 || points[1].x != -1 || points[1].y != 1)
            throw std::runtime_error("bad sampling, pixel mapping or coordinates");
    }
    std::vector<Point> edge;
    points = {{1, 0, 2}, {2, 0, 1}, {3, 0, 1}, {4, 0, 1}};
    detection::frontEdge(points, {0, 2, 4, 6}, 4, edge);
    if (edge.size() != 2 || edge[0].x != 3 || edge[1].x != 2)
        throw std::runtime_error("bad column order, minimum or tie handling");
    detection::frontEdge(points, {}, 4, edge);
    if (!edge.empty()) throw std::runtime_error("stale edge");
    Frame msg{800, 600, 12, 9600, false, std::vector<uint8_t>(5760000)};
    for (size_t i = 0; i < 480000; i += 5) msg.put(i / 800, i % 800, 0, 0, 1);
    for (unsigned step : {1u, 2u}) {
        std::vector<double> times;
        for (int k = 0; k < 105; ++k) {
            auto start = std::chrono::steady_clock::now();
            auto stats = detection::sample(msg, {4, 8, 0}, step, bounds, points, pixels);
            double millis = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - start).count();
            if (stats.zeros != 384000 / step / step || points.size() != 96000 / step / step)
                throw std::runtime_error("bad zero count");
            if (k >= 5) times.push_back(millis);
        }
        std::sort(times.begin(), times.end());
        std::printf("800x600 step=%u kept=%zu median=%.3f ms p95=%.3f ms\n",
                    step, points.size(), (times[49]+times[50])/2, times[94]);
    }
}
