#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstddef>
#include <chrono>
#include <utility>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

// Physical front-face coordinates, metres. Input is optical XYZ (right, down, forward).
// This module is independent of PCL/ROS so the same estimator can be tested offline.
namespace front {

struct Vec {
    double x = 0, y = 0, z = 0;
    Vec operator+(Vec b) const { return {x+b.x, y+b.y, z+b.z}; }
    Vec operator-(Vec b) const { return {x-b.x, y-b.y, z-b.z}; }
    Vec operator*(double s) const { return {x*s, y*s, z*s}; }
    double dot(Vec b) const { return x*b.x + y*b.y + z*b.z; }
    Vec cross(Vec b) const { return {y*b.z-z*b.y, z*b.x-x*b.z, x*b.y-y*b.x}; }
    Vec unit() const { return *this * (1.0/std::sqrt(dot(*this))); }
};

template<class P> Vec xyz(const P &p) { return {p.x, p.y, p.z}; }

// Compile the 1 cm binary mask into six runs (deck + three feet + two openings).
struct Model {
    int w, h, deck = 0;
    std::array<int, 6> edges{};
    Model(const uint8_t *mask, int width, int height, int stride) : w(width), h(height) {
        if (w != 120 || h != 14 || !mask || stride < w)
            throw std::invalid_argument("m120 requires a 120x14 mask at 1 px/cm");
        const auto *bottom = mask + (h-1)*stride;
        while (deck < h && std::all_of(mask+deck*stride, mask+deck*stride+w,
                                       [](uint8_t v){ return v == 255; })) ++deck;
        int runs = 1;
        for (int x=1; x<w; ++x) {
            if (bottom[x] != bottom[x-1]) {
                if (runs == 5) throw std::invalid_argument("Too many template runs");
                edges[runs++] = x;
            }
        }
        edges[5] = w;
        if (runs != 5 || !deck || bottom[0] != 255)
            throw std::invalid_argument("Expected a deck and two openings");
        for (int y=deck; y<h; ++y)
            for (int x=0; x<w; ++x)
                if ((bottom[x] != 0 && bottom[x] != 255) || mask[y*stride+x] != bottom[x])
                    throw std::invalid_argument("Expected binary, rectangular foot runs");
    }
};

struct Plane {
    // z = ax + by + c. Restrict the search to fronts within ~35 deg of forward
    // and a camera pitch of at most ~25 deg. Excludes floors and side walls.
    double a = 0, b = 0, c = 0;
    double residual(Vec p) const { return p.z - (a*p.x + b*p.y + c); }
    bool plausible() const { return std::abs(a) <= 0.70 && std::abs(b) <= 0.47; }
    Vec normal() const { return Vec{-a,-b,1}.unit(); }
};

struct Timing {
    double segment = 0, match = 0;
};

struct Result {
    bool accepted = false;
    const char *reason = "no_front_plane";
    double score = 0, min_foot = 0, max_gap_fill = 0, deck_fill = 0;
    Vec center, normal, right, down;
    std::vector<size_t> indices;
    double angle() const { return std::atan2(normal.x, normal.z); }
};

// Refine the RANSAC plane using all inliers. Center coordinates to avoid a
// poorly conditioned intercept when the visible vertical extent is small.
template<class Points>
bool fit(const Points &points, const std::vector<size_t> &ids, Plane &plane) {
    if (ids.size() < 3) return false;
    Vec mean;
    for (auto i : ids) mean = mean + xyz(points[i]);
    mean = mean * (1.0/ids.size());
    double xx=0, yy=0, xy=0, xz=0, yz=0;
    for (auto i : ids) {
        Vec p = xyz(points[i]) - mean;
        xx+=p.x*p.x; yy+=p.y*p.y; xy+=p.x*p.y;
        xz+=p.x*p.z; yz+=p.y*p.z;
    }
    const double det = xx*yy-xy*xy;
    if (det <= 1e-10 || xx/ids.size() < 0.01 || yy/ids.size() < 0.00005) return false;
    plane.a = (yy*xz-xy*yz)/det;
    plane.b = (xx*yz-xy*xz)/det;
    plane.c = mean.z-plane.a*mean.x-plane.b*mean.y;
    return plane.plausible();
}

template<class Points>
bool extract(const Points &points, std::vector<size_t> &pool, std::mt19937 &rng,
             Plane &best, std::vector<size_t> &ids) {
    constexpr double band = 0.018; // depth residual, metres
    constexpr size_t minimum = 250;
    if (pool.size() < minimum) return false;
    std::uniform_int_distribution<size_t> pick(0, pool.size()-1);
    auto sample = [&]() { return xyz(points[pool[pick(rng)]]); };
    size_t most = 0;
    const size_t stride = std::max<size_t>(1, pool.size()/3000);
    for (int k=0; k<160; ++k) {
        const Vec p = sample();
        const Vec q = sample();
        const Vec n = (q-p).cross(sample()-p);
        if (std::abs(n.z) < 0.003) continue;
        Plane test{-n.x/n.z, -n.y/n.z, n.dot(p)/n.z};
        if (!test.plausible()) continue;
        size_t count = 0;
        for (size_t j=0; j<pool.size(); j+=stride)
            count += std::abs(test.residual(xyz(points[pool[j]]))) <= band;
        if (count > most) {
            most = count;
            best = test;
        }
    }
    if (most == 0) return false;
    for (int pass=0; pass<3; ++pass) {
        ids.clear();
        for (auto i : pool)
            if (std::abs(best.residual(xyz(points[i]))) <= band) ids.push_back(i);
        if (ids.size() < minimum) return false;
        if (pass < 2 && !fit(points, ids, best)) return false;
    }
    pool.erase(std::remove_if(pool.begin(), pool.end(), [&](size_t i){
        return std::abs(best.residual(xyz(points[i]))) <= band;
    }), pool.end());
    return true;
}

// Occupied cells count once, regardless of sampling density.
struct Grid {
    int w, h;
    std::vector<int> cells;
    Grid(int width, int height) : w(width), h(height), cells((w+1)*(h+1)) {}
    int &at(int x, int y) { return cells[y*(w+1)+x]; }
    void integrate() {
        for (int y=1; y<=h; ++y) {
            int sum = 0;
            for (int x=1; x<=w; ++x) {
                sum += at(x,y);
                at(x,y) = sum + at(x,y-1);
            }
        }
    }
    int count(int x, int y, int width, int height) {
        return at(x+width,y+height)-at(x,y+height)-at(x+width,y)+at(x,y);
    }
};

template<class Points>
Result match(const Points &points, const std::vector<size_t> &ids, const Plane &plane,
             const Model &m, double threshold) {
    Result best;
    const Vec normal = plane.normal();
    const Vec right = Vec{1,0,plane.a}.unit();
    const Vec down = normal.cross(right);
    const Vec origin = xyz(points[ids.front()]);
    auto project = [&](size_t i) {
        Vec delta = xyz(points[i])-origin;
        return std::array<int,2>{int(std::floor(delta.dot(right)*100)),
                                 int(std::floor(delta.dot(down)*100))};
    };
    int left=0, top=0, end=0, bottom=0;
    for (auto i : ids) {
        auto [x,y] = project(i);
        left=std::min(left,x); top=std::min(top,y);
        end=std::max(end,x); bottom=std::max(bottom,y);
    }
    if (end-left < m.w-20 || bottom-top < m.deck+3 || end-left>600 || bottom-top>500)
        return best;
    left -= 12; top -= 6;
    Grid grid(end-left+13, bottom-top+7);
    for (auto i : ids) {
        auto [x,y] = project(i);
        grid.at(x-left+1,y-top+1) = 1;
    }
    grid.integrate();
    const int leg_h = m.h-m.deck;
    int bx=0, by=0;
    for (int y=2; y+m.h+2<=grid.h; ++y) {
        for (int x=2; x+m.w+2<=grid.w; ++x) {
            const double deck = double(grid.count(x,y,m.w,m.deck))/(m.w*m.deck);
            if (deck < 0.15) continue;
            double foot = 1, sum = 0, gap = 0;
            for (int run=0; run<5; ++run) {
                const int width = m.edges[run+1]-m.edges[run];
                const double fill = double(grid.count(x+m.edges[run], y+m.deck, width, leg_h))
                                      /(width*leg_h);
                if (run%2) gap = std::max(gap, fill);
                else { foot = std::min(foot, fill); sum += fill; }
            }
            // Penalize filled openings, and material just outside the outline.
            const int border = grid.count(x-2,y-2,m.w+4,m.h+4)-grid.count(x,y,m.w,m.h);
            const double spill = double(border)/((m.w+4)*(m.h+4)-m.w*m.h);
            const double score = std::clamp(0.40*deck + 0.60*(sum/3) - 0.70*gap - 0.25*spill, 0., 1.);
            const char *reason = deck < 0.45 ? "weak_deck" : foot < 0.35 ? "missing_foot" :
                gap > 0.30 ? "filled_opening" : score < threshold ? "low_score" : nullptr;
            const bool pass = !reason;
            if (pass < best.accepted || (pass == best.accepted && score <= best.score && best.deck_fill>0))
                continue;
            best.score=score; best.deck_fill=deck; best.min_foot=foot; best.max_gap_fill=gap;
            best.accepted=pass; best.reason=pass ? "ok" : reason;
            bx=x+left; by=y+top;
        }
    }
    if (best.deck_fill == 0) return best;
    for (auto i : ids) {
        auto [x,y] = project(i);
        if (x>=bx && x<bx+m.w && y>=by && y<by+m.h) best.indices.push_back(i);
    }
    // Refit using the winning rectangle only, excluding unrelated co-planar clutter.
    Plane local;
    if (!fit(points,best.indices,local)) {
        best.reason="unstable_fit"; best.accepted=false;
        return best;
    }
    best.center = origin + right*((bx+m.w*0.5)*0.01) + down*((by+m.h*0.5)*0.01);
    best.center.z -= local.residual(best.center);
    best.normal=local.normal();
    best.right=Vec{1,0,local.a}.unit();
    best.down=best.normal.cross(best.right);
    return best;
}

template<class Points>
Result detect(const Points &points, const Model &model, double threshold, Timing *times = nullptr) {
    using Clock = std::chrono::steady_clock;
    using Millis = std::chrono::duration<double,std::milli>;
    auto start = Clock::now();
    std::vector<size_t> pool(points.size());
    std::iota(pool.begin(), pool.end(), 0);
    std::mt19937 rng(42);
    Result best;
    for (int attempt=0; attempt<3; ++attempt) {
        Plane plane;
        std::vector<size_t> ids;
        const bool extracted = extract(points,pool,rng,plane,ids);
        auto now = Clock::now();
        if (times) times->segment += Millis(now-start).count();
        if (!extracted) break;
        auto candidate = match(points,ids,plane,model,threshold);
        start = Clock::now();
        if (times) times->match += Millis(start-now).count();
        if (candidate.accepted > best.accepted ||
            (candidate.accepted == best.accepted &&
             (candidate.score > best.score || (best.indices.empty() && !candidate.indices.empty()))))
            best = std::move(candidate);
    }
    return best;
}

} // namespace front
