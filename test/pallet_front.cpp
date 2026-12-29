#include "../src/pallet_front.hpp"
#include <chrono>
#include <cstdio>

using front::Vec;
constexpr double rad = 3.141592653589793/180;
const Vec center{-0.14,0.20,1.17};
enum class Shape { M, Wall, Blocked, NoFoot, Deck, Old };

void check(bool ok, const char *msg) {
    if (!ok) throw std::runtime_error(msg);
}

std::vector<Vec> scene(Shape type, double angle, double pitch=0, int seed=7, double trim=0) {
    std::mt19937 rng(seed);
    std::normal_distribution<double> noise(0,0.003);
    const Vec right{std::cos(angle),0,-std::sin(angle)};
    const Vec normal{std::sin(angle)*std::cos(pitch),-std::sin(pitch),std::cos(angle)*std::cos(pitch)};
    const Vec down=normal.cross(right);
    std::vector<Vec> data;
    for (int y=0; y<28; ++y) {
        for (int x=0; x<240; ++x) {
            bool leg=x<40 || (x>=100 && x<140) || x>=200;
            if (type==Shape::Wall) leg=true;
            if (type==Shape::Blocked && x<100) leg=true;
            if (type==Shape::NoFoot && x<40) leg=false;
            if (type==Shape::Deck) leg=false;
            if (type==Shape::Old) {
                if (x<20 || x>=220) continue;
                leg=x<46 || (x>=110 && x<130) || x>=194;
            }
            if ((y>=6 && !leg) || y>=28-trim*200 || rng()%100<12) continue;
            auto p = center + right*((x-119.5)*0.005) + down*((y-13.5)*0.005);
            p.z += noise(rng);
            data.push_back(p);
        }
    }
    // Residual horizontal floor patches and a sparse background.
    for (int i=0; i<1800; ++i) {
        data.push_back({0.001*int(rng()%1500)-0.75, 0.30+noise(rng), 0.6+0.001*(rng()%500)});
        if (i%3==0) data.push_back({0.001*int(rng()%1800)-0.9, 0.001*(rng()%500), 1.3+0.001*(rng()%300)});
    }
    return data;
}

// Sample rays on a 320x240 pinhole grid after 2x decimation. The focal
// length is a test value, not a calibration for any particular device.
std::vector<Vec> pinhole(double z, double angle, double focal, int seed) {
    const Vec origin{0.05,0.2,z};
    const Vec normal{std::sin(angle),0,std::cos(angle)};
    const Vec right{std::cos(angle),0,-std::sin(angle)};
    std::mt19937 rng(seed);
    std::normal_distribution<double> noise(0,0.003);
    std::vector<Vec> points;
    for (int y=0; y<240; ++y) {
        for (int x=0; x<320; ++x) {
            Vec ray{(x-159.5)/focal,(y-119.5)/focal,1};
            const double dist=normal.dot(origin)/normal.dot(ray);
            if (dist<0.2 || dist>1.7) continue;
            const Vec delta=ray*dist-origin;
            const double u=std::abs(delta.dot(right));
            // Exclude the bottom 2 cm as if removed with the floor.
            if (u>0.6 || delta.y< -0.07 || delta.y>0.05) continue;
            if (delta.y> -0.04 && u>0.10 && u<0.40) continue;
            if (rng()%100 < 8) continue;
            points.push_back(ray*(dist+noise(rng)));
        }
    }
    return points;
}

int main() {
    uint8_t mask[14][120]{};
    for (int y=0;y<14;++y)
        for (int x=0;x<120;++x)
            mask[y][x]=(y<3 || x<20 || (x>=50 && x<70) || x>=100) ? 255 : 0;
    const front::Model m(&mask[0][0],120,14,120);
    constexpr double threshold=0.65;
    check(!front::detect(std::vector<Vec>{},m,threshold).accepted, "empty");
    for (auto type : {Shape::Wall,Shape::Blocked,Shape::NoFoot,Shape::Deck,Shape::Old}) {
        auto r=front::detect(scene(type,0),m,threshold);
        std::printf("negative %d accepted=%d reason=%s score=%.3f\n",int(type),r.accepted,r.reason,r.score);
        check(!r.accepted, "negative accepted");
    }
    std::vector<double> ms;
    double max_angle=0, max_shift=0;
    for (int deg : {-25,-10,0,10,25}) {
        for (int i=0;i<20;++i) {
            auto cloud=scene(Shape::M,deg*rad,(i%2 ? 10 : 0)*rad,42+i,0.01*(i%3));
            auto start=std::chrono::steady_clock::now();
            auto r=front::detect(cloud,m,threshold);
            ms.push_back(std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count());
            Vec shift=r.center-center;
            auto delta=std::sqrt(shift.dot(shift));
            auto error=std::abs(r.angle()/rad-deg);
            if (i==0 || !r.accepted || delta>0.025 || error>1)
                std::printf("%d deg n=%zu score=%.3f reason=%s shift=%.4f angle=%.3f\n",
                            deg,cloud.size(),r.score,r.reason,delta,r.angle()/rad);
            check(r.accepted && delta<0.025 && error<1, "bad front pose");
            max_shift=std::max(max_shift,delta);
            max_angle=std::max(max_angle,error);
        }
    }
    for (double z : {1.0,1.2,1.4}) {
        for (int deg : {-10,0,10}) {
            auto cloud = pinhole(z,deg*rad,170,35);
            auto r = front::detect(cloud,m,threshold);
            std::printf("pinhole z=%.2f angle=%d n=%zu score=%.3f reason=%s center=(%.3f %.3f %.3f) angle=%.2f\n",
                z,deg,cloud.size(),r.score,r.reason,r.center.x,r.center.y,r.center.z,r.angle()/rad);
            check(r.accepted && std::abs(r.center.x-0.05)<0.02 && std::abs(r.center.y-0.2)<0.02 &&
                    std::abs(r.center.z-z)<0.01 && std::abs(r.angle()/rad-deg)<1,"pinhole");
        }
    }
    auto valid=scene(Shape::M,0);
    check(!front::detect(valid,m,1.0).accepted, "score gate ignored");
    std::sort(ms.begin(),ms.end());
    std::printf("100 fronts max_shift=%.5f m max_angle=%.3f deg P50=%.3f ms P95=%.3f ms\n",
                max_shift,max_angle,ms[49],ms[94]);
}
