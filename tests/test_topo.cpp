#include "qia_memory/topo.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

static void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        std::exit(1);
    }
}

int main() {
    // 1. Square of side length 1.0 (diagonal = sqrt(2) ~= 1.4142):
    //    For eps in [1.0, sqrt(2)), all 4 perimeter edges exist and NO triangles exist -> beta_0 = 1, beta_1 = 1!
    //    For eps >= sqrt(2), diagonals fill the square with triangles -> beta_0 = 1, beta_1 = 0!
    std::vector<topo::Point> square = {
        {{0.0, 0.0}}, {{1.0, 0.0}}, {{1.0, 1.0}}, {{0.0, 1.0}}
    };
    auto r_sq = topo::rips(square, 2);

    auto b_pre = r_sq.betti_at(0.5, 1);
    check(b_pre[0] == 4 && b_pre[1] == 0, "Square at eps=0.5 must have beta0=4, beta1=0");

    auto b_loop = r_sq.betti_at(1.2, 1);
    check(b_loop[0] == 1 && b_loop[1] == 1, "Square at eps=1.2 must have beta0=1, beta1=1");

    auto b_filled = r_sq.betti_at(1.5, 1);
    check(b_filled[0] == 1 && b_filled[1] == 0, "Square at eps=1.5 must have beta0=1, beta1=0");

    const topo::Interval* h1 = r_sq.longest(1);
    check(h1 != nullptr, "Square must produce a finite H1 persistence interval");
    check(std::fabs(h1->birth - 1.0) < 1e-6 && std::fabs(h1->death - std::sqrt(2.0)) < 1e-6,
          "Square H1 interval must be [1.0, sqrt(2))");

    // 2. Two separated clusters of 3 points each -> beta_0 = 2 at mid-scale, matching clusters_at_distance
    std::vector<topo::Point> two_clusters = {
        {{0.0, 0.0}}, {{0.1, 0.0}}, {{0.0, 0.1}},
        {{5.0, 5.0}}, {{5.1, 5.0}}, {{5.0, 5.1}}
    };
    auto r_cl = topo::rips(two_clusters, 2);
    auto b_cl = r_cl.betti_at(0.5, 1);
    check(b_cl[0] == 2 && b_cl[1] == 0, "Two clusters at eps=0.5 must have beta0=2, beta1=0");

    std::vector<std::vector<double>> D(6, std::vector<double>(6, 0.0));
    for (int i = 0; i < 6; ++i)
        for (int j = 0; j < 6; ++j)
            D[static_cast<size_t>(i)][static_cast<size_t>(j)] =
                topo::euclid(two_clusters[static_cast<size_t>(i)], two_clusters[static_cast<size_t>(j)]);
    auto uf = topo::clusters_at_distance(D, 0.5);
    check(uf.size() == 2, "Union-Find clusters_at_distance must match H0 beta0=2");

    std::printf("test_topo PASSED (square H1=[%.4f, %.4f), persistence=%.4f)\n",
                h1->birth, h1->death, h1->persistence());
    return 0;
}
