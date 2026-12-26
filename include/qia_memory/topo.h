// topo.h - Persistent Homology from scratch (Vietoris-Rips filtration over Z2, H0 / H1 / H2).
//
// Pipeline:
//   points / distance matrix -> simplices up to `max_dim` -> filtration by max edge length
//   -> boundary matrix reduction over Z2 (symmetric difference) -> persistence intervals [birth, death)
//   -> Betti numbers beta_d(eps) at any filtration scale.
//
// Part of qia-topology-memory (Core White Topology Engine).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <iterator>
#include <limits>
#include <map>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace topo {

struct Point {
    std::vector<double> c;
};

inline double euclid(const Point& a, const Point& b) {
    double s = 0.0;
    const size_t n = std::min(a.c.size(), b.c.size());
    for (size_t i = 0; i < n; ++i) {
        const double d = a.c[i] - b.c[i];
        s += d * d;
    }
    return std::sqrt(s);
}

struct Simplex {
    int dim = 0;
    std::vector<int> v;     // sorted vertex ids
    double filt = 0.0;      // filtration value: max pairwise distance inside the simplex
    int id = -1;
};

struct Interval {
    int dim = 0;
    double birth = 0.0;
    double death = 0.0;     // +inf if essential (never dies)
    std::vector<int> v;     // representative generator vertices
    bool infinite() const { return std::isinf(death); }
    double persistence() const {
        return infinite() ? std::numeric_limits<double>::infinity() : (death - birth);
    }
};

struct Result {
    std::vector<Interval> intervals;
    std::vector<Simplex> simplices;
    std::vector<int> betti;          // essential Betti numbers at final scale
    double max_scale = 0.0;

    // Betti numbers at filtration scale eps: count intervals with birth <= eps < death.
    std::vector<int> betti_at(double eps, int max_dim) const {
        std::vector<int> b(static_cast<size_t>(max_dim + 1), 0);
        for (const auto& iv : intervals) {
            if (iv.dim <= max_dim && iv.birth <= eps && eps < iv.death) {
                ++b[static_cast<size_t>(iv.dim)];
            }
        }
        return b;
    }

    // Longest finite-persistence interval in homology dimension d.
    const Interval* longest(int d) const {
        const Interval* best = nullptr;
        for (const auto& iv : intervals) {
            if (iv.dim != d || iv.infinite()) continue;
            if (!best || iv.persistence() > best->persistence()) best = &iv;
        }
        return best;
    }
};

// Vietoris-Rips filtration with exact Z2 boundary matrix reduction (dimensions 0..max_dim, up to 2).
inline Result rips_from_distances(const std::vector<std::vector<double>>& d, int max_dim = 2,
                                  double max_radius = std::numeric_limits<double>::infinity()) {
    const int n = static_cast<int>(d.size());
    if (n < 2) throw std::runtime_error("topo::rips_from_distances(): need at least 2 points");
    if (max_dim > 2) throw std::runtime_error("topo::rips_from_distances(): max_dim > 2 not supported");

    std::vector<Simplex> S;
    auto push = [&](int dim, std::vector<int> v, double f) {
        if (f > max_radius) return;
        S.push_back({dim, std::move(v), f, -1});
    };

    for (int i = 0; i < n; ++i) push(0, {i}, 0.0);
    for (int i = 0; i < n; ++i) {
        for (int j = i + 1; j < n; ++j) {
            push(1, {i, j}, d[static_cast<size_t>(i)][static_cast<size_t>(j)]);
        }
    }
    if (max_dim >= 2) {
        for (int i = 0; i < n; ++i) {
            for (int j = i + 1; j < n; ++j) {
                const double dij = d[static_cast<size_t>(i)][static_cast<size_t>(j)];
                if (dij > max_radius) continue;
                for (int k = j + 1; k < n; ++k) {
                    const double f = std::max({
                        dij,
                        d[static_cast<size_t>(i)][static_cast<size_t>(k)],
                        d[static_cast<size_t>(j)][static_cast<size_t>(k)]
                    });
                    push(2, {i, j, k}, f);
                }
            }
        }
    }

    // Total filtration order: by scale, then by dimension, then lexicographically by vertices.
    std::sort(S.begin(), S.end(), [](const Simplex& a, const Simplex& b) {
        if (a.filt != b.filt) return a.filt < b.filt;
        if (a.dim != b.dim) return a.dim < b.dim;
        return a.v < b.v;
    });
    for (int i = 0; i < static_cast<int>(S.size()); ++i) S[static_cast<size_t>(i)].id = i;

    std::map<std::vector<int>, int> vid;
    std::map<std::vector<int>, int> eid;
    for (const auto& s : S) {
        if (s.dim == 0) vid[s.v] = s.id;
        else if (s.dim == 1) eid[s.v] = s.id;
    }

    auto boundary = [&](const Simplex& s) {
        std::vector<int> out;
        if (s.dim == 1) {
            out.push_back(vid[{s.v[0]}]);
            out.push_back(vid[{s.v[1]}]);
        } else if (s.dim == 2) {
            out.push_back(eid[{s.v[0], s.v[1]}]);
            out.push_back(eid[{s.v[0], s.v[2]}]);
            out.push_back(eid[{s.v[1], s.v[2]}]);
        }
        return out;
    };

    // Standard column reduction over Z2 (addition = symmetric set difference).
    std::vector<std::vector<int>> cols(S.size());
    std::vector<int> low(S.size(), -1);
    std::map<int, int> pivot;  // row -> column
    std::vector<Interval> intervals;
    std::vector<bool> paired(S.size(), false);

    for (int j = 0; j < static_cast<int>(S.size()); ++j) {
        std::vector<int> c = boundary(S[static_cast<size_t>(j)]);
        std::sort(c.begin(), c.end());
        c.erase(std::unique(c.begin(), c.end()), c.end());
        while (!c.empty()) {
            const int lo = c.back();
            auto it = pivot.find(lo);
            if (it == pivot.end()) break;
            std::vector<int> x;
            std::set_symmetric_difference(
                c.begin(), c.end(),
                cols[static_cast<size_t>(it->second)].begin(),
                cols[static_cast<size_t>(it->second)].end(),
                std::back_inserter(x));
            c.swap(x);
        }
        cols[static_cast<size_t>(j)] = c;
        if (!c.empty()) {
            const int lo = c.back();
            low[static_cast<size_t>(j)] = lo;
            pivot[lo] = j;
            paired[static_cast<size_t>(lo)] = true;
            Interval iv;
            iv.dim = S[static_cast<size_t>(lo)].dim;
            iv.birth = S[static_cast<size_t>(lo)].filt;
            iv.death = S[static_cast<size_t>(j)].filt;
            iv.v = S[static_cast<size_t>(lo)].v;
            intervals.push_back(std::move(iv));
        }
    }

    // Unpaired zero-boundary columns correspond to essential (infinite) homology classes.
    for (int j = 0; j < static_cast<int>(S.size()); ++j) {
        if (!cols[static_cast<size_t>(j)].empty() || paired[static_cast<size_t>(j)]) continue;
        Interval iv;
        iv.dim = S[static_cast<size_t>(j)].dim;
        iv.birth = S[static_cast<size_t>(j)].filt;
        iv.death = std::numeric_limits<double>::infinity();
        iv.v = S[static_cast<size_t>(j)].v;
        intervals.push_back(std::move(iv));
    }

    Result r;
    r.simplices = std::move(S);
    r.intervals = std::move(intervals);
    r.max_scale = 0.0;
    for (const auto& s : r.simplices) r.max_scale = std::max(r.max_scale, s.filt);

    r.betti.assign(static_cast<size_t>(max_dim + 1), 0);
    for (const auto& iv : r.intervals) {
        if (iv.dim <= max_dim && iv.infinite()) ++r.betti[static_cast<size_t>(iv.dim)];
    }
    return r;
}

// Point-cloud Euclidean Vietoris-Rips entry point.
inline Result rips(const std::vector<Point>& pts, int max_dim = 2,
                   double max_radius = std::numeric_limits<double>::infinity()) {
    const int n = static_cast<int>(pts.size());
    if (n < 2) throw std::runtime_error("topo::rips(): need at least 2 points");
    std::vector<std::vector<double>> d(static_cast<size_t>(n),
                                       std::vector<double>(static_cast<size_t>(n), 0.0));
    for (int i = 0; i < n; ++i) {
        for (int j = i + 1; j < n; ++j) {
            d[static_cast<size_t>(i)][static_cast<size_t>(j)] =
                d[static_cast<size_t>(j)][static_cast<size_t>(i)] =
                    euclid(pts[static_cast<size_t>(i)], pts[static_cast<size_t>(j)]);
        }
    }
    return rips_from_distances(d, max_dim, max_radius);
}

// Fast Union-Find connected components on distance matrix D at threshold eps (cross-checks H0).
inline std::vector<std::vector<int>> clusters_at_distance(const std::vector<std::vector<double>>& d,
                                                          double eps) {
    const int n = static_cast<int>(d.size());
    std::vector<int> p(static_cast<size_t>(n));
    std::iota(p.begin(), p.end(), 0);
    std::function<int(int)> find = [&](int x) {
        return p[static_cast<size_t>(x)] == x
                   ? x
                   : (p[static_cast<size_t>(x)] = find(p[static_cast<size_t>(x)]));
    };
    for (int i = 0; i < n; ++i) {
        for (int j = i + 1; j < n; ++j) {
            if (d[static_cast<size_t>(i)][static_cast<size_t>(j)] <= eps) {
                int a = find(i), b = find(j);
                if (a != b) p[static_cast<size_t>(a)] = b;
            }
        }
    }
    std::map<int, std::vector<int>> groups;
    for (int i = 0; i < n; ++i) groups[find(i)].push_back(i);
    std::vector<std::vector<int>> out;
    out.reserve(groups.size());
    for (auto& kv : groups) out.push_back(std::move(kv.second));
    return out;
}

}  // namespace topo
