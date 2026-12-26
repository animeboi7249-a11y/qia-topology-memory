// topo.h - Persistent Homology from scratch (Vietoris-Rips filtration over Z2, H0 / H1 / H2).
//
// Pipeline:
//   points / distance matrix -> simplices up to `max_dim` -> filtration by max edge length
//   -> boundary matrix reduction over Z2 (flat O(1) index tables + pivot array)
//   -> persistence intervals [birth, death) -> Betti numbers beta_d(eps) at any filtration scale.
//
// Part of qia-topology-memory (Core White Topology Engine).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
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
// Uses zero-heap-allocation RawSimplex sorting, flat O(1) vertex/edge lookup tables, and flat pivot array.
inline Result rips_from_distances(const std::vector<std::vector<double>>& d, int max_dim = 2,
                                  double max_radius = std::numeric_limits<double>::infinity()) {
    const int n = static_cast<int>(d.size());
    if (n < 2) throw std::runtime_error("topo::rips_from_distances(): need at least 2 points");
    if (max_dim > 2) throw std::runtime_error("topo::rips_from_distances(): max_dim > 2 not supported");

    struct RawSimplex {
        double filt;
        int dim;
        int v0;
        int v1;
        int v2;
    };

    std::vector<RawSimplex> raw;
    raw.reserve(static_cast<size_t>(n + (n * (n - 1)) / 2));

    for (int i = 0; i < n; ++i) {
        raw.push_back({0.0, 0, i, -1, -1});
    }

    // Adjacency list of valid edges (d <= max_radius) accelerates triangle enumeration dramatically.
    std::vector<std::vector<int>> valid_nbrs(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
        for (int j = i + 1; j < n; ++j) {
            const double dij = d[static_cast<size_t>(i)][static_cast<size_t>(j)];
            if (dij <= max_radius) {
                raw.push_back({dij, 1, i, j, -1});
                valid_nbrs[static_cast<size_t>(i)].push_back(j);
            }
        }
    }

    if (max_dim >= 2) {
        for (int i = 0; i < n; ++i) {
            const auto& ni = valid_nbrs[static_cast<size_t>(i)];
            const size_t deg = ni.size();
            for (size_t a = 0; a < deg; ++a) {
                const int j = ni[a];
                const double dij = d[static_cast<size_t>(i)][static_cast<size_t>(j)];
                for (size_t b = a + 1; b < deg; ++b) {
                    const int k = ni[b];
                    const double djk = d[static_cast<size_t>(j)][static_cast<size_t>(k)];
                    if (djk > max_radius) continue;
                    const double dik = d[static_cast<size_t>(i)][static_cast<size_t>(k)];
                    const double f = std::max({dij, dik, djk});
                    raw.push_back({f, 2, i, j, k});
                }
            }
        }
    }

    // Total filtration order: by scale, then by dimension, then lexicographically by vertices.
    std::sort(raw.begin(), raw.end(), [](const RawSimplex& a, const RawSimplex& b) {
        if (a.filt != b.filt) return a.filt < b.filt;
        if (a.dim != b.dim) return a.dim < b.dim;
        if (a.v0 != b.v0) return a.v0 < b.v0;
        if (a.v1 != b.v1) return a.v1 < b.v1;
        return a.v2 < b.v2;
    });

    const size_t m = raw.size();
    std::vector<int> vid(static_cast<size_t>(n), -1);
    std::vector<int> eid(static_cast<size_t>(n) * static_cast<size_t>(n), -1);
    double max_sc = 0.0;

    for (size_t idx = 0; idx < m; ++idx) {
        const auto& rs = raw[idx];
        if (rs.filt > max_sc) max_sc = rs.filt;
        if (rs.dim == 0) {
            vid[static_cast<size_t>(rs.v0)] = static_cast<int>(idx);
        } else if (rs.dim == 1) {
            eid[static_cast<size_t>(rs.v0) * static_cast<size_t>(n) + static_cast<size_t>(rs.v1)] =
                static_cast<int>(idx);
        }
    }

    // Standard column reduction over Z2 using flat pivot lookup and reusable scratch buffer.
    std::vector<std::vector<int>> cols(m);
    std::vector<int> pivot(m, -1);  // row -> column
    std::vector<uint8_t> paired(m, 0);
    std::vector<Interval> intervals;
    intervals.reserve(static_cast<size_t>(n * 2));

    std::vector<int> c;
    std::vector<int> scratch;
    c.reserve(32);
    scratch.reserve(32);

    for (size_t j = 0; j < m; ++j) {
        const auto& rs = raw[j];
        c.clear();
        if (rs.dim == 1) {
            int a = vid[static_cast<size_t>(rs.v0)];
            int b = vid[static_cast<size_t>(rs.v1)];
            if (a > b) std::swap(a, b);
            c.push_back(a);
            c.push_back(b);
        } else if (rs.dim == 2) {
            int e0 = eid[static_cast<size_t>(rs.v0) * static_cast<size_t>(n) + static_cast<size_t>(rs.v1)];
            int e1 = eid[static_cast<size_t>(rs.v0) * static_cast<size_t>(n) + static_cast<size_t>(rs.v2)];
            int e2 = eid[static_cast<size_t>(rs.v1) * static_cast<size_t>(n) + static_cast<size_t>(rs.v2)];
            if (e0 > e1) std::swap(e0, e1);
            if (e1 > e2) std::swap(e1, e2);
            if (e0 > e1) std::swap(e0, e1);
            c.push_back(e0);
            c.push_back(e1);
            c.push_back(e2);
        }

        while (!c.empty()) {
            const int lo = c.back();
            const int pcol = pivot[static_cast<size_t>(lo)];
            if (pcol < 0) break;

            const auto& pc = cols[static_cast<size_t>(pcol)];
            scratch.clear();
            size_t ia = 0, ib = 0;
            while (ia < c.size() && ib < pc.size()) {
                if (c[ia] < pc[ib]) {
                    scratch.push_back(c[ia++]);
                } else if (pc[ib] < c[ia]) {
                    scratch.push_back(pc[ib++]);
                } else {
                    ++ia;
                    ++ib;
                }
            }
            while (ia < c.size()) scratch.push_back(c[ia++]);
            while (ib < pc.size()) scratch.push_back(pc[ib++]);
            c.swap(scratch);
        }

        if (!c.empty()) {
            const int lo = c.back();
            pivot[static_cast<size_t>(lo)] = static_cast<int>(j);
            paired[static_cast<size_t>(lo)] = 1;
            paired[j] = 1;  // clearing optimization: column j has non-zero reduced boundary so cannot birth a cycle
            cols[j] = c;

            const auto& birth_s = raw[static_cast<size_t>(lo)];
            Interval iv;
            iv.dim = birth_s.dim;
            iv.birth = birth_s.filt;
            iv.death = rs.filt;
            if (birth_s.dim == 0) iv.v = {birth_s.v0};
            else if (birth_s.dim == 1) iv.v = {birth_s.v0, birth_s.v1};
            else iv.v = {birth_s.v0, birth_s.v1, birth_s.v2};
            intervals.push_back(std::move(iv));
        }
    }

    // Unpaired zero-boundary columns correspond to essential (infinite) homology classes.
    for (size_t j = 0; j < m; ++j) {
        if (!cols[j].empty() || paired[j]) continue;
        const auto& rs = raw[j];
        if (rs.dim > max_dim) continue;
        Interval iv;
        iv.dim = rs.dim;
        iv.birth = rs.filt;
        iv.death = std::numeric_limits<double>::infinity();
        if (rs.dim == 0) iv.v = {rs.v0};
        else if (rs.dim == 1) iv.v = {rs.v0, rs.v1};
        else iv.v = {rs.v0, rs.v1, rs.v2};
        intervals.push_back(std::move(iv));
    }

    Result r;
    r.simplices.resize(m);
    for (size_t idx = 0; idx < m; ++idx) {
        const auto& rs = raw[idx];
        Simplex& s = r.simplices[idx];
        s.dim = rs.dim;
        s.filt = rs.filt;
        s.id = static_cast<int>(idx);
        if (rs.dim == 0) s.v = {rs.v0};
        else if (rs.dim == 1) s.v = {rs.v0, rs.v1};
        else s.v = {rs.v0, rs.v1, rs.v2};
    }
    r.intervals = std::move(intervals);
    r.max_scale = max_sc;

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
    auto find = [&](int x) {
        int root = x;
        while (p[static_cast<size_t>(root)] != root) root = p[static_cast<size_t>(root)];
        while (p[static_cast<size_t>(x)] != root) {
            int next = p[static_cast<size_t>(x)];
            p[static_cast<size_t>(x)] = root;
            x = next;
        }
        return root;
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
