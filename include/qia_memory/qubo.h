// qubo.h - Sparse QUBO / Ising combinatorial optimization foundation (header-only, C++17, zero dependencies).
//
//   QUBO:  minimize  x^T Q x + offset,  x_i in {0, 1}
//   Ising: minimize  sum_{i,j} J_ij s_i s_j + sum_i h_i s_i + c,  s_i in {-1, +1}
//
// Solvers:
//   exact()                    - brute force bitmask ground truth (n <= 24)
//   exact_fixed_cardinality()  - exact combinatorial solver for sum x_i = k
//   anneal()                   - multi-restart geometric simulated annealing (1-flip)
//   tabu()                     - 1-flip tabu search with aspiration criterion
//   anneal_fixed_cardinality() - swap-neighborhood annealing (or exact when n <= 16) keeping sum x_i = k
//
// Part of qia-topology-memory (Core White QIA Engine).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

namespace qubo {

struct Result {
    std::vector<int> x;       // binary assignment {0, 1}^n
    double energy = 0.0;      // objective value at x
    long long evaluations = 0;
    int restarts = 0;
};

// Sparse upper-triangular QUBO model: diagonal terms are linear; off-diagonal (i < j) are quadratic couplings.
class Model {
  public:
    explicit Model(int n = 0) : n_(n), diag_(static_cast<size_t>(n), 0.0), adj_(static_cast<size_t>(n)) {}

    int size() const { return n_; }

    void add(int i, int j, double v) {
        if (i > j) std::swap(i, j);
        if (i == j) {
            diag_[static_cast<size_t>(i)] += v;
            return;
        }
        auto& ai = adj_[static_cast<size_t>(i)];
        for (auto& e : ai) {
            if (e.first == j) {
                e.second += v;
                return;
            }
        }
        ai.emplace_back(j, v);
        adj_[static_cast<size_t>(j)].emplace_back(i, v);
    }

    void set_offset(double v) { offset_ = v; }
    double offset() const { return offset_; }

    // Full energy: sum_i Q_ii x_i + sum_{i<j} Q_ij x_i x_j + offset
    double energy(const std::vector<int>& x) const {
        double e = offset_;
        for (int i = 0; i < n_; ++i) {
            if (!x[static_cast<size_t>(i)]) continue;
            e += diag_[static_cast<size_t>(i)];
            for (const auto& [j, v] : adj_[static_cast<size_t>(i)]) {
                if (j > i && x[static_cast<size_t>(j)]) e += v;
            }
        }
        return e;
    }

    // Incremental O(deg k) energy change from flipping bit k (caller has not flipped x[k] yet).
    double flip_delta(const std::vector<int>& x, int k) const {
        const int xk = x[static_cast<size_t>(k)];
        double d = diag_[static_cast<size_t>(k)] * (1 - 2 * xk);
        for (const auto& [j, v] : adj_[static_cast<size_t>(k)]) {
            const int xj = x[static_cast<size_t>(j)];
            const int before = xk * xj;
            const int after = (1 - xk) * xj;
            if (before != after) d += v * (after - before);
        }
        return d;
    }

    // Algebraic equivalence to Ising spin glass via x_i = (s_i + 1) / 2, s_i in {-1, +1}.
    void to_ising(std::vector<std::vector<double>>& J, std::vector<double>& h, double& c) const {
        J.assign(static_cast<size_t>(n_), std::vector<double>(static_cast<size_t>(n_), 0.0));
        h.assign(static_cast<size_t>(n_), 0.0);
        c = offset_;
        for (int i = 0; i < n_; ++i) {
            c += diag_[static_cast<size_t>(i)] * 0.5;
            h[static_cast<size_t>(i)] += diag_[static_cast<size_t>(i)] * 0.5;
            for (const auto& [j, v] : adj_[static_cast<size_t>(i)]) {
                if (j < i) continue;
                c += v * 0.25;
                h[static_cast<size_t>(i)] += v * 0.25;
                h[static_cast<size_t>(j)] += v * 0.25;
                J[static_cast<size_t>(i)][static_cast<size_t>(j)] += v * 0.25;
                J[static_cast<size_t>(j)][static_cast<size_t>(i)] += v * 0.25;
            }
        }
    }

    // Weighted MaxCut formulated as QUBO minimization.
    static Model max_cut(int n, const std::vector<std::tuple<int, int, double>>& edges) {
        Model m(n);
        for (const auto& [u, v, w] : edges) {
            m.add(u, u, -w);
            m.add(v, v, -w);
            m.add(u, v, 2.0 * w);
            m.offset_ += 0.5 * w;
        }
        return m;
    }

  private:
    int n_;
    std::vector<double> diag_;
    std::vector<std::vector<std::pair<int, double>>> adj_;
    double offset_ = 0.0;
};

// ---------------- Exact Solvers ----------------

inline Result exact(const Model& m) {
    const int n = m.size();
    if (n > 24) throw std::runtime_error("qubo::exact(): n > 24 exceeds practical brute-force limit");
    Result r;
    r.x.assign(static_cast<size_t>(n), 0);
    if (n == 0) return r;
    double best = std::numeric_limits<double>::infinity();
    std::vector<int> x(static_cast<size_t>(n), 0);
    const uint64_t total = 1ull << n;
    for (uint64_t mask = 0; mask < total; ++mask) {
        for (int i = 0; i < n; ++i) x[static_cast<size_t>(i)] = static_cast<int>((mask >> i) & 1ull);
        const double e = m.energy(x);
        if (e < best) {
            best = e;
            r.x = x;
        }
    }
    r.energy = best;
    r.evaluations = static_cast<long long>(total);
    return r;
}

inline long long binom_capped(int n, int k, long long cap = 1000000LL) {
    if (k < 0 || k > n) return 0;
    if (k == 0 || k == n) return 1;
    if (k > n - k) k = n - k;
    long long res = 1;
    for (int i = 1; i <= k; ++i) {
        res = (res * (n - k + i)) / i;
        if (res > cap) return cap + 1;
    }
    return res;
}

inline Result exact_fixed_cardinality(const Model& m, int k) {
    const int n = m.size();
    Result r;
    r.x.assign(static_cast<size_t>(n), 0);
    if (k <= 0 || n == 0) return r;
    k = std::min(k, n);

    // Pre-flatten dense upper-triangular table for O(k^2) fast combination evaluation
    std::vector<double> diag(static_cast<size_t>(n), 0.0);
    std::vector<double> pair_q(static_cast<size_t>(n) * static_cast<size_t>(n), 0.0);
    std::vector<int> probe(static_cast<size_t>(n), 0);
    const double base_off = m.energy(probe);
    for (int i = 0; i < n; ++i) {
        diag[static_cast<size_t>(i)] = m.flip_delta(probe, i);
    }
    for (int i = 0; i < n; ++i) {
        probe[static_cast<size_t>(i)] = 1;
        for (int j = i + 1; j < n; ++j) {
            pair_q[static_cast<size_t>(i) * static_cast<size_t>(n) + static_cast<size_t>(j)] =
                m.flip_delta(probe, j) - diag[static_cast<size_t>(j)];
        }
        probe[static_cast<size_t>(i)] = 0;
    }

    std::vector<int> comb(static_cast<size_t>(k));
    for (int i = 0; i < k; ++i) comb[static_cast<size_t>(i)] = i;
    std::vector<int> best_comb = comb;
    double best = std::numeric_limits<double>::infinity();

    while (true) {
        double e = base_off;
        for (int a = 0; a < k; ++a) {
            const int ia = comb[static_cast<size_t>(a)];
            e += diag[static_cast<size_t>(ia)];
            const size_t row = static_cast<size_t>(ia) * static_cast<size_t>(n);
            for (int b = a + 1; b < k; ++b) {
                e += pair_q[row + static_cast<size_t>(comb[static_cast<size_t>(b)])];
            }
        }
        ++r.evaluations;
        if (e < best) {
            best = e;
            best_comb = comb;
        }

        int pos = k - 1;
        while (pos >= 0 && comb[static_cast<size_t>(pos)] == n - k + pos) --pos;
        if (pos < 0) break;
        ++comb[static_cast<size_t>(pos)];
        for (int j = pos + 1; j < k; ++j) {
            comb[static_cast<size_t>(j)] = comb[static_cast<size_t>(j - 1)] + 1;
        }
    }

    for (int idx : best_comb) r.x[static_cast<size_t>(idx)] = 1;
    r.energy = best;
    return r;
}

// ---------------- Simulated Annealing (1-flip) ----------------

inline Result anneal(const Model& m, uint64_t seed = 12345, int sweeps = 20000,
                     int restarts = 8, double t0 = 1.0, double t1 = 1e-3) {
    const int n = m.size();
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> uni(0.0, 1.0);
    std::uniform_int_distribution<int> pick(0, std::max(0, n - 1));

    Result best;
    best.energy = std::numeric_limits<double>::infinity();
    best.x.assign(static_cast<size_t>(n), 0);
    if (n == 0) return best;

    for (int r = 0; r < restarts; ++r) {
        std::vector<int> x(static_cast<size_t>(n));
        for (auto& b : x) b = static_cast<int>(rng() & 1ull);
        double e = m.energy(x);
        if (e < best.energy) {
            best.energy = e;
            best.x = x;
        }
        for (int s = 0; s < sweeps; ++s) {
            const double t = t0 * std::pow(t1 / t0, static_cast<double>(s) / std::max(1, sweeps - 1));
            const int k = pick(rng);
            const double d = m.flip_delta(x, k);
            ++best.evaluations;
            if (d <= 0.0 || uni(rng) < std::exp(-d / std::max(t, 1e-12))) {
                x[static_cast<size_t>(k)] ^= 1;
                e += d;
                if (e < best.energy) {
                    best.energy = e;
                    best.x = x;
                }
            }
        }
        best.restarts = r + 1;
    }
    best.energy = m.energy(best.x);  // recompute to eliminate floating-point drift
    return best;
}

// ---------------- Tabu Search (1-flip with aspiration) ----------------

inline Result tabu(const Model& m, uint64_t seed = 999, int iterations = 20000, int tenure = 7) {
    const int n = m.size();
    Result r;
    r.x.assign(static_cast<size_t>(n), 0);
    if (n == 0) return r;
    std::vector<int> x(static_cast<size_t>(n), 0);
    for (int i = 0; i < n; ++i) x[static_cast<size_t>(i)] = static_cast<int>((seed >> (i % 63)) & 1ull);
    double e = m.energy(x);
    std::vector<int> tabu_until(static_cast<size_t>(n), 0);
    double best_e = e;
    std::vector<int> best_x = x;

    for (int it = 1; it <= iterations; ++it) {
        int best_k = -1;
        double best_d = std::numeric_limits<double>::infinity();
        for (int k = 0; k < n; ++k) {
            const double d = m.flip_delta(x, k);
            const bool is_tabu = tabu_until[static_cast<size_t>(k)] > it;
            if (is_tabu && !(e + d < best_e - 1e-12)) continue;  // aspiration
            if (d < best_d) {
                best_d = d;
                best_k = k;
            }
        }
        if (best_k < 0) break;
        x[static_cast<size_t>(best_k)] ^= 1;
        e += best_d;
        tabu_until[static_cast<size_t>(best_k)] = it + tenure;
        ++r.evaluations;
        if (e < best_e) {
            best_e = e;
            best_x = x;
        }
    }
    r.x = best_x;
    r.energy = m.energy(best_x);
    return r;
}

// ---------------- Fixed-Cardinality Annealing (swap moves, sum x_i = k) ----------------

inline Result anneal_fixed_cardinality(const Model& m, int k, uint64_t seed = 4242,
                                       int sweeps = 4000, double t0 = 0.5, double t1 = 1e-3) {
    const int n = m.size();
    Result r;
    r.x.assign(static_cast<size_t>(n), 0);
    if (k <= 0 || n == 0) return r;
    if (k >= n) {
        std::fill(r.x.begin(), r.x.end(), 1);
        r.energy = m.energy(r.x);
        return r;
    }
    // Whenever C(n, k) <= 15,000 (e.g. n <= 24, k <= 4 has C(24,4) = 10,626), solve EXACTLY in ~0.04 ms!
    if (n <= 16 || binom_capped(n, k, 15000LL) <= 15000LL) {
        return exact_fixed_cardinality(m, k);
    }

    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> uni(0.0, 1.0);

    std::vector<int> idx(static_cast<size_t>(n));
    std::iota(idx.begin(), idx.end(), 0);
    std::shuffle(idx.begin(), idx.end(), rng);

    std::vector<int> x(static_cast<size_t>(n), 0);
    std::vector<int> ones(idx.begin(), idx.begin() + k);
    std::vector<int> zeros(idx.begin() + k, idx.end());
    for (int u : ones) x[static_cast<size_t>(u)] = 1;

    std::uniform_int_distribution<size_t> pick_one(0, ones.size() - 1);
    std::uniform_int_distribution<size_t> pick_zero(0, zeros.size() - 1);

    double e = m.energy(x);
    double best_e = e;
    std::vector<int> best_x = x;

    for (int s = 0; s < sweeps; ++s) {
        const double t = t0 * std::pow(t1 / t0, static_cast<double>(s) / std::max(1, sweeps - 1));
        const size_t zi = pick_zero(rng);
        const size_t oi = pick_one(rng);
        const int a = zeros[zi];  // 0 -> 1
        const int b = ones[oi];   // 1 -> 0

        const double da = m.flip_delta(x, a);
        x[static_cast<size_t>(a)] = 1;
        const double db = m.flip_delta(x, b);
        const double d = da + db;
        ++r.evaluations;

        if (d <= 0.0 || uni(rng) < std::exp(-d / std::max(t, 1e-12))) {
            x[static_cast<size_t>(b)] = 0;
            zeros[zi] = b;
            ones[oi] = a;
            e += d;
            if (e < best_e) {
                best_e = e;
                best_x = x;
            }
        } else {
            x[static_cast<size_t>(a)] = 0;
        }
    }
    r.x = best_x;
    r.energy = m.energy(best_x);
    return r;
}

}  // namespace qubo
