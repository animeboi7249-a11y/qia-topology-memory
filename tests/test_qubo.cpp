#include "qia_memory/qubo.h"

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
    // 1. Verify exact vs anneal & tabu on a 10-node weighted MaxCut instance
    std::vector<std::tuple<int, int, double>> edges = {
        {0, 1, 1.5}, {1, 2, 2.0}, {2, 3, 1.0}, {3, 4, 2.5}, {4, 0, 1.2},
        {0, 5, 1.8}, {2, 6, 1.4}, {5, 6, 2.2}, {6, 7, 1.1}, {7, 8, 1.7},
        {8, 9, 1.9}, {9, 5, 1.3}, {1, 8, 0.9}, {3, 7, 1.6}
    };
    qubo::Model m = qubo::Model::max_cut(10, edges);

    auto ex = qubo::exact(m);
    auto sa = qubo::anneal(m, 42, 15000, 6);
    auto tb = qubo::tabu(m, 42, 3000, 3);

    check(std::fabs(sa.energy - ex.energy) < 1e-6, "SA must match exact ground state on 10-node MaxCut");
    check(std::fabs(tb.energy - ex.energy) < 1e-6, "Tabu must match exact ground state on 10-node MaxCut");

    // 2. Verify flip_delta matches full energy recomputation across all bits
    std::vector<int> probe = {1, 0, 1, 1, 0, 0, 1, 0, 1, 0};
    double base_e = m.energy(probe);
    for (int k = 0; k < 10; ++k) {
        double d = m.flip_delta(probe, k);
        probe[static_cast<size_t>(k)] ^= 1;
        double e2 = m.energy(probe);
        probe[static_cast<size_t>(k)] ^= 1;
        check(std::fabs((e2 - base_e) - d) < 1e-9, "flip_delta must equal exact energy difference");
    }

    // 3. Verify QUBO <-> Ising equivalence across all 2^6 states
    qubo::Model m6(6);
    m6.add(0, 0, -1.2);
    m6.add(2, 2, 0.7);
    m6.add(4, 4, -0.5);
    m6.add(0, 1, 1.4);
    m6.add(1, 3, -0.9);
    m6.add(2, 5, 2.1);
    m6.set_offset(0.35);

    std::vector<std::vector<double>> J;
    std::vector<double> h;
    double c = 0.0;
    m6.to_ising(J, h, c);
    for (int mask = 0; mask < (1 << 6); ++mask) {
        std::vector<int> x(6), s(6);
        for (int i = 0; i < 6; ++i) {
            x[static_cast<size_t>(i)] = (mask >> i) & 1;
            s[static_cast<size_t>(i)] = 2 * x[static_cast<size_t>(i)] - 1;
        }
        double e_qubo = m6.energy(x);
        double e_ising = c;
        for (int i = 0; i < 6; ++i) {
            e_ising += h[static_cast<size_t>(i)] * s[static_cast<size_t>(i)];
            for (int j = i + 1; j < 6; ++j) {
                e_ising += J[static_cast<size_t>(i)][static_cast<size_t>(j)] *
                           s[static_cast<size_t>(i)] * s[static_cast<size_t>(j)];
            }
        }
        check(std::fabs(e_qubo - e_ising) < 1e-9, "Ising spin energy must exactly match QUBO energy");
    }

    // 4. Verify fixed-cardinality solver selects exactly k bits and finds ground state
    auto fc_ex = qubo::exact_fixed_cardinality(m, 4);
    auto fc_sa = qubo::anneal_fixed_cardinality(m, 4, 123, 5000);
    int ones = 0;
    for (int b : fc_sa.x) ones += b;
    check(ones == 4, "anneal_fixed_cardinality must preserve sum(x) == k");
    check(std::fabs(fc_sa.energy - fc_ex.energy) < 1e-6, "fixed-cardinality solver must match exact");

    std::printf("test_qubo PASSED (exact=%.4f, sa=%.4f, tabu=%.4f)\n", ex.energy, sa.energy, tb.energy);
    return 0;
}
