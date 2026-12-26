#include "qia_memory/memory_engine.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

static void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        std::exit(1);
    }
}

static bool contains_id(const std::vector<qia_memory::MemoryRecord>& list, const std::string& id) {
    for (const auto& m : list) {
        if (m.id == id) return true;
    }
    return false;
}

int main() {
    using namespace qia_memory;
    const int64_t t_now = 1800000000;

    // ---------------- Test 1: Antiferromagnetic Contradiction Resolution ----------------
    // Older episodic memory says Postgres; newer revision says "switched to SQLite instead".
    // Both share anchor tokens & high semantic similarity; the frustrated QUBO Hamiltonian
    // should select ONLY the newer preference and suppress the superseded one!
    {
        EngineConfig cfg;
        cfg.sim_floor = 0.20f;
        cfg.sim_span = 0.80f;
        MemoryEngine eng(cfg);

        eng.add("m_old_db", MemoryKind::Episodic,
                "Our local storage backend uses PostgreSQL database server",
                "sess_1", t_now - 86400 * 5, {0.92f, 0.39f, 0.0f, 0.0f}, false);
        eng.add("m_new_db", MemoryKind::Episodic,
                "We switched to SQLite database instead of PostgreSQL for local storage",
                "sess_2", t_now - 3600, {0.95f, 0.31f, 0.0f, 0.0f}, false);
        eng.add("m_unrelated", MemoryKind::Episodic,
                "Weekend hiking trail weather forecast for mountains",
                "sess_3", t_now - 1800, {0.0f, 0.0f, 1.0f, 0.0f}, false);

        auto res = eng.recall("What database engine does our local storage backend use?",
                              "sess_live", 6, 4, t_now, {0.94f, 0.34f, 0.0f, 0.0f});

        check(contains_id(res.episodic, "m_new_db"), "Newer revised database preference must be recalled");
        check(!contains_id(res.episodic, "m_old_db"), "Contradicted older database memory must be suppressed by QUBO");
        check(!contains_id(res.episodic, "m_unrelated"), "Unrelated memory must be gated out");
    }

    // ---------------- Test 2: Zero-Noise Relevance Gate ----------------
    {
        MemoryEngine eng;
        eng.add("m_cpp", MemoryKind::Episodic,
                "Compile C++17 gateway with MSVC /O2 optimization",
                "sess_1", t_now - 100, {1.0f, 0.0f, 0.0f, 0.0f}, false);

        auto res = eng.recall("How do I bake sourdough bread at home?",
                              "sess_live", 6, 4, t_now, {0.0f, 1.0f, 0.0f, 0.0f});
        check(res.episodic.empty(), "Completely unrelated query must return 0 episodic memories");
    }

    // ---------------- Test 3: Z2 Persistent Homology H0 Cluster Promotion & H1 Loop Detection ----------------
    {
        EngineConfig cfg;
        cfg.sim_floor = 0.0f;
        cfg.sim_span = 1.0f;
        cfg.h0_cluster_eps = 0.35;
        cfg.h1_min_persistence = 0.05;
        MemoryEngine eng(cfg);

        // Dense H0 cluster of 3 episodic memories (high cosine + shared lexical tokens -> distance < 0.35)
        eng.add("c1", MemoryKind::Episodic, "User builds zero-dependency C++17 local inference gateway",
                "s1", t_now - 300, {1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}, false);
        eng.add("c2", MemoryKind::Episodic, "User writes zero-dependency C++17 inference server gateway",
                "s2", t_now - 200, {0.99f, 0.08f, 0.0f, 0.0f, 0.0f, 0.0f}, false);
        eng.add("c3", MemoryKind::Episodic, "User prefers zero-dependency C++17 local gateway tools",
                "s3", t_now - 100, {0.99f, -0.08f, 0.0f, 0.0f, 0.0f, 0.0f}, false);

        auto topo_h0 = eng.analyze_topology();
        check(topo_h0.promotable_clusters == 1, "Tight 3-node episodic cluster must be flagged for H0 Core promotion");

        eng.apply_cluster_promotion({"c1", "c2", "c3"}, "core_1",
                                    "User builds zero-dependency C++17 local inference infrastructure",
                                    {1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f});
        int enabled_cnt = 0;
        for (const auto& r : eng.records()) if (r.enabled) ++enabled_cnt;
        check(enabled_cnt == 1, "Promoting H0 cluster must retire 3 episodic nodes and keep 1 Core node");

        // Construct an explicit 4-cycle on a cone around the z-axis:
        // Adjacent dot = z^2 = 0.5776; opposite dot = z^2 - r^2 = 0.1552 -> persistent H1 loop!
        MemoryEngine cone_eng(cfg);
        const float z = 0.76f;
        const float r = std::sqrt(1.0f - z * z);  // ~0.6499
        // Adjacent dot = z^2 = 0.5776; opposite dot = z^2 - r^2 = 0.1552!
        cone_eng.add("loop_0", MemoryKind::Episodic, "hardware quantization memory constraint", "s1", t_now, {r, 0.0f, z}, false);
        cone_eng.add("loop_1", MemoryKind::Episodic, "sparse expert offloading bandwidth", "s2", t_now, {0.0f, r, z}, false);
        cone_eng.add("loop_2", MemoryKind::Episodic, "latency throughput token scheduling", "s3", t_now, {-r, 0.0f, z}, false);
        cone_eng.add("loop_3", MemoryKind::Episodic, "context cache compression sizing", "s4", t_now, {0.0f, -r, z}, false);

        auto topo_h1 = cone_eng.analyze_topology();
        check(topo_h1.longest_h1_persistence > 0.15, "4-cycle on semantic manifold must produce a persistent H1 loop");
        check(topo_h1.h1_cycle_to_fill.size() >= 3, "H1 cycle-filling candidate set must return loop vertices");
    }

    std::printf("test_memory_engine PASSED (contradiction QUBO, zero-noise gate, H0 promotion, H1 loop detection)\n");
    return 0;
}
