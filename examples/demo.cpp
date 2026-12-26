#include "qia_memory/memory_engine.h"

#include <cmath>
#include <cstdio>
#include <ctime>
#include <string>
#include <vector>

int main() {
    using namespace qia_memory;
    const int64_t now = static_cast<int64_t>(std::time(nullptr));

    EngineConfig cfg;
    cfg.sim_floor = 0.15f;
    cfg.sim_span = 0.85f;
    MemoryEngine engine(cfg);

    std::printf("=== QIA x Topology Memory Engine Demo ===\n\n");

    // 1. Populate cross-session memories (synthetic engineering scenario)
    // Pinned Core rule (always active across every turn) + topic-specific unpinned Core memory
    engine.add("core_lang", MemoryKind::Core,
               "Primary systems language is zero-dependency C++17",
               "sess_01", now - 86400 * 14, {0.95f, 0.31f, 0.0f, 0.0f}, true, /*pinned=*/true);
    engine.add("core_unrelated", MemoryKind::Core,
               "Team weekly standup meeting is scheduled on Friday morning",
               "sess_01", now - 86400 * 10, {0.0f, 0.0f, 0.0f, 1.0f}, true, /*pinned=*/false);

    engine.add("epi_db_old", MemoryKind::Episodic,
               "Session store uses JSON flat files with bge-small-en 384d embeddings",
               "sess_02", now - 86400 * 6, {0.10f, 0.96f, 0.26f, 0.0f});

    engine.add("epi_db_new", MemoryKind::Episodic,
               "We migrated to Qwen3-Embedding 1024d vectors instead of bge-small-en 384d",
               "sess_05", now - 3600, {0.12f, 0.98f, 0.16f, 0.0f});

    // Dense H0 episodic cluster (3 closely related observations ready for Core promotion)
    engine.add("epi_opt_1", MemoryKind::Episodic,
               "User optimizes sparse MoE offloading for 8GB GPU VRAM",
               "sess_03", now - 86400 * 3, {0.0f, 0.0f, 0.99f, 0.14f}, false);
    engine.add("epi_opt_2", MemoryKind::Episodic,
               "User tunes hybrid CPU/GPU MoE offloading under 8GB GPU VRAM",
               "sess_04", now - 86400 * 2, {0.0f, 0.0f, 0.99f, 0.10f}, false);
    engine.add("epi_opt_3", MemoryKind::Episodic,
               "User benchmarks MoE GPU VRAM offloading and flash attention",
               "sess_06", now - 7200, {0.0f, 0.0f, 0.99f, 0.18f}, false);

    // 2. Online Recall: Antiferromagnetic QUBO selects newer embedding migration, suppresses superseded 384d note
    const std::string query = "Which embedding model does the session store currently use?";
    auto recalled = engine.recall(query, "sess_live", 6, 4, now, {0.11f, 0.97f, 0.21f, 0.0f});

    std::printf("[Query] %s\n", query.c_str());
    for (const auto& m : recalled.core) {
        std::printf("  [Core]     (%s) %s\n", m.id.c_str(), m.content.c_str());
    }
    for (const auto& m : recalled.episodic) {
        std::printf("  [Recalled] (%s) %s\n", m.id.c_str(), m.content.c_str());
    }

    // 3. Offline / On-Demand Persistent Homology (Z2 Vietoris-Rips) Consolidation Analysis
    auto report = engine.analyze_topology();
    std::printf("\n[Topology Report (Vietoris-Rips Z2, dim=2)]\n");
    std::printf("  Active memories       : %d\n", report.total_active);
    std::printf("  Betti_0 (components)  : %d\n", report.beta0);
    std::printf("  Betti_1 (1D loops)    : %d\n", report.beta1);
    std::printf("  kNN communities       : %d\n", report.communities);
    std::printf("  Promotable H0 clusters: %d\n", report.promotable_clusters);
    std::printf("  Longest H1 persistence: %.4f\n", report.longest_h1_persistence);

    for (size_t i = 0; i < report.h0_clusters_to_promote.size(); ++i) {
        std::printf("  -> H0 Cluster #%zu ready to synthesize into Core Memory:\n", i + 1);
        for (const auto& m : report.h0_clusters_to_promote[i]) {
            std::printf("       - (%s) %s\n", m.id.c_str(), m.content.c_str());
        }
    }

    return 0;
}
