#include "qia_memory/memory_engine.h"

#include <chrono>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

int main() {
    using namespace qia_memory;
    using Clock = std::chrono::steady_clock;

    constexpr size_t kDim = 1024;  // Realistic 1024-dim embeddings (e.g. Qwen3-Embedding-0.6B)
    const int recall_sizes[] = {10, 24, 50, 100, 200, 500, 1000, 2000};
    const int topo_sizes[] = {50, 75, 120, 200, 500};

    std::mt19937 rng(20261226);
    std::normal_distribution<float> gauss(0.0f, 1.0f);

    // Generate 40 synthetic topic centroids in 1024d so kNN manifold & communities are realistic
    constexpr int kTopics = 40;
    std::vector<std::vector<float>> centroids(kTopics, std::vector<float>(kDim));
    for (int t = 0; t < kTopics; ++t) {
        for (size_t d = 0; d < kDim; ++d) centroids[static_cast<size_t>(t)][d] = gauss(rng);
        MemoryEngine::normalize_l2(centroids[static_cast<size_t>(t)]);
    }

    static const char* kVocab[] = {
        "gateway", "sqlite", "postgres", "vector", "manifold", "qubo", "ising", "topology",
        "homology", "cmake", "compiler", "latency", "offload", "quantization", "session", "token"
    };

    auto make_vec = [&](int topic, float noise_scale) {
        std::vector<float> v(kDim);
        const auto& c = centroids[static_cast<size_t>(topic % kTopics)];
        for (size_t d = 0; d < kDim; ++d) v[d] = c[d] + noise_scale * gauss(rng);
        MemoryEngine::normalize_l2(v);
        return v;
    };

    std::printf("=== qia-topology-memory v0.2 Scale Benchmark (1024-dim embeddings) ===\n\n");
    std::printf("[Online Recall Latency: O(N) Incremental Manifold + O(M^2) Frustrated QUBO]\n");
    std::printf("  %-12s | %-14s | %-14s\n", "Memories (N)", "Single Recall", "Insert Avg");
    std::printf("  -------------+----------------+---------------\n");

    for (int n : recall_sizes) {
        MemoryEngine eng;
        auto t_ins0 = Clock::now();
        for (int i = 0; i < n; ++i) {
            const int topic = i % kTopics;
            std::string text = std::string("Cross-session technical note about ") +
                               kVocab[topic % 16] + " and " + kVocab[(i * 7 + 3) % 16] +
                               " configuration revision #" + std::to_string(i);
            eng.add("m_" + std::to_string(i),
                    (i % 25 == 0) ? MemoryKind::Core : MemoryKind::Episodic,
                    text, "sess_" + std::to_string(i % 19), 1800000000 + i * 60,
                    make_vec(topic, 0.45f), /*deduplicate=*/false);
        }
        auto t_ins1 = Clock::now();
        const double ins_avg_ms =
            std::chrono::duration<double, std::milli>(t_ins1 - t_ins0).count() / static_cast<double>(n);

        std::vector<float> qvec = make_vec(3, 0.25f);
        const std::string query = "What is the current sqlite and manifold configuration?";

        // Warm-up + 20-iteration average
        constexpr int kTrials = 20;
        size_t total_recalled = 0;
        auto t0 = Clock::now();
        for (int tr = 0; tr < kTrials; ++tr) {
            auto r = eng.recall(query, "sess_live", 6, 4, 1800200000, qvec);
            total_recalled += r.core.size() + r.episodic.size();
        }
        auto t1 = Clock::now();
        const double recall_ms =
            std::chrono::duration<double, std::milli>(t1 - t0).count() / static_cast<double>(kTrials);

        std::printf("  %-12d | %9.3f ms   | %9.4f ms   (selected=%zu)\n",
                    n, recall_ms, ins_avg_ms, total_recalled / kTrials);
    }

    std::printf("\n[Topological Consolidation Latency: Community-Partitioned Z2 Vietoris-Rips (dim=2)]\n");
    std::printf("  %-12s | %-14s | %-12s | %-11s\n", "Memories (N)", "analyze_topo", "Active Seen", "Communities");
    std::printf("  -------------+----------------+--------------+------------\n");

    for (int n : topo_sizes) {
        MemoryEngine eng;
        for (int i = 0; i < n; ++i) {
            const int topic = i % 12;
            std::string text = std::string("Episodic observation on ") + kVocab[topic] +
                               " subsystem item " + std::to_string(i);
            eng.add("t_" + std::to_string(i), MemoryKind::Episodic, text,
                    "sess_" + std::to_string(i % 11), 1800000000 + i * 30,
                    make_vec(topic, 0.38f), /*deduplicate=*/false);
        }
        // Force kNN cache warm before timing pure analyze_topology()
        eng.recall("warmup", "sess_live", 2, 2, 1800200000, make_vec(0, 0.2f));

        constexpr int kTrials = 5;
        TopologyReport rep;
        auto t0 = Clock::now();
        for (int tr = 0; tr < kTrials; ++tr) {
            rep = eng.analyze_topology();
        }
        auto t1 = Clock::now();
        const double topo_ms =
            std::chrono::duration<double, std::milli>(t1 - t0).count() / static_cast<double>(kTrials);

        std::printf("  %-12d | %9.3f ms   | %-12d | %-11d (beta0=%d, beta1=%d, H0_promo=%d)\n",
                    n, topo_ms, rep.total_active, rep.communities,
                    rep.beta0, rep.beta1, rep.promotable_clusters);
    }

    return 0;
}
