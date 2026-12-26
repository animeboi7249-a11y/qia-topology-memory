// memory_engine.h - Cross-Session QIA x Topology Memory Engine v0.2 (header-only, C++17, zero dependencies).
//
// Two-stage memory architecture for local & agentic AI systems:
//   1. Online Recall (recall) - O(N) Incremental Manifold + O(M^2) Frustrated QUBO:
//      - Pre-hashed sorted uint64 CJK/ASCII n-grams + optional L2-normalized dense embeddings
//      - Incremental cached sparse kNN manifold graph (zero O(N^2) rebuild on recall)
//      - Personalized PageRank (PPR) + 1-hop manifold propagation for multi-hop bridge recall
//      - Conflict-Aware, Super-Linear Redundancy & Temporal QUBO Hamiltonian ground-state selection:
//            H(x) = -sum_i (r_i + recency_i - tau) x_i
//                   + sum_{i<j} [lambda_sim * S_ij + lambda_dup * max(0, S_ij - s_dup)] x_i x_j
//                   + lambda_conf * sum_{i<j} C_ij x_i x_j
//        Two-tier antiferromagnetic contradiction coupling (C_ij) distinguishes explicit replacement
//        statements ("switched to", "instead", "gai-cheng") from additive/toggle polarity ("enable" vs
//        "disable"), suppressing superseded facts without dropping distinct attributes.
//
//   2. Offline / On-Demand Topological Consolidation (analyze_topology):
//      - Community-partitioned Vietoris-Rips Persistent Homology over Z2 (dim = 2) across the FULL
//        active memory store (no 75-node silent truncation)
//      - Detects tight H0 episodic clusters (beta_0) ready for promotion to permanent Core Memory
//      - Detects persistent H1 semantic loops (beta_1) for Cone Vertex synthesis.
//
//   3. Zero-Dependency Persistence:
//      - Built-in binary serialization (`save` / `load` / `save_stream` / `load_stream`).
#pragma once

#include "ctxsel.h"
#include "qubo.h"
#include "topo.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <ctime>
#include <fstream>
#include <functional>
#include <istream>
#include <limits>
#include <map>
#include <ostream>
#include <set>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace qia_memory {

enum class MemoryKind : uint8_t {
    Core = 0,     // Durable long-term user/system facts (zero temporal decay)
    Episodic = 1  // Cross-session episodic observations (gentle temporal decay + relevance gate)
};

struct MemoryRecord {
    std::string id;
    MemoryKind kind = MemoryKind::Episodic;
    std::string content;
    std::string source_session_id;
    int64_t created_at = 0;  // Unix epoch seconds
    bool enabled = true;
    bool pinned = false;     // If true (on Core records), always injected regardless of query topic
    std::vector<float> vec;  // Optional L2-normalized dense embedding (any dim, e.g., 1024d Qwen3-Embedding)
};

struct EngineConfig {
    // Similarity rebasing: sem_adj(cos) = clamp((cos - sim_floor) / sim_span, 0, 1).
    // Default calibrated for 1024d multilingual embeddings (e.g. Qwen3-Embedding-0.6B):
    //   unrelated <= 0.38 -> 0.0, identical >= 0.88 -> 1.0.
    float sim_floor = 0.38f;
    float sim_span = 0.50f;
    float dedup_cos_threshold = 0.85f;

    // Core memory gating: when true, unpinned Core memories must still be relevant to the query
    // (with zero time decay). Set `pinned = true` on global behavioral rules that apply to every turn.
    bool gate_core_by_relevance = true;
    double core_energy_tau = 0.22;

    // Personalized PageRank & 1-hop manifold bridge diffusion parameters
    int ppr_knn_k = 5;
    float ppr_min_sim = 0.12f;
    int ppr_iters = 16;
    float ppr_damping = 0.42f;
    float ppr_blend = 0.35f;
    float bridge_min_edge_sim = 0.36f;
    float bridge_gain = 0.72f;

    // Conflict-Aware, Super-Linear Redundancy & Temporal QUBO Hamiltonian parameters
    int max_candidates = 24;
    double episodic_decay_per_day = 0.008;
    double recency_bonus = 0.12;
    double episodic_energy_tau = 0.34;
    double lambda_sim = 0.28;      // Gentle diversity coupling for distinct related facts (S < 0.70)
    double dup_sim_hinge = 0.70;   // Hinge threshold above which paraphrase collapse activates
    double lambda_dup = 6.50;      // Super-linear repulsion collapsing N paraphrases to 1 canonical fact
    double lambda_conf = 1.35;     // Antiferromagnetic contradiction penalty
    int anneal_sweeps = 2400;
    uint64_t anneal_seed = 20261208ULL;

    // Persistent Homology (Z2 Vietoris-Rips) consolidation parameters
    int topo_max_nodes = 45;       // Max partition size per Vietoris-Rips subcomplex (< 5 ms at N=75..500)
    double topo_max_radius = 0.75;
    double topo_mid_eps = 0.45;    // Characteristic scale for reporting beta_0, beta_1
    double h0_cluster_eps = 0.34;  // Tight cluster distance (similarity >= 0.66)
    int h0_min_cluster_size = 3;
    double h1_min_persistence = 0.05;
};

struct RecallResult {
    std::vector<MemoryRecord> core;
    std::vector<MemoryRecord> episodic;
};

struct TopologyReport {
    int total_active = 0;
    int beta0 = 0;
    int beta1 = 0;
    int communities = 0;
    int promotable_clusters = 0;
    double longest_h1_persistence = 0.0;
    std::vector<std::vector<MemoryRecord>> h0_clusters_to_promote;
    std::vector<MemoryRecord> h1_cycle_to_fill;
};

class MemoryEngine {
  public:
    using EmbedderFn = std::function<std::vector<float>(const std::string&)>;

    explicit MemoryEngine(EngineConfig cfg = {}, EmbedderFn embedder = nullptr)
        : cfg_(cfg), embedder_(std::move(embedder)) {}

    void set_embedder(EmbedderFn fn) { embedder_ = std::move(fn); }
    const EngineConfig& config() const { return cfg_; }
    EngineConfig& mutable_config() { return cfg_; }
    const std::vector<MemoryRecord>& records() const { return records_; }
    size_t size() const { return records_.size(); }

    void clear() {
        records_.clear();
        cache_.clear();
        knn_cache_.clear();
        knn_dirty_ = false;
    }

    // Add a memory record (with optional cosine + exact deduplication). Returns pointer to inserted/existing record.
    const MemoryRecord* add(std::string id,
                            MemoryKind kind,
                            const std::string& content,
                            std::string source_session_id = "",
                            int64_t created_at = 0,
                            std::vector<float> precomputed_vec = {},
                            bool deduplicate = true,
                            bool pinned = false) {
        std::string trimmed = trim_ws(content);
        if (trimmed.empty()) return nullptr;
        if (created_at <= 0) created_at = static_cast<int64_t>(std::time(nullptr));

        std::vector<float> vec = std::move(precomputed_vec);
        if (vec.empty() && embedder_) vec = embedder_(trimmed);
        normalize_l2(vec);

        RecordCache meta = build_record_cache(trimmed);

        if (deduplicate) {
            const bool is_revision = (meta.pol_flags & (kPolReplace | kPolNegate)) != 0;
            for (size_t i = 0; i < records_.size(); ++i) {
                auto& ex = records_[i];
                if (!ex.enabled) continue;
                if (ex.content == trimmed) {
                    ex.created_at = std::max(ex.created_at, created_at);
                    if (pinned) ex.pinned = true;
                    return &ex;
                }
                if (!is_revision && !vec.empty() && ex.vec.size() == vec.size()) {
                    const bool opposite_toggle =
                        ((meta.pol_flags & kPolEnable) && (cache_[i].pol_flags & kPolNegate));
                    if (!opposite_toggle && cosine_sim(vec, ex.vec) > cfg_.dedup_cos_threshold) {
                        ex.created_at = std::max(ex.created_at, created_at);
                        if (pinned) ex.pinned = true;
                        return &ex;
                    }
                }
            }
        }

        MemoryRecord rec;
        rec.id = std::move(id);
        rec.kind = kind;
        rec.content = std::move(trimmed);
        rec.source_session_id = std::move(source_session_id);
        rec.created_at = created_at;
        rec.enabled = true;
        rec.pinned = pinned;
        rec.vec = std::move(vec);

        const int new_idx = static_cast<int>(records_.size());
        records_.push_back(std::move(rec));
        cache_.push_back(std::move(meta));

        if (!knn_dirty_) {
            insert_into_knn_cache(new_idx);
        }
        return &records_.back();
    }

    bool set_enabled(const std::string& id, bool enabled) {
        for (auto& r : records_) {
            if (r.id == id) {
                r.enabled = enabled;
                return true;
            }
        }
        return false;
    }

    bool set_pinned(const std::string& id, bool pinned) {
        for (auto& r : records_) {
            if (r.id == id) {
                r.pinned = pinned;
                return true;
            }
        }
        return false;
    }

    bool remove(const std::string& id) {
        for (size_t i = 0; i < records_.size(); ++i) {
            if (records_[i].id == id) {
                records_.erase(records_.begin() + static_cast<std::ptrdiff_t>(i));
                cache_.erase(cache_.begin() + static_cast<std::ptrdiff_t>(i));
                knn_dirty_ = true;
                return true;
            }
        }
        return false;
    }

    // Re-embed all records whose vector dimension does not match `expected_dim`.
    int migrate_embeddings(size_t expected_dim) {
        if (!embedder_ || expected_dim == 0) return 0;
        int migrated = 0;
        for (auto& rec : records_) {
            if (!rec.content.empty() && rec.vec.size() != expected_dim) {
                auto v = embedder_(rec.content);
                normalize_l2(v);
                if (v.size() == expected_dim) {
                    rec.vec = std::move(v);
                    ++migrated;
                }
            }
        }
        if (migrated > 0) knn_dirty_ = true;
        return migrated;
    }

    // Stage 1: Online cross-session recall via O(N) Incremental Manifold PPR + O(M^2) Frustrated QUBO.
    RecallResult recall(const std::string& query,
                        const std::string& current_session_id = "",
                        int max_core = 6,
                        int max_episodic = 4,
                        int64_t now_ts = 0,
                        std::vector<float> precomputed_qvec = {}) const {
        if (now_ts <= 0) now_ts = static_cast<int64_t>(std::time(nullptr));
        ensure_knn_cache();

        std::vector<float> qvec = std::move(precomputed_qvec);
        if (qvec.empty() && embedder_) qvec = embedder_(query);
        normalize_l2(qvec);
        const std::vector<uint64_t> q_grams = extract_hashed_grams(query);

        RecallResult out;
        std::vector<int> core_idx;
        std::vector<int> epi_idx;
        core_idx.reserve(32);
        epi_idx.reserve(records_.size());

        for (int i = 0; i < static_cast<int>(records_.size()); ++i) {
            const auto& m = records_[static_cast<size_t>(i)];
            if (!m.enabled) continue;
            if (m.kind == MemoryKind::Core) {
                if (m.pinned) {
                    if (static_cast<int>(out.core.size()) < max_core) out.core.push_back(m);
                } else {
                    core_idx.push_back(i);
                }
            } else {
                if (!current_session_id.empty() && m.source_session_id == current_session_id) continue;
                epi_idx.push_back(i);
            }
        }

        const int rem_core = max_core - static_cast<int>(out.core.size());
        if (rem_core > 0 && !core_idx.empty()) {
            if (!cfg_.gate_core_by_relevance && static_cast<int>(core_idx.size()) <= rem_core) {
                for (int idx : core_idx) out.core.push_back(records_[static_cast<size_t>(idx)]);
            } else {
                auto sel = select_subset_topo_qubo(core_idx, q_grams, qvec, now_ts, rem_core,
                                                   0.0, cfg_.gate_core_by_relevance, cfg_.core_energy_tau);
                for (auto& r : sel) out.core.push_back(std::move(r));
            }
        }

        if (max_episodic > 0 && !epi_idx.empty()) {
            out.episodic = select_subset_topo_qubo(epi_idx, q_grams, qvec, now_ts, max_episodic,
                                                   cfg_.episodic_decay_per_day, true, cfg_.episodic_energy_tau);
        }
        return out;
    }

    // Stage 2: Community-partitioned Vietoris-Rips Z2 Persistent Homology across ALL active memories.
    TopologyReport analyze_topology() const {
        ensure_knn_cache();

        TopologyReport rep;
        std::vector<int> active_idx;
        active_idx.reserve(records_.size());
        for (int i = 0; i < static_cast<int>(records_.size()); ++i) {
            if (records_[static_cast<size_t>(i)].enabled) active_idx.push_back(i);
        }

        const int n = static_cast<int>(active_idx.size());
        rep.total_active = n;
        if (n < 2) {
            rep.beta0 = n;
            rep.communities = n;
            return rep;
        }

        // Build sparse kNN graph over ALL active nodes in O(N * K_cache)
        std::vector<int> global_to_active(records_.size(), -1);
        for (int a = 0; a < n; ++a) global_to_active[static_cast<size_t>(active_idx[static_cast<size_t>(a)])] = a;

        ctxsel::Graph g;
        g.adj.resize(static_cast<size_t>(n));
        for (int a = 0; a < n; ++a) {
            const int gi = active_idx[static_cast<size_t>(a)];
            int kept = 0;
            for (const auto& nb : knn_cache_[static_cast<size_t>(gi)]) {
                if (nb.second < 0.15f) continue;
                const int b = global_to_active[static_cast<size_t>(nb.first)];
                if (b < 0) continue;
                g.adj[static_cast<size_t>(a)].emplace_back(b, nb.second);
                if (++kept >= cfg_.ppr_knn_k) break;
            }
        }

        auto labels = ctxsel::label_propagation(g, 20);
        std::map<int, std::vector<int>> comm_groups;
        for (int a = 0; a < n; ++a) {
            comm_groups[labels[static_cast<size_t>(a)]].push_back(active_idx[static_cast<size_t>(a)]);
        }
        rep.communities = static_cast<int>(comm_groups.size());

        const int max_sub = std::max(8, cfg_.topo_max_nodes);
        std::vector<std::vector<int>> partitions;
        if (n <= 24) {
            partitions.push_back(active_idx);
        } else {
            // Partition by communities so homology H_k(X_1 u X_2) = H_k(X_1) (+) H_k(X_2) covers all N memories
            // without cross-community noise triangles, keeping N=75 well under 5 ms!
            std::vector<int> singletons;
            for (auto& kv : comm_groups) {
                auto& grp = kv.second;
                if (grp.size() == 1) {
                    singletons.push_back(grp[0]);
                    continue;
                }
                for (size_t off = 0; off < grp.size(); off += static_cast<size_t>(max_sub)) {
                    const size_t end = std::min(grp.size(), off + static_cast<size_t>(max_sub));
                    if (end - off >= 2) {
                        partitions.emplace_back(grp.begin() + static_cast<std::ptrdiff_t>(off),
                                                grp.begin() + static_cast<std::ptrdiff_t>(end));
                    } else {
                        singletons.push_back(grp[off]);
                    }
                }
            }
            rep.beta0 += static_cast<int>(singletons.size());
        }

        for (const auto& part : partitions) {
            const int pn = static_cast<int>(part.size());
            if (pn < 2) {
                rep.beta0 += pn;
                continue;
            }

            std::vector<std::vector<double>> D(static_cast<size_t>(pn),
                                               std::vector<double>(static_cast<size_t>(pn), 0.0));
            for (int i = 0; i < pn; ++i) {
                for (int j = i + 1; j < pn; ++j) {
                    const float s = pair_similarity_idx(part[static_cast<size_t>(i)], part[static_cast<size_t>(j)]);
                    D[static_cast<size_t>(i)][static_cast<size_t>(j)] =
                        D[static_cast<size_t>(j)][static_cast<size_t>(i)] =
                            std::max(0.0, 1.0 - static_cast<double>(s));
                }
            }

            topo::Result vr = topo::rips_from_distances(D, 2, cfg_.topo_max_radius);
            auto betti_mid = vr.betti_at(cfg_.topo_mid_eps, 1);
            rep.beta0 += betti_mid.size() > 0 ? betti_mid[0] : 1;
            rep.beta1 += betti_mid.size() > 1 ? betti_mid[1] : 0;

            auto tight_clusters = topo::clusters_at_distance(D, cfg_.h0_cluster_eps);
            for (const auto& cl : tight_clusters) {
                std::vector<MemoryRecord> epi_members;
                for (int local_i : cl) {
                    const auto& rec = records_[static_cast<size_t>(part[static_cast<size_t>(local_i)])];
                    if (rec.kind == MemoryKind::Episodic) epi_members.push_back(rec);
                }
                if (static_cast<int>(epi_members.size()) >= cfg_.h0_min_cluster_size) {
                    ++rep.promotable_clusters;
                    rep.h0_clusters_to_promote.push_back(std::move(epi_members));
                }
            }

            const topo::Interval* best_h1 = nullptr;
            double part_h1_pers = 0.0;
            for (const auto& iv : vr.intervals) {
                if (iv.dim != 1) continue;
                const double p = iv.infinite() ? std::max(0.0, cfg_.topo_max_radius - iv.birth) : iv.persistence();
                if (p > part_h1_pers) {
                    part_h1_pers = p;
                    best_h1 = &iv;
                }
            }
            if (best_h1 && part_h1_pers >= cfg_.h1_min_persistence &&
                part_h1_pers > rep.longest_h1_persistence) {
                rep.longest_h1_persistence = part_h1_pers;
                rep.h1_cycle_to_fill.clear();
                const double fill_bound = best_h1->infinite() ? cfg_.topo_max_radius : (best_h1->death + 0.02);
                std::set<int> loop_verts(best_h1->v.begin(), best_h1->v.end());
                for (int u : best_h1->v) {
                    for (int w = 0; w < pn && loop_verts.size() < 5; ++w) {
                        if (loop_verts.count(w)) continue;
                        const double duw = D[static_cast<size_t>(u)][static_cast<size_t>(w)];
                        if (duw <= fill_bound && duw >= best_h1->birth * 0.6) {
                            loop_verts.insert(w);
                        }
                    }
                }
                for (int local_i : loop_verts) {
                    rep.h1_cycle_to_fill.push_back(records_[static_cast<size_t>(part[static_cast<size_t>(local_i)])]);
                }
            }
        }

        return rep;
    }

    // Apply H0 cluster promotion: retire redundant episodic nodes first, then add synthesized Core memory.
    void apply_cluster_promotion(const std::vector<std::string>& retired_ids,
                                 std::string new_core_id,
                                 const std::string& synthesized_core,
                                 std::vector<float> precomputed_vec = {},
                                 bool pinned = false) {
        if (synthesized_core.empty()) return;
        for (auto& m : records_) {
            if (std::find(retired_ids.begin(), retired_ids.end(), m.id) != retired_ids.end()) {
                m.enabled = false;
            }
        }
        add(std::move(new_core_id), MemoryKind::Core, synthesized_core, "topo_h0", 0,
            std::move(precomputed_vec), true, pinned);
    }

    // ---------------- Built-in Zero-Dependency Binary Persistence (QIAMEM02) ----------------

    bool save_stream(std::ostream& os) const {
        static const char kMagic[8] = {'Q', 'I', 'A', 'M', 'E', 'M', '0', '2'};
        os.write(kMagic, 8);
        const uint32_t count = static_cast<uint32_t>(records_.size());
        write_pod(os, count);
        for (const auto& r : records_) {
            write_str(os, r.id);
            const uint8_t kind_u8 = (r.kind == MemoryKind::Core) ? 0 : 1;
            const uint8_t flags = static_cast<uint8_t>((r.enabled ? 1u : 0u) | (r.pinned ? 2u : 0u));
            write_pod(os, kind_u8);
            write_pod(os, flags);
            write_pod(os, r.created_at);
            write_str(os, r.source_session_id);
            write_str(os, r.content);
            const uint32_t dim = static_cast<uint32_t>(r.vec.size());
            write_pod(os, dim);
            if (dim > 0) {
                os.write(reinterpret_cast<const char*>(r.vec.data()),
                         static_cast<std::streamsize>(dim * sizeof(float)));
            }
        }
        return os.good();
    }

    bool load_stream(std::istream& is) {
        char magic[8] = {};
        if (!is.read(magic, 8) || std::memcmp(magic, "QIAMEM02", 8) != 0) return false;
        uint32_t count = 0;
        if (!read_pod(is, count) || count > 10000000u) return false;

        std::vector<MemoryRecord> loaded;
        std::vector<RecordCache> loaded_cache;
        loaded.reserve(count);
        loaded_cache.reserve(count);

        for (uint32_t i = 0; i < count; ++i) {
            MemoryRecord r;
            uint8_t kind_u8 = 0;
            uint8_t flags = 0;
            uint32_t dim = 0;
            if (!read_str(is, r.id) ||
                !read_pod(is, kind_u8) ||
                !read_pod(is, flags) ||
                !read_pod(is, r.created_at) ||
                !read_str(is, r.source_session_id) ||
                !read_str(is, r.content) ||
                !read_pod(is, dim) || dim > 65536u) {
                return false;
            }
            r.kind = (kind_u8 == 0) ? MemoryKind::Core : MemoryKind::Episodic;
            r.enabled = (flags & 1u) != 0;
            r.pinned = (flags & 2u) != 0;
            r.vec.resize(dim);
            if (dim > 0) {
                if (!is.read(reinterpret_cast<char*>(r.vec.data()),
                             static_cast<std::streamsize>(dim * sizeof(float)))) {
                    return false;
                }
            }
            loaded_cache.push_back(build_record_cache(r.content));
            loaded.push_back(std::move(r));
        }

        records_ = std::move(loaded);
        cache_ = std::move(loaded_cache);
        knn_dirty_ = true;
        return true;
    }

    bool save(const std::string& filepath) const {
        const std::string tmp = filepath + ".tmp";
        {
            std::ofstream ofs(tmp, std::ios::binary | std::ios::trunc);
            if (!ofs || !save_stream(ofs)) return false;
        }
        std::remove(filepath.c_str());
        return std::rename(tmp.c_str(), filepath.c_str()) == 0;
    }

    bool load(const std::string& filepath) {
        std::ifstream ifs(filepath, std::ios::binary);
        if (!ifs) return false;
        return load_stream(ifs);
    }

    // ---------------- Static Similarity & Text Utilities ----------------

    static void normalize_l2(std::vector<float>& v) {
        float norm = 0.0f;
        for (float x : v) norm += x * x;
        if (norm > 1e-12f) {
            const float inv = 1.0f / std::sqrt(norm);
            for (float& x : v) x *= inv;
        }
    }

    static float cosine_sim(const std::vector<float>& a, const std::vector<float>& b) {
        if (a.size() != b.size() || a.empty()) return 0.0f;
        const size_t n = a.size();
        const float* pa = a.data();
        const float* pb = b.data();
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        size_t i = 0;
        for (; i + 3 < n; i += 4) {
            s0 += pa[i] * pb[i];
            s1 += pa[i + 1] * pb[i + 1];
            s2 += pa[i + 2] * pb[i + 2];
            s3 += pa[i + 3] * pb[i + 3];
        }
        float dot = (s0 + s1) + (s2 + s3);
        for (; i < n; ++i) dot += pa[i] * pb[i];
        return dot;
    }

    static uint64_t fnv1a_bytes(const char* data, size_t len) {
        uint64_t h = 1469598103934665603ULL;
        for (size_t i = 0; i < len; ++i) {
            h ^= static_cast<unsigned char>(data[i]);
            h *= 1099511628211ULL;
        }
        return h;
    }

    static std::vector<uint64_t> extract_hashed_grams(const std::string& s) {
        std::vector<uint64_t> out;
        out.reserve(s.size() / 2 + 4);
        std::string ascii_word;
        std::vector<std::pair<size_t, size_t>> utf8_spans;

        auto flush_utf8 = [&]() {
            if (utf8_spans.size() == 1) {
                out.push_back(fnv1a_bytes(s.data() + utf8_spans[0].first, utf8_spans[0].second));
            } else {
                for (size_t k = 0; k + 1 < utf8_spans.size(); ++k) {
                    const size_t start = utf8_spans[k].first;
                    const size_t total_len =
                        (utf8_spans[k + 1].first + utf8_spans[k + 1].second) - start;
                    out.push_back(fnv1a_bytes(s.data() + start, total_len));
                }
            }
            utf8_spans.clear();
        };

        for (size_t i = 0; i < s.size();) {
            const unsigned char c = static_cast<unsigned char>(s[i]);
            if (c < 0x80) {
                if (!utf8_spans.empty()) flush_utf8();
                if (std::isalnum(c)) {
                    ascii_word += static_cast<char>(std::tolower(c));
                } else {
                    if (ascii_word.size() >= 2) {
                        out.push_back(fnv1a_bytes(ascii_word.data(), ascii_word.size()));
                    }
                    ascii_word.clear();
                }
                ++i;
            } else {
                if (ascii_word.size() >= 2) {
                    out.push_back(fnv1a_bytes(ascii_word.data(), ascii_word.size()));
                }
                ascii_word.clear();
                size_t len = 1;
                if ((c & 0xE0) == 0xC0) len = 2;
                else if ((c & 0xF0) == 0xE0) len = 3;
                else if ((c & 0xF8) == 0xF0) len = 4;
                if (i + len <= s.size()) utf8_spans.emplace_back(i, len);
                i += len;
            }
        }
        if (ascii_word.size() >= 2) {
            out.push_back(fnv1a_bytes(ascii_word.data(), ascii_word.size()));
        }
        if (!utf8_spans.empty()) flush_utf8();

        std::sort(out.begin(), out.end());
        out.erase(std::unique(out.begin(), out.end()), out.end());
        return out;
    }

    static float sorted_gram_overlap(const std::vector<uint64_t>& ga, const std::vector<uint64_t>& gb) {
        if (ga.empty() || gb.empty()) return 0.0f;
        size_t ia = 0, ib = 0;
        int hits = 0;
        while (ia < ga.size() && ib < gb.size()) {
            if (ga[ia] == gb[ib]) {
                ++hits;
                ++ia;
                ++ib;
            } else if (ga[ia] < gb[ib]) {
                ++ia;
            } else {
                ++ib;
            }
        }
        if (hits == 0) return 0.0f;
        const float denom = std::sqrt(static_cast<float>(ga.size()) * static_cast<float>(gb.size()));
        return denom > 0.0f ? (static_cast<float>(hits) / denom) : 0.0f;
    }

    static float lexical_cjk_overlap(const std::string& a, const std::string& b) {
        return sorted_gram_overlap(extract_hashed_grams(a), extract_hashed_grams(b));
    }

    static bool has_polarity_or_update_marker(const std::string& s) {
        return classify_polarity_flags(s) != 0;
    }

  private:
    static constexpr uint8_t kPolReplace = 1u << 0;  // Explicit supersession ("switched to", "instead", "gai-cheng")
    static constexpr uint8_t kPolNegate  = 1u << 1;  // Negation / disable ("not", "never", "disable", "bu-yao")
    static constexpr uint8_t kPolEnable  = 1u << 2;  // Affirmative toggle ("enable", "kai-qi")

    struct RecordCache {
        std::vector<uint64_t> grams;
        std::vector<uint64_t> anchors;
        uint8_t pol_flags = 0;
    };

    EngineConfig cfg_;
    EmbedderFn embedder_;
    std::vector<MemoryRecord> records_;
    std::vector<RecordCache> cache_;

    mutable std::vector<std::vector<std::pair<int, float>>> knn_cache_;
    mutable bool knn_dirty_ = false;

    int knn_cache_degree() const {
        return std::max(14, cfg_.ppr_knn_k * 3);
    }

    float sem_adj(float cosv) const {
        return std::min(1.0f, std::max(0.0f, (cosv - cfg_.sim_floor) / std::max(cfg_.sim_span, 1e-4f)));
    }

    float pair_similarity_idx(int ia, int ib) const {
        const auto& a = records_[static_cast<size_t>(ia)];
        const auto& b = records_[static_cast<size_t>(ib)];
        const bool has_vec = (!a.vec.empty() && a.vec.size() == b.vec.size());
        const float lex = sorted_gram_overlap(cache_[static_cast<size_t>(ia)].grams,
                                              cache_[static_cast<size_t>(ib)].grams);
        if (!has_vec) return lex;
        const float sem = sem_adj(cosine_sim(a.vec, b.vec));
        // Combine dense semantic similarity + lexical overlap; only override with pure semantic
        // equivalence when vector similarity is in the near-synonym regime (sem > 0.86).
        float s = 0.72f * sem + 0.28f * lex;
        if (sem > 0.86f) s = std::max(s, 0.88f * sem);
        return s;
    }

    void insert_into_knn_cache(int u) const {
        const int max_deg = knn_cache_degree();
        if (static_cast<int>(knn_cache_.size()) <= u) {
            knn_cache_.resize(static_cast<size_t>(u + 1));
        }

        std::vector<std::pair<int, float>> u_nbrs;
        u_nbrs.reserve(static_cast<size_t>(u));
        for (int i = 0; i < u; ++i) {
            const float s = pair_similarity_idx(u, i);
            if (s <= cfg_.ppr_min_sim) continue;
            u_nbrs.emplace_back(i, s);

            auto& inbrs = knn_cache_[static_cast<size_t>(i)];
            if (static_cast<int>(inbrs.size()) < max_deg || s > inbrs.back().second) {
                auto pos = std::lower_bound(inbrs.begin(), inbrs.end(), s,
                                            [](const std::pair<int, float>& e, float val) {
                                                return e.second > val;
                                            });
                inbrs.insert(pos, {u, s});
                if (static_cast<int>(inbrs.size()) > max_deg) inbrs.resize(static_cast<size_t>(max_deg));
            }
        }

        const int take = std::min(max_deg, static_cast<int>(u_nbrs.size()));
        if (take > 0) {
            std::partial_sort(u_nbrs.begin(), u_nbrs.begin() + take, u_nbrs.end(),
                              [](const auto& a, const auto& b) { return a.second > b.second; });
            u_nbrs.resize(static_cast<size_t>(take));
        }
        knn_cache_[static_cast<size_t>(u)] = std::move(u_nbrs);
    }

    void ensure_knn_cache() const {
        const int n = static_cast<int>(records_.size());
        if (!knn_dirty_ && static_cast<int>(knn_cache_.size()) == n) return;
        knn_cache_.assign(static_cast<size_t>(n), {});
        for (int i = 0; i < n; ++i) {
            insert_into_knn_cache(i);
        }
        knn_dirty_ = false;
    }

    static uint8_t classify_polarity_flags(const std::string& s) {
        static const char* kReplaceMarkers[] = {
            "\xE4\xB8\x8D\xE5\x86\x8D", // bu-zai (no longer)
            "\xE6\x94\xB9\xE6\x88\x90", // gai-cheng (changed to)
            "\xE6\x8F\x9B\xE6\x88\x90", // huan-cheng (switched to)
            "\xE6\x94\xB9\xE7\x82\xBA", // gai-wei (revised to)
            "\xE5\x8F\x96\xE4\xBB\xA3", // qu-dai (replaced)
            "\xE6\xA3\x84\xE7\x94\xA8", // qi-yong (deprecated)
            "\xE5\x8F\x96\xE6\xB6\x88", // qu-xiao (cancelled)
            " instead ", " switched to ", " migrated to ", " replaced ", " no longer ",
            " rather than ", " changed to ", " updated to ", " deprecated "
        };
        static const char* kNegateMarkers[] = {
            "\xE4\xB8\x8D\xE8\xA6\x81", // bu-yao (do not)
            "\xE4\xB8\x8D\xE7\x94\xA8", // bu-yong (do not use)
            "\xE4\xB8\x8D\xE5\x87\x86", // bu-zhun (forbidden)
            "\xE4\xB8\x8D\xE8\x83\xBD", // bu-neng (cannot)
            "\xE9\x97\x9C\xE9\x96\x89", // guan-bi (disable/close)
            "\xE5\x81\x9C\xE7\x94\xA8", // ting-yong (disable)
            "\xE7\xA6\x81\xE6\xAD\xA2", // jin-zhi (prohibit)
            " not ", " never ", " disable", " turned off "
        };
        static const char* kEnableMarkers[] = {
            "\xE9\x96\x8B\xE5\x95\x9F", // kai-qi (enable/open)
            "\xE5\x95\x9F\xE7\x94\xA8", // qi-yong (enable)
            " enable", " turned on "
        };

        std::string low = " " + s + " ";
        for (char& c : low) {
            const unsigned char uc = static_cast<unsigned char>(c);
            if (uc < 0x80) {
                if (std::isalnum(uc) || uc == ' ') c = static_cast<char>(std::tolower(uc));
                else c = ' ';
            }
        }

        uint8_t flags = 0;
        for (const char* m : kReplaceMarkers) {
            if (low.find(m) != std::string::npos) {
                flags |= kPolReplace;
                break;
            }
        }
        for (const char* m : kNegateMarkers) {
            if (low.find(m) != std::string::npos) {
                flags |= kPolNegate;
                break;
            }
        }
        for (const char* m : kEnableMarkers) {
            if (low.find(m) != std::string::npos) {
                flags |= kPolEnable;
                break;
            }
        }
        return flags;
    }

    static std::vector<uint64_t> extract_anchor_hashes(const std::string& s) {
        static const std::unordered_set<std::string> kStop = {
            "the", "and", "app", "for", "with", "use", "using", "uses", "used",
            "our", "are", "was", "were", "has", "have", "had", "from", "into",
            "that", "this", "what", "which", "does", "user", "system", "local",
            "enable", "enabled", "disable", "disabled", "switched", "instead",
            "migrated", "replaced", "never", "not", "changed", "updated"
        };
        std::vector<uint64_t> out;
        std::string cur;
        std::vector<std::pair<size_t, size_t>> cjk;

        auto flush_cjk = [&]() {
            for (size_t k = 0; k + 1 < cjk.size(); ++k) {
                const size_t start = cjk[k].first;
                const size_t len = (cjk[k + 1].first + cjk[k + 1].second) - start;
                out.push_back(fnv1a_bytes(s.data() + start, len));
            }
            cjk.clear();
        };

        for (size_t i = 0; i < s.size();) {
            const unsigned char c = static_cast<unsigned char>(s[i]);
            if (c < 0x80) {
                if (!cjk.empty()) flush_cjk();
                if (std::isalnum(c)) {
                    cur += static_cast<char>(std::tolower(c));
                } else {
                    if (cur.size() >= 3 && !kStop.count(cur)) {
                        out.push_back(fnv1a_bytes(cur.data(), cur.size()));
                    }
                    cur.clear();
                }
                ++i;
            } else {
                if (cur.size() >= 3 && !kStop.count(cur)) {
                    out.push_back(fnv1a_bytes(cur.data(), cur.size()));
                }
                cur.clear();
                size_t len = 1;
                if ((c & 0xE0) == 0xC0) len = 2;
                else if ((c & 0xF0) == 0xE0) len = 3;
                else if ((c & 0xF8) == 0xF0) len = 4;
                if (i + len <= s.size()) cjk.emplace_back(i, len);
                i += len;
            }
        }
        if (cur.size() >= 3 && !kStop.count(cur)) {
            out.push_back(fnv1a_bytes(cur.data(), cur.size()));
        }
        if (!cjk.empty()) flush_cjk();

        std::sort(out.begin(), out.end());
        out.erase(std::unique(out.begin(), out.end()), out.end());
        return out;
    }

    static int count_shared_sorted(const std::vector<uint64_t>& a, const std::vector<uint64_t>& b) {
        size_t ia = 0, ib = 0;
        int hits = 0;
        while (ia < a.size() && ib < b.size()) {
            if (a[ia] == b[ib]) {
                ++hits;
                ++ia;
                ++ib;
            } else if (a[ia] < b[ib]) {
                ++ia;
            } else {
                ++ib;
            }
        }
        return hits;
    }

    static RecordCache build_record_cache(const std::string& content) {
        RecordCache rc;
        rc.grams = extract_hashed_grams(content);
        rc.anchors = extract_anchor_hashes(content);
        rc.pol_flags = classify_polarity_flags(content);
        return rc;
    }

    static std::string trim_ws(const std::string& s) {
        size_t a = 0, b = s.size();
        while (a < b && (s[a] == ' ' || s[a] == '\t' || s[a] == '\r' || s[a] == '\n')) ++a;
        while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\r' || s[b - 1] == '\n')) --b;
        return s.substr(a, b - a);
    }

    template <typename T>
    static void write_pod(std::ostream& os, const T& val) {
        os.write(reinterpret_cast<const char*>(&val), sizeof(T));
    }

    template <typename T>
    static bool read_pod(std::istream& is, T& val) {
        return static_cast<bool>(is.read(reinterpret_cast<char*>(&val), sizeof(T)));
    }

    static void write_str(std::ostream& os, const std::string& s) {
        const uint32_t len = static_cast<uint32_t>(s.size());
        write_pod(os, len);
        if (len > 0) os.write(s.data(), static_cast<std::streamsize>(len));
    }

    static bool read_str(std::istream& is, std::string& s) {
        uint32_t len = 0;
        if (!read_pod(is, len) || len > (16u << 20)) return false;
        s.resize(len);
        if (len > 0 && !is.read(&s[0], static_cast<std::streamsize>(len))) return false;
        return true;
    }

    // O(N) sparse manifold recall + O(M^2) Conflict-Aware & Super-Linear Redundancy QUBO
    std::vector<MemoryRecord> select_subset_topo_qubo(const std::vector<int>& pool_idx,
                                                      const std::vector<uint64_t>& q_grams,
                                                      const std::vector<float>& qvec,
                                                      int64_t now_ts,
                                                      int max_k,
                                                      double decay_per_day,
                                                      bool gated,
                                                      double energy_tau) const {
        const int n = static_cast<int>(pool_idx.size());
        if (n == 0 || max_k <= 0) return {};

        std::vector<float> r0(static_cast<size_t>(n), 0.0f);
        float max_r0 = 1e-6f;
        for (int i = 0; i < n; ++i) {
            const int gi = pool_idx[static_cast<size_t>(i)];
            const auto& rec = records_[static_cast<size_t>(gi)];
            const bool has_vec = (!qvec.empty() && rec.vec.size() == qvec.size());
            const float sem = has_vec ? sem_adj(cosine_sim(qvec, rec.vec)) : 0.0f;
            const float lex = sorted_gram_overlap(q_grams, cache_[static_cast<size_t>(gi)].grams);
            r0[static_cast<size_t>(i)] = has_vec ? (0.5f * sem + 0.5f * lex) : lex;
            if (r0[static_cast<size_t>(i)] > max_r0) max_r0 = r0[static_cast<size_t>(i)];
        }

        // Personalized PageRank + 1-hop bridge propagation over cached sparse kNN manifold
        std::vector<float> diffused = r0;
        if (n >= 2 && max_r0 > 0.08f) {
            std::vector<int> global_to_pool(records_.size(), -1);
            for (int i = 0; i < n; ++i) {
                global_to_pool[static_cast<size_t>(pool_idx[static_cast<size_t>(i)])] = i;
            }

            ctxsel::Graph g;
            g.adj.resize(static_cast<size_t>(n));
            std::vector<float> bridge_boost(static_cast<size_t>(n), 0.0f);
            const float seed_cut = 0.45f * max_r0;

            for (int i = 0; i < n; ++i) {
                const int gi = pool_idx[static_cast<size_t>(i)];
                int kept = 0;
                for (const auto& nb : knn_cache_[static_cast<size_t>(gi)]) {
                    const int pj = global_to_pool[static_cast<size_t>(nb.first)];
                    if (pj < 0) continue;
                    g.adj[static_cast<size_t>(i)].emplace_back(pj, nb.second);
                    if (nb.second >= cfg_.bridge_min_edge_sim && r0[static_cast<size_t>(pj)] >= seed_cut) {
                        const float prop = cfg_.bridge_gain * r0[static_cast<size_t>(pj)] * nb.second;
                        if (prop > bridge_boost[static_cast<size_t>(i)]) {
                            bridge_boost[static_cast<size_t>(i)] = prop;
                        }
                    }
                    if (++kept >= cfg_.ppr_knn_k) break;
                }
            }

            if (n >= 3) {
                std::vector<float> ppr =
                    ctxsel::personalized_pagerank(g, r0, cfg_.ppr_iters, cfg_.ppr_damping);
                float max_ppr = 1e-6f;
                for (float v : ppr) if (v > max_ppr) max_ppr = v;
                for (int i = 0; i < n; ++i) {
                    const float ppr_scaled = (ppr[static_cast<size_t>(i)] / max_ppr) * max_r0;
                    const float ppr_mix =
                        (1.0f - cfg_.ppr_blend) * r0[static_cast<size_t>(i)] + cfg_.ppr_blend * ppr_scaled;
                    diffused[static_cast<size_t>(i)] =
                        std::max(ppr_mix, 0.50f * r0[static_cast<size_t>(i)] + bridge_boost[static_cast<size_t>(i)]);
                }
            } else {
                for (int i = 0; i < n; ++i) {
                    diffused[static_cast<size_t>(i)] =
                        std::max(r0[static_cast<size_t>(i)],
                                 0.50f * r0[static_cast<size_t>(i)] + bridge_boost[static_cast<size_t>(i)]);
                }
            }
        }

        float max_d = 1e-6f;
        for (float v : diffused) if (v > max_d) max_d = v;
        if (gated && max_r0 < 0.08f) return {};

        const float abs_floor = (decay_per_day > 0.0) ? 0.11f : 0.08f;
        const float rel_floor = (decay_per_day > 0.0) ? 0.30f : 0.22f;

        std::vector<int> cand_local;
        cand_local.reserve(static_cast<size_t>(std::min(n, cfg_.max_candidates * 2)));
        for (int i = 0; i < n; ++i) {
            const float d = diffused[static_cast<size_t>(i)];
            if (!gated || (d >= abs_floor && d >= rel_floor * max_d)) {
                cand_local.push_back(i);
            }
        }
        if (cand_local.empty()) return {};

        if (static_cast<int>(cand_local.size()) > cfg_.max_candidates) {
            std::partial_sort(cand_local.begin(), cand_local.begin() + cfg_.max_candidates, cand_local.end(),
                              [&](int a, int b) {
                                  return diffused[static_cast<size_t>(a)] > diffused[static_cast<size_t>(b)];
                              });
            cand_local.resize(static_cast<size_t>(cfg_.max_candidates));
        } else {
            std::sort(cand_local.begin(), cand_local.end(), [&](int a, int b) {
                return diffused[static_cast<size_t>(a)] > diffused[static_cast<size_t>(b)];
            });
        }

        const int m = static_cast<int>(cand_local.size());
        const int want = std::min(max_k, m);

        // Build M x M Conflict-Aware, Super-Linear Redundancy & Temporal QUBO Hamiltonian (M <= 24)
        qubo::Model qm(m);
        std::vector<double> field(static_cast<size_t>(m), 0.0);
        std::vector<int64_t> ts(static_cast<size_t>(m), 0);
        double max_field = 1e-6;
        for (int a = 0; a < m; ++a) {
            const int gi = pool_idx[static_cast<size_t>(cand_local[static_cast<size_t>(a)])];
            const auto& rec = records_[static_cast<size_t>(gi)];
            ts[static_cast<size_t>(a)] = rec.created_at;
            const double age_days = std::max(0.0, static_cast<double>(now_ts - rec.created_at) / 86400.0);
            const double w_time = (decay_per_day > 0.0) ? std::exp(-decay_per_day * age_days) : 1.0;
            field[static_cast<size_t>(a)] =
                std::max(0.05, static_cast<double>(diffused[static_cast<size_t>(cand_local[static_cast<size_t>(a)])])) *
                w_time;
            if (field[static_cast<size_t>(a)] > max_field) max_field = field[static_cast<size_t>(a)];
        }

        std::vector<int64_t> sorted_ts = ts;
        std::sort(sorted_ts.begin(), sorted_ts.end());
        const double tau = gated ? energy_tau : 0.0;
        for (int a = 0; a < m; ++a) {
            const double rank =
                (m > 1)
                    ? static_cast<double>(std::lower_bound(sorted_ts.begin(), sorted_ts.end(),
                                                           ts[static_cast<size_t>(a)]) -
                                          sorted_ts.begin()) /
                          static_cast<double>(m - 1)
                    : 0.0;
            field[static_cast<size_t>(a)] =
                field[static_cast<size_t>(a)] / max_field + ((decay_per_day > 0.0) ? cfg_.recency_bonus * rank : 0.03 * rank);
            qm.add(a, a, -(field[static_cast<size_t>(a)] - tau));
        }

        for (int a = 0; a < m; ++a) {
            const int ga = pool_idx[static_cast<size_t>(cand_local[static_cast<size_t>(a)])];
            for (int b = a + 1; b < m; ++b) {
                const int gb = pool_idx[static_cast<size_t>(cand_local[static_cast<size_t>(b)])];
                const double sim = static_cast<double>(pair_similarity_idx(ga, gb));
                const int shared_anchors =
                    count_shared_sorted(cache_[static_cast<size_t>(ga)].anchors,
                                        cache_[static_cast<size_t>(gb)].anchors);
                if (sim <= 0.04 && shared_anchors == 0) continue;

                // Super-linear paraphrase repulsion: gentle below dup_sim_hinge (0.70) so distinct
                // related facts & 2-hop bridges coexist, steep above 0.70 so paraphrases collapse to 1.
                // When one node is a multi-hop bridge (low direct r0) linked to a direct seed hit,
                // attenuate base similarity penalty so the bridge edge is not punished as redundant.
                const float r0_a = r0[static_cast<size_t>(cand_local[static_cast<size_t>(a)])];
                const float r0_b = r0[static_cast<size_t>(cand_local[static_cast<size_t>(b)])];
                const bool is_bridge_pair =
                    (std::min(r0_a, r0_b) < 0.38f * max_r0 && std::max(r0_a, r0_b) >= 0.45f * max_r0);
                double coupling = (is_bridge_pair ? 0.30 : 1.0) * cfg_.lambda_sim * sim;
                if (sim > cfg_.dup_sim_hinge) {
                    coupling += cfg_.lambda_dup * (sim - cfg_.dup_sim_hinge);
                }

                // Two-tier antiferromagnetic contradiction coupling
                if (ts[static_cast<size_t>(a)] != ts[static_cast<size_t>(b)]) {
                    const bool a_newer = ts[static_cast<size_t>(a)] >= ts[static_cast<size_t>(b)];
                    const uint8_t new_pol = cache_[static_cast<size_t>(a_newer ? ga : gb)].pol_flags;
                    const uint8_t old_pol = cache_[static_cast<size_t>(a_newer ? gb : ga)].pol_flags;

                    bool conflict = false;
                    if ((new_pol & kPolReplace) != 0) {
                        // Explicit replacement ("switched to", "instead", "gai-cheng")
                        conflict = (sim >= 0.28 || shared_anchors >= 1);
                    } else if (((new_pol & kPolEnable) && (old_pol & kPolNegate)) ||
                               ((new_pol & kPolNegate) && (old_pol & kPolEnable))) {
                        // Opposite toggle polarity ("disable" <-> "enable") on the same feature
                        conflict = (shared_anchors >= 2 || sim >= 0.50);
                    } else if ((new_pol & kPolNegate) != 0) {
                        // Explicit negation ("not", "never", "disable") targeting the older statement
                        conflict = (shared_anchors >= 2 || sim >= 0.56);
                    }

                    if (conflict) {
                        coupling += cfg_.lambda_conf * std::max(sim, 0.50);
                    }
                }

                qm.add(a, b, coupling);
            }
        }

        qubo::Result best_sol;
        best_sol.energy = std::numeric_limits<double>::infinity();
        for (int kk = 1; kk <= want; ++kk) {
            qubo::Result sol = qubo::anneal_fixed_cardinality(qm, kk, cfg_.anneal_seed, cfg_.anneal_sweeps);
            if (sol.energy < best_sol.energy - 1e-9) best_sol = std::move(sol);
        }
        if (best_sol.x.empty() || best_sol.energy >= 0.0) return {};

        std::vector<int> chosen_local;
        for (int a = 0; a < m; ++a) {
            if (a < static_cast<int>(best_sol.x.size()) && best_sol.x[static_cast<size_t>(a)]) {
                chosen_local.push_back(a);
            }
        }
        std::sort(chosen_local.begin(), chosen_local.end(), [&](int a, int b) {
            return field[static_cast<size_t>(a)] > field[static_cast<size_t>(b)];
        });

        std::vector<MemoryRecord> out;
        out.reserve(chosen_local.size());
        for (int a : chosen_local) {
            const int gi = pool_idx[static_cast<size_t>(cand_local[static_cast<size_t>(a)])];
            out.push_back(records_[static_cast<size_t>(gi)]);
        }
        return out;
    }
};

}  // namespace qia_memory
