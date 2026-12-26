// memory_engine.h - Cross-Session QIA x Topology Memory Engine (header-only, C++17, zero dependencies).
//
// Two-stage memory architecture for local & agentic AI systems:
//   1. Online Recall (recall):
//      - Hybrid dense-vector + CJK/ASCII bigram similarity manifold
//      - Personalized PageRank (PPR) heat diffusion on kNN graph for multi-hop bridge recall
//      - Conflict-Aware & Temporal QUBO Hamiltonian ground-state selection:
//            H(x) = -sum_i (r_i + recency_i - tau) x_i
//                   + lambda_sim  * sum_{i<j} S_ij x_i x_j
//                   + lambda_conf * sum_{i<j} C_ij x_i x_j
//        Antiferromagnetic contradiction coupling (C_ij) suppresses superseded facts when
//        newer memories carry revision/polarity markers. Variable cardinality k' in [1..k_max]
//        with energy threshold E < 0 prevents irrelevant memories from leaking into prompts.
//
//   2. Offline / On-Demand Topological Consolidation (analyze_topology):
//      - Vietoris-Rips Persistent Homology over Z2 (dim = 2: vertices, edges, triangles)
//      - Detects tight H0 episodic clusters (beta_0) ready for promotion to permanent Core Memory
//      - Detects persistent H1 semantic loops (beta_1) where multi-session threads circle an
//        unsynthesized central concept, returning the loop vertices for Cone Vertex synthesis.
//
// Completely platform-independent (Windows / Linux / macOS) with plug-in embedding callback.
#pragma once

#include "ctxsel.h"
#include "qubo.h"
#include "topo.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <ctime>
#include <functional>
#include <limits>
#include <set>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace qia_memory {

enum class MemoryKind {
    Core,      // Durable long-term user/system facts (no temporal decay)
    Episodic   // Cross-session episodic observations (gentle temporal decay + relevance gate)
};

struct MemoryRecord {
    std::string id;
    MemoryKind kind = MemoryKind::Episodic;
    std::string content;
    std::string source_session_id;
    int64_t created_at = 0;  // Unix epoch seconds
    bool enabled = true;
    std::vector<float> vec;  // Optional L2-normalized dense embedding (any dim, e.g., 1024d Qwen3-Embedding)
};

struct EngineConfig {
    // Similarity rebasing: sem_adj(cos) = clamp((cos - sim_floor) / sim_span, 0, 1).
    // Default calibrated for 1024d multilingual embeddings (e.g. Qwen3-Embedding-0.6B):
    //   unrelated <= 0.38 -> 0.0, identical >= 0.88 -> 1.0.
    float sim_floor = 0.38f;
    float sim_span = 0.50f;
    float dedup_cos_threshold = 0.85f;

    // Personalized PageRank diffusion parameters
    int ppr_knn_k = 5;
    float ppr_min_sim = 0.12f;
    int ppr_iters = 20;
    float ppr_damping = 0.38f;
    float ppr_blend = 0.32f;  // (1 - blend) * direct + blend * ppr_scaled

    // Conflict-Aware & Temporal QUBO Hamiltonian parameters
    int max_candidates = 24;
    double episodic_decay_per_day = 0.008;
    double recency_bonus = 0.12;
    double episodic_energy_tau = 0.34;
    double lambda_sim = 0.65;
    double lambda_conf = 1.20;
    int anneal_sweeps = 3000;
    uint64_t anneal_seed = 20261208ULL;

    // Persistent Homology (Z2 Vietoris-Rips) consolidation parameters
    int topo_max_nodes = 75;       // Keeps dim=2 Vietoris-Rips under ~15 ms
    double topo_max_radius = 0.85;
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
    // Optional plug-in embedder: takes UTF-8 text and returns a dense float vector (automatically L2-normalized).
    using EmbedderFn = std::function<std::vector<float>(const std::string&)>;

    explicit MemoryEngine(EngineConfig cfg = {}, EmbedderFn embedder = nullptr)
        : cfg_(cfg), embedder_(std::move(embedder)) {}

    void set_embedder(EmbedderFn fn) { embedder_ = std::move(fn); }
    const EngineConfig& config() const { return cfg_; }
    const std::vector<MemoryRecord>& records() const { return records_; }

    // Add a memory record (with optional cosine + exact deduplication). Returns pointer to inserted/existing record.
    const MemoryRecord* add(std::string id,
                            MemoryKind kind,
                            const std::string& content,
                            std::string source_session_id = "",
                            int64_t created_at = 0,
                            std::vector<float> precomputed_vec = {},
                            bool deduplicate = true) {
        std::string trimmed = trim_ws(content);
        if (trimmed.empty()) return nullptr;
        if (created_at <= 0) created_at = static_cast<int64_t>(std::time(nullptr));

        std::vector<float> vec = std::move(precomputed_vec);
        if (vec.empty() && embedder_) vec = embedder_(trimmed);
        normalize_l2(vec);

        if (deduplicate) {
            for (auto& ex : records_) {
                if (!ex.enabled) continue;
                if (ex.content == trimmed) {
                    ex.created_at = std::max(ex.created_at, created_at);
                    return &ex;
                }
                if (!vec.empty() && ex.vec.size() == vec.size()) {
                    // Do not swallow genuine revisions/updates carrying polarity markers as duplicates;
                    // let them enter the manifold so antiferromagnetic QUBO suppresses the superseded fact!
                    if (cosine_sim(vec, ex.vec) > cfg_.dedup_cos_threshold &&
                        !has_polarity_or_update_marker(trimmed)) {
                        ex.created_at = std::max(ex.created_at, created_at);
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
        rec.vec = std::move(vec);
        records_.push_back(std::move(rec));
        return &records_.back();
    }

    // Re-embed all enabled records whose vector dimension does not match `expected_dim`.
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
        return migrated;
    }

    // Stage 1: Online cross-session recall via Personalized PageRank diffusion + Conflict-Aware QUBO.
    RecallResult recall(const std::string& query,
                        const std::string& current_session_id = "",
                        int max_core = 6,
                        int max_episodic = 4,
                        int64_t now_ts = 0,
                        std::vector<float> precomputed_qvec = {}) const {
        if (now_ts <= 0) now_ts = static_cast<int64_t>(std::time(nullptr));
        std::vector<float> qvec = std::move(precomputed_qvec);
        if (qvec.empty() && embedder_) qvec = embedder_(query);
        normalize_l2(qvec);

        std::vector<MemoryRecord> core_pool;
        std::vector<MemoryRecord> epi_pool;
        for (const auto& m : records_) {
            if (!m.enabled) continue;
            if (m.kind == MemoryKind::Core) {
                core_pool.push_back(m);
            } else {
                if (!current_session_id.empty() && m.source_session_id == current_session_id) continue;
                epi_pool.push_back(m);
            }
        }

        RecallResult out;
        if (static_cast<int>(core_pool.size()) <= max_core) {
            out.core = core_pool;
        } else {
            out.core = select_subset_topo_qubo(core_pool, query, qvec, now_ts, max_core, 0.0);
        }
        if (!epi_pool.empty()) {
            out.episodic = select_subset_topo_qubo(epi_pool, query, qvec, now_ts, max_episodic,
                                                   cfg_.episodic_decay_per_day);
        }
        return out;
    }

    // Stage 2: Vietoris-Rips Z2 Persistent Homology analysis for H0 promotion & H1 cycle filling.
    TopologyReport analyze_topology() const {
        TopologyReport rep;
        std::vector<MemoryRecord> active;
        for (const auto& m : records_) {
            if (m.enabled) active.push_back(m);
            if (static_cast<int>(active.size()) >= cfg_.topo_max_nodes) break;
        }

        const int n = static_cast<int>(active.size());
        rep.total_active = n;
        if (n < 2) {
            rep.beta0 = n;
            rep.communities = n;
            return rep;
        }

        std::vector<std::vector<float>> S(static_cast<size_t>(n),
                                          std::vector<float>(static_cast<size_t>(n), 0.0f));
        std::vector<std::vector<double>> D(static_cast<size_t>(n),
                                           std::vector<double>(static_cast<size_t>(n), 0.0));
        for (int i = 0; i < n; ++i) {
            S[static_cast<size_t>(i)][static_cast<size_t>(i)] = 1.0f;
            for (int j = i + 1; j < n; ++j) {
                const float s = pair_similarity(active[static_cast<size_t>(i)], active[static_cast<size_t>(j)]);
                S[static_cast<size_t>(i)][static_cast<size_t>(j)] =
                    S[static_cast<size_t>(j)][static_cast<size_t>(i)] = s;
                D[static_cast<size_t>(i)][static_cast<size_t>(j)] =
                    D[static_cast<size_t>(j)][static_cast<size_t>(i)] = std::max(0.0, 1.0 - static_cast<double>(s));
            }
        }

        // 1. kNN graph communities (Label Propagation)
        ctxsel::Graph g = ctxsel::build_knn_from_sim(S, cfg_.ppr_knn_k, 0.15f);
        auto labels = ctxsel::label_propagation(g, 20);
        std::set<int> uniq_comm(labels.begin(), labels.end());
        rep.communities = static_cast<int>(uniq_comm.size());

        // 2. Vietoris-Rips Z2 Persistent Homology (dim 0, 1, 2)
        topo::Result vr = topo::rips_from_distances(D, 2, cfg_.topo_max_radius);
        auto betti_mid = vr.betti_at(cfg_.topo_mid_eps, 1);
        rep.beta0 = betti_mid.size() > 0 ? betti_mid[0] : 1;
        rep.beta1 = betti_mid.size() > 1 ? betti_mid[1] : 0;

        // 3. Dense H0 episodic clusters eligible for promotion into Core Memory
        auto tight_clusters = topo::clusters_at_distance(D, cfg_.h0_cluster_eps);
        for (const auto& cl : tight_clusters) {
            std::vector<MemoryRecord> epi_members;
            for (int idx : cl) {
                if (active[static_cast<size_t>(idx)].kind == MemoryKind::Episodic) {
                    epi_members.push_back(active[static_cast<size_t>(idx)]);
                }
            }
            if (static_cast<int>(epi_members.size()) >= cfg_.h0_min_cluster_size) {
                ++rep.promotable_clusters;
                rep.h0_clusters_to_promote.push_back(std::move(epi_members));
            }
        }

        // 4. Longest-lived H1 topological loop (both finite and essential/unfilled cycles surviving past max_radius)
        const topo::Interval* best_h1 = nullptr;
        double best_h1_pers = 0.0;
        for (const auto& iv : vr.intervals) {
            if (iv.dim != 1) continue;
            const double p = iv.infinite() ? std::max(0.0, cfg_.topo_max_radius - iv.birth) : iv.persistence();
            if (p > best_h1_pers) {
                best_h1_pers = p;
                best_h1 = &iv;
            }
        }
        if (best_h1 && best_h1_pers >= cfg_.h1_min_persistence) {
            rep.longest_h1_persistence = best_h1_pers;
            const double fill_bound = best_h1->infinite() ? cfg_.topo_max_radius : (best_h1->death + 0.02);
            std::set<int> loop_verts(best_h1->v.begin(), best_h1->v.end());
            for (int u : best_h1->v) {
                for (int w = 0; w < n && loop_verts.size() < 5; ++w) {
                    if (loop_verts.count(w)) continue;
                    const double duw = D[static_cast<size_t>(u)][static_cast<size_t>(w)];
                    if (duw <= fill_bound && duw >= best_h1->birth * 0.6) {
                        loop_verts.insert(w);
                    }
                }
            }
            for (int idx : loop_verts) rep.h1_cycle_to_fill.push_back(active[static_cast<size_t>(idx)]);
        }

        return rep;
    }

    // Apply H0 cluster promotion: retire redundant episodic nodes first, then add synthesized Core memory.
    void apply_cluster_promotion(const std::vector<std::string>& retired_ids,
                                 std::string new_core_id,
                                 const std::string& synthesized_core,
                                 std::vector<float> precomputed_vec = {}) {
        if (synthesized_core.empty()) return;
        for (auto& m : records_) {
            if (std::find(retired_ids.begin(), retired_ids.end(), m.id) != retired_ids.end()) {
                m.enabled = false;
            }
        }
        add(std::move(new_core_id), MemoryKind::Core, synthesized_core, "topo_h0", 0,
            std::move(precomputed_vec), true);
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
        float dot = 0.0f;
        for (size_t i = 0; i < a.size(); ++i) dot += a[i] * b[i];
        return dot;
    }

    static std::unordered_set<std::string> extract_grams(const std::string& s) {
        std::unordered_set<std::string> out;
        std::string ascii_word;
        std::vector<std::string> utf8_chars;
        for (size_t i = 0; i < s.size();) {
            unsigned char c = static_cast<unsigned char>(s[i]);
            if (c < 0x80) {
                if (std::isalnum(c)) {
                    ascii_word += static_cast<char>(std::tolower(c));
                } else {
                    if (ascii_word.size() >= 2) out.insert(ascii_word);
                    ascii_word.clear();
                }
                ++i;
            } else {
                if (ascii_word.size() >= 2) out.insert(ascii_word);
                ascii_word.clear();
                size_t len = 1;
                if ((c & 0xE0) == 0xC0) len = 2;
                else if ((c & 0xF0) == 0xE0) len = 3;
                else if ((c & 0xF8) == 0xF0) len = 4;
                if (i + len <= s.size()) utf8_chars.push_back(s.substr(i, len));
                i += len;
            }
        }
        if (ascii_word.size() >= 2) out.insert(ascii_word);
        for (size_t k = 0; k + 1 < utf8_chars.size(); ++k) {
            out.insert(utf8_chars[k] + utf8_chars[k + 1]);
        }
        return out;
    }

    static float lexical_cjk_overlap(const std::string& a, const std::string& b) {
        auto ga = extract_grams(a);
        auto gb = extract_grams(b);
        if (ga.empty() || gb.empty()) return 0.0f;
        int hits = 0;
        for (const auto& g : ga) {
            if (gb.count(g)) ++hits;
        }
        const float denom = std::sqrt(static_cast<float>(ga.size()) * static_cast<float>(gb.size()));
        return denom > 0.0f ? (static_cast<float>(hits) / denom) : 0.0f;
    }

    static bool has_polarity_or_update_marker(const std::string& s) {
        static const char* kMarkers[] = {
            "\xE4\xB8\x8D\xE5\x86\x8D", // bu-zai (no longer)
            "\xE4\xB8\x8D\xE8\xA6\x81", // bu-yao (do not)
            "\xE4\xB8\x8D\xE7\x94\xA8", // bu-yong (do not use)
            "\xE4\xB8\x8D\xE5\x87\x86", // bu-zhun (forbidden)
            "\xE4\xB8\x8D\xE8\x83\xBD", // bu-neng (cannot)
            "\xE6\x94\xB9\xE6\x88\x90", // gai-cheng (changed to)
            "\xE6\x8F\x9B\xE6\x88\x90", // huan-cheng (switched to)
            "\xE6\x94\xB9\xE7\x82\xBA", // gai-wei (revised to)
            "\xE9\x97\x9C\xE9\x96\x89", // guan-bi (disable)
            "\xE9\x96\x8B\xE5\x95\x9F", // kai-qi (enable)
            "\xE7\xA6\x81\xE6\xAD\xA2", // jin-zhi (prohibit)
            "\xE5\x8F\x96\xE6\xB6\x88", // qu-xiao (cancel)
            " not ", " never ", " instead ", " disable", " enable", " switched to ", " migrated to ", " replaced "
        };
        std::string low = " " + s + " ";
        for (char& c : low) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        for (const char* m : kMarkers) {
            if (low.find(m) != std::string::npos) return true;
        }
        return false;
    }

  private:
    EngineConfig cfg_;
    EmbedderFn embedder_;
    std::vector<MemoryRecord> records_;

    float sem_adj(float cosv) const {
        return std::min(1.0f, std::max(0.0f, (cosv - cfg_.sim_floor) / std::max(cfg_.sim_span, 1e-4f)));
    }

    float pair_similarity(const MemoryRecord& a, const MemoryRecord& b) const {
        const bool has_vec = (!a.vec.empty() && a.vec.size() == b.vec.size());
        const float sem = has_vec ? sem_adj(cosine_sim(a.vec, b.vec)) : 0.0f;
        const float lex = lexical_cjk_overlap(a.content, b.content);
        return has_vec ? (0.7f * sem + 0.3f * lex) : lex;
    }

    static bool share_anchor_token(const std::string& a, const std::string& b) {
        auto toks = [](const std::string& s) {
            std::unordered_set<std::string> out;
            std::string cur;
            for (unsigned char c : s) {
                if (c < 0x80 && std::isalnum(c)) {
                    cur += static_cast<char>(std::tolower(c));
                } else {
                    if (cur.size() >= 3) out.insert(cur);
                    cur.clear();
                }
            }
            if (cur.size() >= 3) out.insert(cur);
            return out;
        };
        static const std::unordered_set<std::string> kStop = {"the", "and", "app", "for", "with", "use", "using"};
        auto ta = toks(a), tb = toks(b);
        for (const auto& t : ta) {
            if (kStop.count(t)) continue;
            if (tb.count(t)) return true;
        }
        return false;
    }

    static std::string trim_ws(const std::string& s) {
        size_t a = 0, b = s.size();
        while (a < b && (s[a] == ' ' || s[a] == '\t' || s[a] == '\r' || s[a] == '\n')) ++a;
        while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\r' || s[b - 1] == '\n')) --b;
        return s.substr(a, b - a);
    }

    std::vector<MemoryRecord> select_subset_topo_qubo(const std::vector<MemoryRecord>& pool,
                                                      const std::string& query,
                                                      const std::vector<float>& qvec,
                                                      int64_t now_ts,
                                                      int max_k,
                                                      double decay_per_day) const {
        const int n = static_cast<int>(pool.size());
        if (n == 0 || max_k <= 0) return {};

        std::vector<float> r0(static_cast<size_t>(n), 0.0f);
        float max_r0 = 1e-6f;
        for (int i = 0; i < n; ++i) {
            const bool has_vec = (!qvec.empty() && pool[static_cast<size_t>(i)].vec.size() == qvec.size());
            const float sem = has_vec ? sem_adj(cosine_sim(qvec, pool[static_cast<size_t>(i)].vec)) : 0.0f;
            const float lex = lexical_cjk_overlap(query, pool[static_cast<size_t>(i)].content);
            r0[static_cast<size_t>(i)] = has_vec ? (0.5f * sem + 0.5f * lex) : lex;
            max_r0 = std::max(max_r0, r0[static_cast<size_t>(i)]);
        }

        // Pairwise similarity matrix S_full
        std::vector<std::vector<float>> S_full(static_cast<size_t>(n),
                                               std::vector<float>(static_cast<size_t>(n), 0.0f));
        for (int i = 0; i < n; ++i) {
            S_full[static_cast<size_t>(i)][static_cast<size_t>(i)] = 1.0f;
            for (int j = i + 1; j < n; ++j) {
                S_full[static_cast<size_t>(i)][static_cast<size_t>(j)] =
                    S_full[static_cast<size_t>(j)][static_cast<size_t>(i)] =
                        pair_similarity(pool[static_cast<size_t>(i)], pool[static_cast<size_t>(j)]);
            }
        }

        // Personalized PageRank heat diffusion on kNN manifold
        std::vector<float> diffused = r0;
        if (n >= 3 && max_r0 > 0.08f) {
            ctxsel::Graph g = ctxsel::build_knn_from_sim(S_full, cfg_.ppr_knn_k, cfg_.ppr_min_sim);
            std::vector<float> ppr = ctxsel::personalized_pagerank(g, r0, cfg_.ppr_iters, cfg_.ppr_damping);
            float max_ppr = 1e-6f;
            for (float v : ppr) max_ppr = std::max(max_ppr, v);
            for (int i = 0; i < n; ++i) {
                const float ppr_scaled = (ppr[static_cast<size_t>(i)] / max_ppr) * max_r0;
                diffused[static_cast<size_t>(i)] =
                    (1.0f - cfg_.ppr_blend) * r0[static_cast<size_t>(i)] + cfg_.ppr_blend * ppr_scaled;
            }
        }

        // Relevance gate for episodic memories
        float max_d = 1e-6f;
        for (float v : diffused) max_d = std::max(max_d, v);
        const bool gated = (decay_per_day > 0.0);
        std::vector<int> cand_idx;
        for (int i = 0; i < n; ++i) {
            const float d = diffused[static_cast<size_t>(i)];
            if (!gated || (d >= 0.12f && d >= 0.45f * max_d)) cand_idx.push_back(i);
        }
        if (cand_idx.empty()) return {};

        std::sort(cand_idx.begin(), cand_idx.end(), [&](int a, int b) {
            return diffused[static_cast<size_t>(a)] > diffused[static_cast<size_t>(b)];
        });
        if (static_cast<int>(cand_idx.size()) > cfg_.max_candidates) {
            cand_idx.resize(static_cast<size_t>(cfg_.max_candidates));
        }

        const int m = static_cast<int>(cand_idx.size());
        const int want = std::min(max_k, m);

        // Build Conflict-Aware & Temporal QUBO Hamiltonian
        qubo::Model qm(m);
        std::vector<double> field(static_cast<size_t>(m), 0.0);
        std::vector<int64_t> ts(static_cast<size_t>(m), 0);
        double max_field = 1e-6;
        for (int a = 0; a < m; ++a) {
            const auto& rec = pool[static_cast<size_t>(cand_idx[static_cast<size_t>(a)])];
            ts[static_cast<size_t>(a)] = rec.created_at;
            const double age_days = std::max(0.0, static_cast<double>(now_ts - rec.created_at) / 86400.0);
            const double w_time = (decay_per_day > 0.0) ? std::exp(-decay_per_day * age_days) : 1.0;
            field[static_cast<size_t>(a)] =
                std::max(0.05, static_cast<double>(diffused[static_cast<size_t>(cand_idx[static_cast<size_t>(a)])])) *
                w_time;
            max_field = std::max(max_field, field[static_cast<size_t>(a)]);
        }

        std::vector<int64_t> sorted_ts = ts;
        std::sort(sorted_ts.begin(), sorted_ts.end());
        const double tau = gated ? cfg_.episodic_energy_tau : 0.0;
        for (int a = 0; a < m; ++a) {
            const double rank =
                (m > 1)
                    ? static_cast<double>(std::lower_bound(sorted_ts.begin(), sorted_ts.end(),
                                                           ts[static_cast<size_t>(a)]) -
                                          sorted_ts.begin()) /
                          static_cast<double>(m - 1)
                    : 0.0;
            field[static_cast<size_t>(a)] =
                field[static_cast<size_t>(a)] / max_field + (gated ? cfg_.recency_bonus * rank : 0.0);
            qm.add(a, a, -(field[static_cast<size_t>(a)] - tau));
        }

        for (int a = 0; a < m; ++a) {
            for (int b = a + 1; b < m; ++b) {
                const int ia = cand_idx[static_cast<size_t>(a)];
                const int ib = cand_idx[static_cast<size_t>(b)];
                const double sim = static_cast<double>(S_full[static_cast<size_t>(ia)][static_cast<size_t>(ib)]);
                const bool shared_anchor =
                    share_anchor_token(pool[static_cast<size_t>(ia)].content, pool[static_cast<size_t>(ib)].content);
                if (sim <= 0.05 && !shared_anchor) continue;

                double coupling = cfg_.lambda_sim * sim;
                const bool a_newer = ts[static_cast<size_t>(a)] >= ts[static_cast<size_t>(b)];
                const auto& newer = pool[static_cast<size_t>(a_newer ? ia : ib)];
                if (ts[static_cast<size_t>(a)] != ts[static_cast<size_t>(b)] &&
                    has_polarity_or_update_marker(newer.content) && (sim >= 0.30 || shared_anchor)) {
                    coupling += cfg_.lambda_conf * std::max(sim, 0.45);
                }
                qm.add(a, b, coupling);
            }
        }

        // Search variable cardinality k' in [1, want] for lowest total energy (< 0).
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
        for (int a : chosen_local) out.push_back(pool[static_cast<size_t>(cand_idx[static_cast<size_t>(a)])]);
        return out;
    }
};

}  // namespace qia_memory
