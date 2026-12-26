// ctxsel.h - CJK-aware hashed TF-IDF, kNN similarity manifold graph, PageRank /
// Personalized PageRank heat diffusion, Label Propagation, Greedy Cholesky DPP MAP,
// and QUBO diverse context selector (header-only, C++17, zero dependencies).
//
// Part of qia-topology-memory.
#pragma once

#include "qubo.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <map>
#include <numeric>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace ctxsel {

// ---------------- CJK-Aware Tokenization & Sparse Hashed TF-IDF ----------------

inline uint64_t fnv1a(const std::string& s) {
    uint64_t h = 1469598103934665603ull;
    for (unsigned char c : s) {
        h ^= c;
        h *= 1099511628211ull;
    }
    return h;
}

inline std::vector<std::string> tokenize(const std::string& text) {
    std::vector<std::string> out;
    std::string cur;
    std::vector<std::string> cjk;
    auto flush_cjk = [&]() {
        for (size_t i = 0; i < cjk.size(); ++i) {
            out.push_back(cjk[i]);
            if (i + 1 < cjk.size()) out.push_back(cjk[i] + cjk[i + 1]);
        }
        cjk.clear();
    };
    size_t i = 0;
    while (i < text.size()) {
        unsigned char c = static_cast<unsigned char>(text[i]);
        if (c >= 0x80) {
            if (!cur.empty()) {
                out.push_back(cur);
                cur.clear();
            }
            size_t len = 1;
            if ((c & 0xE0) == 0xC0) len = 2;
            else if ((c & 0xF0) == 0xE0) len = 3;
            else if ((c & 0xF8) == 0xF0) len = 4;
            if (i + len > text.size()) len = 1;
            cjk.push_back(text.substr(i, len));
            i += len;
            continue;
        }
        if (std::isalnum(c)) {
            if (!cjk.empty()) flush_cjk();
            cur.push_back(static_cast<char>(std::tolower(c)));
        } else {
            if (!cur.empty()) {
                out.push_back(cur);
                cur.clear();
            }
            if (!cjk.empty()) flush_cjk();
        }
        ++i;
    }
    if (!cur.empty()) out.push_back(cur);
    flush_cjk();
    return out;
}

struct SparseVec {
    std::vector<std::pair<uint32_t, float>> v;  // bucket -> weight, sorted
    float norm = 0.0f;

    void finalize() {
        std::sort(v.begin(), v.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
        size_t w = 0;
        for (size_t i = 0; i < v.size(); ++i) {
            if (w && v[w - 1].first == v[i].first) v[w - 1].second += v[i].second;
            else v[w++] = v[i];
        }
        v.resize(w);
        float s = 0.0f;
        for (const auto& p : v) s += p.second * p.second;
        norm = std::sqrt(s);
    }
};

class Tfidf {
  public:
    static constexpr uint32_t kBuckets = 1u << 16;

    void observe(const std::string& text) {
        ++n_docs_;
        std::unordered_map<uint32_t, int> seen;
        for (const auto& t : tokenize(text)) seen[static_cast<uint32_t>(fnv1a(t) & (kBuckets - 1))] = 1;
        for (const auto& kv : seen) ++df_[kv.first];
    }

    SparseVec encode(const std::string& text) const {
        std::unordered_map<uint32_t, int> tf;
        for (const auto& t : tokenize(text)) ++tf[static_cast<uint32_t>(fnv1a(t) & (kBuckets - 1))];
        SparseVec out;
        out.v.reserve(tf.size());
        for (const auto& kv : tf) {
            const float w = (1.0f + std::log(static_cast<float>(kv.second))) * idf(kv.first);
            out.v.emplace_back(kv.first, w);
        }
        out.finalize();
        return out;
    }

    float idf(uint32_t b) const {
        auto it = df_.find(b);
        const double d = (it == df_.end()) ? 0.0 : static_cast<double>(it->second);
        return static_cast<float>(std::log((n_docs_ + 1.0) / (d + 1.0)) + 1.0);
    }

    size_t docs() const { return n_docs_; }

  private:
    size_t n_docs_ = 0;
    std::unordered_map<uint32_t, uint32_t> df_;
};

inline float cosine(const SparseVec& a, const SparseVec& b) {
    if (a.norm == 0.0f || b.norm == 0.0f) return 0.0f;
    size_t i = 0, j = 0;
    float dot = 0.0f;
    while (i < a.v.size() && j < b.v.size()) {
        if (a.v[i].first == b.v[j].first) {
            dot += a.v[i].second * b.v[j].second;
            ++i;
            ++j;
        } else if (a.v[i].first < b.v[j].first) {
            ++i;
        } else {
            ++j;
        }
    }
    return dot / (a.norm * b.norm);
}

// ---------------- Manifold Graph, PageRank Diffusion & Communities ----------------

struct Graph {
    std::vector<std::vector<std::pair<int, float>>> adj;  // (neighbor, weight)
    int n() const { return static_cast<int>(adj.size()); }
};

inline Graph build_knn_from_sim(const std::vector<std::vector<float>>& S, int k = 6, float min_sim = 0.08f) {
    const int n = static_cast<int>(S.size());
    Graph g;
    g.adj.resize(static_cast<size_t>(n));
    if (n < 2) return g;
    for (int i = 0; i < n; ++i) {
        std::vector<std::pair<float, int>> sims;
        sims.reserve(static_cast<size_t>(n - 1));
        for (int j = 0; j < n; ++j) {
            if (i == j) continue;
            const float s = S[static_cast<size_t>(i)][static_cast<size_t>(j)];
            if (s > min_sim) sims.emplace_back(s, j);
        }
        const int take = std::min<int>(k, static_cast<int>(sims.size()));
        if (take == 0) continue;
        std::partial_sort(sims.begin(), sims.begin() + take, sims.end(),
                          [](const auto& a, const auto& b) { return a.first > b.first; });
        for (int t = 0; t < take; ++t) {
            g.adj[static_cast<size_t>(i)].emplace_back(sims[static_cast<size_t>(t)].second,
                                                       sims[static_cast<size_t>(t)].first);
        }
    }
    return g;
}

inline Graph build_knn(const std::vector<SparseVec>& docs, int k = 8) {
    const int n = static_cast<int>(docs.size());
    std::vector<std::vector<float>> S(static_cast<size_t>(n),
                                      std::vector<float>(static_cast<size_t>(n), 0.0f));
    for (int i = 0; i < n; ++i) {
        for (int j = i + 1; j < n; ++j) {
            S[static_cast<size_t>(i)][static_cast<size_t>(j)] =
                S[static_cast<size_t>(j)][static_cast<size_t>(i)] =
                    cosine(docs[static_cast<size_t>(i)], docs[static_cast<size_t>(j)]);
        }
    }
    return build_knn_from_sim(S, k, 0.0f);
}

// Personalized PageRank / Heat Diffusion seeded by initial query relevance vector `seed_scores`.
inline std::vector<float> personalized_pagerank(const Graph& g,
                                                const std::vector<float>& seed_scores,
                                                int iters = 25,
                                                float damping = 0.45f) {
    const int n = g.n();
    if (n == 0) return {};
    std::vector<float> tele(static_cast<size_t>(n), 0.0f);
    float sum_seed = 0.0f;
    for (int i = 0; i < n; ++i) {
        tele[static_cast<size_t>(i)] =
            std::max(0.0f, i < static_cast<int>(seed_scores.size()) ? seed_scores[static_cast<size_t>(i)] : 0.0f);
        sum_seed += tele[static_cast<size_t>(i)];
    }
    if (sum_seed > 1e-8f) {
        for (float& v : tele) v /= sum_seed;
    } else {
        std::fill(tele.begin(), tele.end(), 1.0f / static_cast<float>(n));
    }

    std::vector<float> rank = tele;
    std::vector<float> next(static_cast<size_t>(n), 0.0f);
    std::vector<float> outw(static_cast<size_t>(n), 0.0f);
    for (int i = 0; i < n; ++i) {
        for (const auto& e : g.adj[static_cast<size_t>(i)]) outw[static_cast<size_t>(i)] += e.second;
    }

    for (int it = 0; it < iters; ++it) {
        float dangling = 0.0f;
        for (int i = 0; i < n; ++i) {
            if (outw[static_cast<size_t>(i)] <= 1e-8f) dangling += rank[static_cast<size_t>(i)];
        }
        for (int i = 0; i < n; ++i) {
            next[static_cast<size_t>(i)] =
                (1.0f - damping) * tele[static_cast<size_t>(i)] + damping * dangling * tele[static_cast<size_t>(i)];
        }
        for (int i = 0; i < n; ++i) {
            if (outw[static_cast<size_t>(i)] <= 1e-8f) continue;
            for (const auto& e : g.adj[static_cast<size_t>(i)]) {
                next[static_cast<size_t>(e.first)] +=
                    damping * rank[static_cast<size_t>(i)] * (e.second / outw[static_cast<size_t>(i)]);
            }
        }
        rank.swap(next);
    }
    return rank;
}

inline std::vector<int> label_propagation(const Graph& g, int iters = 20) {
    const int n = g.n();
    std::vector<int> label(static_cast<size_t>(n));
    std::iota(label.begin(), label.end(), 0);
    for (int it = 0; it < iters; ++it) {
        bool changed = false;
        for (int i = 0; i < n; ++i) {
            std::map<int, float> score;
            for (const auto& e : g.adj[static_cast<size_t>(i)]) {
                score[label[static_cast<size_t>(e.first)]] += e.second;
            }
            if (score.empty()) continue;
            int best = label[static_cast<size_t>(i)];
            float bv = -1.0f;
            for (const auto& kv : score) {
                if (kv.second > bv) {
                    bv = kv.second;
                    best = kv.first;
                }
            }
            if (best != label[static_cast<size_t>(i)]) {
                label[static_cast<size_t>(i)] = best;
                changed = true;
            }
        }
        if (!changed) break;
    }
    return label;
}

// ---------------- Greedy Cholesky DPP MAP & QUBO Diverse Context Selection ----------------

inline std::vector<int> dpp_greedy(const std::vector<float>& q,
                                   const std::vector<std::vector<float>>& S,
                                   int k, float eps = 1e-8f) {
    const int n = static_cast<int>(q.size());
    std::vector<int> chosen;
    std::vector<std::vector<float>> L;
    std::vector<float> diag(static_cast<size_t>(n), 0.0f);
    for (int i = 0; i < n; ++i) diag[static_cast<size_t>(i)] = q[static_cast<size_t>(i)] * q[static_cast<size_t>(i)];

    for (int step = 0; step < k && step < n; ++step) {
        int best = -1;
        double best_val = -1e30;
        std::vector<float> best_row;
        for (int i = 0; i < n; ++i) {
            if (std::find(chosen.begin(), chosen.end(), i) != chosen.end()) continue;
            std::vector<float> row(chosen.size(), 0.0f);
            for (size_t j = 0; j < chosen.size(); ++j) {
                row[j] = q[static_cast<size_t>(i)] * q[static_cast<size_t>(chosen[j])] *
                         S[static_cast<size_t>(i)][static_cast<size_t>(chosen[j])];
            }
            std::vector<float> tmp(chosen.size(), 0.0f);
            float rem = diag[static_cast<size_t>(i)];
            for (size_t j = 0; j < chosen.size(); ++j) {
                float s = row[j];
                for (size_t t = 0; t < j; ++t) s -= tmp[t] * L[j][t];
                tmp[j] = s / std::max(L[j][j], eps);
                rem -= tmp[j] * tmp[j];
            }
            if (rem > best_val) {
                best_val = rem;
                best = i;
                best_row = tmp;
            }
        }
        if (best < 0 || best_val <= eps) break;
        std::vector<float> new_row(chosen.size() + 1, 0.0f);
        for (size_t j = 0; j < chosen.size(); ++j) new_row[j] = best_row[j];
        new_row[chosen.size()] = std::sqrt(std::max(static_cast<float>(best_val), eps));
        chosen.push_back(best);
        L.push_back(std::move(new_row));
    }
    return chosen;
}

struct QuboResult {
    std::vector<int> selected;
    double energy = 0.0;
    int sweeps = 0;
};

inline QuboResult qubo_select(const std::vector<float>& q,
                              const std::vector<std::vector<float>>& S,
                              int k, float lambda = 0.35f, uint64_t seed = 12345, int sweeps = 4000) {
    const int n = static_cast<int>(q.size());
    QuboResult res;
    if (n == 0 || k <= 0) return res;
    k = std::min(k, n);

    qubo::Model m(n);
    for (int i = 0; i < n; ++i) {
        m.add(i, i, -static_cast<double>(q[static_cast<size_t>(i)]));
        for (int j = i + 1; j < n; ++j) {
            const float sij = S[static_cast<size_t>(i)][static_cast<size_t>(j)];
            if (sij != 0.0f) m.add(i, j, static_cast<double>(lambda) * static_cast<double>(sij));
        }
    }
    const qubo::Result r = qubo::anneal_fixed_cardinality(m, k, seed, sweeps);
    for (int i = 0; i < n; ++i) {
        if (r.x[static_cast<size_t>(i)]) res.selected.push_back(i);
    }
    res.energy = r.energy;
    res.sweeps = sweeps;
    return res;
}

}  // namespace ctxsel
