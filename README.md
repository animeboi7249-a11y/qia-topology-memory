# qia-topology-memory (v0.2)

**Zero-dependency, header-only C++17 cross-session AI memory engine powered by Quantum-Inspired Combinatorial Optimization (QUBO / Ising) and Algebraic Topology (Vietoris–Rips $\mathbb{Z}_2$ Persistent Homology) — with $O(N)$ incremental manifold recall (~2.3 ms at 2,000 $\times$ 1024d memories) and built-in binary persistence.**

Extracted from the **Core White** local AI architecture. Compiles cleanly on Windows (MSVC `/W4 /WX`), Linux (GCC `-Wall -Wextra`), and macOS (Clang) with standard C++17 only — zero external libraries required.

---

## Why Not Just Top-K Cosine Vector Search?

Standard RAG / top-$k$ vector recall suffers from four well-known failure modes in long-horizon cross-session AI memory:

1. **Redundancy collapse**: Top-$k$ fills the context budget with 3–4 near-duplicate paraphrases of the same memory instead of 1 canonical statement.
2. **Temporal contradiction poisoning**: When a user updates a preference (*"we switched to SQLite instead of PostgreSQL"*), both the old and new statements score high against *"what database do we use?"* — injecting conflicting facts into the prompt simultaneously. Naive keyword contradiction rules also misfire when an additive statement (*"enable JSON logging on gateway"*) shares a noun with an unrelated attribute (*"gateway listens on port 8090"*).
3. **Single-hop blindness**: Important bridging facts that share zero direct words or low direct cosine with the query fail to surface.
4. **Unbounded episodic drift**: Flat memory lists accumulate indefinitely without topological structure showing which themes have converged (ready to promote to Core Memory) or which multi-session threads form unresolved cycles.

`qia-topology-memory` solves all four failure modes in two mathematically grounded stages.

---

## Architecture (v0.2)

```mermaid
flowchart LR
    Add["add() / load()"] --> Cache["Pre-Hashed Sorted uint64 Grams + Incremental Sparse kNN Manifold"]
    Query["Incoming Query + Optional Embedding"] --> Sim["O(N) Hybrid Relevance (1024d Cosine + Zero-Alloc Sorted Merge)"]
    Cache --> PPR["Sparse PPR + 1-Hop Manifold Bridge Propagation"]
    Sim --> PPR
    PPR --> QUBO["O(M^2) Two-Tier Conflict & Super-Linear Paraphrase QUBO (M <= 24)"]
    QUBO --> Recall["Diverse, Non-Contradictory Recalled Subset (Exact Ground State C(M,k) <= 15k)"]

    Cache --> LP["Label Propagation Communities Across Full Store"]
    LP --> VR["Partitioned Vietoris-Rips Z2 Persistent Homology (dim = 2)"]
    VR --> H0["H0 Dense Clusters (beta_0) -> Core Memory Promotion"]
    VR --> H1["H1 Persistent Loops (beta_1) -> Cone Vertex Synthesis"]
```

### Stage 1 — Online Recall: $O(N)$ Incremental Manifold + $O(M^2)$ Frustrated QUBO

1. **Zero-Allocation Feature & Incremental $k$-NN Cache**:
   - On `add()`, UTF-8 CJK bigrams and ASCII tokens are pre-hashed (64-bit FNV-1a), sorted, and deduplicated into contiguous `std::vector<uint64_t>` arrays alongside pre-classified polarity flags and domain anchor hashes.
   - An incremental sparse $k$-NN similarity graph is maintained on insert/load, eliminating $O(N^2)$ similarity matrix rebuilds and vector copies during `recall()`.
2. **Sparse Personalized PageRank + 1-Hop Bridge Propagation** (`ctxsel.h`, `memory_engine.h`):
   - Diffuses initial query relevance $r_0$ across the cached sparse $k$-NN manifold so multi-hop bridge memories surface reliably even when $r_0(\text{bridge}) = 0$.
3. **Conflict-Aware, Super-Linear Redundancy & Temporal QUBO Hamiltonian** (`qubo.h`, `memory_engine.h`) on Top-$M$ ($M \le 24$) candidates:

$$H(x) = -\sum_{i=1}^{m} \left(\tilde{r}_i + \gamma\,\text{rank}(t_i) - \tau\right) x_i + \sum_{i<j} \Phi_{\text{red}}(S_{ij})\, x_i x_j + \lambda_{\text{conf}} \sum_{i<j} C_{ij}\, x_i x_j, \qquad x_i \in \{0, 1\}$$

$$\Phi_{\text{red}}(S_{ij}) = \alpha_{\text{bridge}}\,\lambda_{\text{sim}}\, S_{ij} + \lambda_{\text{dup}} \max\!\left(0,\; S_{ij} - s_{\text{dup}}\right)$$

- **Super-linear paraphrase collapse**: Below $s_{\text{dup}} = 0.70$, gentle diversity coupling ($\lambda_{\text{sim}} = 0.28$, attenuated by $\alpha_{\text{bridge}} = 0.30$ across seed–bridge pairs) allows distinct related facts and 2-hop bridges to coexist. Above $s_{\text{dup}}$, steep repulsion ($\lambda_{\text{dup}} = 6.50$) makes selecting multiple paraphrases energetically unfavorable ($+\Delta E > 0$), strictly collapsing $N$ paraphrases to the 1 newest canonical fact.
- **Two-tier antiferromagnetic contradiction coupling ($C_{ij}$)**:
  - *Tier 1 (Explicit replacement)*: Phrases like `"switched to"`, `"instead"`, `"migrated to"`, `"replaced"`, `"改成"`, `"換成"`, `"不再"` trigger frustration across topically linked older facts.
  - *Tier 2 (Toggle / negation specificity)*: Opposite toggles (`"disabled"` $\leftrightarrow$ `"enable"`) or negations (`"never"`, `"not"`, `"不要"`) require high target overlap ($\ge 2$ shared domain anchors or $S_{ij} \ge 0.50$), preventing additive feature statements (*"enable JSON logging on gateway"*) from suppressing unrelated facts (*"gateway listens on port 8090"*).
- **Relevance-Gated vs. Pinned Core Memories**: Global behavioral rules (`pinned = true`) are always injected, whereas unpinned `Core` facts are relevance-gated ($\tau_{\text{core}} = 0.22$) with zero temporal decay so unrelated Core facts never pollute off-topic queries.
- **Exact Combinatorial Ground State**: Whenever $\binom{m}{k} \le 15{,}000$ (covering all $m \le 24, k \le 4$ recalls), `qubo::exact_fixed_cardinality` evaluates the flattened upper-triangular table directly in $\sim 0.04\text{ ms}$ for the **exact** ground state, falling back to $O(\deg)$ incremental swap simulated annealing for larger $k$.

### Stage 2 — Full-Store Consolidation: Partitioned Vietoris–Rips $\mathbb{Z}_2$ Persistent Homology

- Uses zero-heap-allocation `RawSimplex` sorting, flat $O(1)$ vertex/edge index tables, and flat pivot arrays with clearing optimization in `topo.h`.
- Partitions the **entire** active memory store by Label Propagation communities ($H_k(\bigsqcup C_m) \cong \bigoplus H_k(C_m)$) so stores of $100\text{–}2{,}000+$ memories are analyzed completely in milliseconds without silent 75-node truncation.
- Detects tight $H_0$ episodic clusters ($\varepsilon \le 0.34$, size $\ge 3$) for `Core` promotion and persistent $H_1$ loops ($\beta_1$) for Cone Vertex synthesis.

### Stage 3 — Zero-Dependency Binary Persistence (`QIAMEM02`)

- Built-in `engine.save("memories.qiam")` / `engine.load("memories.qiam")` (and `save_stream` / `load_stream`) serialize all records, timestamps, `enabled` / `pinned` flags, and float embedding vectors atomically using standard `<fstream>` only.

---

## Measured Scale Benchmark (1024-dim Embeddings, Single Thread, `/O2`)

Reproducible via `qia_memory_bench` ([`benchmarks/bench_scale.cpp`](benchmarks/bench_scale.cpp)) using 1024-dimensional L2-normalized vectors:

| Active Memories ($N$) | Online `recall()` | Avg `add()` (Incremental $k$-NN) | Full-Store `analyze_topology()` | Active Nodes Analyzed |
|---:|---:|---:|---:|---:|
| 10 | **0.017 ms** | 0.023 ms | — | — |
| 24 | **0.040 ms** | 0.021 ms | — | — |
| 50 | **0.160 ms** | 0.028 ms | **0.081 ms** | 50 / 50 (100%) |
| 75 | — | — | **0.123 ms** | 75 / 75 (100%) |
| 100 | **0.285 ms** | 0.032 ms | — | — |
| 120 | — | — | **0.257 ms** | 120 / 120 (100%) |
| 200 | **0.378 ms** | 0.041 ms | **0.560 ms** | 200 / 200 (100%) |
| 500 | **0.905 ms** | 0.084 ms | **3.033 ms** | 500 / 500 (100%) |
| 1,000 | **1.461 ms** | 0.163 ms | — | — |
| 2,000 | **2.270 ms** | 0.326 ms | — | — |

---

## Header Modules

| Header | Purpose |
|---|---|
| [`include/qia_memory/qubo.h`](include/qia_memory/qubo.h) | Sparse upper-triangular QUBO/Ising model, $O(\deg k)$ `flip_delta`, fast combination `exact_fixed_cardinality`, incremental-swap `anneal_fixed_cardinality`, `anneal`, `tabu`, `to_ising`, `max_cut` |
| [`include/qia_memory/topo.h`](include/qia_memory/topo.h) | Zero-alloc `RawSimplex` Vietoris–Rips filtration up to `dim=2`, flat-indexed $\mathbb{Z}_2$ boundary reduction with clearing, `betti_at(eps)`, `longest(dim)`, Union-Find `clusters_at_distance` |
| [`include/qia_memory/ctxsel.h`](include/qia_memory/ctxsel.h) | CJK-aware FNV-1a hashed TF-IDF, $k$-NN manifold graph, Personalized PageRank diffusion, Label Propagation, Greedy Cholesky DPP MAP, QUBO diverse context selector |
| [`include/qia_memory/memory_engine.h`](include/qia_memory/memory_engine.h) | Complete `MemoryEngine` v0.2: incremental sparse $k$-NN cache, 2-hop bridge propagation, super-linear paraphrase & two-tier conflict QUBO, `pinned` vs gated Core, partitioned $H_0/H_1$ consolidation, and `QIAMEM02` binary `save`/`load` |

---

## Quick Start

### Build, Test & Benchmark (CMake, Windows / Linux / macOS)

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
./build/qia_memory_bench   # or .\build\Release\qia_memory_bench.exe on Windows
```

### Minimal C++17 Usage

```cpp
#include "qia_memory/memory_engine.h"
#include <iostream>

int main() {
    qia_memory::MemoryEngine engine;

    // Optional: plug in any local or remote embedding provider (llama-server, Ollama, ONNX, etc.)
    // engine.set_embedder([](const std::string& text) -> std::vector<float> { ... });

    // Pinned global rule (always injected) vs topic-gated memories
    engine.add("rule_lang", qia_memory::MemoryKind::Core,
               "Always reply in concise written Traditional Chinese", "sess_0", 1700000000, {}, true, /*pinned=*/true);
    engine.add("m1", qia_memory::MemoryKind::Episodic,
               "Our local storage backend uses PostgreSQL", "sess_1", 1700100000);
    engine.add("m2", qia_memory::MemoryKind::Episodic,
               "We switched to SQLite instead of PostgreSQL for local storage", "sess_2", 1700500000);

    auto res = engine.recall("What database does our local storage use?", "sess_3");
    for (const auto& m : res.episodic) {
        std::cout << "[" << m.id << "] " << m.content << "\n";
    }

    // Zero-dependency persistence
    engine.save("memories.qiam");
}
```

---

## License

Released under the **MIT + NO CLAUDE License (`MITNC-1.0` / `LicenseRef-MITNC-1.0`)** — see [`LICENSE`](LICENSE) for full terms.
Free to use, modify, distribute, and sell for individuals, researchers, and organizations worldwide, **explicitly excluding Anthropic, PBC, its affiliates, crawlers, and Claude models/services** (Source-Available; not an OSI-approved license).
