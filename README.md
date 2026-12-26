# qia-topology-memory

**Zero-dependency, header-only C++17 cross-session AI memory engine powered by Quantum-Inspired Combinatorial Optimization (QUBO / Ising) and Algebraic Topology (Vietoris–Rips $\mathbb{Z}_2$ Persistent Homology).**

Extracted from the **Core White** local AI architecture. Compiles cleanly on Windows (MSVC), Linux (GCC), and macOS (Clang) with standard C++17 only — zero external libraries required.

---

## Why Not Just Top-K Cosine Vector Search?

Standard RAG / top-$k$ vector recall suffers from four well-known failure modes in long-horizon cross-session AI memory:

1. **Redundancy collapse**: Top-$k$ fills the context budget with near-duplicate paraphrases of the same memory.
2. **Temporal contradiction poisoning**: When a user updates a preference (*"we switched to SQLite instead of PostgreSQL"*), both the old and new statements score high against *"what database do we use?"* — injecting conflicting facts into the prompt simultaneously.
3. **Single-hop blindness**: Important bridging facts that do not share exact query words fail to surface.
4. **Unbounded episodic drift**: Flat memory lists accumulate indefinitely without topological structure showing which themes have converged (ready to promote to Core Memory) or which multi-session threads form unresolved cycles.

`qia-topology-memory` solves these four failure modes using two mathematically grounded stages.

---

## Architecture

```mermaid
flowchart LR
    Query["Incoming Query + Optional Embedding"] --> Sim["Hybrid Similarity Manifold (Dense + CJK/ASCII Bigram)"]
    Sim --> PPR["Personalized PageRank Heat Diffusion (Multi-Hop Recall)"]
    PPR --> QUBO["Conflict-Aware & Temporal QUBO Hamiltonian (Antiferromagnetic Coupling)"]
    QUBO --> Recall["Diverse, Non-Contradictory Recalled Subset (Zero-Noise Gate E < 0)"]

    Store["Active Memory Store"] --> VR["Vietoris-Rips Z2 Persistent Homology (dim = 2)"]
    VR --> H0["H0 Dense Clusters (beta_0) -> Core Memory Promotion"]
    VR --> H1["H1 Persistent Loops (beta_1) -> Cone Vertex Synthesis"]
```

### Stage 1 — Online Recall: Manifold Diffusion + Frustrated Antiferromagnetic QUBO

1. **Hybrid Similarity Manifold**: Combines L2-normalized dense embeddings (model-agnostic callback; default calibration tuned for 1024-dim multilingual models such as `Qwen3-Embedding-0.6B`) with UTF-8 CJK bigram + ASCII lexical overlap (`0.7 * sem + 0.3 * lex`, or pure lexical offline).
2. **Personalized PageRank (PPR) Heat Diffusion** (`ctxsel.h`): Diffuses initial query relevance $r_0$ across the memory $k$-NN manifold so strongly connected bridging memories surface alongside direct hits.
3. **Conflict-Aware & Temporal QUBO Hamiltonian** (`qubo.h`, `memory_engine.h`):

$$H(x) = -\sum_{i=1}^{m} \left(\tilde{r}_i + \gamma\,\text{rank}(t_i) - \tau\right) x_i + \lambda_{\text{sim}} \sum_{i<j} S_{ij}\, x_i x_j + \lambda_{\text{conf}} \sum_{i<j} C_{ij}\, x_i x_j, \qquad x_i \in \{0, 1\}$$

- **Linear field** $-(\tilde{r}_i + \gamma\,\text{rank}(t_i) - \tau)$ rewards relevance and recency while penalizing noise below energy gate $\tau$.
- **Similarity coupling** $+\lambda_{\text{sim}} S_{ij}$ enforces set diversity (equivalent to quadratic redundancy suppression).
- **Antiferromagnetic contradiction coupling** $+\lambda_{\text{conf}} C_{ij}$ adds strong energetic frustration whenever a newer memory shares topic similarity/anchors with an older memory and carries revision/polarity markers (*"switched to"*, *"instead"*, *"no longer"*, *"改成"*, *"不再"*, etc.). Selecting both simultaneously incurs high energy, so the ground state keeps the newest truth and suppresses the superseded memory.
- **Exact + Quantum-Inspired Annealing**: Solves exact combinatorial ground states in $< 0.2\text{ ms}$ when candidate pool $m \le 16$, and transitions seamlessly to swap-neighborhood fixed-cardinality simulated annealing for larger pools, searching $k' \in [1, k_{\max}]$ and returning an empty set if $\min H(x) \ge 0$.

### Stage 2 — Offline / On-Demand Consolidation: Vietoris–Rips $\mathbb{Z}_2$ Persistent Homology

Built from scratch in `topo.h` (true simplicial homology, not graph clustering):

- Constructs 0-, 1-, and 2-simplices (vertices, edges, triangles) over metric distance $D_{ij} = 1 - S_{ij}$ up to filtration radius `max_radius`.
- Performs exact **$\mathbb{Z}_2$ boundary matrix column reduction** via `std::set_symmetric_difference` to extract exact birth-death persistence intervals $[b, d)$ and Betti numbers $\beta_0(\varepsilon), \beta_1(\varepsilon)$ in $< 15\text{ ms}$ for $n \le 75$ active memories.
- **$H_0$ Cluster Promotion**: Tight connected episodic clusters ($\varepsilon \le 0.34$, size $\ge 3$) are flagged for synthesis into a single permanent `Core` memory, retiring redundant episodic nodes.
- **$H_1$ Loop Detection**: Persistent 1-dimensional homology loops ($\beta_1$, persistence $\ge 0.05$) identify recurring multi-session themes circling an unstated conclusion, returning the generator cycle vertices for "Cone Vertex" summarization.

---

## Header Modules

| Header | Lines | Purpose |
|---|---:|---|
| [`include/qia_memory/qubo.h`](include/qia_memory/qubo.h) | ~260 | Sparse upper-triangular QUBO/Ising model, $O(\deg k)$ `flip_delta`, `exact`, `exact_fixed_cardinality`, multi-restart `anneal`, `tabu`, `anneal_fixed_cardinality`, `to_ising`, `max_cut` |
| [`include/qia_memory/topo.h`](include/qia_memory/topo.h) | ~210 | Vietoris–Rips filtration up to `dim=2`, $\mathbb{Z}_2$ boundary matrix reduction, persistence intervals, `betti_at(eps)`, `longest(dim)`, Union-Find `clusters_at_distance` |
| [`include/qia_memory/ctxsel.h`](include/qia_memory/ctxsel.h) | ~270 | CJK-aware FNV-1a hashed TF-IDF, $k$-NN manifold graph, Personalized PageRank diffusion, Label Propagation, Greedy Cholesky DPP MAP, QUBO diverse context selector |
| [`include/qia_memory/memory_engine.h`](include/qia_memory/memory_engine.h) | ~390 | Complete plug-in `MemoryEngine` combining PPR diffusion, conflict-aware temporal QUBO recall, embedding migration, and $H_0/H_1$ topological consolidation |

---

## Quick Start

### Build & Run Tests (CMake, Windows / Linux / macOS)

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
```

### Minimal C++17 Usage

```cpp
#include "qia_memory/memory_engine.h"
#include <iostream>

int main() {
    qia_memory::MemoryEngine engine;

    // Optional: plug in any local or remote embedding provider (llama-server, Ollama, etc.)
    // engine.set_embedder([](const std::string& text) -> std::vector<float> { ... });

    engine.add("m1", qia_memory::MemoryKind::Episodic,
               "Our local storage backend uses PostgreSQL", "sess_1", 1700000000);
    engine.add("m2", qia_memory::MemoryKind::Episodic,
               "We switched to SQLite instead of PostgreSQL for local storage", "sess_2", 1700500000);

    auto res = engine.recall("What database does our local storage use?", "sess_3");
    for (const auto& m : res.episodic) {
        std::cout << "[" << m.id << "] " << m.content << "\n";
    }

    auto topo = engine.analyze_topology();
    std::cout << "beta0=" << topo.beta0 << " beta1=" << topo.beta1
              << " promotable_h0=" << topo.promotable_clusters << "\n";
}
```

---

## License

Released under the **MIT + NO CLAUDE License (`MITNC-1.0` / `LicenseRef-MITNC-1.0`)** — see [`LICENSE`](LICENSE) for full terms.
Free to use, modify, distribute, and sell for individuals, researchers, and organizations worldwide, **explicitly excluding Anthropic, PBC, its affiliates, crawlers, and Claude models/services** (Source-Available; not an OSI-approved license).
