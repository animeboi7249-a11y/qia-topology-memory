#include "qia_memory/memory_engine.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <sstream>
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

    // 1. Explicit English replacement ("switched to" / "instead"): keeps SQLite, suppresses PostgreSQL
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

        check(contains_id(res.episodic, "m_new_db"), "Case 1: Newer revised database preference must be recalled");
        check(!contains_id(res.episodic, "m_old_db"), "Case 1: Contradicted older database memory must be suppressed");
        check(!contains_id(res.episodic, "m_unrelated"), "Case 1: Unrelated memory must be gated out");
    }

    // 2. Chinese contradiction ("gai-cheng" / changed to): keeps new port/model, drops superseded Chinese fact
    {
        EngineConfig cfg;
        cfg.sim_floor = 0.20f;
        cfg.sim_span = 0.80f;
        MemoryEngine eng(cfg);

        eng.add("cn_old", MemoryKind::Episodic,
                "\xE9\xA0\x90\xE8\xA8\xAD\xE6\x8E\xA8\xE7\x90\x86\xE5\xBC\x95\xE6\x93\x8E\xE4\xBD\xBF\xE7\x94\xA8 Ollama \xE6\x9C\x8D\xE5\x8B\x99",
                "s1", t_now - 86400 * 4, {0.91f, 0.41f, 0.0f, 0.0f}, false);
        eng.add("cn_new", MemoryKind::Episodic,
                "\xE9\xA0\x90\xE8\xA8\xAD\xE6\x8E\xA8\xE7\x90\x86\xE5\xBC\x95\xE6\x93\x8E\xE5\xB7\xB2\xE6\x94\xB9\xE6\x88\x90\xE5\x8E\x9F\xE7\x94\x9F llama-server",
                "s2", t_now - 1200, {0.94f, 0.34f, 0.0f, 0.0f}, false);

        auto res = eng.recall("\xE9\xA0\x90\xE8\xA8\xAD\xE6\x8E\xA8\xE7\x90\x86\xE5\xBC\x95\xE6\x93\x8E\xE6\x98\xAF\xE4\xBB\x80\xE9\xBA\xBC\xEF\xBC\x9F",
                              "s3", 6, 4, t_now, {0.93f, 0.37f, 0.0f, 0.0f});
        check(res.episodic.size() == 1 && res.episodic[0].id == "cn_new",
              "Case 2: Chinese gai-cheng revision must keep only newer statement");
    }

    // 3. Zero-noise relevance gate on completely unrelated query
    {
        MemoryEngine eng;
        eng.add("m_cpp", MemoryKind::Episodic,
                "Compile C++17 gateway with MSVC /O2 optimization",
                "sess_1", t_now - 100, {1.0f, 0.0f, 0.0f, 0.0f}, false);

        auto res = eng.recall("How do I bake sourdough bread at home?",
                              "sess_live", 6, 4, t_now, {0.0f, 1.0f, 0.0f, 0.0f});
        check(res.episodic.empty(), "Case 3: Completely unrelated query must return 0 episodic memories");
    }

    // 4. Additive "enable" statement MUST NOT falsely suppress an older distinct attribute (port + logging!)
    {
        EngineConfig cfg;
        cfg.sim_floor = 0.20f;
        cfg.sim_span = 0.80f;
        MemoryEngine eng(cfg);

        eng.add("m_port", MemoryKind::Episodic,
                "Gateway HTTP server listens on TCP port 8090",
                "s1", t_now - 86400 * 3, {0.82f, 0.57f, 0.0f, 0.0f}, false);
        eng.add("m_log", MemoryKind::Episodic,
                "Enable structured JSON access logging on the gateway server",
                "s2", t_now - 1800, {0.80f, 0.0f, 0.60f, 0.0f}, false);

        auto res = eng.recall("What port does the gateway server listen on and is JSON logging enabled?",
                              "s3", 6, 4, t_now, {0.85f, 0.37f, 0.37f, 0.0f});

        check(contains_id(res.episodic, "m_port"),
              "Case 4 (Grok Regression #1): Older port memory must NOT be suppressed by additive 'enable' statement");
        check(contains_id(res.episodic, "m_log"),
              "Case 4 (Grok Regression #1): Newer logging memory must also be recalled alongside port memory");
    }

    // 5. True opposite toggle ("disabled" -> "enable") on the SAME feature MUST still suppress old state
    {
        EngineConfig cfg;
        cfg.sim_floor = 0.20f;
        cfg.sim_span = 0.80f;
        MemoryEngine eng(cfg);

        eng.add("m_log_off", MemoryKind::Episodic,
                "Structured JSON access logging is disabled on gateway server",
                "s1", t_now - 86400 * 3, {0.86f, 0.0f, 0.51f, 0.0f}, false);
        eng.add("m_log_on", MemoryKind::Episodic,
                "Enable structured JSON access logging on gateway server",
                "s2", t_now - 900, {0.88f, 0.0f, 0.47f, 0.0f}, false);

        auto res = eng.recall("Is structured JSON access logging enabled on gateway server?",
                              "s3", 6, 4, t_now, {0.87f, 0.0f, 0.49f, 0.0f});

        check(contains_id(res.episodic, "m_log_on") && !contains_id(res.episodic, "m_log_off"),
              "Case 5: Opposite toggle ('disabled' -> 'enable') on same feature must keep only newer state");
    }

    // 6. Four near-duplicate paraphrases (even with varied surface synonyms) MUST collapse to 1
    {
        EngineConfig cfg;
        cfg.sim_floor = 0.30f;
        cfg.sim_span = 0.55f;
        MemoryEngine eng(cfg);

        eng.add("p1", MemoryKind::Episodic,
                "User prefers a dark mode interface across desktop applications",
                "s1", t_now - 86400 * 4, {0.96f, 0.25f, 0.12f, 0.0f}, false);
        eng.add("p2", MemoryKind::Episodic,
                "Customer likes night color theme in software UI windows",
                "s2", t_now - 86400 * 3, {0.95f, 0.28f, 0.13f, 0.0f}, false);
        eng.add("p3", MemoryKind::Episodic,
                "Always render dark UI theme by default for the user",
                "s3", t_now - 86400 * 2, {0.97f, 0.22f, 0.10f, 0.0f}, false);
        eng.add("p4", MemoryKind::Episodic,
                "Dark color appearance is the preferred UI theme setting",
                "s4", t_now - 600, {0.96f, 0.26f, 0.11f, 0.0f}, false);

        auto res = eng.recall("Which UI color theme appearance does the user prefer?",
                              "s5", 6, 4, t_now, {0.96f, 0.25f, 0.11f, 0.0f});

        check(res.episodic.size() == 1,
              "Case 6 (Grok Regression #2): 4 near-duplicate paraphrases must collapse into exactly 1 memory");
        check(res.episodic[0].id == "p4",
              "Case 6 (Grok Regression #2): Newest paraphrase must win via temporal rank");
    }

    // 7. Unrelated Core memory gating vs Pinned Core global rule
    {
        EngineConfig cfg;
        cfg.sim_floor = 0.30f;
        cfg.sim_span = 0.55f;
        MemoryEngine eng(cfg);

        eng.add("core_pinned_rule", MemoryKind::Core,
                "Always respond in concise written Traditional Chinese",
                "s0", t_now - 86400 * 30, {0.0f, 0.0f, 1.0f, 0.0f}, true, /*pinned=*/true);
        eng.add("core_relevant", MemoryKind::Core,
                "Production deployment target runs Ubuntu 24.04 LTS on ARM64",
                "s1", t_now - 86400 * 20, {0.95f, 0.31f, 0.0f, 0.0f}, true, /*pinned=*/false);
        eng.add("core_irrelevant", MemoryKind::Core,
                "User favorite weekend sport is indoor bouldering",
                "s2", t_now - 86400 * 10, {0.0f, 1.0f, 0.0f, 0.0f}, true, /*pinned=*/false);

        auto res = eng.recall("Which Linux OS architecture is our production deployment target?",
                              "s3", 6, 4, t_now, {0.96f, 0.28f, 0.0f, 0.0f});

        check(contains_id(res.core, "core_pinned_rule"),
              "Case 7: Pinned Core rule must always be included");
        check(contains_id(res.core, "core_relevant"),
              "Case 7: Relevant unpinned Core memory must be recalled without time decay");
        check(!contains_id(res.core, "core_irrelevant"),
              "Case 7 (Grok Regression #3): Unrelated unpinned Core memory must NOT leak into unrelated query");
    }

    // 8. Multi-hop bridge recall EVEN when bridge memory has ZERO direct vector & ZERO lexical overlap with query!
    {
        EngineConfig cfg;
        cfg.sim_floor = 0.25f;
        cfg.sim_span = 0.65f;
        MemoryEngine eng(cfg);

        // Query asks about "Project Horizon" with qvec = {1, 0, 0, 0}.
        // Bridge memory has vec = {0, 1, 0, 0} -> dot(qvec, bridge) == 0.0 AND 0 shared words with query!
        // Seed memory links them with vec = {0.707, 0.707, 0, 0} and shared "codename Zephyr".
        eng.add("hop1_seed", MemoryKind::Episodic,
                "Project Horizon is deployed under internal service codename Zephyr",
                "s1", t_now - 7200, {0.7071f, 0.7071f, 0.0f, 0.0f}, false);
        eng.add("hop2_bridge", MemoryKind::Episodic,
                "Internal service codename Zephyr runs in Tokyo region ap-northeast-1",
                "s2", t_now - 86400 * 2, {0.0f, 1.0f, 0.0f, 0.0f}, false);
        eng.add("distractor", MemoryKind::Episodic,
                "Office espresso machine maintenance schedule is monthly",
                "s3", t_now - 1800, {0.0f, 0.0f, 0.0f, 1.0f}, false);

        auto res = eng.recall("Where is Project Horizon hosted?",
                              "s4", 6, 4, t_now, {1.0f, 0.0f, 0.0f, 0.0f});

        check(contains_id(res.episodic, "hop1_seed") && contains_id(res.episodic, "hop2_bridge"),
              "Case 8: Orthogonal 2-hop bridge memory (r0 == 0) must be recalled alongside seed hit");
        check(!contains_id(res.episodic, "distractor"),
              "Case 8: Unrelated distractor must remain excluded");
    }

    // 9. Exclude current-session episodic memories (prevent echoing what is already in live chat window)
    {
        MemoryEngine eng;
        eng.add("same_sess", MemoryKind::Episodic,
                "Compiler flag /arch:AVX2 enabled for benchmark target",
                "sess_active", t_now - 60, {1.0f, 0.0f, 0.0f, 0.0f}, false);
        eng.add("prev_sess", MemoryKind::Episodic,
                "CMake Release target links against native WinHTTP library",
                "sess_old", t_now - 3600, {0.88f, 0.47f, 0.0f, 0.0f}, false);

        auto res = eng.recall("Which compiler and CMake flags are configured for the target?",
                              "sess_active", 6, 4, t_now, {0.94f, 0.34f, 0.0f, 0.0f});
        check(!contains_id(res.episodic, "same_sess") && contains_id(res.episodic, "prev_sess"),
              "Case 9: Current-session episodic memory must be excluded while cross-session memory is recalled");
    }

    // 10. Z2 Persistent Homology: H0 promotion, H1 loop detection, AND >80-node full-store coverage (no truncation!)
    {
        EngineConfig cfg;
        cfg.sim_floor = 0.0f;
        cfg.sim_span = 1.0f;
        cfg.h0_cluster_eps = 0.35;
        cfg.h1_min_persistence = 0.05;
        cfg.topo_max_nodes = 40;  // Force multi-community partitioning on 100+ nodes!
        MemoryEngine eng(cfg);

        // Insert 95 isolated background memories FIRST (so indices 95..97 would have been truncated in v0.1!)
        for (int i = 0; i < 95; ++i) {
            std::vector<float> v(16, 0.0f);
            v[static_cast<size_t>(i % 12)] = 0.7f;
            v[12 + static_cast<size_t>((i / 12) % 4)] = 0.714f;
            // Make each orthogonal/distant enough not to form 3-clusters
            eng.add("bg_" + std::to_string(i), MemoryKind::Core,
                    "Isolated fact number " + std::to_string(i * 97 + 13),
                    "s_bg", t_now - i * 10, v, false);
        }

        // Now add a tight 3-node episodic cluster at indices 95, 96, 97 (well past index 75!)
        std::vector<float> cv1(16, 0.0f), cv2(16, 0.0f), cv3(16, 0.0f);
        cv1[15] = 1.0f;
        cv2[15] = 0.995f; cv2[14] = 0.099f;
        cv3[15] = 0.995f; cv3[14] = -0.099f;
        eng.add("late_c1", MemoryKind::Episodic, "User builds zero-dependency C++17 local inference gateway",
                "s1", t_now - 300, cv1, false);
        eng.add("late_c2", MemoryKind::Episodic, "User writes zero-dependency C++17 inference server gateway",
                "s2", t_now - 200, cv2, false);
        eng.add("late_c3", MemoryKind::Episodic, "User prefers zero-dependency C++17 local gateway tools",
                "s3", t_now - 100, cv3, false);

        auto topo_large = eng.analyze_topology();
        check(topo_large.total_active == 98, "Case 10: analyze_topology must inspect all 98 active memories without 75-node cap");
        check(topo_large.promotable_clusters >= 1, "Case 10: H0 cluster at indices 95..97 must be discovered");

        eng.apply_cluster_promotion({"late_c1", "late_c2", "late_c3"}, "core_promoted",
                                    "User builds zero-dependency C++17 local inference infrastructure", cv1);
        int active_after = 0;
        for (const auto& r : eng.records()) if (r.enabled) ++active_after;
        check(active_after == 96, "Case 10: Promoting H0 cluster retires 3 episodic nodes and adds 1 Core node");

        // Explicit 4-cycle on semantic manifold -> persistent H1 loop
        MemoryEngine cone_eng(cfg);
        const float z = 0.76f;
        const float r = std::sqrt(1.0f - z * z);
        cone_eng.add("loop_0", MemoryKind::Episodic, "hardware quantization memory constraint", "s1", t_now, {r, 0.0f, z}, false);
        cone_eng.add("loop_1", MemoryKind::Episodic, "sparse expert offloading bandwidth", "s2", t_now, {0.0f, r, z}, false);
        cone_eng.add("loop_2", MemoryKind::Episodic, "latency throughput token scheduling", "s3", t_now, {-r, 0.0f, z}, false);
        cone_eng.add("loop_3", MemoryKind::Episodic, "context cache compression sizing", "s4", t_now, {0.0f, -r, z}, false);

        auto topo_h1 = cone_eng.analyze_topology();
        check(topo_h1.longest_h1_persistence > 0.15, "Case 10: 4-cycle on semantic manifold must produce persistent H1 loop");
        check(topo_h1.h1_cycle_to_fill.size() >= 3, "Case 10: H1 cycle-filling candidate set must return loop vertices");
    }

    // 11. Zero-dependency binary persistence round-trip (`save_stream` / `load_stream` & `save` / `load`)
    {
        MemoryEngine eng1;
        eng1.add("p_core", MemoryKind::Core, "Always answer in Traditional Chinese",
                 "s0", t_now - 5000, {0.6f, 0.8f, 0.0f, 0.0f}, true, /*pinned=*/true);
        eng1.add("p_epi", MemoryKind::Episodic, "Migrated vector index to 1024d Qwen3-Embedding",
                 "s1", t_now - 100, {0.0f, 0.6f, 0.8f, 0.0f}, true, /*pinned=*/false);

        std::stringstream ss(std::ios::in | std::ios::out | std::ios::binary);
        check(eng1.save_stream(ss), "Case 11: save_stream must succeed");

        MemoryEngine eng2;
        check(eng2.load_stream(ss), "Case 11: load_stream must succeed");
        check(eng2.size() == 2, "Case 11: Loaded engine must contain exact record count");
        check(eng2.records()[0].pinned && eng2.records()[0].kind == MemoryKind::Core,
              "Case 11: Loaded Core record must preserve pinned flag and kind");

        const std::string tmp_file = "test_qiamem02_roundtrip.bin";
        check(eng2.save(tmp_file), "Case 11: Disk save() must succeed");
        MemoryEngine eng3;
        check(eng3.load(tmp_file), "Case 11: Disk load() must succeed");
        std::remove(tmp_file.c_str());

        auto res = eng3.recall("Which 1024d embedding model does the vector index use?",
                               "s_live", 6, 4, t_now, {0.0f, 0.6f, 0.8f, 0.0f});
        check(contains_id(res.core, "p_core") && contains_id(res.episodic, "p_epi"),
              "Case 11: Recalling from persisted-and-reloaded engine must return pinned Core + matching Episodic");
    }

    std::printf("test_memory_engine PASSED (11/11 capability, topology scaling, and persistence suites)\n");
    return 0;
}
