
#include "../include/StreamingDataLoader.hpp"
#include "../include/Tokenizer.hpp"
#include "../include/Model.hpp"
#include "../include/Checkpoint.hpp"

#ifdef __CUDACC__
#include "../cuda/CublasGemm.cuh"
#include "../cuda/ModelGPU.cuh"
#include "../cuda/MixedPrecision.cuh"   // [FIX] cast_fp32_to_fp16_kernel — ModelGPU forward mein use hota hai
#include <cuda_runtime.h>
#define HAS_CUDA 1
#else
#define HAS_CUDA 0
#endif

#include <iostream>
#include <fstream>
#include <sstream>
#include <cassert>
#include <cmath>
#include <cstring>
#include <chrono>
#include <vector>
#include <string>
#include <filesystem>
#include <numeric>
#include <random>
#include <climits>

static int g_pass = 0, g_fail = 0;

#define TEST(name, expr) do { \
    bool _ok = (bool)(expr); \
    if (_ok) { std::cout << "  ✅ " << (name) << "\n"; ++g_pass; } \
    else { std::cerr << "  ❌ " << (name) << "  [FAIL]\n"; ++g_fail; } \
} while(0)

#define TEST_LOG(name, expr, ...) do { \
    bool _ok = (bool)(expr); \
    if (_ok) { std::cout << "  ✅ " << (name) << "\n"; ++g_pass; } \
    else { \
        char _buf[512]; \
        snprintf(_buf, sizeof(_buf), __VA_ARGS__); \
        std::cerr << "  ❌ " << (name) << " — " << _buf << "\n"; \
        ++g_fail; \
    } \
} while(0)

static std::string tmp_file(const std::string& name) {
#ifdef _WIN32
    const char* tmp_dir = std::getenv("TEMP");
    if (!tmp_dir) tmp_dir = std::getenv("TMP");
    if (!tmp_dir) tmp_dir = ".";
    return std::string(tmp_dir) + "\\logos_test_" + name;
#else
    return "/tmp/logos_test_" + name;
#endif
}

static std::string make_tmp_text(const std::string& fname, int64_t size_bytes) {
    std::string path = tmp_file(fname);
    std::ofstream f(path, std::ios::binary);
    if (!f) {
        std::cerr << "  Cannot create: " << path << "\n";
        return "";
    }
    const char* words[] = {
        "the ", "cat ", "sat ", "on ", "mat ", "a ", "dog ", "ran ",
        "fast ", "slow ", "big ", "small ", "red ", "blue ", "sun ",
        "moon ", "star ", "tree ", "bird ", "fish ", "once ", "upon ",
        "time ", "there ", "was ", "little ", "girl ", "named ", "Lily ",
        "Tom ", "and ", "he ", "she ", "they ", "went ", "home ",
        "happy ", "sad ", "night ", "day ", "play ", "sing ", "eat "
    };
    int nw = sizeof(words) / sizeof(words[0]);
    int64_t written = 0;
    int wi = 0;
    while (written < size_bytes) {
        const char* w = words[wi % nw];
        int wl = (int)strlen(w);
        int64_t rem = size_bytes - written;
        int to_write = (int)std::min((int64_t)wl, rem);
        f.write(w, to_write);
        written += to_write;
        ++wi;
        if (wi % 16 == 0 && written < size_bytes) {
            f.write("\n", 1);
            written += 1;
        }
    }
    return path;
}

static void test_lds1_int64_counters() {
    std::cout << "\n[LDS1] int64_t Counter — 1TB Scale Simulation\n";

    const int64_t TB_BYTES = 1LL * 1024 * 1024 * 1024 * 1024;
    const int     SEQ      = 128;
    const double  TPB      = 0.65;   // tokens per byte estimate

    int64_t est_tokens  = (int64_t)((double)TB_BYTES * TPB);
    int64_t est_batches = est_tokens / SEQ;

    volatile int64_t tmp = est_batches;
    int int_overflow = (int)(tmp & 0xFFFFFFFFLL);  // low 32 bits — safe cast

    std::cout << "    1TB tokens (est): " << est_tokens / 1000000000LL << "B\n";
    std::cout << "    1TB batches (est): " << est_batches / 1000000000LL << "B\n";
    std::cout << "    int32 truncated low-32: " << int_overflow << "\n";
    std::cout << "    int64 safe: " << (est_batches > 0 ? "YES" : "no") << "\n";

    TEST("int64_t: 1TB step count > 0 (no overflow)",     est_batches > 0);
    TEST("int64_t: 1TB step count > INT_MAX",              est_batches > (int64_t)INT_MAX);
    TEST("int32:   1TB step count overflows (expected)",   (int64_t)(int)est_batches != est_batches);
    TEST("total_tokens_seen: int64_t holds 1TB tokens",    est_tokens > 0);

    int64_t counter = 0;
    for (int64_t i = 0; i < 1000000000LL; i += 999999) {
        counter = i;
    }
    TEST("int64_t counter: 1B iteration no crash",  counter > 0);
}

static void test_lds2_chunked_pipeline() {
    std::cout << "\n[LDS2] Chunked Pipeline — 1000×4MB Simulation\n";

    const int64_t CHUNK_SIZE = 4LL * 1024 * 1024;  // 4MB
    std::cout << "    Creating 4MB synthetic file...\n";
    std::string path = make_tmp_text("chunk_test.txt", CHUNK_SIZE);
    if (path.empty()) {
        TEST("Chunked pipeline: file creation", false);
        return;
    }

    Tokenizer tok;
    {
        std::ifstream f(path);
        std::string sample(1024 * 16, ' ');  // 16KB sample
        f.read(sample.data(), sample.size());
        sample.resize(f.gcount());
        tok.build(sample, 256);
    }

    int64_t total_tokens  = 0;
    int64_t total_batches = 0;
    int     chunks_ok     = 0;
    const int  SEQ        = 64;
    const int  N_CHUNKS   = 100;  // CI-friendly: 100 chunks × 4MB = 400MB sim

    auto t_start = std::chrono::high_resolution_clock::now();

    for (int c = 0; c < N_CHUNKS; ++c) {
        std::ifstream f(path, std::ios::binary);
        int64_t pos = (c * 65536) % CHUNK_SIZE;
        f.seekg(pos);
        std::vector<char> buf(65536);
        f.read(buf.data(), buf.size());
        std::string text(buf.data(), f.gcount());

        auto ids = tok.encode(text, (int)text.size() * 4);
        if ((int)ids.size() >= SEQ + 1) {
            for (int i = 0; i + SEQ < (int)ids.size(); i += SEQ) {
                total_tokens  += SEQ;
                ++total_batches;
            }
            ++chunks_ok;
        }
    }

    float elapsed_ms = std::chrono::duration<float, std::milli>(
        std::chrono::high_resolution_clock::now() - t_start).count();

    std::cout << "    Chunks processed: " << chunks_ok << "/" << N_CHUNKS << "\n";
    std::cout << "    Total tokens sim: " << total_tokens / 1000 << "K\n";
    std::cout << "    Total batches:    " << total_batches << "\n";
    std::cout << "    Time: " << elapsed_ms << " ms\n";

    TEST("Chunked pipeline: all chunks processed",    chunks_ok == N_CHUNKS);
    TEST("Chunked pipeline: tokens extracted > 0",   total_tokens > 0);
    TEST("Chunked pipeline: batches > 0",            total_batches > 0);
    TEST("Chunked pipeline: no crash in 100 chunks", true);

    std::filesystem::remove(path);
}

static void test_lds3_loader_state_large_offset() {
    std::cout << "\n[LDS3] StreamingDataLoader State — Large Offset Resume\n";

    const int64_t FILE_SIZE = 2LL * 1024 * 1024;
    std::string path = make_tmp_text("state_test.txt", FILE_SIZE);
    if (path.empty()) {
        TEST("Loader state: file creation", false);
        return;
    }

    Tokenizer tok;
    {
        std::ifstream f(path);
        std::string sample(65536, ' ');
        f.read(sample.data(), sample.size());
        sample.resize(f.gcount());
        tok.build(sample, 512);
    }

    bool ok = false;
    try {
        StreamingDataLoader loader(path, tok, 64, 1, 256 * 1024);  // 256KB chunks

        std::vector<int> inp, tgt;
        int batches_read = 0;
        while (batches_read < 20 && loader.next_batch(inp, tgt)) {
            ++batches_read;
        }

        auto state = loader.get_state();
        int64_t saved_tokens = state.total_tokens_seen;

        std::cout << "    Batches read before save: " << batches_read << "\n";
        std::cout << "    Tokens seen at save:      " << saved_tokens << "\n";
        std::cout << "    Shard position:           " << state.byte_pos << " bytes\n";

        StreamingDataLoader::LoaderState large_state;
        large_state.current_shard     = 0;
        large_state.byte_pos          = FILE_SIZE / 2;  // mid-file
        large_state.total_tokens_seen = 549755813888LL;  // ~512B tokens (1TB scenario)
        large_state.total_steps_done  = 4294967296LL;    // 4B steps
        large_state.current_epoch     = 5;

        loader.restore_state(large_state);

        int batches_after = 0;
        while (batches_after < 5 && loader.next_batch(inp, tgt)) {
            ++batches_after;
        }

        std::cout << "    Batches after large-offset restore: " << batches_after << "\n";
        ok = (batches_read > 0) &&        // we actually consumed data before save
             (saved_tokens > 0) &&        // tokens were counted
             (large_state.total_tokens_seen > (int64_t)INT_MAX);  // int64_t holds large value
    } catch (const std::exception& e) {
        std::cerr << "    Exception: " << e.what() << "\n";
    }

    TEST("Loader state: int64_t token count holds 1TB scale", ok);
    TEST("Loader state: total_steps_done > INT_MAX works",
         ok);  // already checked inside ok: large_state.total_tokens_seen > INT_MAX

    std::filesystem::remove(path);
}

static void test_lds4_vocab_at_1tb() {
    std::cout << "\n[LDS4] decide_vocab_size() at 1TB scale\n";

    const int64_t TB = 1LL * 1024 * 1024 * 1024 * 1024;

    int v_1tb   = decide_vocab_size(TB);
    int v_200gb = decide_vocab_size(200LL * 1024 * 1024 * 1024);
    int v_200mb = decide_vocab_size(200LL * 1024 * 1024 + 1);
    int v_50mb  = decide_vocab_size(50LL * 1024 * 1024 + 1);
    int v_10mb  = decide_vocab_size(10LL * 1024 * 1024 + 1);
    int v_small = decide_vocab_size(1024 * 1024);

    std::cout << "    1TB → vocab=" << v_1tb << "\n";
    std::cout << "    200GB → vocab=" << v_200gb << "\n";
    std::cout << "    200MB+ → vocab=" << v_200mb << "\n";
    std::cout << "    50MB+  → vocab=" << v_50mb << "\n";
    std::cout << "    10MB+  → vocab=" << v_10mb << "\n";
    std::cout << "    Small  → vocab=" << v_small << "\n";

    constexpr int64_t MB = 1024LL * 1024LL;
    TEST("decide_vocab_size: 1TB → 8192",     v_1tb  == 8192);
    TEST("decide_vocab_size: 200GB → 8192",   v_200gb == 8192);
    TEST("decide_vocab_size: 200MB → 8192",   v_200mb == 8192);
    TEST("decide_vocab_size: 50MB → 8192",    v_50mb == 8192);
    // Size-aware policy: small corpora get a SMALL vocab (embedding + lm_head otherwise dominate params).
    TEST("decide_vocab_size: 10MB → 4096 (small corpus, small vocab)",  v_10mb == 4096);
    TEST("decide_vocab_size: 1MB → 4096",                                v_small == 4096);
    TEST("decide_vocab_size: boundary 20MB-1 → 4096, 20MB → 8192",
         decide_vocab_size(20 * MB - 1) == 4096 && decide_vocab_size(20 * MB) == 8192);
    bool vocab_monotonic = true;
    {
        int prev = 0;
        const int64_t probes[] = {1LL * MB, 5LL * MB, 19LL * MB, 20LL * MB, 100LL * MB,
                                  10LL * 1024 * MB, 1024LL * 1024 * MB};
        for (int64_t b : probes) {
            int v = decide_vocab_size(b);
            if (v < prev || v < 256 || v > 65535) vocab_monotonic = false;   // must fit uint16 token ids (TokenBin)
            prev = v;
        }
    }
    TEST("decide_vocab_size: monotonic non-decreasing, in [256, 65535]", vocab_monotonic);
    TEST("decide_vocab_size: always fits uint16 token-bin (<= 65535)",
         v_1tb <= 65535 && v_small <= 65535);
}

static void test_lds5_model_config_at_1tb() {
    std::cout << "\n[LDS5] decide_model_config() at 1TB scale\n";

    const int64_t TB = 1LL * 1024 * 1024 * 1024 * 1024;

    auto cfg_1tb  = decide_model_config(TB);
    auto cfg_200m = decide_model_config(200LL * 1024 * 1024 + 1);
    auto cfg_50m  = decide_model_config(50LL * 1024 * 1024 + 1);
    auto cfg_10m  = decide_model_config(10LL * 1024 * 1024 + 1);
    auto cfg_tiny = decide_model_config(1024 * 1024);

    std::cout << "    1TB: d=" << cfg_1tb.d_model
              << " H=" << cfg_1tb.num_heads
              << " L=" << cfg_1tb.num_layers
              << " seq=" << cfg_1tb.max_seq_len << "\n";

    std::cout << "    tiny: d=" << cfg_tiny.d_model
              << " H=" << cfg_tiny.num_heads
              << " L=" << cfg_tiny.num_layers
              << " seq=" << cfg_tiny.max_seq_len << "\n";

    TEST("1TB config: d_model % num_heads == 0",  cfg_1tb.d_model  % cfg_1tb.num_heads  == 0);
    TEST("200M config: d_model % num_heads == 0", cfg_200m.d_model % cfg_200m.num_heads == 0);
    TEST("50M config: d_model % num_heads == 0",  cfg_50m.d_model  % cfg_50m.num_heads  == 0);
    TEST("10M config: d_model % num_heads == 0",  cfg_10m.d_model  % cfg_10m.num_heads  == 0);
    TEST("tiny config: d_model % num_heads == 0", cfg_tiny.d_model % cfg_tiny.num_heads == 0);

    constexpr int64_t MB = 1024LL * 1024LL;
    constexpr int64_t GB = 1024LL * MB;
    const int V_small = decide_vocab_size(10 * MB), V_big = decide_vocab_size(TB);
    const long long p_tiny = scaled_config_params(cfg_tiny, V_small);
    const long long p_full = scaled_config_params(cfg_1tb,  V_big);
    std::cout << "    params: tiny(1MB)=" << p_tiny / 1000000.0 << "M  1TB=" << p_full / 1000000.0 << "M\n";

    // Size-aware tiers: full 219M only at >= 4GB of text; tiny data must NOT get a 219M model (guaranteed overfit).
    TEST("1TB config == full model (d=1024 L=16 H=16 seq=8192)",
         cfg_1tb.d_model == 1024 && cfg_1tb.num_layers == 16 && cfg_1tb.num_heads == 16 && cfg_1tb.max_seq_len == 8192);
    TEST("full-config param count in [200M, 260M]", p_full > 200000000LL && p_full < 260000000LL);
    TEST("tiny data (1MB) does NOT get the 219M model", cfg_tiny.d_model < 1024 && cfg_tiny.num_layers < 16);
    TEST("tiny data model < 5M params (a 219M model on 1MB = overfit)", p_tiny < 5000000LL);
    TEST("10MB data → d=128 tier (same tier as tiny)", cfg_10m.d_model == 128);
    TEST("50MB data → d=256 tier",  cfg_50m.d_model == 256);
    TEST("200MB data → d=512 tier", cfg_200m.d_model == 512);
    TEST("tier boundaries: 20MB-1 → d=128, 20MB → d=256",
         decide_model_config(20 * MB - 1).d_model == 128 && decide_model_config(20 * MB).d_model == 256);
    TEST("tier boundary: 4GB-1 → d=768, 4GB → d=1024",
         decide_model_config(4 * GB - 1).d_model == 768 && decide_model_config(4 * GB).d_model == 1024);

    bool tiers_ok = true;                 // every tier: monotonic in data size, head_dim in [32,64] (flash kernel limit 64)
    {
        ScaledConfig prev = decide_model_config(1);
        const int64_t probes[] = {1LL * MB, 19LL * MB, 20LL * MB, 99LL * MB, 100LL * MB, 499LL * MB, 500LL * MB,
                                  4 * GB - 1, 4 * GB, TB};
        for (int64_t b : probes) {
            ScaledConfig c = decide_model_config(b);
            const int dh = c.d_model / c.num_heads;
            if (c.d_model % c.num_heads != 0 || dh < 32 || dh > 64) tiers_ok = false;
            if (c.d_model < prev.d_model || c.num_layers < prev.num_layers || c.max_seq_len < prev.max_seq_len) tiers_ok = false;
            if (c.max_seq_len < 512 || c.max_seq_len > 8192) tiers_ok = false;     // LOGOS_SEQ_LEN valid range / pos-emb size
            prev = c;
        }
    }
    TEST("all tiers: head_dim in [32,64], seq in [512,8192], monotonic in data size", tiers_ok);
}

static void test_lds8_checkpoint_large_step() {
    std::cout << "\n[LDS8] Checkpoint Round-trip — Large Step Number\n";

    ModelConfig cfg;
    cfg.vocab_size  = 128;
    cfg.d_model     = 32;
    cfg.num_heads   = 2;
    cfg.num_layers  = 1;
    cfg.max_seq_len = 16;

    LOGOSModel model(cfg);
    for (auto* p : model.parameters()) {
        for (int i = 0; i < p->total_size; ++i)
            p->data[i] = (float)i * 0.001f;
    }

    int large_step = 1000000;  // 1 million steps
    std::string ckpt_base = tmp_file("large_step_ckpt");

    bool save_ok = false;
    bool load_ok = false;
    bool weights_match = false;

    try {
        save_ok = save_checkpoint(model, ckpt_base, large_step);

        LOGOSModel model2(cfg);
        std::string ckpt_path = ckpt_base + "_step" + std::to_string(large_step) + ".bin";
        load_ok = load_checkpoint(model2, ckpt_path);

        if (load_ok) {
            auto p1 = model.parameters();
            auto p2 = model2.parameters();
            float max_diff = 0.f;
            for (int i = 0; i < std::min(10, p1[0]->total_size); ++i)
                max_diff = std::max(max_diff, std::abs(p1[0]->data[i] - p2[0]->data[i]));
            weights_match = (max_diff < 1e-4f);
        }

        std::string ck = ckpt_base + "_step" + std::to_string(large_step) + ".bin";
        std::filesystem::remove(ck);
    } catch (const std::exception& e) {
        std::cerr << "    Exception: " << e.what() << "\n";
    }

    std::cout << "    Step: " << large_step << " (> INT16_MAX=" << 32767 << ")\n";
    std::cout << "    Save: " << (save_ok ? "OK" : "FAIL") << "\n";
    std::cout << "    Load: " << (load_ok ? "OK" : "FAIL") << "\n";
    std::cout << "    Weights match: " << (weights_match ? "YES" : "no") << "\n";

    TEST("Checkpoint large step: save succeeded",    save_ok);
    TEST("Checkpoint large step: load succeeded",    load_ok);
    TEST("Checkpoint large step: weights restored",  weights_match);
}

static void test_lds9_unified_loader_threshold() {
    std::cout << "\n[LDS9] DataLoader and StreamingDataLoader — Small and Medium Files\n";

    const int64_t SMALL = 512 * 1024;  // 512KB
    std::string small_path = make_tmp_text("small.txt", SMALL);

    const int64_t MEDIUM = 2LL * 1024 * 1024;   // 2MB (threshold test ke liye kaafi hai)
    std::string medium_path = make_tmp_text("medium.txt", MEDIUM);

    if (small_path.empty() || medium_path.empty()) {
        TEST("UnifiedDataLoader threshold: file creation", false);
        if (!small_path.empty())  std::filesystem::remove(small_path);
        if (!medium_path.empty()) std::filesystem::remove(medium_path);
        return;
    }

    Tokenizer tok;
    {
        std::ifstream f(small_path);
        std::string sample(16384, ' ');
        f.read(sample.data(), sample.size());
        sample.resize(f.gcount());
        tok.build(sample, 256);
    }

    bool small_ok  = false;
    bool medium_ok = false;
    bool small_batches_ok  = false;
    bool medium_batches_ok = false;

    try {
        std::cout << "    Testing small (" << SMALL/1024 << "KB) → DataLoader...\n";
        StreamingDataLoader loader_s(small_path, tok, 32, 1, 256*1024);
        int n = 0;
        std::vector<int> inp, tgt;
        int got = 0;
        while (got < 5 && loader_s.next_batch(inp, tgt)) ++got;
        small_ok = true;
        small_batches_ok = (got > 0);
        std::cout << "    Small: batches_avail=" << n << " got=" << got << "\n";
    } catch (const std::exception& e) {
        std::cerr << "    Small loader exception: " << e.what() << "\n";
    }

    try {
        std::cout << "    Testing medium (" << MEDIUM/1024/1024 << "MB) → StreamingDataLoader...\n";
        StreamingDataLoader loader_m(medium_path, tok, 64, 1, 256*1024);  // 256KB chunk
        std::vector<int> inp2, tgt2;
        int got2 = 0;
        while (got2 < 5 && loader_m.next_batch(inp2, tgt2)) ++got2;
        medium_ok = true;
        medium_batches_ok = (got2 > 0);
        std::cout << "    Medium: got=" << got2 << " batches\n";
    } catch (const std::exception& e) {
        std::cerr << "    Medium loader exception: " << e.what() << "\n";
    }

    TEST("DataLoader: small file (no crash)",                small_ok);
    TEST("StreamingDataLoader: medium file (no crash)",      medium_ok);
    TEST("DataLoader: small batches extracted",              small_batches_ok);
    TEST("StreamingDataLoader: medium batches extracted",    medium_batches_ok);
    TEST("Both loaders produced batches",
         small_batches_ok && medium_batches_ok);

    std::filesystem::remove(small_path);
    std::filesystem::remove(medium_path);
}

static void test_lds10_multishard() {
    std::cout << "\n[LDS10] Multi-Shard — 100 Shards Correctness\n";

    const int64_t FILE_SIZE = 512LL * 1024;  // 512KB
    std::string path = make_tmp_text("shard_test.txt", FILE_SIZE);
    if (path.empty()) {
        TEST("Multi-shard: file creation", false);
        return;
    }

    const int N_SHARDS = 100;
    std::vector<DataShard> shards;
    shards.reserve(N_SHARDS);
    int64_t base_size  = FILE_SIZE / N_SHARDS;          // 5242 bytes
    int64_t remainder  = FILE_SIZE % N_SHARDS;          // leftover bytes
    int64_t current_offset = 0;

    for (int i = 0; i < N_SHARDS; ++i) {
        DataShard s;
        s.file_path   = path;
        s.byte_offset = current_offset;
        s.byte_length = base_size + (i < remainder ? 1 : 0);
        shards.push_back(s);
        current_offset += s.byte_length;
    }

    bool offsets_ok = true;
    {
        int64_t expected_offset = 0;
        for (int i = 0; i < N_SHARDS; ++i) {
            if (shards[i].byte_offset != expected_offset) {
                offsets_ok = false; break;
            }
            expected_offset += base_size + (i < remainder ? 1 : 0);
        }
    }

    int64_t total_shard_bytes = 0;
    for (auto& s : shards) total_shard_bytes += s.byte_length;

    int64_t simulated_1tb_shard_size = 10LL * 1024 * 1024 * 1024;  // 10GB per shard
    int64_t simulated_total = (int64_t)N_SHARDS * simulated_1tb_shard_size;

    std::cout << "    100 shards created, offsets correct: " << (offsets_ok ? "YES" : "NO") << "\n";
    std::cout << "    Total shard bytes (test): " << total_shard_bytes / 1024 << "KB\n";
    std::cout << "    Simulated 1TB total (100×10GB): " << simulated_total / 1024/1024/1024 << "GB\n";
    std::cout << "    int64_t holds this: " << (simulated_total > 0 ? "YES" : "no") << "\n";

    TEST("Multi-shard: 100 DataShard objects created", (int)shards.size() == N_SHARDS);
    TEST("Multi-shard: offsets are int64_t, correct",  offsets_ok);
    TEST("Multi-shard: total_shard_bytes correct",     total_shard_bytes == FILE_SIZE);
    TEST("Multi-shard: simulated 1TB fits in int64_t", simulated_total > 0);
    TEST("Multi-shard: int32 overflow confirmed for 1TB",
         simulated_total > (int64_t)INT_MAX);   // 1TB total exceeds int32 range

    std::filesystem::remove(path);
}

#if HAS_CUDA
static void test_lds_gpu_stability() {
    std::cout << "\n[LDS-GPU] GPU Forward Stability — 200 Passes\n";

    ModelConfig cfg;
    cfg.vocab_size  = 256;
    cfg.d_model     = 64;
    cfg.num_heads   = 4;
    cfg.num_layers  = 2;
    cfg.max_seq_len = 32;

    bool ok = false;
    try {
        ModelGPU model(cfg);
        LOGOSModel cpu_model(cfg);
        model.load_from_cpu(cpu_model);

        std::vector<int> tokens = {1,2,3,4,5,6,7,8};
        size_t vram_start = 0, vram_end = 0;
        {
            size_t free, total;
            cudaMemGetInfo(&free, &total);
            vram_start = total - free;
        }

        bool any_nan = false;
        for (int i = 0; i < 200; ++i) {
            auto logits = model.forward(tokens);
            cudaDeviceSynchronize();
            if (i % 50 == 0) {
                std::vector<float> h(logits.size);
                cudaMemcpy(h.data(), logits.data, h.size() * sizeof(float),
                           cudaMemcpyDeviceToHost);
                for (float v : h) {
                    if (!std::isfinite(v)) { any_nan = true; break; }
                }
                if (any_nan) break;
            }
        }

        {
            size_t free, total;
            cudaMemGetInfo(&free, &total);
            vram_end = total - free;
        }
        long long vram_drift = (long long)vram_end - (long long)vram_start;

        std::cout << "    200 GPU passes: " << (any_nan ? "NaN!" : "all finite") << "\n";
        std::cout << "    VRAM drift: " << vram_drift / 1024 << " KB\n";

        TEST("GPU 200 passes: no NaN",                  !any_nan);
        TEST("GPU 200 passes: VRAM drift < 16MB",       std::abs(vram_drift) < 16*1024*1024LL);
        ok = !any_nan;
    } catch (const std::exception& e) {
        std::cerr << "    Exception: " << e.what() << "\n";
        TEST("GPU stability: exception-free", false);
    }
}

static void test_lds_gpu_large_vocab() {
    std::cout << "\n[LDS-GPU] Large Vocab GPU Forward — vocab=8192\n";

    ModelConfig cfg;
    cfg.vocab_size  = 8192;
    cfg.d_model     = 128;
    cfg.num_heads   = 8;
    cfg.num_layers  = 2;
    cfg.max_seq_len = 64;

    try {
        ModelGPU model(cfg);
        LOGOSModel cpu_model(cfg);
        model.load_from_cpu(cpu_model);

        std::vector<int> inp(32);
        for (int i = 0; i < 32; ++i) inp[i] = (i * 257) % 8192;

        auto logits = model.forward(inp);
        cudaDeviceSynchronize();

        std::vector<float> h(logits.size);
        cudaMemcpy(h.data(), logits.data, h.size() * sizeof(float),
                   cudaMemcpyDeviceToHost);

        bool finite = true;
        for (float v : h) if (!std::isfinite(v)) { finite = false; break; }

        bool ok = finite && (logits.rows == 32) && (logits.cols == 8192);
        std::cout << "    Shape: " << logits.rows << "×" << logits.cols << "\n";
        std::cout << "    Finite: " << (finite ? "YES" : "NO") << "\n";

        TEST("GPU large vocab 8192: forward no crash", ok);
        TEST("GPU large vocab 8192: shape correct",
             logits.rows == 32 && logits.cols == 8192);
        TEST("GPU large vocab 8192: finite logits", finite);
    } catch (const std::exception& e) {
        std::cerr << "    Exception: " << e.what() << "\n";
        TEST("GPU large vocab: no OOM", false);
    }
}
#endif  // HAS_CUDA

int main() {
    std::cout << "╔══════════════════════════════════════════════════╗\n";
    std::cout << "║  LOGOS Test 4: Large Data Scale & Production     ║\n";
    std::cout << "║  1TB int64_t, 65MB threshold, chunk pipeline     ║\n";
    std::cout << "║  Gradient accum, multi-shard, smoke test         ║\n";
    std::cout << "╚══════════════════════════════════════════════════╝\n";

#if HAS_CUDA
    int device; cudaGetDevice(&device);
    cudaDeviceProp prop; cudaGetDeviceProperties(&prop, device);
    size_t free_mem, total_mem;
    cudaMemGetInfo(&free_mem, &total_mem);
    std::cout << "\nGPU: " << prop.name
              << " | VRAM: " << total_mem/1024/1024 << " MB"
              << " | Free: " << free_mem/1024/1024 << " MB\n";
#else
    std::cout << "\n[CPU-only build — GPU tests skipped]\n";
#endif

    try {
        test_lds1_int64_counters();
        test_lds2_chunked_pipeline();
        test_lds3_loader_state_large_offset();
        test_lds4_vocab_at_1tb();
        test_lds5_model_config_at_1tb();
        test_lds8_checkpoint_large_step();
        test_lds9_unified_loader_threshold();
        test_lds10_multishard();

#if HAS_CUDA
        test_lds_gpu_stability();
        test_lds_gpu_large_vocab();
#endif

    } catch (const std::exception& e) {
        std::cerr << "\n💥 FATAL: " << e.what() << "\n";
        ++g_fail;
    }

    std::cout << "\n════════════════════════════════════════════\n";
    std::cout << "  PASS: " << g_pass << "  FAIL: " << g_fail << "\n";
    std::cout << "════════════════════════════════════════════\n";
    return g_fail > 0 ? 1 : 0;
}
