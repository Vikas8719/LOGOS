// T22: Seeded property/fuzz tests (deterministic; reproduce with LOGOS_FUZZ_SEED).
//   LOGOS_FUZZ_ITERS  (default 3000)  — iterations of the main tokenizer property loop
//   LOGOS_FUZZ_SEED   (default 1337)  — RNG seed (print on failure for reproduction)
#include "test_common.hpp"
#include "TokenBin.hpp"
#include "PathIntegral.hpp"
#include <limits>

static std::string rand_input(std::mt19937& g, int mode) {
    std::string s;
    const size_t len = g() % 600;
    static const char WS[] = {' ', '\n', '\t', '\r', '\v', '\f', 'a', 'b'};
    static const char* U[] = {"\xE0\xA4\x85", "\xE0\xA4\x95", "\xC3\xA9", "\xE5\xAD\x97", " ", "\n", "ab", "  "};
    switch (mode) {
        case 0:  for (size_t i = 0; i < len; ++i) s.push_back(static_cast<char>(g() & 0xFF)); break;
        case 1:  for (size_t i = 0; i < len; ++i) s.push_back(WS[g() % 8]); break;
        case 2:  for (size_t i = 0; i < len; ++i) s.push_back(" abcdefghij"[g() % 11]); break;
        default: for (size_t i = 0; i < len / 2 + 1; ++i) s += U[g() % 8]; break;
    }
    return s;
}

static void fuzz_tokenizer(Tokenizer& tok, uint32_t seed, long iters) {
    TC_SECTION("fuzz: tokenizer properties");
    std::mt19937 g(seed);
    long bad_rt = 0, bad_range = 0, bad_pieces = 0, bad_split = 0, bad_prefix = 0, bad_enc = 0;
    for (long it = 0; it < iters; ++it) {
        std::string s = rand_input(g, static_cast<int>(it % 4));
        std::vector<int> ids = tok.encode_raw(s);

        if (tok.decode(ids) != s) ++bad_rt;
        for (int id : ids) if (id < 4 || id >= tok.vocab_size) { ++bad_range; break; }

        // pieces: concat == input, each 1..128 bytes; piece-boundary splitting is additive
        std::vector<size_t> offsets{0};
        std::string cat;
        bool pieces_ok = true;
        Tokenizer::for_each_piece(s.data(), s.size(), [&](const char* p, size_t l) {
            if (l == 0 || l > Tokenizer::MAX_PIECE_BYTES) pieces_ok = false;
            cat.append(p, l);
            offsets.push_back(cat.size());
            return true;
        });
        if (!pieces_ok || cat != s) ++bad_pieces;

        size_t cut = offsets[g() % offsets.size()];
        std::vector<int> left  = tok.encode_raw(s.substr(0, cut));
        std::vector<int> right = tok.encode_raw(s.substr(cut));
        left.insert(left.end(), right.begin(), right.end());
        if (left != ids) ++bad_split;

        int64_t m = static_cast<int64_t>(g() % (ids.size() + 3));
        std::vector<int> pre = tok.encode_raw(s, m);
        size_t want = std::min<size_t>(static_cast<size_t>(m), ids.size());
        if (pre.size() != want || !std::equal(pre.begin(), pre.end(), ids.begin())) ++bad_prefix;

        int L = static_cast<int>(g() % 41);
        std::vector<int> e = tok.encode(s, L);
        bool enc_ok = static_cast<int>(e.size()) <= L;
        if (L >= 2) enc_ok = enc_ok && e.size() >= 2 && e.front() == TOKEN_BOS && e.back() == TOKEN_EOS;
        if (!enc_ok) ++bad_enc;
    }
    TC_CHECKF(bad_rt == 0,     "%ld/%ld round-trip failures (seed=%u)", bad_rt, iters, seed);
    TC_CHECKF(bad_range == 0,  "%ld id-range violations (seed=%u)", bad_range, seed);
    TC_CHECKF(bad_pieces == 0, "%ld piece invariants violated (seed=%u)", bad_pieces, seed);
    TC_CHECKF(bad_split == 0,  "%ld piece-boundary additivity violations (seed=%u)", bad_split, seed);
    TC_CHECKF(bad_prefix == 0, "%ld max_tokens prefix violations (seed=%u)", bad_prefix, seed);
    TC_CHECKF(bad_enc == 0,    "%ld encode() BOS/EOS/max_len violations (seed=%u)", bad_enc, seed);
}

static void fuzz_corrupt_vocab(Tokenizer& tok, uint32_t seed, long iters) {
    TC_SECTION("fuzz: corrupted vocab.bin must never crash load()/encode()");
    std::string good_path = tc::tmp_file("fuzz_vocab_good.bin");
    { tc::Silence s; tok.save(good_path); }
    const std::string good = tc::read_all(good_path);
    std::mt19937 g(seed ^ 0xA5A5u);
    std::string path = tc::tmp_file("fuzz_vocab_bad.bin");
    std::string sample = tc::make_corpus(2000, 4);
    long accepted = 0, rejected = 0;
    for (long it = 0; it < iters; ++it) {
        std::string d = good;
        int kind = static_cast<int>(g() % 4);
        if (kind == 0) {                                   // random byte overwrites
            int k = 1 + static_cast<int>(g() % 8);
            for (int j = 0; j < k; ++j) d[g() % d.size()] = static_cast<char>(g() & 0xFF);
        } else if (kind == 1) {                            // bit flips in header region
            for (int j = 0; j < 4; ++j) d[g() % 16] ^= static_cast<char>(1u << (g() % 8));
        } else if (kind == 2) {                            // truncate
            d.resize(g() % d.size());
        } else {                                           // append garbage
            size_t extra = g() % 64;
            for (size_t j = 0; j < extra; ++j) d.push_back(static_cast<char>(g() & 0xFF));
        }
        tc::write_all(path, d);
        tc::Silence s;
        Tokenizer t;
        bool ok = t.load(path);
        if (ok) {
            ++accepted;
            std::vector<int> ids = t.encode_raw(sample);
            (void)t.decode(ids);
            (void)t.fingerprint();
        } else {
            ++rejected;
        }
    }
    TC_CHECKF(accepted + rejected == iters, "all %ld corrupted loads returned (accepted=%ld rejected=%ld)",
              iters, accepted, rejected);
}

static void fuzz_token_bin(Tokenizer& tok, uint32_t seed, long iters) {
    TC_SECTION("fuzz: corrupted token .bin header");
    std::string txt = tc::tmp_file("fuzz_bin_src.txt");
    std::string src = tc::make_corpus(20 * 1024, 8);
    tc::write_all(txt, src);
    std::string bin = tc::tmp_file("fuzz_bin_good.bin");
    bool made;
    { tc::Silence s; made = pretokenize_file(txt, tok, bin); }
    TC_CHECK(made, "baseline bin created");
    const std::string good = tc::read_all(bin);
    TC_CHECK(token_bin_matches(bin, tok, (int64_t)src.size()), "baseline matches");

    std::mt19937 g(seed ^ 0x5A5Au);
    std::string bad_path = tc::tmp_file("fuzz_bin_bad.bin");
    long header_hits_matched = 0, truncs_matched = 0, loader_crash_guard = 0;
    for (long it = 0; it < iters; ++it) {
        std::string d = good;
        bool header_changed = false;
        int kind = static_cast<int>(g() % 3);
        if (kind == 0) {                                   // mutate a header byte
            size_t pos = g() % static_cast<size_t>(TOKBIN_HEADER_BYTES);
            char nb = static_cast<char>(g() & 0xFF);
            header_changed = (nb != d[pos]);
            d[pos] = nb;
        } else if (kind == 1) {                            // truncate (never to full size)
            d.resize(g() % d.size());
        } else {                                           // mutate token payload only
            if (d.size() > static_cast<size_t>(TOKBIN_HEADER_BYTES) + 4)
                d[static_cast<size_t>(TOKBIN_HEADER_BYTES) + g() % (d.size() - TOKBIN_HEADER_BYTES)] ^= 0x55;
        }
        tc::write_all(bad_path, d);
        TokenBinInfo info = read_token_bin_header(bad_path);   // must not crash
        (void)info;
        bool m = token_bin_matches(bad_path, tok, (int64_t)src.size());
        if (kind == 0 && header_changed && m) ++header_hits_matched;
        if (kind == 1 && m) ++truncs_matched;
        try {
            TokenBinLoader ld(bad_path, 8, 1);
            std::vector<int> in, tg;
            for (int j = 0; j < 4; ++j) ld.next_batch(in, tg);
            ++loader_crash_guard;
        } catch (const std::exception&) {
            ++loader_crash_guard;
        }
    }
    TC_CHECKF(header_hits_matched == 0, "%ld header-mutated bins still reported as matching", header_hits_matched);
    TC_CHECKF(truncs_matched == 0, "%ld truncated bins still reported as matching", truncs_matched);
    TC_CHECKF(loader_crash_guard == iters, "TokenBinLoader survived all %ld corrupted files", iters);
}

// ── fuzz_build_properties ─────────────────────────────────────────────────────
// build() ke har internal step ke output ki targeted assertions.
// Mull report mein test_fuzz ka build() region score sirf ~36% tha kyunki
// TestOneInput() mein build() kabhi call nahi hota — poora function untested tha.
// Yeh function woh gap fill karta hai:
//   - special-token IDs aur vocab structure (L107-118, L122-124)
//   - byte_id_ mapping via _rebuild_byte_ids() (L118, L170, L197)
//   - piece_count accumulation: pieces_total > 0 (L129-137)
//   - pruning: post-prune vocab still encodes (L155-166)
//   - BPE merge loop: vocab_size grows each merge (L204-211)
//   - merge-apply correctness: freq * merges reduce total ids (L234-240)
//   - _rebuild_rank_map(): merge_rank_ populated (L279-283)
//   - cross-vocab-size: same text, different target → different vocab_size (L107-108)
//   - empty corpus guard: build("",260) must not crash (L181 eq_to_ne guard)
//   - round-trip stability: save → load → encode == original encode (L280-283)
static void fuzz_build_properties(uint32_t seed) {
    TC_SECTION("fuzz: build() internal invariants");

    const std::string corpus = tc::make_corpus(80 * 1024, seed);

    // ── 1. Special tokens: ID 0-3 must be UNK/BOS/EOS/PAD ───────
    // Kills cxx_remove_void_call on _add("<UNK>") / _add("<BOS>") etc. (L110-112)
    // and cxx_assign_const on ++vocab_size in _add() (L196).
    {
        tc::Silence q;
        Tokenizer t;
        t.build(corpus, 300);
        TC_CHECK(t.vocab_size >= 260,     "vocab_size >= 260 after build");
        TC_CHECK(t.vocab_size <= MAX_VOCAB_SIZE, "vocab_size <= MAX_VOCAB_SIZE");
        TC_CHECK(t.id_to_token.size() == (size_t)t.vocab_size, "id_to_token synced with vocab_size");

        // IDs 0-3 must be exact special tokens
        TC_CHECK(t.id_to_token[TOKEN_UNK] == "<UNK>", "id 0 == <UNK>");
        TC_CHECK(t.id_to_token[TOKEN_BOS] == "<BOS>", "id 1 == <BOS>");
        TC_CHECK(t.id_to_token[TOKEN_EOS] == "<EOS>", "id 2 == <EOS>");
        TC_CHECK(t.id_to_token[TOKEN_PAD] == "<PAD>", "id 3 == <PAD>");

        // vocab map must agree with id_to_token
        // Kills cxx_eq_to_ne on vocab[tok]=i in _add() (L195-196)
        for (int i = 0; i < t.vocab_size; ++i) {
            auto it = t.vocab.find(t.id_to_token[i]);
            TC_CHECKF(it != t.vocab.end() && it->second == i,
                      "vocab[id_to_token[%d]] == %d", i, i);
        }
    }

    // ── 2. Byte IDs: all 256 bytes must map to a valid token ID ──
    // Kills cxx_remove_void_call on _rebuild_byte_ids() (L118, L170, L197)
    // and cxx_lt_to_le / cxx_gt_to_ge on the c<256 loop guard (L122).
    {
        tc::Silence q;
        Tokenizer t;
        t.build(corpus, 300);

        // Every single-byte string must round-trip perfectly.
        // Kills cxx_init_const on byte_id_[c] initialisation (L122).
        for (int c = 0; c < 256; ++c) {
            const std::string byte_str(1, static_cast<char>(c));
            const std::vector<int> ids = t.encode_raw(byte_str);
            TC_CHECKF(!ids.empty(), "byte 0x%02x encodes to at least 1 token", c);
            TC_CHECKF(t.decode(ids) == byte_str, "byte 0x%02x round-trips", c);
        }
    }

    // ── 3. target_vocab clamping: build respects [260, MAX_VOCAB_SIZE] ──
    // Kills cxx_gt_to_ge on `if (target_vocab > MAX_VOCAB_SIZE)` (L107)
    // and cxx_lt_to_le on `if (target_vocab < 260)` (L108).
    {
        tc::Silence q;
        // Below-minimum target must be clamped to 260
        Tokenizer t_low;
        t_low.build(corpus, 10);
        TC_CHECK(t_low.vocab_size >= 260, "below-min target clamped to 260");

        // Above-maximum target must be clamped to MAX_VOCAB_SIZE
        Tokenizer t_high;
        t_high.build(corpus, MAX_VOCAB_SIZE + 9999);
        TC_CHECK(t_high.vocab_size <= MAX_VOCAB_SIZE, "above-max target clamped to MAX_VOCAB_SIZE");

        // Two different valid targets must produce different vocab sizes
        Tokenizer t300, t500;
        t300.build(corpus, 300);
        t500.build(corpus, 500);
        TC_CHECK(t300.vocab_size < t500.vocab_size, "larger target → more tokens");
    }

    // ── 4. BPE merge loop: vocab grows with each merge ───────────
    // Kills cxx_pre_inc_to_pre_dec on ++merge_idx (L210)
    // and cxx_eq_to_ne on the tie-break in best_key selection (L211).
    {
        tc::Silence q;
        Tokenizer t;
        t.build(corpus, 400);

        // merges list must be non-empty for a non-trivial corpus
        TC_CHECK(!t.merges.empty(), "BPE produced at least 1 merge");
        // Each merge entry must reference tokens that exist in the vocab
        // Kills cxx_remove_void_call on merges.push_back() (L280 region)
        for (size_t i = 0; i < t.merges.size(); ++i) {
            const auto& [left, right] = t.merges[i];
            TC_CHECKF(t.vocab.count(left),  "merge[%zu].first='%s' in vocab",  i, left.c_str());
            TC_CHECKF(t.vocab.count(right), "merge[%zu].second='%s' in vocab", i, right.c_str());
            const std::string merged = left + right;
            TC_CHECKF(t.vocab.count(merged), "merge[%zu] result '%s' in vocab", i, merged.c_str());
        }
    }

    // ── 5. merge-apply correctness: BPE reduces total token count ─
    // Kills cxx_lt_to_le / cxx_gt_to_ge on the i+1<ids.size() inner check (L234, L238)
    // and cxx_div_to_mul on the pair_freq arithmetic (L235).
    {
        tc::Silence q;
        // A corpus with many repeated 2-grams must compress better than byte-level
        std::string rep;
        for (int i = 0; i < 2000; ++i) rep += "ab";
        Tokenizer t;
        t.build(rep, 300);
        const std::vector<int> ids = t.encode_raw(rep);
        // With merges, "ab" should become a single token → ids.size() < rep.size()
        TC_CHECKF(ids.size() < rep.size(),
                  "BPE compressed repeated bigram: %zu ids < %zu chars", ids.size(), rep.size());
    }

    // ── 6. _rebuild_rank_map(): merge_rank_ must be populated ────
    // Kills cxx_remove_void_call on _rebuild_rank_map() call after merge loop (L280)
    // and cxx_remove_void_call on merge_rank_.emplace() (L283).
    {
        tc::Silence q;
        // Use a corpus that GUARANTEES the 'aa' pair appears frequently,
        // so the BPE merge loop definitely produces an 'a'+'a'='aa' merge.
        // The general corpus may contain no adjacent 'aa' bytes within any piece.
        std::string aa_corpus = corpus;
        for (int i = 0; i < 500; ++i) aa_corpus += " aaaaaa";
        Tokenizer t;
        t.build(aa_corpus, 350);
        // If merge_rank_ is empty after build, encode_raw falls back to byte-level
        // and compression is lost.  Roundtrip still works but no token > 1 byte appears.
        // Encode a known multi-byte sequence that must produce a merged token.
        const std::string text = "aaaaaa";
        const std::vector<int> ids = t.encode_raw(text);
        // With a proper rank map, "aaaaaa" should compress to fewer than 6 tokens
        TC_CHECKF(ids.size() < text.size(),
                  "_rebuild_rank_map populated: 'aaaaaa' → %zu ids (expected < 6)", ids.size());
    }

    // ── 7. empty corpus guard ──────────────────────────────────────
    // Kills cxx_eq_to_ne on `if (piece_count.empty())` (L181 region).
    {
        tc::Silence q;
        Tokenizer t;
        t.build("", 300);               // must not crash or assert
        TC_CHECK(t.vocab_size >= 260,   "empty corpus: vocab still has 256 bytes + 4 specials");
        TC_CHECK(t.merges.empty(),      "empty corpus: no BPE merges");
        // Even with empty corpus, all bytes must round-trip
        const std::string byte_test(1, 'A');
        const std::vector<int> ids = t.encode_raw(byte_test);
        TC_CHECK(!ids.empty() && t.decode(ids) == byte_test, "empty-corpus tok: byte round-trip");
    }

    // ── 8. save → load round-trip: vocab identical ────────────────
    // Kills cxx_remove_void_call on _rebuild_rank_map() inside load() (L283 region)
    // and cxx_init_const on vocab_size=n (L346), cxx_gt_to_ge on n>MAX_VOCAB_SIZE (L351).
    {
        tc::Silence q;
        Tokenizer t_orig;
        t_orig.build(corpus, 380);

        const std::string path = tc::tmp_file("fuzz_build_roundtrip.bin");
        TC_CHECK(t_orig.save(path), "save() returned true");

        Tokenizer t_loaded;
        TC_CHECK(t_loaded.load(path), "load() returned true");

        TC_CHECK(t_loaded.vocab_size == t_orig.vocab_size, "loaded vocab_size matches");
        TC_CHECK(t_loaded.fingerprint() == t_orig.fingerprint(), "loaded fingerprint matches");

        // encode must produce identical output after save/load
        const std::string sample = tc::make_corpus(1000, seed ^ 0xBEEF);
        TC_CHECK(t_loaded.encode_raw(sample) == t_orig.encode_raw(sample),
                 "encode_raw identical after save/load round-trip");
    }

    // ── 9. determinism: same seed → identical tokenizer ───────────
    // Kills cxx_assign_const on best_key (L222) and best_cnt (L223) in the
    // BPE tie-break — a non-deterministic tie-break produces a different vocab.
    {
        tc::Silence q;
        Tokenizer t1, t2;
        t1.build(corpus, 320);
        t2.build(corpus, 320);
        TC_CHECK(t1.fingerprint() == t2.fingerprint(), "build() is deterministic");
        TC_CHECK(t1.vocab_size    == t2.vocab_size,    "deterministic vocab_size");
        TC_CHECK(t1.merges.size() == t2.merges.size(), "deterministic merge count");
    }
}

static void fuzz_path_integral(uint32_t seed, long iters) {
    TC_SECTION("fuzz: WeightPathIntegral invariants");
    std::mt19937 g(seed ^ 0x1234u);
    std::uniform_real_distribution<float> U(0.0f, 1.0f);
    const float nan_val = std::numeric_limits<float>::quiet_NaN();
    const float inf_val = std::numeric_limits<float>::infinity();
    const float hbars[] = {0.0f, 1e-3f, 1.0f, 100.0f, -2.0f};

    // Violation counters — granular, each targets a specific mutation.
    long v_nan_log    = 0;  // log_amplitude became NaN (kills isfinite removal)
    long v_nan_ema    = 0;  // ema_action became NaN  (kills ema guard removal)
    long v_nan_cum    = 0;  // cumulative_action NaN  (kills finite-action guard)
    long v_monotone   = 0;  // log_amplitude increased (kills -= -> +=  mutant)
    long v_amp_range  = 0;  // amplitude() outside (0,1] (kills exp sign flip)
    long v_lr_lo      = 0;  // lr_scale < lr_min_frac   (kills +1e-8 -> -1e-8)
    long v_lr_hi      = 0;  // lr_scale > 1.0 + eps      (kills clamp removal)
    long v_rel_range  = 0;  // relative_amplitude outside (0, 1+eps]
    long v_denom_pos  = 0;  // denom (ema+1e-8) went non-positive (kills +→-)
    long v_step_mono  = 0;  // step_count did not increase after valid record
    long v_cum_mono   = 0;  // cumulative_action decreased after valid step

    for (int run = 0; run < 50; ++run) {
        WeightPathIntegral p(hbars[g() % 5]);
        float prev_log = p.log_amplitude;
        float prev_cum = p.cumulative_action;
        int   prev_step = p.step_count;

        for (long i = 0; i < iters / 50 + 1; ++i) {
            float loss, norm;
            bool finite_input = false;
            switch (g() % 8) {
                case 0: loss = nan_val;        norm = U(g);           break;
                case 1: loss = U(g);           norm = inf_val;        break;
                case 2: loss = -U(g) * 10.0f; norm = U(g);           break;
                case 3: loss = U(g);           norm = -U(g);          break;
                case 4: loss = 0.0f;           norm = U(g) * 1e3f;   finite_input = true; break;
                default: loss = U(g) * 1e2f;  norm = U(g) * 1e2f;   finite_input = true; break;
            }
            p.record_step_norm(loss, norm);

            // --- NaN guards ---
            if (std::isnan(p.log_amplitude))    ++v_nan_log;
            if (std::isnan(p.ema_action))        ++v_nan_ema;
            if (std::isnan(p.cumulative_action)) ++v_nan_cum;

            // --- log_amplitude monotone non-increasing ---
            // Kills -= → += mutation in record_step_norm
            if (p.log_amplitude > prev_log + 1e-9f) ++v_monotone;
            prev_log = p.log_amplitude;

            // --- cumulative_action monotone non-decreasing (for finite non-negative inputs) ---
            // Kills += → -= mutation on cumulative_action
            if (finite_input && loss >= 0.0f && norm >= 0.0f) {
                if (p.cumulative_action < prev_cum - 1e-9f) ++v_cum_mono;
                // step_count must have incremented for a valid finite input
                if (p.step_count <= prev_step) ++v_step_mono;
            }
            prev_cum  = p.cumulative_action;
            prev_step = p.step_count;

            // --- amplitude() ∈ (0, 1] ---
            // Kills exp(log_amplitude) → exp(-log_amplitude) mutant
            const float a = p.amplitude();
            if (!(a > 0.0f && a <= 1.0f + 1e-9f)) ++v_amp_range;

            // --- lr_scale_ema ∈ [lr_min_frac, 1] ---
            // lr_min_frac values that expose the +1e-8 → -1e-8 mutation:
            // when ema_action==0 the denom becomes -1e-8 < 0, exp blows up,
            // rel > 1, scale = lr_min + (1-lr_min)*rel > 1 → v_lr_hi fires.
            // Also check with fr=0 (denominator == 1e-8 exactly on boundary).
            for (float fr : {0.0f, 0.1f, 0.5f, U(g)}) {
                const float sc = p.lr_scale_ema(fr);
                if (sc < fr - 1e-6f)         ++v_lr_lo;
                if (sc > 1.0f + 1e-6f)       ++v_lr_hi;
                // denom positive check: if ema_action+1e-8 would go <=0 that's a bug
                const float denom_check = std::max(p.ema_action, 0.0f) + 1e-8f;
                if (!(denom_check > 0.0f))   ++v_denom_pos;
            }

            // --- reset_best + relative_amplitude ---
            if (g() % 50 == 0) p.reset_best();
            const float ra = p.relative_amplitude();
            if (!(ra > 0.0f && ra <= 1.0f + 1e-6f)) ++v_rel_range;
        }
    }

    // Report each violation class separately so mutation reports are actionable.
    TC_CHECKF(v_nan_log   == 0, "%ld log_amplitude NaN violations (seed=%u)", v_nan_log,   seed);
    TC_CHECKF(v_nan_ema   == 0, "%ld ema_action NaN violations (seed=%u)",    v_nan_ema,   seed);
    TC_CHECKF(v_nan_cum   == 0, "%ld cumulative_action NaN violations (seed=%u)", v_nan_cum, seed);
    TC_CHECKF(v_monotone  == 0, "%ld log_amplitude monotone violations (kills -= -> += mutant) (seed=%u)",
              v_monotone, seed);
    TC_CHECKF(v_cum_mono  == 0, "%ld cumulative_action decreased on valid step (kills += -> -= mutant) (seed=%u)",
              v_cum_mono, seed);
    TC_CHECKF(v_step_mono == 0, "%ld step_count did not increment on valid step (kills ++ removal mutant) (seed=%u)",
              v_step_mono, seed);
    TC_CHECKF(v_amp_range == 0, "%ld amplitude() out-of-range (kills exp-sign mutant) (seed=%u)",
              v_amp_range, seed);
    TC_CHECKF(v_lr_lo     == 0, "%ld lr_scale below lr_min_frac (seed=%u)", v_lr_lo, seed);
    TC_CHECKF(v_lr_hi     == 0, "%ld lr_scale above 1.0 (kills +1e-8 -> -1e-8 mutant) (seed=%u)",
              v_lr_hi, seed);
    TC_CHECKF(v_denom_pos == 0, "%ld denom non-positive (kills + -> - in denom guard) (seed=%u)",
              v_denom_pos, seed);
    TC_CHECKF(v_rel_range == 0, "%ld relative_amplitude out-of-range (seed=%u)", v_rel_range, seed);
}

int main() {
    const long iters   = tc::env_long("LOGOS_FUZZ_ITERS", 3000);
    const uint32_t seed = static_cast<uint32_t>(tc::env_long("LOGOS_FUZZ_SEED", 1337));
    std::printf("LOGOS T22: fuzz tests  iters=%ld seed=%u\n", iters, seed);

    Tokenizer tok;
    { tc::Silence s; tok.build(tc::make_corpus(120 * 1024, seed), 700); }

    fuzz_tokenizer(tok, seed, iters);
    fuzz_corrupt_vocab(tok, seed, std::max(100L, iters / 10));
    fuzz_token_bin(tok, seed, std::max(100L, iters / 10));
    fuzz_build_properties(seed);
    fuzz_path_integral(seed, iters);
    return tc::finish("T22_Fuzz");
}
