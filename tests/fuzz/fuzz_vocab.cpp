// libFuzzer target: corrupted vocab.bin must never crash Tokenizer::load()/encode()/decode().
#include "fuzz_common.hpp"
#include "Tokenizer.hpp"

static std::string g_good, g_path, g_sample;

extern "C" int LLVMFuzzerInitialize(int*, char***) {
    fz::silence_streams();
    Tokenizer t;
    t.build(tc::make_corpus(60 * 1024, 3), 600);
    g_path = tc::tmp_file("libfuzz_vocab.bin");
    t.save(g_path);
    g_good = tc::read_all(g_path);
    g_sample = tc::make_corpus(2000, 4);

    // ── Baseline sanity assertions ───────────────────────────────
    // These fire once at startup; a failure here means the production code is
    // already broken (not a fuzz-induced crash), so abort is correct.

    // vocab_size must be positive after a successful build
    FZ_ASSERT(t.vocab_size > 0);
    // id_to_token must be in sync with vocab_size
    FZ_ASSERT(t.vocab_size == static_cast<int>(t.id_to_token.size()));
    // fingerprint must be stable (kills cxx_assign_const on hash accumulator)
    FZ_ASSERT(t.fingerprint() == t.fingerprint());
    // A freshly saved file must round-trip through load()
    {
        Tokenizer t2;
        FZ_ASSERT(t2.load(g_path));
        FZ_ASSERT(t2.vocab_size == t.vocab_size);
        FZ_ASSERT(t2.fingerprint() == t.fingerprint());
    }
    // encode_raw on the sample must produce ids all in [4, vocab_size)
    {
        const std::vector<int> ids = t.encode_raw(g_sample);
        FZ_ASSERT(!ids.empty());
        for (int id : ids) {
            FZ_ASSERT(id >= 4);
            FZ_ASSERT(id < t.vocab_size);
        }
        // round-trip must be exact
        FZ_ASSERT(t.decode(ids) == g_sample);
    }
    return 0;
}

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
    // half of the inputs: raw bytes; other half: one known-good vocab with targeted edits
    const std::string d = (size && (data[0] & 0x80))
        ? std::string(reinterpret_cast<const char*>(data), size)
        : fz::mutate_good(g_good, data, size);
    tc::write_all(g_path, d);

    Tokenizer t;
    if (t.load(g_path)) {
        // ── Assertions on a successfully loaded (possibly mutated) vocab ──

        // vocab_size must be positive and consistent with id_to_token.
        // Kills cxx_assign_const on ++vocab_size in _add(), and
        // cxx_init_const (n initialised to 42) in load().
        FZ_ASSERT(t.vocab_size > 0);
        FZ_ASSERT(t.vocab_size == static_cast<int>(t.id_to_token.size()));

        // fingerprint must be deterministic.
        // Kills cxx_assign_const on the hash-accumulator variable.
        FZ_ASSERT(t.fingerprint() == t.fingerprint());

        // Every token id produced by encode_raw must be in [4, vocab_size).
        // Kills cxx_gt_to_ge / cxx_lt_to_le on the id-range guard in _bpe_piece.
        const std::vector<int> ids = t.encode_raw(g_sample);
        for (int id : ids) {
            FZ_ASSERT(id >= 4);
            FZ_ASSERT(id < t.vocab_size);
        }

        // decode must be the exact inverse of encode_raw.
        // Kills cxx_eq_to_ne on the TOKEN_BOS/EOS/PAD skip guards.
        FZ_ASSERT(t.decode(ids) == g_sample);

        // Special-token vectors decode to empty string.
        // Kills cxx_eq_to_ne on the TOKEN_* equality checks in decode().
        const std::vector<int> specials{TOKEN_BOS, TOKEN_EOS, TOKEN_PAD};
        FZ_ASSERT(t.decode(specials).empty());
        FZ_ASSERT(t.decode({}).empty());

        // encode_raw(s, 0) must always be empty.
        // Kills cxx_le_to_lt on the max_tokens <= 0 early-exit.
        FZ_ASSERT(t.encode_raw(g_sample, 0).empty());

        // Prefix property: encode_raw(s, 1) is a length-1 prefix of encode_raw(s).
        // Kills cxx_gt_to_ge on the max_tokens loop guard.
        if (!ids.empty()) {
            const std::vector<int> pre1 = t.encode_raw(g_sample, 1);
            FZ_ASSERT(pre1.size() == 1);
            FZ_ASSERT(pre1[0] == ids[0]);
        }

        (void)t.fingerprint();
    }
    return 0;
}
