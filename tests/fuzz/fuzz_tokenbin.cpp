// libFuzzer target: corrupted pre-tokenized .bin (header, truncation, payload).
// Header parsing, token_bin_matches() and TokenBinLoader must never crash / overflow / hang.
#include "fuzz_common.hpp"
#include "Tokenizer.hpp"
#include "TokenBin.hpp"

#include <exception>

static Tokenizer* g_tok = nullptr;
static std::string g_good, g_bad_path;
static int64_t g_src_size = 0;

extern "C" int LLVMFuzzerInitialize(int*, char***) {
    fz::silence_streams();
    g_tok = new Tokenizer();
    g_tok->build(tc::make_corpus(60 * 1024, 5), 600);

    const std::string src = tc::make_corpus(20 * 1024, 8);
    g_src_size = static_cast<int64_t>(src.size());
    const std::string txt = tc::tmp_file("libfuzz_bin_src.txt");
    const std::string bin = tc::tmp_file("libfuzz_bin_good.bin");
    tc::write_all(txt, src);
    if (!pretokenize_file(txt, *g_tok, bin)) {
        std::fprintf(stderr, "setup: pretokenize failed\n"); std::exit(2);
    }
    g_good = tc::read_all(bin);
    g_bad_path = tc::tmp_file("libfuzz_bin_bad.bin");

    // ── Baseline assertions on the known-good .bin ───────────────

    // token_bin_matches() must accept the freshly produced file.
    // Kills cxx_eq_to_ne on fingerprint / vocab_size comparison in token_bin_matches().
    FZ_ASSERT(token_bin_matches(bin, *g_tok, g_src_size));

    // Header must be parseable and sane.
    // Kills cxx_assign_const on info.valid / info.n_tokens assignments in
    // read_token_bin_header().
    TokenBinInfo info = read_token_bin_header(bin);
    FZ_ASSERT(info.valid);
    FZ_ASSERT(info.n_tokens > 0);
    FZ_ASSERT(info.vocab_size == static_cast<uint32_t>(g_tok->vocab_size));
    FZ_ASSERT(info.fingerprint == g_tok->fingerprint());
    FZ_ASSERT(info.src_size == g_src_size);

    // File size must equal TOKBIN_HEADER_BYTES + 2 * n_tokens.
    // Kills cxx_add_to_sub / cxx_mul_to_div on the size formula.
    {
        std::error_code ec;
        auto fsz = std::filesystem::file_size(bin, ec);
        FZ_ASSERT(!ec);
        FZ_ASSERT(static_cast<int64_t>(fsz) == TOKBIN_HEADER_BYTES + 2 * info.n_tokens);
    }

    // TokenBinLoader must load the good file and serve at least one batch.
    // Kills cxx_lt_to_le / cxx_gt_to_ge on the range-check in next_batch().
    {
        TokenBinLoader ld(bin, 8, 1);
        std::vector<int> in, tg;
        bool got_batch = ld.next_batch(in, tg);
        FZ_ASSERT(got_batch);
        // input and target must each have seq_len elements
        FZ_ASSERT(static_cast<int>(in.size())  == ld.seq_len);
        FZ_ASSERT(static_cast<int>(tg.size())  == ld.seq_len);
        // target[i] == input[i+1]: the sliding-window invariant.
        // Kills cxx_add_to_sub on buf_pos_ + (size_t)i + 1 in next_batch().
        for (int i = 0; i + 1 < ld.seq_len; ++i)
            FZ_ASSERT(tg[i] == in[i + 1]);
    }

    return 0;
}

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
    tc::write_all(g_bad_path, fz::mutate_good(g_good, data, size));

    // read_token_bin_header() must never crash regardless of content.
    TokenBinInfo info = read_token_bin_header(g_bad_path);

    // If the header claims to be valid, its fields must be internally consistent.
    // Kills cxx_assign_const on info.valid / info.n_tokens in read_token_bin_header().
    if (info.valid) {
        // n_tokens must be non-negative (overflow guard: n_tokens > INT64_MAX/2 returns false)
        FZ_ASSERT(info.n_tokens >= 0);
        // vocab_size from a "valid" header must be plausible (≤ 65535, same as pretokenize guard)
        FZ_ASSERT(info.vocab_size <= 65535u);
    }

    // token_bin_matches() must return false for files that do NOT match our tokenizer/src_size,
    // unless the mutated file happens to be bit-for-bit identical to the good one (vanishingly rare).
    // We only assert the negative case: a truncated file must never match.
    // Kills cxx_le_to_gt / cxx_sub_to_add on the file-size equality check.
    if (size > 0 && g_good.size() > 0) {
        const std::string mutated = fz::mutate_good(g_good, data, size);
        if (mutated.size() < g_good.size()) {   // definitely truncated
            FZ_ASSERT(!token_bin_matches(g_bad_path, *g_tok, g_src_size));
        }
    }

    // TokenBinLoader must not crash/hang; exceptions are the correct rejection path.
    // Kills cxx_gt_to_ge / cxx_lt_to_le on the range / seq_len guards in the constructor
    // and next_batch(), and cxx_add_to_sub on the sliding-window offset.
    try {
        TokenBinLoader ld(g_bad_path, 8, 1);
        std::vector<int> in, tg;
        for (int j = 0; j < 8; ++j) {
            bool ok = ld.next_batch(in, tg);
            if (ok) {
                // Sliding-window invariant: target[i] == input[i+1].
                // Kills cxx_add_to_sub on buf_pos_ + (size_t)i + 1.
                FZ_ASSERT(static_cast<int>(in.size())  == ld.seq_len);
                FZ_ASSERT(static_cast<int>(tg.size())  == ld.seq_len);
                for (int i = 0; i + 1 < ld.seq_len; ++i)
                    FZ_ASSERT(tg[i] == in[i + 1]);
            }
        }
    } catch (const std::exception&) {
        // Rejecting a corrupt file with an exception is the correct behaviour.
    }
    return 0;
}
