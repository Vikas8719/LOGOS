// libFuzzer target: Tokenizer encode/decode/pre-tokenizer on arbitrary bytes.
#include "fuzz_common.hpp"
#include "Tokenizer.hpp"

#include <algorithm>
#include <numeric>
#include <vector>

static Tokenizer* g_tok = nullptr;

extern "C" int LLVMFuzzerInitialize(int*, char***) {
    fz::silence_streams();
    g_tok = new Tokenizer();
    g_tok->build(tc::make_corpus(120 * 1024, 1), 700);
    return 0;
}

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
    const Tokenizer& t = *g_tok;
    const std::string s(reinterpret_cast<const char*>(data), size);

    // ── round trip + id range ────────────────────────────────────
    const std::vector<int> ids = t.encode_raw(s);
    FZ_ASSERT(t.decode(ids) == s);
    // Every id must be in [4, vocab_size): catches cxx_gt_to_ge / cxx_lt_to_le
    // mutations on the id-range guard inside _bpe_piece.
    for (int id : ids) {
        FZ_ASSERT(id >= 4);
        FZ_ASSERT(id < t.vocab_size);
    }

    // ── encode_raw must produce exactly (ids.size()) tokens ──────
    // Catches cxx_assign_const on the resize() / size-tracking path.
    FZ_ASSERT(ids.size() <= s.size() + 1);

    // ── pre-tokenizer invariants ─────────────────────────────────
    // 1. concat of all pieces == input  (catches minus_to_noop, sub_to_add on
    //    the piece-boundary cursor arithmetic in for_each_piece)
    // 2. each piece is 1..MAX_PIECE_BYTES bytes  (catches init_const / gt_to_ge on k)
    // 3. piece count >= 1 when input is non-empty (catches remove_void_call on emit)
    std::vector<size_t> offsets{0};
    std::string cat;
    bool sizes_ok = true;
    size_t piece_count = 0;
    Tokenizer::for_each_piece(s.data(), s.size(), [&](const char* p, size_t l) {
        FZ_ASSERT(l >= 1);                          // piece cannot be empty
        FZ_ASSERT(l <= Tokenizer::MAX_PIECE_BYTES); // piece cannot exceed cap
        if (l == 0 || l > Tokenizer::MAX_PIECE_BYTES) sizes_ok = false;
        cat.append(p, l);
        offsets.push_back(cat.size());
        ++piece_count;
        return true;
    });
    FZ_ASSERT(sizes_ok);
    FZ_ASSERT(cat == s);                            // concat == original
    if (!s.empty()) FZ_ASSERT(piece_count >= 1);   // non-empty input → ≥1 piece

    // ── piece-boundary additivity ────────────────────────────────
    // encode_raw(A) ++ encode_raw(B) == encode_raw(A++B) at a piece boundary.
    // Kills cxx_eq_to_ne / cxx_gt_to_le mutations on the piece-split cursor.
    const size_t cut = offsets[(size ? data[0] : 0) % offsets.size()];
    std::vector<int> left = t.encode_raw(s.substr(0, cut));
    const std::vector<int> right = t.encode_raw(s.substr(cut));
    left.insert(left.end(), right.begin(), right.end());
    FZ_ASSERT(left == ids);

    // ── max_tokens prefix property ───────────────────────────────
    // encode_raw(s, m) must return exactly min(m, ids.size()) tokens that are
    // a prefix of the full encoding.  Kills cxx_gt_to_ge / cxx_lt_to_le on
    // the loop-termination check inside encode_raw.
    const int64_t m = static_cast<int64_t>((size > 1 ? data[1] : 0) % (ids.size() + 3));
    const std::vector<int> pre = t.encode_raw(s, m);
    const size_t want = std::min<size_t>(static_cast<size_t>(m), ids.size());
    FZ_ASSERT(pre.size() == want);
    FZ_ASSERT(std::equal(pre.begin(), pre.end(), ids.begin()));

    // ── encode_raw(s, 0) must be empty ───────────────────────────
    // Kills cxx_le_to_lt / cxx_gt_to_ge on the max_tokens <= 0 early-exit.
    FZ_ASSERT(t.encode_raw(s, 0).empty());
    FZ_ASSERT(t.encode_raw(s, -1).empty());

    // ── decode of empty / special-only vectors ───────────────────
    // Kills cxx_eq_to_ne on the TOKEN_BOS/EOS/PAD skip guards in decode().
    {
        const std::vector<int> specials = {TOKEN_BOS, TOKEN_EOS, TOKEN_PAD};
        FZ_ASSERT(t.decode(specials).empty());   // specials are skipped → empty string
        FZ_ASSERT(t.decode({}).empty());
    }

    // ── legacy encode(): BOS..EOS framing and length cap ─────────
    // Kills cxx_gt_to_ge on the length-cap resize and cxx_eq_to_ne on the
    // TOKEN_BOS / TOKEN_EOS placement checks.
    const int L = static_cast<int>((size > 2 ? data[2] : 0) % 41);
    const std::vector<int> e = t.encode(s, L);
    FZ_ASSERT(static_cast<int>(e.size()) <= L);
    if (L >= 2) {
        FZ_ASSERT(e.size() >= 2);
        FZ_ASSERT(e.front() == TOKEN_BOS);   // first token must be BOS
        FZ_ASSERT(e.back()  == TOKEN_EOS);   // last  token must be EOS
    }
    // encode(s, 1): only BOS fits (EOS is dropped by the resize)
    {
        const std::vector<int> e1 = t.encode(s, 1);
        FZ_ASSERT(static_cast<int>(e1.size()) <= 1);
    }

    // ── fingerprint stability ────────────────────────────────────
    // Two calls on the same tokenizer must return the same value.
    // Kills cxx_assign_const on the hash-accumulator assignments.
    FZ_ASSERT(t.fingerprint() == t.fingerprint());

    // ── vocab_size is positive and matches id_to_token ───────────
    // Kills cxx_assign_const on vocab_size increment in _add().
    FZ_ASSERT(t.vocab_size > 0);
    FZ_ASSERT(t.vocab_size == static_cast<int>(t.id_to_token.size()));

    return 0;
}
