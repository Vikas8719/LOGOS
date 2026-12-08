#pragma once

#include <string>
#include <fstream>
#include <iostream>
#include <cstdint>
#include <cmath>
#include <vector>
#include <filesystem>
#include <system_error>

static constexpr uint32_t TRAINSTATE_MAGIC   = 0x54524E31u; // "TRN1"
// v2: step/metrics/AMP/loader.   v3: + horizon, optimizer step, dataset/vocab identity, hyper-params,
//     PathIntegral state, dropout RNG seeds, GPU1 Reynolds running stats.  v2 files still load (new fields = defaults).
static constexpr uint32_t TRAINSTATE_VERSION = 3u;
static constexpr uint64_t TRAINSTATE_MAX_AUX_FLOATS = 64ull * 1024ull * 1024ull;

namespace trainstate_detail {
template <typename T> inline void put(std::ofstream& f, const T& v) {
    f.write(reinterpret_cast<const char*>(&v), sizeof(T));
}
template <typename T> inline void get(std::ifstream& f, T& v) {
    f.read(reinterpret_cast<char*>(&v), sizeof(T));
}
} // namespace trainstate_detail

struct TrainingState {
    // ---------------- v2 ----------------
    int64_t step         = 0;      // number of training steps COMPLETED (resume starts at this step)
    float   best_loss    = 999.f;

    float   prev_train_ce    = 999.f;
    float   prev_val_ce      = 999.f;
    int     overfit_streak   = 0;

    float   amp_scale        = 65536.f;
    int     amp_window       = 0;      // steps_since_last_overflow
    int     amp_overflows    = 0;
    int     amp_scale_ups    = 0;
    int     amp_scale_downs  = 0;

    int     loader_shard        = 0;
    int64_t loader_byte_pos     = 0;   // position in current shard (TokenBinLoader: token position in range)
    int64_t loader_tokens_seen  = 0;
    int     loader_epoch        = 0;
    int64_t val_loader_byte_pos = 0;   // val loader position

    float   gnorm_ema    = 0.f;
    float   train_ce_ema = 999.f;
    float   val_ce_ema   = 999.f;

    // ---------------- v3 ----------------
    int64_t  total_steps        = 0;   // training horizon (cosine T / alpha_H schedule + stop point)
    int64_t  optimizer_step     = 0;   // GPUSHMOpt::step (differs from `step` after AMP-overflow skips)
    int64_t  dataset_size       = 0;   // bytes of the text dataset the loader position refers to
    uint64_t vocab_fingerprint  = 0;   // Tokenizer::fingerprint() of the vocab used for this run
    int      vocab_size         = 0;
    int      seq_len            = 0;
    int      grad_accum         = 0;
    float    lr_init            = 0.f;
    float    clip_norm          = 0.f;
    int      warmup_steps       = 0;

    // WeightPathIntegral (the adaptive LRx) full state
    float    pi_last_action        = 0.f;
    float    pi_cumulative_action  = 0.f;
    float    pi_best_log_amplitude = -1e30f;
    int      pi_step_count         = 0;
    int      pi_best_step          = 0;

    // Feynman-dropout RNG (per replica) so the masks continue exactly
    int      has_dropout_seeds = 0;
    uint32_t dropout_seed0     = 0;
    uint32_t dropout_seed1     = 0;

    // Reynolds running stats of the GPU1 replica (the .bin only stores GPU0's)
    std::vector<float> gpu1_run_stats;

    bool save(const std::string& base_path, int step_n) const {
        using namespace trainstate_detail;
        namespace fs = std::filesystem;
        const std::string path = base_path + "_step" + std::to_string(step_n) + ".trainstate";
        const std::string tmp  = path + ".tmp";
        {
            std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
            if (!f) {
                std::cerr << "⚠️  Cannot save training state: " << path << "\n";
                return false;
            }

            put(f, TRAINSTATE_MAGIC);
            put(f, TRAINSTATE_VERSION);

            put(f, step);
            put(f, best_loss);

            put(f, prev_train_ce);
            put(f, prev_val_ce);
            put(f, overfit_streak);

            put(f, amp_scale);
            put(f, amp_window);
            put(f, amp_overflows);
            put(f, amp_scale_ups);
            put(f, amp_scale_downs);

            put(f, loader_shard);
            put(f, loader_byte_pos);
            put(f, loader_tokens_seen);
            put(f, loader_epoch);
            put(f, val_loader_byte_pos);

            put(f, gnorm_ema);
            put(f, train_ce_ema);
            put(f, val_ce_ema);

            // ---- v3 ----
            put(f, total_steps);
            put(f, optimizer_step);
            put(f, dataset_size);
            put(f, vocab_fingerprint);
            put(f, vocab_size);
            put(f, seq_len);
            put(f, grad_accum);
            put(f, lr_init);
            put(f, clip_norm);
            put(f, warmup_steps);

            put(f, pi_last_action);
            put(f, pi_cumulative_action);
            put(f, pi_best_log_amplitude);
            put(f, pi_step_count);
            put(f, pi_best_step);

            put(f, has_dropout_seeds);
            put(f, dropout_seed0);
            put(f, dropout_seed1);

            const uint64_t n_aux = static_cast<uint64_t>(gpu1_run_stats.size());
            put(f, n_aux);
            if (n_aux > 0)
                f.write(reinterpret_cast<const char*>(gpu1_run_stats.data()),
                        static_cast<std::streamsize>(n_aux * sizeof(float)));

            f.flush();
            f.close();
            if (f.fail()) {
                std::cerr << "❌ TrainingState write error: " << path << "\n";
                std::error_code rm_ec; fs::remove(tmp, rm_ec);
                return false;
            }
        }

        // atomic publish (same scheme as save_checkpoint)
        std::error_code ec;
        fs::rename(tmp, path, ec);
        if (ec) {
            std::error_code rm_ec;
            fs::remove(path, rm_ec);
            ec.clear();
            fs::rename(tmp, path, ec);
        }
        if (ec) {
            std::cerr << "❌ Cannot finalize " << path << ": " << ec.message() << "\n";
            std::error_code rm_ec; fs::remove(tmp, rm_ec);
            return false;
        }
        std::cout << "✅ Training state saved: " << path << "\n";
        return true;
    }

    bool load(const std::string& base_path, int step_n) {
        using namespace trainstate_detail;
        std::string path = base_path + "_step" + std::to_string(step_n) + ".trainstate";
        std::ifstream f(path, std::ios::binary);
        if (!f) {
            std::cout << "  ℹ️  No training state found (" << path << ") — fresh metrics\n";
            return false;
        }

        uint32_t magic = 0, version = 0;
        get(f, magic);
        get(f, version);

        if (magic != TRAINSTATE_MAGIC) {
            std::cerr << "❌ TrainingState corrupt (bad magic): " << path << "\n";
            return false;
        }
        if (version != 2u && version != TRAINSTATE_VERSION) {
            std::cerr << "⚠️  TrainingState version mismatch (file=" << version
                      << " expected=" << TRAINSTATE_VERSION << ") — fresh metrics\n";
            return false;
        }

        get(f, step);
        get(f, best_loss);

        get(f, prev_train_ce);
        get(f, prev_val_ce);
        get(f, overfit_streak);

        get(f, amp_scale);
        get(f, amp_window);
        get(f, amp_overflows);
        get(f, amp_scale_ups);
        get(f, amp_scale_downs);

        get(f, loader_shard);
        get(f, loader_byte_pos);
        get(f, loader_tokens_seen);
        get(f, loader_epoch);
        get(f, val_loader_byte_pos);

        get(f, gnorm_ema);
        get(f, train_ce_ema);
        get(f, val_ce_ema);

        if (!f) {
            std::cerr << "⚠️  TrainingState partial read — some fields default\n";
        }

        if (version >= 3u && f) {
            // read the v3 block into locals first: a truncated tail must not leave half-assigned state
            int64_t  l_total = 0, l_opt = 0, l_ds = 0;
            uint64_t l_fp = 0;
            int      l_vs = 0, l_seq = 0, l_ga = 0, l_warm = 0;
            float    l_lr = 0.f, l_clip = 0.f;
            float    l_pi_last = 0.f, l_pi_cum = 0.f, l_pi_best = -1e30f;
            int      l_pi_cnt = 0, l_pi_bstep = 0;
            int      l_has_seed = 0;
            uint32_t l_s0 = 0, l_s1 = 0;
            uint64_t l_naux = 0;

            get(f, l_total); get(f, l_opt); get(f, l_ds); get(f, l_fp);
            get(f, l_vs); get(f, l_seq); get(f, l_ga);
            get(f, l_lr); get(f, l_clip); get(f, l_warm);
            get(f, l_pi_last); get(f, l_pi_cum); get(f, l_pi_best);
            get(f, l_pi_cnt); get(f, l_pi_bstep);
            get(f, l_has_seed); get(f, l_s0); get(f, l_s1);
            get(f, l_naux);

            std::vector<float> l_aux;
            bool ok = static_cast<bool>(f) && l_naux <= TRAINSTATE_MAX_AUX_FLOATS;
            if (ok && l_naux > 0) {
                l_aux.resize(static_cast<size_t>(l_naux));
                f.read(reinterpret_cast<char*>(l_aux.data()),
                       static_cast<std::streamsize>(l_naux * sizeof(float)));
                ok = static_cast<bool>(f);
            }
            if (ok) {
                total_steps = l_total; optimizer_step = l_opt; dataset_size = l_ds; vocab_fingerprint = l_fp;
                vocab_size = l_vs; seq_len = l_seq; grad_accum = l_ga;
                lr_init = l_lr; clip_norm = l_clip; warmup_steps = l_warm;
                pi_last_action = l_pi_last; pi_cumulative_action = l_pi_cum; pi_best_log_amplitude = l_pi_best;
                pi_step_count = l_pi_cnt; pi_best_step = l_pi_bstep;
                has_dropout_seeds = l_has_seed; dropout_seed0 = l_s0; dropout_seed1 = l_s1;
                gpu1_run_stats = std::move(l_aux);
            } else {
                std::cerr << "⚠️  TrainingState v3 block truncated/corrupt — v3 fields default\n";
            }
        }

        if (!std::isfinite(best_loss)    || best_loss    < 0.f) best_loss    = 999.f;
        if (!std::isfinite(prev_train_ce)|| prev_train_ce< 0.f) prev_train_ce= 999.f;
        if (!std::isfinite(prev_val_ce)  || prev_val_ce  < 0.f) prev_val_ce  = 999.f;
        if (!std::isfinite(amp_scale)    || amp_scale    < 1.f) amp_scale    = 65536.f;
        if (overfit_streak < 0) overfit_streak = 0;
        if (loader_byte_pos < 0) loader_byte_pos = 0;
        if (val_loader_byte_pos < 0) val_loader_byte_pos = 0;
        if (total_steps < 0) total_steps = 0;
        if (optimizer_step < 0) optimizer_step = 0;
        if (!std::isfinite(pi_last_action)       || pi_last_action < 0.f)       pi_last_action = 0.f;
        if (!std::isfinite(pi_cumulative_action) || pi_cumulative_action < 0.f) pi_cumulative_action = 0.f;
        if (!std::isfinite(pi_best_log_amplitude)) pi_best_log_amplitude = -1e30f;
        if (pi_step_count < 0) pi_step_count = 0;
        if (pi_best_step  < 0) pi_best_step  = 0;

        std::cout << "✅ Training state loaded: " << path << " (format v" << version << ")\n";
        std::cout << "   step="        << step
                  << " | best_F="      << best_loss
                  << " | train_CE="    << prev_train_ce
                  << " | val_CE="      << prev_val_ce
                  << " | amp_scale="   << amp_scale
                  << "\n";
        std::cout << "   loader_shard=" << loader_shard
                  << " | byte_pos="     << loader_byte_pos
                  << " | tokens_seen="  << loader_tokens_seen
                  << " | epoch="        << loader_epoch
                  << "\n";
        if (version >= 3u) {
            std::cout << "   total_steps="    << total_steps
                      << " | optimizer_step=" << optimizer_step
                      << " | dataset_bytes="  << dataset_size
                      << " | dropout_seeds="  << (has_dropout_seeds ? "yes" : "no")
                      << " | gpu1_stats="     << gpu1_run_stats.size() << " floats"
                      << "\n";
        }
        return true;
    }
};
