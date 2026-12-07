#ifndef LOGOS_CHECKPOINT_CPP
#define LOGOS_CHECKPOINT_CPP

#include "../include/Checkpoint.hpp"
#include "../include/Tensor.hpp"
#include <fstream>
#include <iostream>
#include <string>
#include <cstring>
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <system_error>
#include <cstdint>


// Atomic publish: files are written to "<dst>.tmp" first and renamed over <dst> only after a clean
// flush+close, so a crash / kill mid-save can never leave a half-written checkpoint under the real name.
static bool commit_tmp_file(const std::string& tmp, const std::string& dst) {
    namespace fs = std::filesystem;
    std::error_code ec;
    fs::rename(tmp, dst, ec);
    if (ec) {                          // some platforms refuse to rename over an existing file
        std::error_code rm_ec;
        fs::remove(dst, rm_ec);
        ec.clear();
        fs::rename(tmp, dst, ec);
    }
    if (ec) {
        std::cerr << "❌ Cannot finalize " << dst << ": " << ec.message() << "\n";
        std::error_code rm_ec;
        fs::remove(tmp, rm_ec);
        return false;
    }
    return true;
}

static void write_legacy_position_slot(std::ofstream& f, const ModelConfig& cfg) {
    constexpr size_t CHUNK_BYTES = 64 * 1024;
    const std::vector<char> zeros(CHUNK_BYTES, 0);
    size_t remaining = static_cast<size_t>(cfg.max_seq_len) * cfg.d_model * sizeof(float);
    while (remaining > 0 && f) {
        const size_t chunk = std::min(remaining, CHUNK_BYTES);
        f.write(zeros.data(), static_cast<std::streamsize>(chunk));
        remaining -= chunk;
    }
}

static bool discard_legacy_position_slot(std::ifstream& f,
                                         const ModelConfig& cfg,
                                         const std::string& path,
                                         bool allow_truncated) {
    constexpr size_t CHUNK_BYTES = 64 * 1024;
    std::vector<char> buffer(CHUNK_BYTES);
    size_t remaining = static_cast<size_t>(cfg.max_seq_len) * cfg.d_model * sizeof(float);
    while (remaining > 0) {
        const size_t chunk = std::min(remaining, CHUNK_BYTES);
        f.read(buffer.data(), static_cast<std::streamsize>(chunk));
        const size_t read = static_cast<size_t>(f.gcount());
        if (read != chunk) {
            std::cerr << "❌ Checkpoint truncated in legacy position block: " << path << "\n";
            if (allow_truncated) {
                f.clear();
                return true;
            }
            return false;
        }
        remaining -= read;
    }
    return true;
}

static bool validate_checkpoint_cfg(const ModelConfig& cfg, const std::string& path) {
    auto chk = [&](const char* name, int val, int lo, int hi) -> bool {
        if (val < lo || val > hi) {
            std::cerr << "❌ Checkpoint corrupt [" << path << "]: "
                      << name << "=" << val
                      << " out of range (" << lo << ".." << hi << ")\n";
            return false;
        }
        return true;
    };
    if (!chk("vocab_size",  cfg.vocab_size,  1, CKPT_MAX_VOCAB))   return false;
    if (!chk("d_model",     cfg.d_model,     1, CKPT_MAX_D_MODEL)) return false;
    if (!chk("num_layers",  cfg.num_layers,  1, CKPT_MAX_LAYERS))  return false;
    if (!chk("num_heads",   cfg.num_heads,   1, CKPT_MAX_HEADS))   return false;
    if (!chk("max_seq_len", cfg.max_seq_len, 1, CKPT_MAX_SEQ_LEN)) return false;

    if (cfg.d_model % cfg.num_heads != 0) {
        std::cerr << "❌ Checkpoint corrupt [" << path << "]: "
                  << "d_model (" << cfg.d_model
                  << ") not divisible by num_heads (" << cfg.num_heads << ")\n";
        return false;
    }

    size_t est_params =
        (size_t)cfg.vocab_size * cfg.d_model +
        (size_t)cfg.max_seq_len * cfg.d_model +
        (size_t)cfg.d_model * cfg.vocab_size +
        (size_t)cfg.num_layers * cfg.d_model * cfg.d_model * 10;
    size_t est_mb = (est_params * sizeof(float)) / (1024*1024);
    if (est_mb > CKPT_MAX_FILE_MB) {
        std::cerr << "❌ Checkpoint cfg implies " << est_mb
                  << " MB model — exceeds max " << CKPT_MAX_FILE_MB << " MB\n";
        return false;
    }
    return true;
}

static bool cfgs_match(const ModelConfig& from_file,
                        const ModelConfig& model_cfg,
                        const std::string& path)
{
    bool ok = true;
    auto chk = [&](const char* name, int fval, int mval) {
        if (fval != mval) {
            std::cerr << "❌ Checkpoint cfg mismatch [" << path << "]: "
                      << name << " file=" << fval << " model=" << mval << "\n";
            ok = false;
        }
    };
    chk("vocab_size",  from_file.vocab_size,  model_cfg.vocab_size);
    chk("d_model",     from_file.d_model,     model_cfg.d_model);
    chk("num_layers",  from_file.num_layers,  model_cfg.num_layers);
    chk("num_heads",   from_file.num_heads,   model_cfg.num_heads);
    chk("max_seq_len", from_file.max_seq_len, model_cfg.max_seq_len);
    if (!ok) {
        std::cerr << "   → Use load_checkpoint_force() to load anyway (partial, risky)\n";
        std::cerr << "   → Or rebuild model with matching config before loading\n";
    }
    return ok;
}

static bool read_tensor_safe(std::ifstream& f, Tensor& t, const std::string& path) {
    auto bytes = static_cast<std::streamsize>(t.total_size * sizeof(float));
    f.read(reinterpret_cast<char*>(t.data.data()), bytes);
    if (f.gcount() != bytes) {
        std::cerr << "❌ Checkpoint truncated mid-read: " << path << "\n";
        return false;
    }
    return true;
}

// A strict load promises a numerically usable model. A complete read is not
// sufficient: arbitrary checkpoint bytes can encode NaN or Inf in any tensor.
static bool strict_model_is_finite(const LOGOSModel& model) {
    const auto parameters = const_cast<LOGOSModel&>(model).parameters();
    const auto tensor_is_finite = [](const Tensor& tensor) {
        return std::all_of(tensor.data.begin(), tensor.data.end(),
                           [](float value) { return std::isfinite(value); });
    };
    const auto values_are_finite = [](const std::vector<float>& values) {
        return std::all_of(values.begin(), values.end(),
                           [](float value) { return std::isfinite(value); });
    };

    for (const Tensor* parameter : parameters) {
        if (!tensor_is_finite(*parameter)) return false;
    }
    if (!tensor_is_finite(model.pos_embedding) ||
        !tensor_is_finite(model.final_ln.gamma) ||
        !tensor_is_finite(model.final_ln.beta)) {
        return false;
    }
    for (const auto& block : model.layers) {
        if (!values_are_finite(block.ln1.running_mean) ||
            !values_are_finite(block.ln1.running_var) ||
            !values_are_finite(block.ln2.running_mean) ||
            !values_are_finite(block.ln2.running_var)) {
            return false;
        }
    }
    return true;
}

static bool read_tensor_clamped(std::ifstream& f, Tensor& t, const std::string& path) {
    auto bytes = static_cast<std::streamsize>(t.total_size * sizeof(float));
    f.read(reinterpret_cast<char*>(t.data.data()), bytes);
    if (f.gcount() < bytes) {
        size_t got = static_cast<size_t>(f.gcount());
        std::fill(t.data.begin() + got/sizeof(float), t.data.end(), 0.0f);
        std::cerr << "⚠️  Partial tensor read (" << got << "/" << bytes
                  << " bytes) in: " << path << " — zero-padded\n";
    }
    return true;
}

// Final LayerNorm footer (gamma, beta). Purane checkpoints me ye nahi hota — tab defaults
// (gamma=1, beta=0) rehte hain aur load fail nahi hota.
// returns  1 = tensor read,  0 = absent (file ends exactly before it: older format),
//         -1 = file ends INSIDE the tensor (truncated / corrupt -> caller must reject)
static int read_optional_tensor(std::ifstream& f, Tensor& t, const char* lbl) {
    const auto bytes = static_cast<std::streamsize>(t.total_size * sizeof(float));
    std::vector<float> tmp(static_cast<size_t>(t.total_size));
    f.read(reinterpret_cast<char*>(tmp.data()), bytes);
    if (f.gcount() != bytes) {
        const auto got = f.gcount();
        f.clear();
        if (got > 0) {
            std::cerr << "❌ Checkpoint truncated inside " << lbl << " (" << got << "/" << bytes << " bytes)\n";
            return -1;
        }
        std::cerr << "⚠️  " << lbl << " missing in checkpoint (older format) — default init (gamma=1, beta=0)\n";
        return 0;
    }
    std::copy(tmp.begin(), tmp.end(), t.data.begin());
    return 1;
}

bool save_checkpoint(const LOGOSModel& model,
                     const std::string& path,
                     int step)
{
    std::string full_path = path + "_step" + std::to_string(step) + ".bin";
    const std::string tmp_path = full_path + ".tmp";
    std::ofstream f(tmp_path, std::ios::binary | std::ios::trunc);
    if (!f) {
        std::cerr << "❌ Cannot save checkpoint: " << full_path << "\n";
        return false;
    }

    f.write(reinterpret_cast<const char*>(&model.cfg), sizeof(ModelConfig));

    auto wt = [&](const Tensor& t) {
        f.write(reinterpret_cast<const char*>(t.data.data()),
                t.total_size * sizeof(float));
    };

    wt(model.embedding);
    // [PHASE0] Position slot: pehle zeros likhta tha (learned pos-emb lost ho jaati thi).
    // Ab asli pos_embedding likhte hain; slot ka size same hai => purane checkpoints compatible.
    if (static_cast<size_t>(model.pos_embedding.total_size) ==
        static_cast<size_t>(model.cfg.max_seq_len) * model.cfg.d_model) {
        wt(model.pos_embedding);
    } else {
        write_legacy_position_slot(f, model.cfg);
    }
    wt(model.lm_head);

    auto wv = [&](const std::vector<float>& v) {
        f.write(reinterpret_cast<const char*>(v.data()),
                static_cast<std::streamsize>(v.size() * sizeof(float)));
    };

    for (const auto& block : model.layers) {
        for (const auto& head : block.mha.heads) {
            wt(head.W_Q); wt(head.W_K); wt(head.W_V); wt(head.W_O);
        }
        wt(block.mha.W_proj);
        wt(block.ffn.W1); wt(block.ffn.b1);
        wt(block.ffn.W2); wt(block.ffn.b2);
        wt(block.ln1.gamma); wt(block.ln1.beta);
        wt(block.ln2.gamma); wt(block.ln2.beta);
        wv(block.ln1.running_mean); wv(block.ln1.running_var);
        wv(block.ln2.running_mean); wv(block.ln2.running_var);
    }

    // Footer: final LayerNorm (gamma, beta)
    wt(model.final_ln.gamma);
    wt(model.final_ln.beta);

    if (!f) {
        std::cerr << "❌ Write error: " << full_path << "\n";
        f.close();
        std::error_code rm_ec;
        std::filesystem::remove(tmp_path, rm_ec);
        return false;
    }
    f.flush();
    f.close();
    if (f.fail() || !commit_tmp_file(tmp_path, full_path)) {
        std::cerr << "❌ Checkpoint finalize failed: " << full_path << "\n";
        std::error_code rm_ec;
        std::filesystem::remove(tmp_path, rm_ec);
        return false;
    }
    std::cout << "✅ Checkpoint saved: " << full_path
              << " (step=" << step << ")\n";
    return true;
}

bool read_checkpoint_config(const std::string& path, ModelConfig& out_cfg) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        std::cerr << "❌ Cannot open checkpoint: " << path << "\n";
        return false;
    }
    ModelConfig file_cfg;
    f.read(reinterpret_cast<char*>(&file_cfg), sizeof(ModelConfig));
    if (!f || f.gcount() != sizeof(ModelConfig)) {
        std::cerr << "❌ Checkpoint truncated (can't read cfg): " << path << "\n";
        return false;
    }
    if (!validate_checkpoint_cfg(file_cfg, path)) return false;
    out_cfg = file_cfg;
    return true;
}

bool load_checkpoint(LOGOSModel& model, const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        std::cerr << "❌ Cannot load: " << path << "\n";
        return false;
    }

    ModelConfig file_cfg;
    f.read(reinterpret_cast<char*>(&file_cfg), sizeof(ModelConfig));
    if (!f || f.gcount() != sizeof(ModelConfig)) {
        std::cerr << "❌ Checkpoint truncated (can't read cfg): " << path << "\n";
        return false;
    }

    if (!validate_checkpoint_cfg(file_cfg, path)) return false;
    if (!cfgs_match(file_cfg, model.cfg, path)) {
        std::cerr << "❌ load_checkpoint() aborted — cfg mismatch prevents safe load\n";
        return false;
    }

    auto rt = [&](Tensor& t) -> bool {
        return read_tensor_safe(f, t, path);
    };

    if (!rt(model.embedding))     return false;
    // [PHASE0] Position slot ab model.pos_embedding me load hota hai (purane ckpt me zeros = same behavior)
    if (static_cast<size_t>(model.pos_embedding.total_size) ==
        static_cast<size_t>(file_cfg.max_seq_len) * file_cfg.d_model) {
        if (!rt(model.pos_embedding)) return false;
    } else if (!discard_legacy_position_slot(f, file_cfg, path, false)) {
        return false;
    }
    if (!rt(model.lm_head))       return false;

    // 0 = not seen yet, 1 = stats present, -1 = absent (older format: file ends exactly before them).
    // A cut INSIDE a vector, or between vectors after some were read, is corruption -> reject.
    int stats_state = 0;
    auto rv = [&](std::vector<float>& v, const std::string& lbl) -> bool {
        auto bytes = static_cast<std::streamsize>(v.size() * sizeof(float));
        f.read(reinterpret_cast<char*>(v.data()), bytes);
        if (bytes > 0 && f.gcount() == bytes) stats_state = 1;
        if (f.gcount() != bytes) {
            const auto got = f.gcount();
            f.clear();
            if (got > 0) {
                std::cerr << "❌ Checkpoint truncated inside BN running stat '" << lbl
                          << "' (" << got << "/" << bytes << " bytes): " << path << "\n";
                return false;
            }
            if (stats_state == 1) {
                std::cerr << "❌ Checkpoint truncated between BN running stats ('" << lbl
                          << "' missing after earlier stats were read): " << path << "\n";
                return false;
            }
            stats_state = -1;
            std::fill(v.begin(), v.end(), 0.0f);
            std::cerr << "⚠️  BN running stat '" << lbl
                      << "' missing in checkpoint (older format) — zero-initialised\n";
        }
        return true;
    };

    for (auto& block : model.layers) {
        for (auto& head : block.mha.heads) {
            if (!rt(head.W_Q)) return false;
            if (!rt(head.W_K)) return false;
            if (!rt(head.W_V)) return false;
            if (!rt(head.W_O)) return false;
        }
        if (!rt(block.mha.W_proj)) return false;
        if (!rt(block.ffn.W1))     return false;
        if (!rt(block.ffn.b1))     return false;
        if (!rt(block.ffn.W2))     return false;
        if (!rt(block.ffn.b2))     return false;
        if (!rt(block.ln1.gamma))  return false;
        if (!rt(block.ln1.beta))   return false;
        if (!rt(block.ln2.gamma))  return false;
        if (!rt(block.ln2.beta))   return false;
        if (!rv(block.ln1.running_mean, "ln1.running_mean")) return false;
        if (!rv(block.ln1.running_var,  "ln1.running_var"))  return false;
        if (!rv(block.ln2.running_mean, "ln2.running_mean")) return false;
        if (!rv(block.ln2.running_var,  "ln2.running_var"))  return false;
        block.ln1.initialized = true;
        block.ln2.initialized = true;
    }

    // Footer: final LayerNorm (optional — purane ckpt me nahi hota)
    const int ln_g = read_optional_tensor(f, model.final_ln.gamma, "final_ln.gamma");
    if (ln_g < 0) return false;
    const int ln_b = read_optional_tensor(f, model.final_ln.beta,  "final_ln.beta");
    if (ln_b < 0 || (ln_g == 1 && ln_b == 0)) {
        std::cerr << "❌ Checkpoint truncated in final LayerNorm footer: " << path << "\n";
        return false;
    }

    if (!strict_model_is_finite(model)) {
        std::cerr << "❌ Checkpoint corrupt — non-finite value in model state: " << path << "\n";
        return false;
    }

    std::cout << "✅ Checkpoint loaded: " << path
              << " (vocab=" << file_cfg.vocab_size
              << " d=" << file_cfg.d_model
              << " L=" << file_cfg.num_layers << ")\n";
    return true;
}

bool load_checkpoint_force(LOGOSModel& model, const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        std::cerr << "❌ Cannot load: " << path << "\n";
        return false;
    }

    ModelConfig file_cfg;
    f.read(reinterpret_cast<char*>(&file_cfg), sizeof(ModelConfig));
    if (!f || f.gcount() != sizeof(ModelConfig)) {
        std::cerr << "❌ Checkpoint truncated (can't read cfg): " << path << "\n";
        return false;
    }

    if (!validate_checkpoint_cfg(file_cfg, path)) return false;

    if (file_cfg.vocab_size  != model.cfg.vocab_size  ||
        file_cfg.d_model     != model.cfg.d_model     ||
        file_cfg.num_layers  != model.cfg.num_layers)
    {
        std::cerr << "⚠️  load_checkpoint_force: cfg mismatch — loading anyway\n";
        std::cerr << "   File: vocab=" << file_cfg.vocab_size << " d=" << file_cfg.d_model
                  << " L=" << file_cfg.num_layers << "\n";
        std::cerr << "   Model: vocab=" << model.cfg.vocab_size << " d=" << model.cfg.d_model
                  << " L=" << model.cfg.num_layers << "\n";
    }

    auto rt = [&](Tensor& t) -> bool {
        return read_tensor_clamped(f, t, path);
    };

    if (!rt(model.embedding))     return false;
    if (static_cast<size_t>(model.pos_embedding.total_size) ==
        static_cast<size_t>(file_cfg.max_seq_len) * file_cfg.d_model) {
        if (!rt(model.pos_embedding)) return false;
    } else if (!discard_legacy_position_slot(f, file_cfg, path, true)) {
        return false;
    }
    if (!rt(model.lm_head))       return false;

    for (auto& block : model.layers) {
        for (auto& head : block.mha.heads) {
            if (!rt(head.W_Q)) return false;
            if (!rt(head.W_K)) return false;
            if (!rt(head.W_V)) return false;
            if (!rt(head.W_O)) return false;
        }
        if (!rt(block.mha.W_proj)) return false;
        if (!rt(block.ffn.W1))     return false;
        if (!rt(block.ffn.b1))     return false;
        if (!rt(block.ffn.W2))     return false;
        if (!rt(block.ffn.b2))     return false;
        if (!rt(block.ln1.gamma))  return false;
        if (!rt(block.ln1.beta))   return false;
        if (!rt(block.ln2.gamma))  return false;
        if (!rt(block.ln2.beta))   return false;
        // Running stats: read (clamped) to keep file offset in sync with save_checkpoint.
        // Older checkpoints may omit them — read_tensor_clamped handles truncation gracefully.
        auto rc_vec = [&](std::vector<float>& v) -> bool {
            auto bytes = static_cast<std::streamsize>(v.size() * sizeof(float));
            f.read(reinterpret_cast<char*>(v.data()), bytes);
            if (f.gcount() < bytes) {
                size_t got = static_cast<size_t>(f.gcount());
                std::fill(v.begin() + got / sizeof(float), v.end(), 0.0f);
                f.clear();   // eof is fine in force-load mode
            }
            return true;
        };
        if (!rc_vec(block.ln1.running_mean)) return false;
        if (!rc_vec(block.ln1.running_var))  return false;
        if (!rc_vec(block.ln2.running_mean)) return false;
        if (!rc_vec(block.ln2.running_var))  return false;
        block.ln1.initialized = true;
        block.ln2.initialized = true;
    }

    // Footer: final LayerNorm (optional — purane ckpt me nahi hota; force-load accepts missing)
    read_optional_tensor(f, model.final_ln.gamma, "final_ln.gamma");
    read_optional_tensor(f, model.final_ln.beta,  "final_ln.beta");

    // NaN/Inf guard: force-load accepts truncated / mismatched files, but a tensor that
    // successfully loaded (i.e. read_tensor_clamped returned bytes) must not contain
    // non-finite values — that would mean the file bytes themselves decode to NaN/Inf,
    // which is a corrupt file, not merely a truncated one.  Sanitize in-place so the
    // model is at least numerically safe; log a warning so callers know the file was bad.
    auto sanitize = [&](Tensor& t, const char* name) {
        bool had_nan = false;
        for (float& v : t.data) {
            if (!std::isfinite(v)) { v = 0.0f; had_nan = true; }
        }
        if (had_nan)
            std::cerr << "⚠️  load_checkpoint_force: NaN/Inf in " << name
                      << " — zeroed out (" << path << ")\n";
    };

    sanitize(model.embedding,     "embedding");
    sanitize(model.pos_embedding, "pos_embedding");
    sanitize(model.lm_head,       "lm_head");
    for (int li = 0; li < model.cfg.num_layers; ++li) {
        auto& blk = model.layers[static_cast<size_t>(li)];
        for (auto& h : blk.mha.heads) {
            sanitize(h.W_Q, "W_Q"); sanitize(h.W_K, "W_K");
            sanitize(h.W_V, "W_V"); sanitize(h.W_O, "W_O");
        }
        sanitize(blk.mha.W_proj, "W_proj");
        sanitize(blk.ffn.W1, "W1"); sanitize(blk.ffn.b1, "b1");
        sanitize(blk.ffn.W2, "W2"); sanitize(blk.ffn.b2, "b2");
        sanitize(blk.ln1.gamma, "ln1.gamma"); sanitize(blk.ln1.beta, "ln1.beta");
        sanitize(blk.ln2.gamma, "ln2.gamma"); sanitize(blk.ln2.beta, "ln2.beta");
    }
    sanitize(model.final_ln.gamma, "final_ln.gamma");
    sanitize(model.final_ln.beta,  "final_ln.beta");

    std::cout << "⚠️  Checkpoint force-loaded: " << path << "\n";
    return true;
}


static constexpr uint32_t OPTSTATE_MAGIC   = 0x4F505431u;
static constexpr uint32_t OPTSTATE_VERSION = 1u;

bool save_optimizer_state(const OptimizerState& state,
                          const std::string& base_path,
                          int step)
{
    std::string path = base_path + "_step" + std::to_string(step) + ".optstate";
    const std::string tmp_path = path + ".tmp";
    std::ofstream f(tmp_path, std::ios::binary | std::ios::trunc);
    if (!f) {
        std::cerr << "⚠️  Cannot save optimizer state: " << path
                  << " (training continues, next resume will be cold)\n";
        return false;
    }

    uint32_t magic   = OPTSTATE_MAGIC;
    uint32_t version = OPTSTATE_VERSION;
    int64_t  n_params = static_cast<int64_t>(state.velocities.size());
    f.write(reinterpret_cast<const char*>(&magic),    sizeof(magic));
    f.write(reinterpret_cast<const char*>(&version),  sizeof(version));
    f.write(reinterpret_cast<const char*>(&n_params), sizeof(n_params));

    for (const auto& vel : state.velocities) {
        uint32_t sz = static_cast<uint32_t>(vel.size());
        f.write(reinterpret_cast<const char*>(&sz), sizeof(sz));
        f.write(reinterpret_cast<const char*>(vel.data()),
                static_cast<std::streamsize>(sz * sizeof(float)));
    }

    f.write(reinterpret_cast<const char*>(&state.ema_action),    sizeof(float));
    f.write(reinterpret_cast<const char*>(&state.log_amplitude), sizeof(float));
    f.write(reinterpret_cast<const char*>(&state.step_count),    sizeof(int64_t));

    if (!f) {
        std::cerr << "❌ Write error: " << path << "\n";
        f.close();
        std::error_code rm_ec;
        std::filesystem::remove(tmp_path, rm_ec);
        return false;
    }
    f.flush();
    f.close();
    if (f.fail() || !commit_tmp_file(tmp_path, path)) {
        std::cerr << "❌ Optimizer state finalize failed: " << path << "\n";
        std::error_code rm_ec;
        std::filesystem::remove(tmp_path, rm_ec);
        return false;
    }
    std::cout << "✅ Optimizer state saved: " << path
              << " (" << n_params << " param groups)\n";
    return true;
}


bool load_optimizer_state(OptimizerState& state,
                          const std::string& base_path,
                          int step)
{
    std::string path = base_path + "_step" + std::to_string(step) + ".optstate";
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        std::cout << "  ℹ️  No optimizer state found (" << path
                  << ") — optimizer starts cold (normal for step 60000 checkpoint)\n";
        return false;
    }

    uint32_t magic = 0, version = 0;
    int64_t  n_params = 0;
    f.read(reinterpret_cast<char*>(&magic),    sizeof(magic));
    f.read(reinterpret_cast<char*>(&version),  sizeof(version));
    f.read(reinterpret_cast<char*>(&n_params), sizeof(n_params));

    if (magic != OPTSTATE_MAGIC) {
        std::cerr << "❌ Optimizer state corrupt (bad magic): " << path << "\n";
        return false;
    }
    if (version != OPTSTATE_VERSION) {
        std::cerr << "⚠️  Optimizer state version mismatch (file=" << version
                  << " expected=" << OPTSTATE_VERSION << ") — skipping\n";
        return false;
    }
    if (n_params <= 0 || n_params > 100000) {
        std::cerr << "❌ Optimizer state corrupt (n_params=" << n_params << ")\n";
        return false;
    }

    state.velocities.resize(static_cast<size_t>(n_params));
    for (auto& vel : state.velocities) {
        uint32_t sz = 0;
        f.read(reinterpret_cast<char*>(&sz), sizeof(sz));
        if (!f || sz == 0 || sz > 100000000u) {
            std::cerr << "❌ Optimizer state corrupt (vel size=" << sz << ")\n";
            return false;
        }
        vel.resize(sz);
        f.read(reinterpret_cast<char*>(vel.data()),
               static_cast<std::streamsize>(sz * sizeof(float)));
        if (static_cast<size_t>(f.gcount()) != sz * sizeof(float)) {
            std::cerr << "❌ Optimizer state truncated mid-velocity\n";
            return false;
        }
    }

    f.read(reinterpret_cast<char*>(&state.ema_action),    sizeof(float));
    f.read(reinterpret_cast<char*>(&state.log_amplitude), sizeof(float));
    f.read(reinterpret_cast<char*>(&state.step_count),    sizeof(int64_t));

    if (!f) {
        std::cerr << "⚠️  Optimizer EMA footer missing — velocities loaded, EMA cold\n";
        state.ema_action = 0.0f; state.log_amplitude = 0.0f; state.step_count = 0;
    }

    std::cout << "✅ Optimizer state loaded: " << path
              << " (" << n_params << " param groups"
              << " | ema_action=" << state.ema_action
              << " | steps=" << state.step_count << ")\n";
    return true;
}

#endif
