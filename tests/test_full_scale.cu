// T9: REAL-SIZE and TRAINING-LEVEL tests (everything T1..T8 never exercised because they use d=32..256, seq<=256).
//
//  1. FULL config d=1024 H=16 L=16 V=8192 max_seq=8192 (the "219M" model): parameter count, forward, backward,
//     gradient correctness at full depth (directional finite differences, see below), 5 Adam steps, VRAM fit,
//     and a long-sequence (default 2048) forward+backward.
//  2. Tiny overfit gate: one fixed batch, d=128 L=2, CE must fall below 0.1 (plain mode) -- if it does not, the
//     model/backward/optimizer cannot learn and a real run would only burn GPU hours. A production-like pass
//     (Reynolds norm + Feynman dropout + running stats) must also learn.
//  3. Two-GPU data-parallel gradient reduce (same host-staging scheme as train_gpu.cu): reduced gradients ==
//     single-GPU sequential accumulation. Skipped (loudly, not counted as pass) with < 2 GPUs.
//
// Gradient check at full size: per-entry finite differences are hopeless in float32 (gradients ~1e-4 vs loss noise
// ~1e-6). Instead we use the DIRECTIONAL derivative along the analytic gradient itself:
//   d/dh F(w + h*g/|g|) at h=0  ==  |g|     (central difference => even-order error terms cancel).
// That signal is |g| (large) instead of one tiny component, so noise is a fraction of a percent.
//
// Env: LOGOS_T9_SEQ (default 256) full-model sequence length, LOGOS_T9_LONG_SEQ (default 2048).
#include "gpu_test_common.cuh"

#include <chrono>
#include <cstdlib>
#include <exception>
#include <memory>
#include <thread>

namespace {

int env_int(const char* name, int def) {
    const char* s = std::getenv(name);
    return (s && *s) ? std::atoi(s) : def;
}

__global__ void t9_adam_kernel(float* w, const float* g, float* m, float* v,
                               float lr, float b1, float b2, float eps, float bc1, float bc2, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float gi = g[i];
    const float mi = b1 * m[i] + (1.f - b1) * gi;
    const float vi = b2 * v[i] + (1.f - b2) * gi * gi;
    m[i] = mi; v[i] = vi;
    w[i] -= lr * (mi / bc1) / (sqrtf(vi / bc2) + eps);
}

struct Adam {
    std::vector<GPUTensor> m, v;
    int t = 0;
    void init(const std::vector<GPUTensor*>& params) {
        m.reserve(params.size()); v.reserve(params.size());
        for (auto* p : params) { m.push_back(gpu_alloc(p->rows, p->cols)); v.push_back(gpu_alloc(p->rows, p->cols)); }
    }
    void step(const std::vector<GPUTensor*>& params, const std::vector<GPUTensor*>& grads, float lr) {
        ++t;
        const float b1 = 0.9f, b2 = 0.999f;
        const float bc1 = 1.f - std::pow(b1, (float)t), bc2 = 1.f - std::pow(b2, (float)t);
        for (size_t i = 0; i < params.size(); ++i) {
            const int n = params[i]->size;
            t9_adam_kernel<<<(n + 255) / 256, 256>>>(params[i]->data, grads[i]->data, m[i].data, v[i].data,
                                                     lr, b1, b2, 1e-8f, bc1, bc2, n);
            CUDA_KERNEL_CHECK();
        }
        CUDA_CHECK(cudaDeviceSynchronize());
    }
};

void zero_grads(const std::vector<GPUTensor*>& grads) {
    for (auto* g : grads) CUDA_CHECK(cudaMemset(g->data, 0, (size_t)g->size * sizeof(float)));
}

struct Loss { float F, CE; };

// forward + free-energy loss; optionally returns dF/dlogits.
Loss eval_loss(ModelGPU& m, const std::vector<int>& in, const std::vector<int>& tg, float T, GPUTensor* grad_out) {
    const int seq = (int)in.size(), V = m.cfg.vocab_size;
    GPUTensor logits = m.forward(in);
    CudaPtr<int>   d_t(seq);
    CudaPtr<float> d_l(seq);
    CudaPtr<float> d_g(seq * V, false);
    CUDA_CHECK(cudaMemcpy(d_t.get(), tg.data(), (size_t)seq * sizeof(int), cudaMemcpyHostToDevice));
    FreeEnergyResult fe;
    cuda_free_energy_loss(logits.data, d_t.get(), d_l.get(), d_g.get(), seq, V, T, fe);
    if (grad_out) {
        *grad_out = gpu_alloc(seq, V);
        CUDA_CHECK(cudaMemcpy(grad_out->data, d_g.get(), (size_t)seq * V * sizeof(float), cudaMemcpyDeviceToDevice));
    }
    return {fe.free_energy, fe.cross_entropy};
}

std::vector<int> rand_tokens(int n, int V, uint32_t seed) {
    gt::Lcg r(seed);
    std::vector<int> t(n);
    for (int& x : t) x = r.below(V);
    return t;
}

double l2(const std::vector<float>& v) {
    double s = 0.0;
    for (float x : v) s += (double)x * x;
    return std::sqrt(s);
}

// ------------------------------------------------------------------------------------------------------------
// 1. FULL-SIZE MODEL
// ------------------------------------------------------------------------------------------------------------
void test_full_scale_model() {
    GT_SECTION("FULL config d=1024 H=16 L=16 V=8192: forward / backward / gradients / 5 Adam steps / VRAM");
    ModelConfig cfg;
    cfg.vocab_size = 8192; cfg.d_model = 1024; cfg.num_heads = 16; cfg.num_layers = 16; cfg.max_seq_len = 8192;
    const int seq = env_int("LOGOS_T9_SEQ", 256);
    const int H = cfg.num_heads, L = cfg.num_layers, PPL = H * 4 + 9, V = cfg.vocab_size;

    size_t free0 = 0, total = 0;
    CUDA_CHECK(cudaMemGetInfo(&free0, &total));
    const double free_gb = (double)free0 / (1024.0 * 1024.0 * 1024.0);
    std::printf("  GPU memory: %.1f GB free / %.1f GB total; full model at seq=%d needs ~5 GB\n",
                free_gb, (double)total / (1024.0 * 1024.0 * 1024.0), seq);
    GT_CHECKF(free_gb >= 6.0, "enough free VRAM to hold the full model + grads + Adam state (%.1f GB free, need >= 6)", free_gb);
    if (free_gb < 6.0) return;

    auto cpu = std::make_unique<LOGOSModel>(cfg);
    cpu->pos_embedding.fill_random(-0.02f, 0.02f, 7);
    const long long nparams = cpu->count_parameters();
    std::printf("  count_parameters() = %.1fM (+ %.1fM learned pos-embedding)\n",
                (double)nparams / 1e6, (double)cfg.max_seq_len * cfg.d_model / 1e6);
    GT_CHECKF(nparams > 200000000LL && nparams < 260000000LL, "full config parameter count in [200M, 260M] (%.1fM)",
              (double)nparams / 1e6);

    ModelGPU m(cfg);
    m.load_from_cpu(*cpu);
    cpu.reset();                                   // free ~1 GB of host RAM
    m.phys.training = false; m.phys.feynman_dropout = false; m.phys.reynolds = false; m.phys.navier_stokes = true;

    const float T = 0.003f;
    const std::vector<int> in = rand_tokens(seq, V, 11u), tg = rand_tokens(seq, V, 12u);

    // ---- forward ----
    GPUTensor dlog;
    auto t0 = std::chrono::steady_clock::now();
    Loss l0 = eval_loss(m, in, tg, T, &dlog);
    CUDA_CHECK(cudaDeviceSynchronize());
    const double fwd_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    const double ln_v = std::log((double)V);
    std::printf("  forward seq=%d: %.0f ms | CE=%.3f F=%.3f | ln(V)=%.3f\n", seq, fwd_ms, l0.CE, l0.F, ln_v);
    GT_CHECK(std::isfinite(l0.CE) && std::isfinite(l0.F), "full model forward: loss finite");
    GT_CHECKF(std::fabs((double)l0.CE - ln_v) < 1.5, "initial CE (%.3f) is near ln(V)=%.3f, i.e. an untrained LM", l0.CE, ln_v);

    // ---- backward: every parameter tensor must receive a finite, non-zero gradient ----
    std::vector<GPUTensor*> params = m.all_parameters();
    std::vector<GPUTensor*> grads = m.alloc_grad_buffers();
    BackwardScratch scratch;
    t0 = std::chrono::steady_clock::now();
    run_backward_simple(m, grads, dlog, seq, scratch);
    CUDA_CHECK(cudaDeviceSynchronize());
    const double bwd_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::printf("  backward seq=%d: %.0f ms\n", seq, bwd_ms);

    std::vector<int> pick = {0, 1, 2, 3 + L * PPL, 3 + L * PPL + 1};           // emb, pos, lm_head, final LN g/b
    for (int l : {0, L / 2, L - 1}) {
        const int base = 3 + l * PPL;
        for (int off : {0, 4 + 1, 8 + 2, 12 + 3, H * 4, H * 4 + 1, H * 4 + 2, H * 4 + 3, H * 4 + 4, H * 4 + 5, H * 4 + 8})
            pick.push_back(base + off);                                           // Q,K,V,O of heads 0..3; proj; FFN; LN
    }
    std::vector<char> is_pick(grads.size(), 0);
    for (int i : pick) is_pick[i] = 1;

    std::vector<std::vector<float>> gsel(grads.size());
    bool all_finite = true; int zero_tensors = 0; double sq = 0.0;
    for (size_t i = 0; i < grads.size(); ++i) {
        std::vector<float> h = gt::to_host(*grads[i]);
        all_finite = all_finite && gt::all_finite(h);
        const double n = l2(h);
        if (n == 0.0) ++zero_tensors;
        sq += n * n;
        if (is_pick[i]) gsel[i] = std::move(h);
    }
    const double gnorm = std::sqrt(sq);
    std::printf("  global grad norm = %.4f over %zu tensors\n", gnorm, grads.size());
    GT_CHECK(all_finite, "full model: all gradients finite");
    GT_CHECKF(zero_tensors == 0, "full model: no parameter tensor has an all-zero gradient (%d of %zu are zero)",
              zero_tensors, grads.size());
    GT_CHECK(gnorm > 1e-6 && gnorm < 1e4, "full model: global gradient norm in a sane range");

    // ---- directional finite differences at full depth ----
    int tested = 0, bad = 0, skipped = 0;
    for (int i : pick) {
        const std::vector<float>& g = gsel[i];
        const double gn = l2(g);
        GPUTensor& p = *params[i];
        const int n = p.size;
        if (gn < 1e-3) { ++skipped; continue; }                                   // not enough signal vs float noise
        const double h = std::min(0.2, std::max(1e-3, 5e-3 / gn));
        std::vector<float> w = gt::to_host(p), wp(w), wm(w);
        double proj = 0.0;
        for (int k = 0; k < n; ++k) {
            const float d = (float)(h * (double)g[k] / gn);
            wp[k] = w[k] + d; wm[k] = w[k] - d;
            proj += ((double)wp[k] - (double)wm[k]) * (double)g[k] / gn;
        }
        proj *= 0.5;                                                             // actual projected half-step
        h2d(p, wp.data(), n); const double Fp = eval_loss(m, in, tg, T, nullptr).F;
        h2d(p, wm.data(), n); const double Fm = eval_loss(m, in, tg, T, nullptr).F;
        h2d(p, w.data(),  n);
        const double num = (Fp - Fm) / (2.0 * proj);
        const double rel = std::fabs(num - gn) / gn;
        ++tested;
        const bool ok = rel <= 0.03 || std::fabs(Fp - Fm) < 2e-4;                 // 2e-4: below float noise => inconclusive
        if (std::fabs(Fp - Fm) < 2e-4) { --tested; ++skipped; continue; }
        if (!ok) {
            ++bad;
            std::fprintf(stderr, "    MISMATCH %-24s |g|=%.4e directional-FD=%.4e rel=%.1f%%\n",
                         gt::param_name(i, cfg).c_str(), gn, num, rel * 100.0);
        }
    }
    std::printf("  directional FD: tested=%d mismatched=%d low-signal-skipped=%d\n", tested, bad, skipped);
    GT_CHECKF(bad == 0, "full model: analytic gradient == directional finite difference on %d tensors across layers 0/%d/%d",
              tested, L / 2, L - 1);
    GT_CHECKF(tested >= (int)pick.size() / 2, "directional FD had signal on at least half of the sampled tensors (%d/%zu)",
              tested, pick.size());

    // ---- 5 Adam steps on the same batch ----
    Adam opt;
    opt.init(params);
    std::vector<float> ce_traj;
    ce_traj.push_back(l0.CE);
    bool steps_finite = true, gn_ok = true;
    for (int s = 0; s < 5; ++s) {
        zero_grads(grads);
        GPUTensor dl;
        eval_loss(m, in, tg, T, &dl);
        run_backward_simple(m, grads, dl, seq, scratch);
        const float gnorm_s = cuda_clip_gradients(grads, 1.0f);
        gn_ok = gn_ok && std::isfinite(gnorm_s) && gnorm_s > 0.f;
        opt.step(params, grads, 1e-4f);
        Loss ls = eval_loss(m, in, tg, T, nullptr);
        steps_finite = steps_finite && std::isfinite(ls.CE);
        ce_traj.push_back(ls.CE);
    }
    std::printf("  CE over 5 Adam steps (lr=1e-4): ");
    for (float c : ce_traj) std::printf("%.4f ", c);
    std::printf("\n");
    float best = ce_traj[1];
    for (size_t k = 1; k < ce_traj.size(); ++k) best = std::min(best, ce_traj[k]);
    GT_CHECK(steps_finite && gn_ok, "5 training steps at full size: loss and grad norm finite, grad norm > 0");
    GT_CHECKF(best < ce_traj[0], "5 training steps at full size: CE drops below its initial value (%.4f -> best %.4f)",
              ce_traj[0], best);

    // ---- VRAM ----
    size_t free1 = 0, total1 = 0;
    CUDA_CHECK(cudaMemGetInfo(&free1, &total1));
    const double used_gb = (double)(total1 - free1) / (1024.0 * 1024.0 * 1024.0);
    std::printf("  VRAM used after 5 steps (params+grads+Adam+cache): %.2f GB of %.1f GB\n",
                used_gb, (double)total1 / (1024.0 * 1024.0 * 1024.0));
    GT_CHECK((double)(total1 - free1) < 0.97 * (double)total1, "full model fits in VRAM with < 97% used");

    // ---- long sequence forward + backward (attention buffers grow with seq^2) ----
    const int long_seq = std::min(env_int("LOGOS_T9_LONG_SEQ", 2048), cfg.max_seq_len);
    if (long_seq > seq) {
        try {
            const std::vector<int> lin = rand_tokens(long_seq, V, 21u), ltg = rand_tokens(long_seq, V, 22u);
            zero_grads(grads);
            GPUTensor dl;
            Loss ll = eval_loss(m, lin, ltg, T, &dl);
            run_backward_simple(m, grads, dl, long_seq, scratch);
            CUDA_CHECK(cudaDeviceSynchronize());
            bool fin = true;
            for (auto* g : grads) fin = fin && gt::all_finite(gt::to_host(*g));
            std::printf("  seq=%d: CE=%.3f\n", long_seq, ll.CE);
            GT_CHECKF(std::isfinite(ll.CE) && fin, "full model seq=%d: forward+backward finite (CE=%.3f)", long_seq, ll.CE);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "    long-seq exception: %s\n", e.what());
            GT_CHECKF(false, "full model seq=%d forward+backward ran without OOM/exception", long_seq);
        }
    }
    for (auto* g : grads) delete g;
}

// ------------------------------------------------------------------------------------------------------------
// 2. OVERFIT GATE
// ------------------------------------------------------------------------------------------------------------
struct OverfitResult { float ce_first, ce_min, ce_eval; bool finite; };

OverfitResult run_overfit(bool production_like, int steps, float lr) {
    ModelConfig cfg;
    cfg.vocab_size = 128; cfg.d_model = 128; cfg.num_heads = 4; cfg.num_layers = 2; cfg.max_seq_len = 48;
    LOGOSModel cpu(cfg);
    ModelGPU m(cfg);
    m.load_from_cpu(cpu);
    m.phys.navier_stokes = true;
    m.phys.training        = production_like;
    m.phys.feynman_dropout = production_like;
    m.phys.reynolds        = production_like;

    const int seq = 32, V = cfg.vocab_size;
    const float T = 0.003f;
    const std::vector<int> in = rand_tokens(seq, V, 5u), tg = rand_tokens(seq, V, 6u);

    std::vector<GPUTensor*> params = m.all_parameters();
    std::vector<GPUTensor*> grads  = m.alloc_grad_buffers();
    BackwardScratch scratch;
    Adam opt;
    opt.init(params);

    OverfitResult r{0.f, 1e9f, 1e9f, true};
    for (int s = 0; s < steps; ++s) {
        zero_grads(grads);
        GPUTensor dl;
        Loss l = eval_loss(m, in, tg, T, &dl);
        if (s == 0) r.ce_first = l.CE;
        r.ce_min = std::min(r.ce_min, l.CE);
        r.finite = r.finite && std::isfinite(l.CE);
        run_backward_simple(m, grads, dl, seq, scratch);
        // running stats must be updated AFTER backward: reynolds_bwd reads the same rmean/rvar the forward used
        if (production_like) m.update_norm_stats();
        cuda_clip_gradients(grads, 1.0f);
        const float warm = std::min(1.f, (float)(s + 1) / 20.f);
        opt.step(params, grads, lr * warm);
        if (s % 100 == 0 || s == steps - 1)
            std::printf("    [%s] step %3d  CE=%.4f\n", production_like ? "prod " : "plain", s, l.CE);
    }
    m.phys.training = false; m.phys.feynman_dropout = false;          // evaluate deterministically (Reynolds stays as trained)
    r.ce_eval = eval_loss(m, in, tg, T, nullptr).CE;
    r.finite = r.finite && std::isfinite(r.ce_eval);
    for (auto* g : grads) delete g;
    return r;
}

void test_tiny_overfit() {
    GT_SECTION("overfit gate: one fixed batch (d=128 L=2) must be memorised -- CE below 0.1");
    const double ln_v = std::log(128.0);
    {
        OverfitResult r = run_overfit(false, 500, 3e-3f);
        std::printf("  plain: CE %.3f -> %.4f (min %.4f), random baseline ln(V)=%.3f\n", r.ce_first, r.ce_eval, r.ce_min, ln_v);
        GT_CHECK(r.finite, "plain overfit: loss stayed finite");
        GT_CHECKF(r.ce_first > 0.8 * ln_v, "plain overfit: starts near the random baseline (%.3f vs ln V %.3f)", r.ce_first, ln_v);
        GT_CHECKF(r.ce_eval < 0.1f, "plain overfit: CE < 0.1 after 500 steps (got %.4f)", r.ce_eval);
    }
    {
        OverfitResult r = run_overfit(true, 600, 3e-3f);
        std::printf("  production-like (Reynolds + dropout): CE %.3f -> eval %.4f (train min %.4f)\n", r.ce_first, r.ce_eval, r.ce_min);
        GT_CHECK(r.finite, "production-like overfit: loss stayed finite");
        GT_CHECKF(r.ce_eval < 0.5f, "production-like overfit: eval CE < 0.5 after 600 steps (got %.4f)", r.ce_eval);
    }
}

// ------------------------------------------------------------------------------------------------------------
// 3. TWO-GPU GRADIENT REDUCE
// ------------------------------------------------------------------------------------------------------------
void test_two_gpu_grad_reduce() {
    GT_SECTION("2-GPU data parallel: host-staged gradient reduce == single-GPU sequential accumulation");
    int ndev = 0;
    cudaGetDeviceCount(&ndev);
    if (ndev < 2) {
        std::printf("  SKIPPED: needs 2 GPUs, found %d (NOT counted as a pass)\n", ndev);
        return;
    }
    ModelConfig cfg;
    cfg.vocab_size = 64; cfg.d_model = 64; cfg.num_heads = 4; cfg.num_layers = 2; cfg.max_seq_len = 24;
    LOGOSModel cpu(cfg);
    gt::randomize_model(cpu, 2024u);
    const int seq = 16, V = cfg.vocab_size;
    const float T = 0.05f;
    const std::vector<int> in0 = rand_tokens(seq, V, 1u), tg0 = rand_tokens(seq, V, 2u);
    const std::vector<int> in1 = rand_tokens(seq, V, 3u), tg1 = rand_tokens(seq, V, 4u);

    auto setup = [&](int dev) {
        CUDA_CHECK(cudaSetDevice(dev));
        std::unique_ptr<ModelGPU> mp(new ModelGPU(cfg));
        mp->load_from_cpu(cpu);
        mp->phys.training = false; mp->phys.feynman_dropout = false; mp->phys.reynolds = false; mp->phys.navier_stokes = true;
        return mp;
    };
    std::unique_ptr<ModelGPU> m0 = setup(0);
    std::unique_ptr<ModelGPU> m1 = setup(1);
    CUDA_CHECK(cudaSetDevice(0));

    // reference: GPU0 does both micro-batches sequentially, accumulating in place
    std::vector<GPUTensor*> ref = m0->alloc_grad_buffers();
    {
        BackwardScratch sc;
        for (int a = 0; a < 2; ++a) {
            GPUTensor dl;
            eval_loss(*m0, a == 0 ? in0 : in1, a == 0 ? tg0 : tg1, T, &dl);
            run_backward_simple(*m0, ref, dl, seq, sc);
            CUDA_CHECK(cudaDeviceSynchronize());
        }
    }

    // data parallel: one micro-batch per GPU, concurrently, each with its own backward buffers
    std::vector<GPUTensor*> g0, g1;
    std::exception_ptr ex0, ex1;
    auto worker = [&](int dev, ModelGPU& model, const std::vector<int>& in, const std::vector<int>& tg,
                      std::vector<GPUTensor*>& out, std::exception_ptr& ex) {
        try {
            CUDA_CHECK(cudaSetDevice(dev));
            out = model.alloc_grad_buffers();
            BackwardScratch sc; HeadBwdBuffers hb; LayerBwdBuffers lb;
            GPUTensor dl;
            eval_loss(model, in, tg, T, &dl);
            run_backward_simple(model, out, dl, seq, sc, &hb, &lb);
            CUDA_CHECK(cudaDeviceSynchronize());
        } catch (...) { ex = std::current_exception(); }
    };
    std::thread t1([&] { worker(1, *m1, in1, tg1, g1, ex1); });
    worker(0, *m0, in0, tg0, g0, ex0);
    t1.join();
    GT_CHECK(!ex0 && !ex1, "both GPU workers ran forward+backward without exception");
    if (ex0 || ex1) return;

    // reduce exactly like train_gpu.cu: GPU1 -> host -> GPU0 temp -> vec_add_kernel into GPU0 grads
    bool ok_reduce = true;
    int max_sz = 0;
    for (auto* g : g0) max_sz = std::max(max_sz, g->size);
    std::vector<float> host(max_sz);
    CudaPtr<float> tmp0;
    CUDA_CHECK(cudaSetDevice(0));
    tmp0 = CudaPtr<float>(max_sz, false);
    for (size_t i = 0; i < g0.size(); ++i) {
        const int sz = g0[i]->size;
        CUDA_CHECK(cudaSetDevice(1));
        CUDA_CHECK(cudaMemcpy(host.data(), g1[i]->data, (size_t)sz * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaSetDevice(0));
        CUDA_CHECK(cudaMemcpy(tmp0.get(), host.data(), (size_t)sz * sizeof(float), cudaMemcpyHostToDevice));
        vec_add_kernel<<<(sz + 255) / 256, 256>>>(g0[i]->data, tmp0.get(), sz);
        CUDA_KERNEL_CHECK();
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    double worst = 0.0; size_t worst_i = 0;
    for (size_t i = 0; i < g0.size(); ++i) {
        std::vector<float> a = gt::to_host(*g0[i]), b = gt::to_host(*ref[i]);
        double maxabs = 0.0;
        for (float v : b) maxabs = std::max(maxabs, (double)std::fabs(v));
        for (size_t k = 0; k < a.size(); ++k) {
            const double tol = 1e-3 * std::fabs((double)b[k]) + 1e-5 * maxabs + 1e-9;
            const double r = std::fabs((double)a[k] - (double)b[k]) / tol;
            if (r > worst) { worst = r; worst_i = i; }
        }
    }
    ok_reduce = worst < 1.0;
    GT_CHECKF(ok_reduce, "reduced 2-GPU gradients == single-GPU accumulation (worst err/tol %.2e @ %s)",
              worst, gt::param_name((int)worst_i, cfg).c_str());

    CUDA_CHECK(cudaSetDevice(1));
    for (auto* g : g1) delete g;
    g1.clear(); m1.reset();
    CUDA_CHECK(cudaSetDevice(0));
    for (auto* g : g0) delete g;
    for (auto* g : ref) delete g;
}

}  // namespace

int main() {
    std::printf("LOGOS T9: real-size model + training-level tests\n");
    try {
        test_tiny_overfit();             // cheap + most important gate first
        test_two_gpu_grad_reduce();
        test_full_scale_model();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FATAL: %s\n", e.what());
        ++gt::g_fail;
    }
    return gt::finish("T9_FullScale");
}
