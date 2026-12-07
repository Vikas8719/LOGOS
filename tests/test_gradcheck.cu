// T6: finite-difference gradient check of the FULL GPU model backward pass (run_backward in BackwardGPU.cu).
//
// This is the standard correctness test for hand-written backprop: for sampled entries of EVERY parameter
// tensor, compare the analytic gradient with the central difference (F(w+e)-F(w-e))/(2e) of the mean
// free-energy loss F = CE - T*S. Also checks that gradients ACCUMULATE (beta=1 semantics) and that unused
// embedding rows / future positions receive exactly zero gradient.
//
// Scope notes (documented, not hidden):
//  * dropout OFF (stochastic) and Reynolds norm OFF: Reynolds backward treats the mixing weight w as a
//    constant (detached), so it is an approximation by design and not finite-difference exact. The plain
//    LayerNorm path is checked exactly. Navier-Stokes advect/diffuse is checked both ON and OFF.
//  * The finite differences are taken on an independent DOUBLE-precision CPU forward (ref_model_cpu.hpp) of the
//    same weights, not on the float32 GPU forward with eps=1e-2 (that was too noisy to separate a real backward bug
//    from FD error: an old 23% W_Q "mismatch" stayed ambiguous). Tolerance is per tensor (L2 over sampled entries).
//  * Also covered: gradient accumulation across micro-batches (what train_gpu.cu's grad_accum loop relies on).
#include "gpu_test_common.cuh"
#include "ref_model_cpu.hpp"

struct Case { const char* name; bool ns; int seq; int heads; int layers; bool hyper = false; float curv = 1.0f; };

static bool run_case(const Case& c) {
    GT_SECTION(c.name);
    ModelConfig cfg;
    cfg.vocab_size = 32; cfg.d_model = 32; cfg.num_heads = c.heads;
    cfg.num_layers = c.layers; cfg.max_seq_len = c.seq + 3;

    LOGOSModel cpu(cfg);
    gt::randomize_model(cpu, 1234u);
    HyperConfig hcfg;
    hcfg.enabled = c.hyper;
    hcfg.curvature = c.curv;
    ModelGPU m(cfg, hcfg);
    m.load_from_cpu(cpu);
    m.phys.training = false;
    m.phys.feynman_dropout = false;
    m.phys.reynolds = false;
    m.phys.navier_stokes = c.ns;

    const int seq = c.seq, V = cfg.vocab_size, D = cfg.d_model;
    gt::Lcg rng(777u);
    std::vector<int> in(seq), tg(seq);
    for (int i = 0; i < seq; ++i) { in[i] = rng.below(V); tg[i] = rng.below(V); }
    const float T = 0.05f;

    std::vector<GPUTensor*> grads = m.alloc_grad_buffers();
    GPUTensor dlog;
    const float F0 = gt::loss_F(m, in, tg, T, &dlog);
    GT_CHECKF(std::isfinite(F0) && F0 > 0.f, "forward loss finite and > 0 (F=%.5f)", F0);

    BackwardScratch scratch;
    run_backward_simple(m, grads, dlog, seq, scratch);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<GPUTensor*> params = m.all_parameters();
    GT_CHECK(grads.size() == params.size(), "one gradient buffer per parameter");

    std::vector<std::vector<float>> ga(grads.size());
    bool grads_finite = true;
    for (size_t i = 0; i < grads.size(); ++i) {
        ga[i] = gt::to_host(*grads[i]);
        grads_finite = grads_finite && gt::all_finite(ga[i]);
    }
    GT_CHECK(grads_finite, "all analytic gradients finite");

    // ---- finite-difference comparison, every parameter tensor ----
    // Reference = double-precision CPU forward of the SAME float weights the GPU model was loaded from.
    // The GPU weights are never touched here (only the CPU copy is perturbed), so the layer cache stays valid.
    const float step = 1e-3f;                         // central-difference half-step; actual (w+ - w-) is used
    const int   K    = 8;                             // sampled entries per tensor
    const double REL_TOL = 0.02, ABS_TOL = 2e-5;      // a 23% error (old W_Q symptom) fails by a wide margin
    auto ref_F = [&]() {
        return refcpu::loss_F(cpu, in, tg, (double)T, c.ns, (double)m.phys.ns_eta, (double)m.phys.ns_nu,
                              c.hyper, (double)c.curv);
    };
    {
        bool layout_ok = true;
        for (size_t i = 0; i < params.size(); ++i) {
            Tensor* tp = refcpu::param(cpu, (int)i);
            layout_ok = layout_ok && tp != nullptr && tp->total_size == params[i]->size;
        }
        GT_CHECK(layout_ok, "CPU reference tensor layout == GPU all_parameters() layout (size per entry)");
    }
    int tensors_checked = 0, tensors_failed = 0;
    for (size_t i = 0; i < params.size(); ++i) {
        Tensor* tp = refcpu::param(cpu, (int)i);
        if (tp == nullptr) { ++tensors_checked; ++tensors_failed; continue; }
        const int n = tp->total_size;
        const int ns_samples = std::min(n, K);
        double d2 = 0.0, a2 = 0.0, n2 = 0.0;
        for (int s = 0; s < ns_samples; ++s) {
            int idx;
            if (i == 0 && (s & 1))      idx = in[rng.below(seq)] * D + rng.below(D);     // rows that are actually used
            else if (i == 1)            idx = rng.below(seq) * D + rng.below(D);         // positions that are actually used
            else                        idx = rng.below(n);
            const float orig = tp->data[idx];
            const float wp = orig + step, wm = orig - step;
            tp->data[idx] = wp; const double Fp = ref_F();
            tp->data[idx] = wm; const double Fm = ref_F();
            tp->data[idx] = orig;
            const double num = (Fp - Fm) / ((double)wp - (double)wm);
            const double ana = ga[i][idx];
            d2 += (ana - num) * (ana - num); a2 += ana * ana; n2 += num * num;
        }
        const double err = std::sqrt(d2), scale = std::sqrt(a2) + std::sqrt(n2);
        const bool ok = err <= ABS_TOL + REL_TOL * scale;
        ++tensors_checked;
        if (!ok) {
            ++tensors_failed;
            std::fprintf(stderr, "    MISMATCH %-28s |ana|=%.3e |num|=%.3e |diff|=%.3e\n",
                         gt::param_name((int)i, cfg).c_str(), std::sqrt(a2), std::sqrt(n2), err);
        }
    }
    GT_CHECKF(tensors_failed == 0, "GPU backward vs double-precision FD: %d/%d tensors match (step=%.0e, rel tol %.0f%%)",
              tensors_checked - tensors_failed, tensors_checked, step, REL_TOL * 100.0);

    // ---- structural zero-gradient properties ----
    {
        std::vector<char> used(V, 0);
        for (int t : in) used[t] = 1;
        double unused_norm = 0.0;
        for (int v = 0; v < V; ++v)
            if (!used[v]) for (int d = 0; d < D; ++d) unused_norm += std::fabs(ga[0][v * D + d]);
        GT_CHECKF(unused_norm == 0.0, "embedding rows of unused tokens get exactly zero grad (%.3e)", unused_norm);

        double future_pos = 0.0;
        for (int r = seq; r < cfg.max_seq_len; ++r)
            for (int d = 0; d < D; ++d) future_pos += std::fabs(ga[1][r * D + d]);
        GT_CHECKF(future_pos == 0.0, "positions >= seq get exactly zero pos-embedding grad (%.3e)", future_pos);
    }

    // ---- accumulation: a 2nd backward pass must double every gradient ----
    // The FD loop above ran many forwards (with perturbed weights), which overwrote the layer cache.
    // Re-run the forward with the restored weights so the cache + dlog match pass 1 exactly.
    const float F1 = gt::loss_F(m, in, tg, T, &dlog);
    GT_CHECKF(std::fabs(F1 - F0) < 1e-6f, "forward is reproducible after FD restore (|F1-F0|=%.2e)", std::fabs(F1 - F0));
    run_backward_simple(m, grads, dlog, seq, scratch);
    CUDA_CHECK(cudaDeviceSynchronize());
    double worst = 0.0;   // worst |g2 - 2*g1| / tolerance; < 1 means pass
    for (size_t i = 0; i < grads.size(); ++i) {
        std::vector<float> g2 = gt::to_host(*grads[i]);
        double maxabs = 0.0;
        for (float v : ga[i]) maxabs = std::max(maxabs, (double)std::fabs(v));
        for (size_t k = 0; k < g2.size(); ++k) {
            const double want = 2.0 * ga[i][k];
            // atomicAdd ordering gives ~1e-7 relative noise; tolerance scales with |want| and the tensor's max.
            const double tol = 1e-3 * std::fabs(want) + 1e-5 * 2.0 * maxabs + 1e-9;
            worst = std::max(worst, std::fabs(g2[k] - want) / tol);
        }
    }
    GT_CHECKF(worst < 1.0, "gradients accumulate (2 passes == 2x), worst err/tol %.2e", worst);

    for (auto* g : grads) delete g;
    return true;
}

// train_gpu.cu runs `grad_accum` micro-batches (A100=16, H100=32) through forward+backward into the SAME gradient
// buffers. This is exactly that loop: accumulating A distinct micro-batches in place must equal the host-side sum of
// the A independently computed gradients. (A backward that overwrote instead of accumulating, or a stale forward
// cache, fails here with a large relative error.)
static void test_grad_accum_microbatches() {
    GT_SECTION("grad_accum: in-place accumulation over distinct micro-batches == sum of independent gradients");
    ModelConfig cfg;
    cfg.vocab_size = 32; cfg.d_model = 32; cfg.num_heads = 2; cfg.num_layers = 2; cfg.max_seq_len = 24;
    LOGOSModel cpu(cfg);
    gt::randomize_model(cpu, 99u);
    ModelGPU m(cfg);
    m.load_from_cpu(cpu);
    m.phys.training = false; m.phys.feynman_dropout = false; m.phys.reynolds = false; m.phys.navier_stokes = true;

    const int A = 4, seq = 17, V = cfg.vocab_size;
    const float T = 0.05f;
    gt::Lcg rng(4321u);
    std::vector<std::vector<int>> ins(A, std::vector<int>(seq)), tgs(A, std::vector<int>(seq));
    for (int a = 0; a < A; ++a)
        for (int i = 0; i < seq; ++i) { ins[a][i] = rng.below(V); tgs[a][i] = rng.below(V); }

    BackwardScratch scratch;

    std::vector<GPUTensor*> acc = m.alloc_grad_buffers();             // (1) accumulate in place
    for (int a = 0; a < A; ++a) {
        GPUTensor dl;
        gt::loss_F(m, ins[a], tgs[a], T, &dl);
        run_backward_simple(m, acc, dl, seq, scratch);
        CUDA_CHECK(cudaDeviceSynchronize());
    }

    const size_t P = acc.size();                                       // (2) independent gradients, summed on host
    std::vector<std::vector<double>> sum(P);
    for (int a = 0; a < A; ++a) {
        std::vector<GPUTensor*> g = m.alloc_grad_buffers();
        GPUTensor dl;
        gt::loss_F(m, ins[a], tgs[a], T, &dl);
        run_backward_simple(m, g, dl, seq, scratch);
        CUDA_CHECK(cudaDeviceSynchronize());
        for (size_t i = 0; i < P; ++i) {
            std::vector<float> h = gt::to_host(*g[i]);
            if (sum[i].empty()) sum[i].assign(h.size(), 0.0);
            for (size_t k = 0; k < h.size(); ++k) sum[i][k] += h[k];
            delete g[i];
        }
    }

    double worst = 0.0;                                                // worst |acc - sum| / tolerance (<1 passes)
    size_t worst_tensor = 0;
    for (size_t i = 0; i < P; ++i) {
        std::vector<float> h = gt::to_host(*acc[i]);
        double maxabs = 0.0;
        for (double v : sum[i]) maxabs = std::max(maxabs, std::fabs(v));
        for (size_t k = 0; k < h.size(); ++k) {
            const double tol = 1e-3 * std::fabs(sum[i][k]) + 1e-5 * maxabs + 1e-9;
            const double r = std::fabs((double)h[k] - sum[i][k]) / tol;
            if (r > worst) { worst = r; worst_tensor = i; }
        }
    }
    GT_CHECKF(worst < 1.0, "%d-micro-batch in-place accumulation == sum of independent grads (worst err/tol %.2e @ %s)",
              A, worst, gt::param_name((int)worst_tensor, cfg).c_str());
    for (auto* g : acc) delete g;
}

int main() {
    std::printf("LOGOS T6: finite-difference gradient check of the full model backward\n");
    try {
        const Case cases[] = {
            {"NS off, 9 tokens, H=2, L=2",            false,  9, 2, 2},
            {"NS on, 21 tokens (multi flash tile), H=2, L=2", true, 21, 2, 2},
            {"NS on, 10 tokens, H=4, L=1",            true,  10, 4, 1},
            // regression for the NS-off backward bug (bwd used to apply advect/diffuse even when fwd skipped them)
            {"NS off, 21 tokens (multi flash tile), H=2, L=2", false, 21, 2, 2},
            // flash tile boundaries
            {"NS on, 33 tokens (tile boundary), H=2, L=1",  true, 33, 2, 1},
            {"NS off, 65 tokens (tile boundary), H=2, L=1", false, 65, 2, 1},
            // more flash-tile edges: first row of the 2nd tile, exact multiple of the tile (4 x 16), one past it
            {"NS on, 17 tokens (tile+1), H=2, L=1",         true, 17, 2, 1},
            {"NS on, 64 tokens (4 full tiles), H=2, L=1",   true, 64, 2, 1},
            {"NS on, 65 tokens (tile boundary), H=2, L=1",  true, 65, 2, 1},
            // hyperbolic expmap backward (c=1 and c!=1: the old bwd had a stray sqrt(c) that only showed for c!=1)
            {"Hyperbolic ON c=1, NS on, 12 tokens, H=2, L=2",   true, 12, 2, 2, true, 1.0f},
            {"Hyperbolic ON c=0.5, NS on, 12 tokens, H=2, L=2", true, 12, 2, 2, true, 0.5f},
        };
        for (const Case& c : cases) run_case(c);
        test_grad_accum_microbatches();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FATAL: %s\n", e.what());
        ++gt::g_fail;
    }
    return gt::finish("T6_GradCheck");
}
