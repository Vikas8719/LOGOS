#pragma once
// Independent double-precision CPU reference of the LOGOS network (mirrors cuda/ModelGPU.cu) + the
// free-energy loss F = CE - T*S (mirrors free_energy_loss_kernel in CublasGemm.cu).
//
// Used by tests/test_gradcheck.cu (T6) as the *function* whose finite differences the GPU backward must match.
// A float32 GPU forward with eps=1e-2 cannot tell a real backward bug from finite-difference noise (that is
// how the old layer0.head0.W_Q "mismatch" stayed ambiguous); in double the central difference is exact to
// ~1e-9, so the comparison tolerance can be tight.
//
// Architecture: X = emb[tok] + pos  [-> expmap0 if hyperbolic]; per layer:
//   N1 = LN(X); per head Q,K,V = N1 W; optional Navier-Stokes Qa = Q + eta(Q-Q_prev), Vs = (1-nu)V + nu V_prev;
//   causal softmax attention; concat += head_out W_O; X += concat W_proj; N2 = LN(X);
//   X += gelu(N2 W1 + b1) W2 + b2;   finally logits = LN_f(X) lm_head.   (dropout OFF, Reynolds OFF)
#include "../include/Model.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

namespace refcpu {

using Vec = std::vector<double>;

inline Vec matmul(const Vec& A, int M, int K, const Tensor& W) {       // W: K x N (row-major)
    const int N = W.cols();
    Vec C((size_t)M * N, 0.0);
    for (int i = 0; i < M; ++i)
        for (int k = 0; k < K; ++k) {
            const double a = A[(size_t)i * K + k];
            for (int j = 0; j < N; ++j) C[(size_t)i * N + j] += a * (double)W.data[(size_t)k * N + j];
        }
    return C;
}

inline Vec layernorm(const Vec& X, int seq, int D, const Tensor& g, const Tensor& b) {
    Vec Y(X.size());
    for (int i = 0; i < seq; ++i) {
        double mean = 0.0, var = 0.0;
        for (int j = 0; j < D; ++j) mean += X[(size_t)i * D + j];
        mean /= D;
        for (int j = 0; j < D; ++j) { double t = X[(size_t)i * D + j] - mean; var += t * t; }
        var /= D;
        const double inv = 1.0 / std::sqrt(var + 1e-5);
        for (int j = 0; j < D; ++j)
            Y[(size_t)i * D + j] = (double)g.data[j] * (X[(size_t)i * D + j] - mean) * inv + (double)b.data[j];
    }
    return Y;
}

inline double gelu(double x) { return 0.5 * x * (1.0 + std::tanh(0.7978845608 * (x + 0.044715 * x * x * x))); }

// expmap0_kernel (ModelGPU.cu), including its norm clamp.
inline void expmap0_rows(Vec& X, int seq, int D, double curvature) {
    const double sc = std::sqrt(curvature), max_norm = 0.99 / sc;
    for (int i = 0; i < seq; ++i) {
        double sq = 0.0;
        for (int j = 0; j < D; ++j) sq += X[(size_t)i * D + j] * X[(size_t)i * D + j];
        const double norm = std::sqrt(sq + 1e-12), scaled = sc * norm;
        double factor, out_norm;
        if (scaled > 1e-7) {
            out_norm = std::tanh(std::min(scaled * 0.5, 15.0)) / sc;
            factor = out_norm / (norm + 1e-9);
        } else {
            factor = 0.5; out_norm = factor * norm;
        }
        if (out_norm >= max_norm && norm > 1e-9) factor = max_norm / (norm + 1e-9);
        for (int j = 0; j < D; ++j) X[(size_t)i * D + j] *= factor;
    }
}

inline Vec forward(const LOGOSModel& m, const std::vector<int>& tok, bool ns, double eta, double nu,
                   bool hyper = false, double curvature = 1.0) {
    const ModelConfig& c = m.cfg;
    const int seq = (int)tok.size(), D = c.d_model, H = c.num_heads, DH = D / H, V = c.vocab_size;
    Vec X((size_t)seq * D);
    for (int i = 0; i < seq; ++i) {
        int t = tok[i]; if (t < 0 || t >= V) t = 0;
        for (int j = 0; j < D; ++j)
            X[(size_t)i * D + j] = (double)m.embedding.data[(size_t)t * D + j] +
                                   (double)m.pos_embedding.data[(size_t)i * D + j];
    }
    if (hyper) expmap0_rows(X, seq, D, curvature);
    for (const auto& blk : m.layers) {
        Vec N1 = layernorm(X, seq, D, blk.ln1.gamma, blk.ln1.beta);
        Vec concat((size_t)seq * D, 0.0);
        for (int h = 0; h < H; ++h) {
            const auto& hw = blk.mha.heads[h];
            Vec Q = matmul(N1, seq, D, hw.W_Q), K = matmul(N1, seq, D, hw.W_K), Vv = matmul(N1, seq, D, hw.W_V);
            Vec Qa = Q, Vs = Vv;
            if (ns) {
                for (int i = 1; i < seq; ++i)
                    for (int d = 0; d < DH; ++d) {
                        Qa[(size_t)i * DH + d] = Q[(size_t)i * DH + d] + eta * (Q[(size_t)i * DH + d] - Q[(size_t)(i - 1) * DH + d]);
                        Vs[(size_t)i * DH + d] = (1.0 - nu) * Vv[(size_t)i * DH + d] + nu * Vv[(size_t)(i - 1) * DH + d];
                    }
            }
            Vec out((size_t)seq * DH, 0.0);
            const double scale = 1.0 / std::sqrt((double)DH);
            for (int i = 0; i < seq; ++i) {
                Vec p(i + 1);
                double mx = -1e300;
                for (int j = 0; j <= i; ++j) {
                    double s = 0.0;
                    for (int d = 0; d < DH; ++d) s += Qa[(size_t)i * DH + d] * K[(size_t)j * DH + d];
                    p[j] = s * scale; mx = std::max(mx, p[j]);
                }
                double sum = 0.0;
                for (int j = 0; j <= i; ++j) { p[j] = std::exp(p[j] - mx); sum += p[j]; }
                for (int j = 0; j <= i; ++j)
                    for (int d = 0; d < DH; ++d) out[(size_t)i * DH + d] += (p[j] / sum) * Vs[(size_t)j * DH + d];
            }
            Vec proj = matmul(out, seq, DH, hw.W_O);
            for (size_t k = 0; k < concat.size(); ++k) concat[k] += proj[k];
        }
        Vec attn = matmul(concat, seq, D, blk.mha.W_proj);
        for (size_t k = 0; k < X.size(); ++k) X[k] += attn[k];
        Vec N2 = layernorm(X, seq, D, blk.ln2.gamma, blk.ln2.beta);
        Vec Hh = matmul(N2, seq, D, blk.ffn.W1);
        const int D4 = 4 * D;
        for (int i = 0; i < seq; ++i)
            for (int j = 0; j < D4; ++j) Hh[(size_t)i * D4 + j] = gelu(Hh[(size_t)i * D4 + j] + (double)blk.ffn.b1.data[j]);
        Vec F = matmul(Hh, seq, D4, blk.ffn.W2);
        for (int i = 0; i < seq; ++i)
            for (int j = 0; j < D; ++j) X[(size_t)i * D + j] += F[(size_t)i * D + j] + (double)blk.ffn.b2.data[j];
    }
    Vec L = layernorm(X, seq, D, m.final_ln.gamma, m.final_ln.beta);
    return matmul(L, seq, D, m.lm_head);
}

// Mean over positions of F_i = CE_i - T*S_i  (same clamps as free_energy_loss_kernel).
inline double free_energy(const Vec& logits, const std::vector<int>& tg, int V, double T) {
    const int seq = (int)tg.size();
    double total = 0.0; int cnt = 0;
    for (int i = 0; i < seq; ++i) {
        const double* z = &logits[(size_t)i * V];
        double mx = z[0];
        for (int v = 1; v < V; ++v) mx = std::max(mx, z[v]);
        double sum = 0.0;
        for (int v = 0; v < V; ++v) sum += std::exp(z[v] - mx);
        double S = 0.0, ce = 0.0;
        for (int v = 0; v < V; ++v) {
            const double p = std::exp(z[v] - mx) / sum;
            if (p > 1e-12) S -= p * std::log(p);
            if (v == tg[i]) ce = -std::log(std::max(p, 1e-9));
        }
        total += ce - T * S; ++cnt;
    }
    return cnt ? total / cnt : 0.0;
}

inline double loss_F(const LOGOSModel& m, const std::vector<int>& in, const std::vector<int>& tg, double T,
                     bool ns, double eta, double nu, bool hyper = false, double curvature = 1.0) {
    return free_energy(forward(m, in, ns, eta, nu, hyper, curvature), tg, m.cfg.vocab_size, T);
}

// CPU tensor behind entry `idx` of ModelGPU::all_parameters() (same layout, see ModelGPU.cu / gt::param_name).
inline Tensor* param(LOGOSModel& m, int idx) {
    const int H = m.cfg.num_heads, L = m.cfg.num_layers, PPL = H * 4 + 9;
    if (idx == 0) return &m.embedding;
    if (idx == 1) return &m.pos_embedding;
    if (idx == 2) return &m.lm_head;
    const int last = 3 + L * PPL;
    if (idx == last)     return &m.final_ln.gamma;
    if (idx == last + 1) return &m.final_ln.beta;
    if (idx < 3 || idx > last + 1) return nullptr;
    const int l = (idx - 3) / PPL, off = (idx - 3) % PPL;
    auto& blk = m.layers[l];
    if (off < H * 4) {
        auto& hw = blk.mha.heads[off / 4];
        switch (off % 4) { case 0: return &hw.W_Q; case 1: return &hw.W_K; case 2: return &hw.W_V; default: return &hw.W_O; }
    }
    switch (off - H * 4) {
        case 0:  return &blk.mha.W_proj;
        case 1:  return &blk.ffn.W1;      case 2: return &blk.ffn.b1;
        case 3:  return &blk.ffn.W2;      case 4: return &blk.ffn.b2;
        case 5:  return &blk.ln1.gamma;   case 6: return &blk.ln1.beta;
        case 7:  return &blk.ln2.gamma;   default: return &blk.ln2.beta;
    }
}

}  // namespace refcpu
