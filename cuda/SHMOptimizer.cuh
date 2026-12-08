#pragma once
// SHM (Hamiltonian + Langevin hybrid) optimizer. Shared by train_gpu.cu and tests/test_full_scale.cu,
// so the tests exercise exactly the optimizer that training uses.
#include "CublasGemm.cuh"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

static constexpr float GPU_T_MIN_FLOOR = 1e-3f;

class GPUSHMOpt {
public:
    float   lr;
    float   friction;
    float   mom_decay;
    float   temperature, T_start, T_end;
    float   alpha_H_start, alpha_H_end;
    int64_t total_steps;
    int64_t step = 0;

    float   noise_gain = 0.05f;
    int     warmup_steps = 100;  // [v40-BUG4] warmup field

    std::vector<float*> d_velocity;
    std::vector<int>    sizes;

    float alpha_H = 0.3f;
    float alpha_L = 0.7f;

    GPUSHMOpt(float lr_        = 2e-4f,
              float friction_  = 0.8f,
              float mom_decay_ = 0.7f,
              float T_s        = 0.05f,
              float T_e        = 1e-3f,
              float aH_start   = 0.3f,
              float aH_end     = 0.9f,
              int64_t steps    = 500000)
        : lr(lr_), friction(friction_), mom_decay(mom_decay_),
          temperature(T_s), T_start(T_s),
          T_end(fmaxf(T_e, GPU_T_MIN_FLOOR)),
          alpha_H_start(aH_start), alpha_H_end(aH_end),
          total_steps(steps)
    {}

    // owns device memory (d_velocity) => no copies
    GPUSHMOpt(const GPUSHMOpt&)            = delete;
    GPUSHMOpt& operator=(const GPUSHMOpt&) = delete;

    void init(const std::vector<GPUTensor*>& params) {
        for (auto* p : params) {
            float* vel;
            CUDA_CHECK(cudaMalloc(&vel, p->size * sizeof(float)));
            CUDA_CHECK(cudaMemset(vel, 0, p->size * sizeof(float)));
            d_velocity.push_back(vel);
            sizes.push_back(p->size);
        }
    }

    void anneal() {
        float r = total_steps > 0
            ? std::min(1.0f, (float)step / (float)total_steps) : 1.0f;
        float c = 0.5f * (1.0f + cosf(3.14159265f * r));

        temperature = fmaxf(GPU_T_MIN_FLOOR, T_end + (T_start - T_end) * c);

        alpha_H = alpha_H_start + (alpha_H_end - alpha_H_start) * (1.0f - c);
        alpha_L = 1.0f - alpha_H;
    }

    void update(const std::vector<GPUTensor*>& params,
                const std::vector<GPUTensor*>& grads,
                float scale = 1.0f)
    {
        anneal();

        // [v40-BUG4] warmup: LR rises linearly for the first warmup_steps
        float warmup_scale = (warmup_steps > 0 && step < (int64_t)warmup_steps)
            ? (float)(step + 1) / (float)warmup_steps
            : 1.0f;
        float lr_scaled   = lr * scale * warmup_scale;
        float noise_scale = noise_gain * sqrtf(friction * temperature * lr_scaled * alpha_L);

        for (int i = 0; i < (int)params.size(); ++i) {
            int sz = params[i]->size;
            shm_hybrid_kernel<<<(sz+255)/256, 256>>>(
                params[i]->data,
                d_velocity[i],
                grads[i]->data,
                lr_scaled,
                mom_decay,
                friction,
                alpha_H,
                alpha_L,
                noise_scale,
                (unsigned int)((step * 2654435769LL + i * 1234567LL) & 0xFFFFFFFFLL),
                sz);
        }
        CUDA_KERNEL_CHECK();
        ++step;
    }

    void get_state(float& out_T, float& out_aH, float& out_aL) const {
        out_T  = temperature;
        out_aH = alpha_H;
        out_aL = alpha_L;
    }

    ~GPUSHMOpt() { for (auto* v : d_velocity) cudaFree(v); }
};
