// Single-channel sensitivity test for Mini's three live 64-key tiles.
// Compile with g++ for CPU only or hipcc for a paired host/device check.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#ifdef __HIPCC__
#include <hip/hip_runtime.h>
#define BOTH __host__ __device__
#else
#define BOTH
#endif

BOTH float bf16(float x) {
    uint32_t u = __builtin_bit_cast(uint32_t, x);
    u = (u + 0x7fffU + ((u >> 16) & 1U)) & 0xffff0000U;
    return __builtin_bit_cast(float, u);
}

// The denominator always uses FP32. Change only the reference maximum
// used before the probability cast, then restore a common scale.
BOTH float channel(int n, unsigned seed, bool local, bool cast, bool flat) {
    float numerator = 0, denominator = 0;
    for (int base = 0; base < n; base += 64) {
        // Synthetic log2 scores, with a known maximum at each tile start.
        float peak = flat ? 0.f : -float(base / 64) * 1.375f;
        float ref = local ? peak : 0.f;
        float part = 0, mass = 0;
        for (int i = base; i < n && i < base + 64; ++i) {
            seed = 1664525U * seed + 1013904223U;
            float score = peak - (i == base ? 0.f : float(seed >> 24) / 32.f);
            float value = float(int((seed >> 8) & 255) - 128) / 64.f;
            float p = exp2f(score - ref);
            mass += p;
            part += (cast ? bf16(p) : p) * value;
        }
        numerator += part * exp2f(ref);
        denominator += mass * exp2f(ref);
    }
    return numerator / denominator;
}

struct Sample {
    float running, local, fp32_gap, flat_gap;
};

constexpr int rows = 1024;
constexpr int count = 3 * rows;

BOTH Sample sample(int i) {
    int n = i < rows ? 129 : (i < 2 * rows ? 132 : 133);
    unsigned seed = 1 + i % rows;
    return {bf16(channel(n, seed, false, true, false)),
            bf16(channel(n, seed, true, true, false)),
            fabsf(channel(n, seed, false, false, false) - channel(n, seed, true, false, false)),
            fabsf(channel(n, seed, false, true, true) - channel(n, seed, true, true, true))};
}

#ifdef __HIPCC__
__global__ void run(Sample *out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) out[i] = sample(i);
}
void check(hipError_t status) {
    if (status != hipSuccess) {
        fprintf(stderr, "%s\n", hipGetErrorString(status));
        exit(1);
    }
}
#endif

int main() {
    Sample results[count];
#ifdef __HIPCC__
    hipDeviceProp_t props{};
    check(hipGetDeviceProperties(&props, 0));
    printf("%s %s\n", props.name, props.gcnArchName);
    Sample *device = nullptr;
    check(hipMalloc(&device, sizeof(results)));
    run<<<count / 128, 128>>>(device);
    check(hipGetLastError());
    check(hipMemcpy(results, device, sizeof(results), hipMemcpyDeviceToHost));
    check(hipFree(device));
#else
    for (int i = 0; i < count; ++i) results[i] = sample(i);
#endif
    for (int start = 0; start < count; start += rows) {
        int changed = 0, host_diff = 0;
        float gap = 0;
        for (int i = start; i < start + rows; ++i) {
            Sample x = results[i], host = sample(i);
            if (!std::isfinite(x.local) || !std::isfinite(x.running) ||
                !(x.fp32_gap <= 0.000002f) || x.flat_gap != 0) return 1;
            changed += x.local != x.running;
            host_diff += x.local != host.local || x.running != host.running;
            gap = fmaxf(gap, x.fp32_gap);
        }
        printf("position=%d changed=%d/%d fp32_max=%g host_disagreements=%d\n",
               start == 0 ? 2 : (start == rows ? 5 : 6), changed, rows, gap, host_diff);
        if (!changed || host_diff) return 1;
    }
}
