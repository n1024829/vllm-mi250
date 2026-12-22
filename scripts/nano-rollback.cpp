// Isolate depth-one GDP snapshot selection. Synthetic one-hot keys allow
// independent updates for each coordinate of the 24 x 64 x 128 FP32 state.
// Compile with -ffp-contract=off on both host and device.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#ifdef __HIPCC__
#include <hip/hip_runtime.h>
#define HD __host__ __device__
static void check(hipError_t rc) {
    if (rc != hipSuccess) {
        std::fprintf(stderr, "%s\n", hipGetErrorString(rc));
        std::exit(2);
    }
}
#else
#define HD
#endif

constexpr int length = 4096, rows = 24 * 64, width = 128, elements = rows * width;

HD static bool reject(int pos) {
    // Long acceptance runs, rejection bursts around page boundaries, mixed windows.
    return pos % 64 >= 60 || pos % 64 < 4 || (pos / 64 % 2 && pos % 7 < 3);
}

HD static float raw(int row, int pos) {
    if (pos < 0) return 0;
    return float(((row * 13 + pos * 37) & 127) - 64) / 64;
}

HD static int key(int pos, int j) { return (pos * 17 + j * 29) & 127; }

HD static uint32_t record(uint32_t hash, float x) {
    return (hash ^ __builtin_bit_cast(uint32_t, x)) * 16777619u;
}

// Clean CPU oracle consumes each committed token once without scratch slots.
static void serial(uint32_t *out) {
    for (int r = 0; r < rows; ++r) {
        float state[width] = {};
        uint32_t *hash = out + r * width;
        for (int i = 0; i < length; ++i) {
            float v = (raw(r,i-3) + raw(r,i-2) + raw(r,i-1) + raw(r,i)) * 0.25f;
            for (float &x : state) x *= 0.99609375f;
            for (int j = 0; j < 3; ++j) {
                float &x = state[key(i,j)];
                x += 0.5f * (v - x);
            }
            for (int k = 0; k < width; ++k) hash[k] = record(hash[k], state[k]);
        }
    }
}

HD static uint32_t replay(int lane, bool corrupt) {
    int row = lane / width, col = lane % width;
    float memory[2] = {}, conv[4] = {};
    int incoming = 1;
    uint32_t hash = 0;
    for (int i = 0; i < length;) {
        int off = incoming - 1;
        if (corrupt && i == 2048) off = 1;  // deliberately consume a poisoned rejection
        float x = memory[off];
        float a = conv[off], b = conv[off+1], c = conv[off+2];
        int n = i == length - 1 ? 1 : 2;
        int used = reject(i) ? 1 : n;
        for (int j = 0; j < n; ++j) {
            int token = i + j + (j >= used ? 11 : 0);
            float d = raw(row, token);
            float v = (a + b + c + d) * 0.25f;
            x *= 0.99609375f;
            for (int t = 0; t < 3; ++t)
                if (col == key(token,t)) x += 0.5f * (v - x);
            memory[j] = x;
            if (j == 0) {
                conv[0] = b;
                conv[1] = c;
                conv[2] = d;
            } else {
                conv[3] = d;
            }
            if (j < used) hash = record(hash, x);
            a = b;
            b = c;
            c = d;
        }
        if (used < n) memory[1] = conv[3] = 99.0f;
        incoming = used;
        i += used;
    }
    return hash;
}

#ifdef __HIPCC__
__global__ void run(uint32_t *out, bool corrupt) {
    int lane = blockDim.x * blockIdx.x + threadIdx.x;
    out[lane] = replay(lane, corrupt);
}
#endif

int main() {
    std::vector<uint32_t> expected(elements), actual(elements);
    serial(expected.data());
    int hits = 0, misses = 0;
    for (int i = 0; i < length - 1;) {
        if (reject(i)) { ++misses; ++i; }
        else { ++hits; i += 2; }
    }
    std::printf("rows=%d accepted=%d resumed=%d coordinates=%d\n", length, hits, misses, elements);
#ifdef __HIPCC__
    hipDeviceProp_t device{};
    check(hipGetDeviceProperties(&device, 0));
    std::printf("%s %s\n", device.name, device.gcnArchName);
    uint32_t *buf;
    check(hipMalloc(&buf, elements * sizeof(uint32_t)));
#endif
    for (bool corrupt : {false, true}) {
#ifdef __HIPCC__
        run<<<elements / 256, 256>>>(buf, corrupt);
        check(hipGetLastError());
        check(hipMemcpy(actual.data(), buf, elements * sizeof(uint32_t), hipMemcpyDeviceToHost));
#else
        for (int i = 0; i < elements; ++i) actual[i] = replay(i, corrupt);
#endif
        int mismatches = 0;
        for (int i = 0; i < elements; ++i) mismatches += actual[i] != expected[i];
        std::printf("corrupt=%d mismatches=%d\n", int(corrupt), mismatches);
        if ((mismatches != 0) != corrupt) return 1;
    }
#ifdef __HIPCC__
    check(hipFree(buf));
#endif
}
