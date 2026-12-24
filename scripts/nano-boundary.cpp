// Weight-free cross-check for prefill_boundary --export. This exercises
// ordered products, not the gfx90a Triton implementation or the exponential.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#ifdef __HIPCC__
#include <hip/hip_runtime.h>
#define BOTH __host__ __device__
#else
#define BOTH
#endif

constexpr int heads = 16, dim = 256;

BOTH float product(const float *q, const float *kv, const float *prob,
                   int n, int h, int col, bool score) {
    if (score && col >= n) return 0;
    int full = (score ? n : dim) / 8 * 8;
    bool edge = (h < 6 && col < 8) ||
                (h / 6 == (full / 8) % 2 && col >= full - 8);
    bool paired = n <= 256 && col < full && (h >= 12 || (full >= 16 && edge));
    int steps = score ? dim : n;
    float a = 0, b = 0;
    for (int j = 0; j < steps; ++j) {
        float x = score ? q[j] : prob[j];
        float y = score ? kv[col * 512 + j] : kv[j * 512 + dim + col];
        float &sum = paired && j < steps / 8 * 8 && j % 2 ? b : a;
        sum = fmaf(x, y, sum);
    }
    return (a + b) * (score ? 0.0625f : 1.0f);
}

#ifdef __HIPCC__
__global__ void evaluate(const float *data, float *out, int width, int n, bool score) {
    int h = blockIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    auto kv = data + heads * dim;
    auto prob = kv + width * 512;
    out[h * (score ? width : dim) + col] =
        product(data + h * dim, kv, prob + h * width, n, h, col, score);
}

void check(hipError_t status) {
    if (status != hipSuccess) {
        fprintf(stderr, "%s\n", hipGetErrorString(status));
        exit(1);
    }
}
#endif

void read_exact(FILE *in, void *data, size_t bytes) {
    if (fread(data, 1, bytes, in) != bytes) {
        fprintf(stderr, "Incomplete CPU fixture\n");
        exit(1);
    }
}

int main(int argc, char **argv) {
    if (argc != 2) return 2;
    FILE *in = fopen(argv[1], "rb");
    if (!in) return 2;
    constexpr int capacity = heads * dim + 512 * (512 + heads);
    std::vector<float> data(capacity), out(heads * 512);
#ifdef __HIPCC__
    hipDeviceProp_t props{};
    check(hipGetDeviceProperties(&props, 0));
    printf("%s %s\n", props.name, props.gcnArchName);
    float *input, *output;
    check(hipMalloc(&input, capacity * sizeof(float)));
    check(hipMalloc(&output, out.size() * sizeof(float)));
#endif
    for (const char *order : {"A", "B", "AB", "BA"}) {
        int width = strcmp(order, "A") == 0 ? 256 : 512;
        int rows = strlen(order) == 1 ? 17 : 19;
        int lengths[19];
        read_exact(in, lengths, rows * sizeof(int));
        int query = heads * dim, cache = width * 512, scores = heads * width;
        std::vector<float> q(rows * query), kv(rows * cache), s(rows * scores),
            p(rows * scores), mix(rows * query);
        for (auto tensor : {&q, &kv, &s, &p, &mix})
            read_exact(in, tensor->data(), tensor->size() * sizeof(float));
        for (int i = 0; i < rows; ++i) {
            int length = i < 9 * int(strlen(order)) ? 248 + i % 9 + (order[i / 9] == 'B') : 0;
            if (lengths[i] != length) return 1;
            auto k = data.data() + query;
            auto probs = k + cache;
            memcpy(data.data(), &q[i * query], query * sizeof(float));
            memcpy(k, &kv[i * cache], cache * sizeof(float));
            memcpy(probs, &p[i * scores], scores * sizeof(float));
#ifdef __HIPCC__
            check(hipMemcpy(input, data.data(), (query + cache + scores) * sizeof(float), hipMemcpyHostToDevice));
#endif
            for (bool score : {true, false}) {
                int cols = score ? width : dim;
                auto expected = score ? &s[i * scores] : &mix[i * query];
#ifdef __HIPCC__
                evaluate<<<dim3(cols / 64, heads), 64>>>(input, output, width, length, score);
                check(hipGetLastError());
                check(hipMemcpy(out.data(), output, heads * cols * sizeof(float), hipMemcpyDeviceToHost));
#else
                for (int h = 0; h < heads; ++h)
                    for (int c = 0; c < cols; ++c)
                        out[h * cols + c] = product(&data[h * dim], k, probs + h * width, length, h, c, score);
#endif
                for (int j = 0; j < heads * cols; ++j)
                    if (!std::isfinite(out[j]) || memcmp(&out[j], expected + j, sizeof(float))) {
                        fprintf(stderr, "%s row %d %s word %d got %a expected %a\n",
                            order, i, score ? "score" : "mix", j, out[j], expected[j]);
                        return 1;
                    }
            }
        }
        printf("%s %d scores and %d mix words matched\n", order, rows * scores, rows * query);
    }
#ifdef __HIPCC__
    check(hipFree(input));
    check(hipFree(output));
#endif
    if (fgetc(in) != EOF || ferror(in)) return 1;
    fclose(in);
}
