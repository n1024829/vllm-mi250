/* Optional CPU accelerator for the offline Mini trajectory study.
 * Inputs have already passed the reference activation rounding. Each task
 * computes whole rows for disjoint routes. No checkpoint data is modified.
 */
#include <immintrin.h>
#include <stdint.h>

#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT __attribute__((visibility("default")))
#endif

static inline float reduce8(__m256 v) {
    __m128 x = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    x = _mm_add_ps(x, _mm_movehl_ps(x, x));
    return _mm_cvtss_f32(_mm_add_ss(x, _mm_shuffle_ps(x, x, 1)));
}

/* Signed twice-E2M1 fits in a byte. Every product with the finite E4M3
 * block scale is exactly representable in half precision. */
static inline float nv_row(const uint8_t *w, const uint8_t *s, const float *x,
                           const float *half_scale, int n) {
    const __m128i code = _mm_setr_epi8(0,1,2,3,4,6,8,12,0,-1,-2,-3,-4,-6,-8,-12);
    const __m128i mask = _mm_set1_epi8(15);
    __m256 a = _mm256_setzero_ps(), b = a;
    for (int j = 0; j < n; j += 16) {
        __m128i pack = _mm_loadl_epi64((const __m128i *)(w + j/2));
        __m128i idx = _mm_and_si128(mask, _mm_unpacklo_epi8(pack, _mm_srli_epi16(pack, 4)));
        __m128i q = _mm_shuffle_epi8(code, idx);
        __m256 scale = _mm256_set1_ps(half_scale[s[j/16]]);
        __m256 lo = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q));
        __m256 hi = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q, 8)));
        a = _mm256_fmadd_ps(_mm256_mul_ps(lo, scale), _mm256_loadu_ps(x+j), a);
        b = _mm256_fmadd_ps(_mm256_mul_ps(hi, scale), _mm256_loadu_ps(x+j+8), b);
    }
    return reduce8(_mm256_add_ps(a, b));
}

static inline float mx_row(const uint8_t *w, const uint8_t *s, const float *x,
                           const float *table, int n) {
    __m256 a = _mm256_setzero_ps();
    for (int j = 0; j < n; j += 32) {
        const float *lut = table + 256 * s[j/32];
        for (int k = 0; k < 32; k += 8) {
            __m128i bytes = _mm_loadl_epi64((const __m128i *)(w + j + k));
            __m256 vals = _mm256_i32gather_ps(lut, _mm256_cvtepu8_epi32(bytes), 4);
            a = _mm256_fmadd_ps(vals, _mm256_loadu_ps(x+j+k), a);
        }
    }
    return reduce8(a);
}

EXPORT void projection(const uint8_t *weights, const uint8_t *scales,
                       const int64_t *ids, const float *values, const float *table,
                       float *out, int rows, int n, int nv, int begin, int end) {
    for (int t = begin; t < end; t++) {
        int route = t / rows;
        int64_t row = ids[route] * rows + t % rows;
        const float *x = values + (int64_t)route*n;
        if (nv)
            out[t] = nv_row(weights + row*(n/2), scales + row*(n/16), x, table, n);
        else
            out[t] = mx_row(weights + row*n, scales + row*(n/32), x, table, n);
    }
}
