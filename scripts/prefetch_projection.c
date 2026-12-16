/* CPU-only Mini experiment. Compile this translation unit on its own so the
 * control and the reuse path are built with exactly the same flags. */
#include "dspark_projection.c"

/* Groups of 2 or 4 share each unpack. Keep every lane's accumulation order. */
static inline void group_rows(const uint8_t *weights, const uint8_t *scales,
                              const float *values, const float *table, float *out,
                              int rows, int n, int nv, int begin, int end,
                              int expert, const int *routes, int count) {
    const float *x[4];
    float *y[4];
    for (int t = 0; t < count; ++t) {
        x[t] = values + (int64_t)routes[t]*n;
        y[t] = out + (int64_t)routes[t]*rows;
    }
    const __m128i code = _mm_setr_epi8(0,1,2,3,4,6,8,12,0,-1,-2,-3,-4,-6,-8,-12);
    for (int i = begin; i < end; ++i) {
        int64_t offset = (int64_t)expert*rows + i;
        const uint8_t *w = weights + offset*(nv ? n/2 : n);
        const uint8_t *s = scales + offset*(nv ? n/16 : n/32);
        if (count == 1) {
            y[0][i] = nv ? nv_row(w, s, x[0], table, n) : mx_row(w, s, x[0], table, n);
            continue;
        }
        __m256 a[4] = {0}, b[4] = {0};
        if (nv) {
            for (int j = 0; j < n; j += 16) {
                __m128i pack = _mm_loadl_epi64((const __m128i *)(w + j/2));
                __m128i idx = _mm_unpacklo_epi8(pack, _mm_srli_epi16(pack, 4));
                __m128i q = _mm_shuffle_epi8(code, _mm_and_si128(_mm_set1_epi8(15), idx));
                __m256 scale = _mm256_set1_ps(table[s[j/16]]);
                __m256 lo = _mm256_mul_ps(scale, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q)));
                __m256 hi = _mm256_mul_ps(scale, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q,8))));
                for (int t = 0; t < count; ++t) {
                    a[t] = _mm256_fmadd_ps(lo, _mm256_loadu_ps(x[t]+j), a[t]);
                    b[t] = _mm256_fmadd_ps(hi, _mm256_loadu_ps(x[t]+j+8), b[t]);
                }
            }
        } else {
            for (int j = 0; j < n; j += 32) {
                const float *lut = table + 256*s[j/32];
                for (int k = 0; k < 32; k += 8) {
                    __m128i bytes = _mm_loadl_epi64((const __m128i *)(w+j+k));
                    __m256 vals = _mm256_i32gather_ps(lut, _mm256_cvtepu8_epi32(bytes), 4);
                    for (int t = 0; t < count; ++t)
                        a[t] = _mm256_fmadd_ps(vals, _mm256_loadu_ps(x[t]+j+k), a[t]);
                }
            }
        }
        for (int t = 0; t < count; ++t)
            y[t][i] = reduce8(nv ? _mm256_add_ps(a[t], b[t]) : a[t]);
    }
}

/* Each worker owns disjoint output columns across every expert. Bounded
 * pending lists avoid a sort, a heap allocation and any activation copies. */
EXPORT void projection_reuse(const uint8_t *weights, const uint8_t *scales,
                             const int64_t *ids, const float *values, const float *table,
                             float *out, int rows, int n, int nv, int routes, int begin, int end) {
    int pending[128][4];
    volatile unsigned char used[128];
    for (int e = 0; e < 128; ++e) used[e] = 0;
    for (int r = 0; r < routes; ++r) {
        if ((uint64_t)ids[r] >= 128) return;
        int e = (int)ids[r];
        int slot = used[e];
        pending[e][slot] = r;
        used[e] = (slot + 1) % 4;
        if (slot == 3)
            group_rows(weights, scales, values, table, out, rows, n, nv, begin, end, e, pending[e], 4);
    }
    for (int e = 0; e < 128; ++e) {
        int left = used[e];
        if (left >= 2)
            group_rows(weights, scales, values, table, out, rows, n, nv, begin, end, e, pending[e], 2);
        if (left & 1)
            group_rows(weights, scales, values, table, out, rows, n, nv, begin, end, e, pending[e]+left-1, 1);
    }
}
