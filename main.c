// C benchmark kernel — identical math to main.rls:
//   sum += (x > 100.0) ? x * x : 0.0   over the whole f64 column.
//
// Build: cc -O3 -march=native -o bench_c main.c
// Run:   ./bench_c data/arena_0.bin [iters] [x8]
//        x8 selects the four-accumulator intrinsics kernel (default: one accumulator)
#include <math.h>
#include <stdint.h>
#ifndef RUL_BENCH_NO_INTRINSICS
#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#elif defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#endif
#endif
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static double *load_column(const char *path, size_t *n_out) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); exit(1); }
    fseek(f, 0, SEEK_END);
    long bytes = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (bytes <= 0 || bytes % 8 != 0) { fprintf(stderr, "bad arena size\n"); exit(1); }
    double *buf = malloc((size_t)bytes);
    if (!buf) { perror("malloc"); exit(1); }
    if (fread(buf, 1, (size_t)bytes, f) != (size_t)bytes) { perror("fread"); exit(1); }
    fclose(f);
    *n_out = (size_t)bytes / 8;
    return buf;
}

#if !defined(RUL_BENCH_NO_INTRINSICS) && defined(__AVX2__)
// 4x f64 AVX2: mask = x > 100, acc += mask ? x*x : 0
static double kernel_avx2(const double *x, size_t n) {
    const __m256d thr = _mm256_set1_pd(100.0);
    __m256d acc = _mm256_setzero_pd();
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        __m256d v = _mm256_loadu_pd(x + i);
        __m256d sq = _mm256_mul_pd(v, v);
        __m256d m = _mm256_cmp_pd(v, thr, _CMP_GT_OQ);
        acc = _mm256_add_pd(acc, _mm256_and_pd(sq, m));
    }
    double tmp[4];
    _mm256_storeu_pd(tmp, acc);
    double sum = tmp[0] + tmp[1] + tmp[2] + tmp[3];
    for (; i < n; i++)
        if (x[i] > 100.0) sum += x[i] * x[i];
    return sum;
}

// Same math with four accumulators (4x 4 lanes), so adds are not serialized on one register
static double kernel_avx2_x8(const double *x, size_t n) {
    const __m256d thr = _mm256_set1_pd(100.0);
    __m256d acc[4];
    for (int k = 0; k < 4; k++) acc[k] = _mm256_setzero_pd();
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        for (int k = 0; k < 4; k++) {
            __m256d v = _mm256_loadu_pd(x + i + 4 * k);
            __m256d sq = _mm256_mul_pd(v, v);
            __m256d m = _mm256_cmp_pd(v, thr, _CMP_GT_OQ);
            acc[k] = _mm256_add_pd(acc[k], _mm256_and_pd(sq, m));
        }
    }
    double tmp[4];
    _mm256_storeu_pd(tmp, _mm256_add_pd(_mm256_add_pd(acc[0], acc[1]),
                                        _mm256_add_pd(acc[2], acc[3])));
    double sum = tmp[0] + tmp[1] + tmp[2] + tmp[3];
    for (; i < n; i++)
        if (x[i] > 100.0) sum += x[i] * x[i];
    return sum;
}
#endif

#if !defined(RUL_BENCH_NO_INTRINSICS) && (defined(__ARM_NEON) || defined(__aarch64__))
// 2x f64 NEON: mask = x > 100, acc += mask ? x*x : 0
static double kernel_neon(const double *x, size_t n) {
    const float64x2_t thr = vdupq_n_f64(100.0);
    const float64x2_t zero = vdupq_n_f64(0.0);
    float64x2_t acc = vdupq_n_f64(0.0);
    size_t i = 0;
    for (; i + 2 <= n; i += 2) {
        float64x2_t v = vld1q_f64(x + i);
        float64x2_t sq = vmulq_f64(v, v);
        uint64x2_t m = vcgtq_f64(v, thr);
        acc = vaddq_f64(acc, vbslq_f64(m, sq, zero));
    }
    double tmp[2];
    vst1q_f64(tmp, acc);
    double sum = tmp[0] + tmp[1];
    for (; i < n; i++)
        if (x[i] > 100.0) sum += x[i] * x[i];
    return sum;
}

// Same math with four accumulators (4x 2 lanes), so adds are not serialized on one register
static double kernel_neon_x8(const double *x, size_t n) {
    const float64x2_t thr = vdupq_n_f64(100.0);
    const float64x2_t zero = vdupq_n_f64(0.0);
    float64x2_t acc[4] = {zero, zero, zero, zero};
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        for (int k = 0; k < 4; k++) {
            float64x2_t v = vld1q_f64(x + i + 2 * k);
            float64x2_t sq = vmulq_f64(v, v);
            uint64x2_t m = vcgtq_f64(v, thr);
            acc[k] = vaddq_f64(acc[k], vbslq_f64(m, sq, zero));
        }
    }
    double sum = vaddvq_f64(vaddq_f64(vaddq_f64(acc[0], acc[1]), vaddq_f64(acc[2], acc[3])));
    for (; i < n; i++)
        if (x[i] > 100.0) sum += x[i] * x[i];
    return sum;
}
#endif

// Portable scalar reference (also what -O3 auto-vectorizes well)
static double kernel_scalar(const double *x, size_t n) {
    double sum = 0.0;
    for (size_t i = 0; i < n; i++)
        if (x[i] > 100.0) sum += x[i] * x[i];
    return sum;
}

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s <arena_0.bin> [iters] [x8]\n", argv[0]); return 2; }
    int iters = argc > 2 ? atoi(argv[2]) : 5;
    int x8 = argc > 3 && strcmp(argv[3], "x8") == 0;
    if (argc > 3 && !x8) { fprintf(stderr, "unknown kernel: %s\n", argv[3]); return 2; }

    double (*kernel)(const double *, size_t) = kernel_scalar;
#if !defined(RUL_BENCH_NO_INTRINSICS) && defined(__AVX2__)
    kernel = x8 ? kernel_avx2_x8 : kernel_avx2;
#elif !defined(RUL_BENCH_NO_INTRINSICS) && (defined(__ARM_NEON) || defined(__aarch64__))
    kernel = x8 ? kernel_neon_x8 : kernel_neon;
#else
    if (x8) { fprintf(stderr, "x8 needs an AVX2 or NEON intrinsics build\n"); return 2; }
#endif

    size_t n;
    double *data = load_column(argv[1], &n);

    double sum = 0.0;
    double best = 1e30;
    for (int r = 0; r < iters; r++) {
        double t0 = now_sec();
        sum = kernel(data, n);
        double dt = now_sec() - t0;
        if (dt < best) best = dt;
    }

    printf("result=%.10e n=%zu best=%.3f ms\n", sum, n, best * 1e3);
    free(data);
    return 0;
}
