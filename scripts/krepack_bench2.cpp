// Is the blocked K repack faster than the scalar loop at the real layout?
//
// Two things this settles, both of which an earlier version of this file got
// wrong:
//
//   - the key stride in the tiled FA loop is nbk1 = DK * n_head_kv * 2 = 4096
//     bytes, not 512. One key's 512-byte row occupies the first eighth of its
//     own page.
//   - a single tile is 258 KB and stays in L2, so timing one tile repeatedly
//     measures L2. The op visits every key once per q tile, so the working set
//     is nek1 * 4096 bytes. This walks all keys in tiles, per pass.
//
// Build: g++ -O3 -march=rv64gcv_zfh_zvfh -ffp-contract=off krepack_bench2.cpp
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <ctime>

#include <riscv_vector.h>

static inline double now_ms() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e3 + ts.tv_nsec / 1e6;
}

static void k_repack_scalar(const uint16_t * k_row0, long row_stride_bytes, long dk, int kv_tile,
                            int kv_tile_sz, float * dst) {
    for (int tk = 0; tk < kv_tile; tk++) {
        const uint16_t * row = (const uint16_t *) ((const char *) k_row0 + tk * row_stride_bytes);
        for (long j = 0; j < dk; j++) {
            _Float16 h;
            memcpy(&h, &row[j], 2);
            dst[j * kv_tile_sz + tk] = (float) h;
        }
    }
}

static void k_repack_blocked(const uint16_t * k_row0, long row_stride_bytes, long dk, int kv_tile,
                             int kv_tile_sz, float * dst) {
    const ptrdiff_t kstride = (ptrdiff_t) row_stride_bytes;
    const long      dstride = kv_tile_sz;

    long d0 = 0;
    while (d0 < dk) {
        const long ncol = (dk - d0 < 32) ? (dk - d0) : 32;
        for (long j = 0; j < ncol; ++j) {
            const char * src = (const char *) k_row0 + (d0 + j) * (long) sizeof(uint16_t);
            float *      out = dst + (d0 + j) * dstride;
            int tk = 0;
            while (tk < kv_tile) {
                const size_t vl = __riscv_vsetvl_e32m4((size_t) (kv_tile - tk));
                const vfloat16m2_t h = __riscv_vlse16_v_f16m2(
                        (const _Float16 *) (src + tk * kstride), kstride, vl);
                __riscv_vse32_v_f32m4(out + tk, __riscv_vfwcvt_f_f_v_f32m4(h, vl), vl);
                tk += (int) vl;
            }
        }
        d0 += ncol;
    }
}

typedef void (*repack_fn)(const uint16_t *, long, long, int, int, float *);

static void one_pass(repack_fn fn, const uint16_t * k, long hw_per_key, long dk, int kv_tile,
                     int kv_tile_sz, long ntile, float * a) {
    for (long t = 0; t < ntile; ++t) {
        fn(k + t * kv_tile * hw_per_key, hw_per_key * 2, dk, kv_tile, kv_tile_sz, a);
    }
}

int main() {
    const long dk         = 256;
    const int  kv_tile    = 64;
    const int  kv_tile_sz = 64;
    const long stride     = 4096; // nbk1 = DK * n_head_kv * 2, in bytes
    const long n_keys     = 4096; // one 4k context
    const int  passes     = 32;
    const long ntile      = n_keys / kv_tile;
    const long hw_per_key = stride / 2;

    const long words = n_keys * hw_per_key;
    uint16_t * k = new uint16_t[words];
    for (long i = 0; i < words; ++i) {
        const _Float16 h = (_Float16) (0.001f * (float) (i % 8191));
        memcpy(&k[i], &h, 2);
    }
    float * a = new float[kv_tile_sz * dk];
    float * b = new float[kv_tile_sz * dk];

    k_repack_scalar(k, stride, dk, kv_tile, kv_tile_sz, a);
    k_repack_blocked(k, stride, dk, kv_tile, kv_tile_sz, b);
    printf("identical: %s\n", memcmp(a, b, sizeof(float) * kv_tile_sz * dk) == 0 ? "yes" : "NO");

    double bs = 1e9, bb = 1e9;
    for (int r = 0; r < 3; ++r) {
        double t0 = now_ms();
        for (int p = 0; p < passes; ++p)
            one_pass(k_repack_scalar, k, hw_per_key, dk, kv_tile, kv_tile_sz, ntile, a);
        double t1 = now_ms();
        for (int p = 0; p < passes; ++p)
            one_pass(k_repack_blocked, k, hw_per_key, dk, kv_tile, kv_tile_sz, ntile, b);
        double t2 = now_ms();
        if (t1 - t0 < bs) bs = t1 - t0;
        if (t2 - t1 < bb) bb = t2 - t1;
    }

    const double per_tile = 1e3 / (double) ntile;
    printf("working set %.1f MB, %ld keys, %ld tiles/pass\n",
           (double) words * 2 / 1e6, n_keys, ntile);
    printf("scalar  %8.2f us/tile\n", bs * per_tile / passes);
    printf("blocked %8.2f us/tile\n", bb * per_tile / passes);
    printf("blocked/scalar %.2fx\n", bs / bb);
    return 0;
}
