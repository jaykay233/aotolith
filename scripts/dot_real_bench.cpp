// Is the real ggml_vec_dot_f32 slower than an identical local copy?
//
// gdn_loop_bench.cpp measured 59 ns for a locally compiled copy of the riscv
// m8 dot while the same call inside GATED_DELTA_NET costs 180 ns. Either the
// built function differs from the copy, or something around the call site in
// ops.cpp does. This links the real libggml-cpu.so and calls the real symbol,
// so only the compilation unit differs from the copy.
//
// Build: g++ -O3 -march=rv64gcv_zfh -ffp-contract=off dot_real_bench.cpp \
//          -L/path/to/build-smt/bin -lggml-cpu -Wl,-rpath,/path/to/build-smt/bin
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <ctime>

extern "C" void ggml_vec_dot_f32(int n, float * s, size_t bs, const float * x, size_t bx,
                                 const float * y, size_t by, int nrc);

static inline double now_ns() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double) ts.tv_sec * 1e9 + (double) ts.tv_nsec;
}

int main() {
    static float state[128 * 128];
    static float k[128], q[128], out[128];
    for (int i = 0; i < 128 * 128; ++i) state[i] = 0.001f * (float) (i % 997);
    for (int i = 0; i < 128; ++i) {
        k[i] = 0.01f * (float) i;
        q[i] = 0.02f * (float) i;
    }

    const int REPS = 200000;

    // 1. real symbol, hot buffers.
    double t0 = now_ns();
    float acc = 0.0f;
    for (int r = 0; r < REPS; ++r) {
        float sum = 0.0f;
        ggml_vec_dot_f32(128, &sum, 0, k, 0, q, 0, 1);
        acc += sum;
    }
    double t1 = now_ns();
    printf("real dot hot     %7.1f ns/call  (acc %g)\n", (t1 - t0) / REPS, acc);

    // 2. real symbol over the state rows, same shape as the op.
    const int ROWS = 4000;
    t0 = now_ns();
    acc = 0.0f;
    for (int r = 0; r < ROWS; ++r) {
        for (int j = 0; j < 128; ++j) {
            float sum = 0.0f;
            ggml_vec_dot_f32(128, &sum, 0, &state[j * 128], 0, k, 0, 1);
            acc += sum;
        }
    }
    t1 = now_ns();
    printf("real dot rows    %7.1f ns/call  (acc %g)\n", (t1 - t0) / (ROWS * 128), acc);

    // 3. same but through a function pointer, to price the call itself.
    void (*fn)(int, float *, size_t, const float *, size_t, const float *, size_t, int) =
        ggml_vec_dot_f32;
    t0 = now_ns();
    for (int r = 0; r < REPS; ++r) {
        float sum = 0.0f;
        fn(128, &sum, 0, k, 0, q, 0, 1);
        acc += sum;
    }
    t1 = now_ns();
    printf("real dot indirect%7.1f ns/call\n", (t1 - t0) / REPS);

    return 0;
}
