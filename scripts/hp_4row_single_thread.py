import re

P = "/home/bianbu/workspace/llama.cpp-omni/ggml/src/ggml-cpu/spacemit/ime2_kernels.cpp"

s = open(P).read()

OLD_HEAD = '''    // The check calls gemm_kernel_i8i4_hp, which re-enters this hook; without a
    // guard the recursion is infinite and overflows the stack.
    static bool in_check = false;
    fprintf(stderr, "[hp-4row] gemm check ENTER in_check=%d\\n", (int) in_check);
    fflush(stderr);
    if (in_check) {
        return;
    }
    struct guard {
        bool * f;
        explicit guard(bool * p) : f(p) { *f = true; }
        ~guard() { *f = false; }
    } g(&in_check);
'''

NEW_HEAD = '''    // The check calls gemm_kernel_i8i4_hp, which re-enters this hook, so the
    // thread already inside the check just returns. Only the first entrant does
    // the work: the other threads must not reach the exit(0) that follows it.
    static thread_local bool in_check = false;
    static std::atomic<int> claimed { 0 };
    if (in_check) {
        return;
    }
    if (claimed.exchange(1) != 0) {
        // Another thread is running the check and will exit the process.
        return;
    }
    struct guard {
        bool * f;
        explicit guard(bool * p) : f(p) { *f = true; }
        ~guard() { *f = false; }
    } g(&in_check);
'''

assert OLD_HEAD in s, "head not found"
s = s.replace(OLD_HEAD, NEW_HEAD)

# include <atomic>
if "#include <atomic>" not in s:
    s = s.replace("#include <stdexcept>", "#include <atomic>\n#include <stdexcept>", 1)

open(P, "w").write(s)
print("single-threaded guard installed")
