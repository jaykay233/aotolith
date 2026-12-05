import re

P = "/home/bianbu/workspace/llama.cpp-omni/ggml/src/ggml-cpu/spacemit/ime2_kernels.cpp"

s = open(P).read()

# 1) The hook must not exit: a nested call returns from the check and would then
#    exit the process mid-check.
OLD_HOOK = '''    if (getenv("SPACEMIT_HP_4ROW_GEMM") != nullptr) {
        hp_4row_gemm_check();
        exit(0);
    }'''
NEW_HOOK = '''    if (getenv("SPACEMIT_HP_4ROW_GEMM") != nullptr) {
        // The check exits for the claiming thread itself; a nested call must
        // return normally instead of tearing the process down mid-check.
        hp_4row_gemm_check();
    }'''
assert OLD_HOOK in s, "hook not found"
s = s.replace(OLD_HOOK, NEW_HOOK)

# 2) The check exits once it has printed.
OLD_TAIL = '''            (bad_rows[0] | bad_rows[1] | bad_rows[2] | bad_rows[3]) ? "M4-DIFFERS" : "OK");
    fflush(stderr);
}'''
NEW_TAIL = '''            (bad_rows[0] | bad_rows[1] | bad_rows[2] | bad_rows[3]) ? "M4-DIFFERS" : "OK");
    fflush(stderr);
    exit(0);
}'''
assert OLD_TAIL in s, "tail not found"
s = s.replace(OLD_TAIL, NEW_TAIL)

open(P, "w").write(s)
print("exit moved into the check")
