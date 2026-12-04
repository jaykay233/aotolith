#!/usr/bin/env python3
"""Restore the two SpacemiT tensor-trait entry points.

A `git checkout` of `spacemit/ime.cpp` removed working-tree-only code, which is
the same failure mode as section 23.3. The two symbols the build now misses are
declared in `spacemit/ime.h` and called from `ggml-cpu.cpp`:

    ggml_backend_cpu_riscv64_spacemit_supports_tensor   is there a repacked
        kernel for this tensor (the model loader uses it to decide whether the
        weights may live on the SpacemiT buffer)
    ggml_backend_cpu_riscv64_spacemit_attach_traits     attach the repack traits
        to a tensor whose contents are written at runtime by preadv (LES
        experts), returning whether it succeeded

Both are the trait lookup plus, for the second, the same assignment the buffer's
`init_tensor` already performs: `tensor->extra = get_optimal_repack_type(...)`.
The shape and type conditions live entirely in that lookup, so routing both
through it reproduces the previous behaviour.

Usage: restore_trait_hooks.py [--revert]
"""
import sys

SRC = "/home/bianbu/workspace/llama.cpp-omni/ggml/src/ggml-cpu/spacemit/ime.cpp"

ANCHOR = "static enum ggml_status ggml_backend_riscv64_spacemit_buffer_init_tensor(ggml_backend_buffer_t buffer,\n"

CODE = """// Entry points used by ggml-cpu.cpp when it decides where weights may live and
// when it attaches traits to tensors filled at runtime (LES experts). Both are a
// lookup in the same table the buffer's init_tensor uses, so the conditions on
// type and shape stay in one place.
extern "C" bool ggml_backend_cpu_riscv64_spacemit_supports_tensor(const struct ggml_tensor * t) {
    return ggml_riscv64_spacemit_get_optimal_repack_type(t) != nullptr;
}

extern "C" bool ggml_backend_cpu_riscv64_spacemit_attach_traits(struct ggml_tensor * t) {
    const ggml::cpu::tensor_traits * traits = ggml_riscv64_spacemit_get_optimal_repack_type(t);
    if (traits == nullptr) {
        return false;
    }
    t->extra = (void *) const_cast<ggml::cpu::tensor_traits *>(traits);
    return true;
}

"""


def main():
    src = open(SRC).read()

    if "--revert" in sys.argv:
        if CODE not in src:
            print("not applied")
            return 0
        src = src.replace(CODE, "", 1)
        open(SRC, "w").write(src)
        print("reverted")
        return 0

    if CODE in src:
        print("already applied")
        return 0
    if src.count(ANCHOR) != 1:
        print("anchor count %d" % src.count(ANCHOR))
        return 1

    src = src.replace(ANCHOR, CODE + ANCHOR, 1)
    open(SRC, "w").write(src)
    print("trait hooks restored")
    return 0


sys.exit(main())
