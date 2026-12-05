import re

P = "/home/bianbu/workspace/llama.cpp-omni/ggml/src/ggml-cpu/spacemit/ime2_kernels.cpp"

s = open(P).read()

marks = [
    ('const size_t count_n = ntiles * 32;', 'M1_ENTER'),
    ('    // Reference: four single-row packs, four m1 calls.', 'M2_AFTER_B'),
    ('    // Four-row: per-row pack, one m4 call writing four rows at ldc = count_n.', 'M3_AFTER_REF'),
    ('    size_t bad_rows[4] = { 0, 0, 0, 0 };', 'M4_AFTER_M4'),
]

for anchor, name in marks:
    if name in s:
        continue
    assert s.count(anchor) == 1, anchor
    s = s.replace(anchor, '    fprintf(stderr, "[hp4] %s\\n");\n' % name + anchor)

open(P, "w").write(s)
print("milestones added")
