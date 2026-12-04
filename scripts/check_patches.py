import sys

ROOT = "/home/bianbu/workspace/llama.cpp-omni"
cmake = ROOT + "/ggml/src/ggml-cpu/CMakeLists.txt"
ops = ROOT + "/ggml/src/ggml-cpu/ops.cpp"

s = open(cmake).read()
src = "                ggml-cpu/spacemit/ssm_conv_rvv.cpp\n"
prop = ('            set_source_files_properties(ggml-cpu/spacemit/ssm_conv_rvv.cpp\n'
        '                PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")\n')
while s.count(src + src):
    s = s.replace(src + src, src, 1)
while s.count(prop + prop):
    s = s.replace(prop + prop, prop, 1)
open(cmake, "w").write(s)
print("cmake: ssm src entries = %d, ffp-contract blocks = %d" % (s.count(src), s.count(prop)))

o = open(ops).read()
for name, needle in (
        ("SSM_CONV nc4 dispatch", "ssm_conv_nc4(s, c, x, ir, ncs)"),
        ("FA mask tile", "fa_mask_tile("),
        ("FA v row pack", "fa_f16_to_f32_row("),
        ("PAD dim-1 rows", "Dim-1 padding only"),
):
    print("%-24s %d" % (name, o.count(needle)))
