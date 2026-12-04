ROOT = "/home/bianbu/workspace/llama.cpp-omni"
p = ROOT + "/ggml/src/ggml-cpu/CMakeLists.txt"

BLOCK = ("            # Only this kernel needs contraction off: it must reproduce the\n"
         "            # generic loop's mul-then-add order bit for bit. Applying the flag to\n"
         "            # the whole of ops.cpp would change every other operator.\n"
         '            set_source_files_properties(ggml-cpu/spacemit/ssm_conv_rvv.cpp\n'
         '                PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")\n')

s = open(p).read()
n = s.count(BLOCK)
if n > 1:
    s = s.replace(BLOCK * n, BLOCK, 1)
open(p, "w").write(s)
print("blocks before %d, after %d" % (n, s.count(BLOCK)))
