"""Cut the delta-net conv CONCAT from 293 us to a memory-bound copy.

Measured (FINDINGS 98): `CONCAT 3x8192 -> 4x8192` costs 293 us per call, 30 calls per
token, 9.07 ms of a 156 ms token. It moves 128 KB, so it is running at 437 MB/s.

Two things cost more than the copy. The existing dim-0 row path computes
`i3 = r/(ne1*ne2); i2 = (r/ne1)%ne2; i1 = r%ne1` per row, and RISC-V has no integer
divide instruction, so every row pays two software divisions. Then it calls libc memcpy
twice per row for 12 bytes and 4 bytes.

Both vanish for this shape: the state has one sequence, so ne2 == ne3 == 1 and the row
index is the bare loop counter; and 3 floats of retained state plus 1 new float is
exactly 16 bytes, which two fixed-width loads and stores cover. The generic row path
stays for every other shape.
"""
import sys

PATH = "/home/bianbu/workspace/llama.cpp-omni/ggml/src/ggml-cpu/ops.cpp"

OLD = """        const int64_t nrows = ne1 * ne2 * ne3;
        const int64_t n0    = ne00;
        const int64_t n1    = ne0 - ne00;

        for (int64_t r = ith; r < nrows; r += nth) {
            const int64_t i3 = r / (ne1 * ne2);
            const int64_t i2 = (r / ne1) % ne2;
            const int64_t i1 = r % ne1;

            char * drow = (char *) dst->data + i1 * nb1 + i2 * nb2 + i3 * nb3;

            const char * s0 = (const char *) src0->data + i1 * nb01 + i2 * nb02 + i3 * nb03;
            memcpy(drow, s0, (size_t) n0 * sizeof(float));

            if (n1 > 0) {
                const char * s1 = (const char *) src1->data + i1 * nb11 + i2 * nb12 + i3 * nb13;
                memcpy(drow + n0 * sizeof(float), s1, (size_t) n1 * sizeof(float));
            }
        }
        return;"""

NEW = """        const int64_t nrows = ne1 * ne2 * ne3;
        const int64_t n0    = ne00;
        const int64_t n1    = ne0 - ne00;

        // CONCAT_CONV_ROW_BEGIN (FINDINGS 98)
        // One sequence means ne2 == ne3 == 1, so the row index is the loop counter and
        // the two software integer divisions per row go away. The delta-net conv row is
        // 3 floats of retained state plus 1 new one, 16 bytes exactly, so it also stops
        // paying two libc calls per row. 8192 rows, 30 layers, every decode token.
        if (ne2 == 1 && ne3 == 1) {
            if (n0 == 3 && n1 == 1) {
                for (int64_t r = ith; r < nrows; r += nth) {
                    const char * s0 = (const char *) src0->data + r * nb01;
                    const char * s1 = (const char *) src1->data + r * nb11;
                    char *       drow = (char *) dst->data + r * nb1;
                    uint64_t a;
                    uint32_t b, c;
                    memcpy(&a, s0, 8);        // state floats 0, 1
                    memcpy(&b, s0 + 8, 4);    // state float 2
                    memcpy(&c, s1, 4);        // new token
                    memcpy(drow, &a, 8);
                    memcpy(drow + 8, &b, 4);
                    memcpy(drow + 12, &c, 4);
                }
                return;
            }
            const size_t b0 = (size_t) n0 * sizeof(float);
            const size_t b1 = (size_t) n1 * sizeof(float);
            for (int64_t r = ith; r < nrows; r += nth) {
                char * drow = (char *) dst->data + r * nb1;
                memcpy(drow, (const char *) src0->data + r * nb01, b0);
                if (b1 > 0) {
                    memcpy(drow + b0, (const char *) src1->data + r * nb11, b1);
                }
            }
            return;
        }
        // CONCAT_CONV_ROW_END

        for (int64_t r = ith; r < nrows; r += nth) {
            const int64_t i3 = r / (ne1 * ne2);
            const int64_t i2 = (r / ne1) % ne2;
            const int64_t i1 = r % ne1;

            char * drow = (char *) dst->data + i1 * nb1 + i2 * nb2 + i3 * nb3;

            const char * s0 = (const char *) src0->data + i1 * nb01 + i2 * nb02 + i3 * nb03;
            memcpy(drow, s0, (size_t) n0 * sizeof(float));

            if (n1 > 0) {
                const char * s1 = (const char *) src1->data + i1 * nb11 + i2 * nb12 + i3 * nb13;
                memcpy(drow + n0 * sizeof(float), s1, (size_t) n1 * sizeof(float));
            }
        }
        return;"""


def main():
    s = open(PATH).read()
    if "CONCAT_CONV_ROW_BEGIN" in s:
        print("already applied")
        return 0
    n = s.count(OLD)
    if n != 1:
        print("anchor count %d" % n)
        return 1
    open(PATH, "w").write(s.replace(OLD, NEW, 1))
    print("applied")
    return 0


sys.exit(main())
