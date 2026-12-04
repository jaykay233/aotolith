#!/usr/bin/env python3
"""Shape-keyed op profile for the matmul ops, alongside the existing per-op one.

`GGML_OP_PROFILE=1` only totals by op, which hides the fact that MUL_MAT at 10k
runs at 61 GMAC/s while MUL_MAT_ID runs at 337 GMAC/s with the same weight
format. The difference has to be in which shapes take the IME2 path
(`q4_0_32x256_q8_0` needs the weight's ne[0] % 256 == 0 and ne[1] % 32 == 0), so
the profile needs the shape in the key.

Dumped with the existing table when GGML_OP_PROFILE_SHAPE=1.

Every insertion is wrapped in a marker pair, so `--revert` removes exactly what
was added no matter how many times this ran.

Usage: op_profile_shape.py [--revert]
"""
import re
import sys

CPP = "/home/bianbu/workspace/llama.cpp-omni/ggml/src/ggml-cpu/ggml-cpu.c"

BEGIN = "/*<<<SHAPE_PROFILE_BEGIN>>>*/\n"
END = "/*<<<SHAPE_PROFILE_END>>>*/\n"

TABLE_ANCHOR = """static uint64_t g_barrier_ns;
static int g_op_prof_on = -1;
"""

TABLE_BODY = """/*<<<SHAPE_PROFILE_BEGIN>>>*/
// Per-shape breakdown for the ops whose cost depends on the operand shape.
// Keyed by the weight shape plus the output shape, which is what decides whether
// a Q4_0 weight can be repacked for IME2 and how much work the op is.
#define GGML_OP_PROF_SHAPE_MAX 256
struct ggml_op_prof_shape {
    int      op;
    int      type;
    int64_t  w0, w1;     // weight ne[0], ne[1]
    int64_t  o0, o1, o2; // output ne[0], ne[1], ne[2]
    uint64_t ns;
    uint64_t calls;
};
static struct ggml_op_prof_shape g_op_shape[GGML_OP_PROF_SHAPE_MAX];
static int g_op_shape_n = 0;
static int g_op_shape_on = -1;

static void ggml_op_prof_shape_add(const struct ggml_tensor * node, uint64_t dt) {
    if (g_op_shape_on != 1) {
        return;
    }
    const struct ggml_tensor * s0 = node->src[0];
    if (s0 == NULL) {
        return;
    }
    const int      key_op   = (int) node->op;
    const int      key_type = (int) s0->type;
    const int64_t  kw0 = s0->ne[0], kw1 = s0->ne[1];
    const int64_t  ko0 = node->ne[0], ko1 = node->ne[1], ko2 = node->ne[2];

    for (int i = 0; i < g_op_shape_n; ++i) {
        struct ggml_op_prof_shape * e = &g_op_shape[i];
        if (e->op == key_op && e->type == key_type &&
            e->w0 == kw0 && e->w1 == kw1 &&
            e->o0 == ko0 && e->o1 == ko1 && e->o2 == ko2) {
            e->ns    += dt;
            e->calls += 1;
            return;
        }
    }
    if (g_op_shape_n >= GGML_OP_PROF_SHAPE_MAX) {
        return;
    }
    struct ggml_op_prof_shape * e = &g_op_shape[g_op_shape_n++];
    e->op    = key_op;
    e->type  = key_type;
    e->w0 = kw0; e->w1 = kw1;
    e->o0 = ko0; e->o1 = ko1; e->o2 = ko2;
    e->ns    = dt;
    e->calls = 1;
}
/*<<<SHAPE_PROFILE_END>>>*/
"""

DUMP_ANCHOR = """                   (double) g_op_ns[i] / (double) g_op_calls[i] / 1e3);
    }
}
"""

DUMP_BODY = """                   (double) g_op_ns[i] / (double) g_op_calls[i] / 1e3);
    }

/*<<<SHAPE_PROFILE_BEGIN>>>*/
    if (g_op_shape_on == 1 && g_op_shape_n > 0) {
        for (int i = 0; i < g_op_shape_n; ++i) {
            for (int j = i + 1; j < g_op_shape_n; ++j) {
                if (g_op_shape[j].ns > g_op_shape[i].ns) {
                    struct ggml_op_prof_shape t = g_op_shape[i];
                    g_op_shape[i] = g_op_shape[j];
                    g_op_shape[j] = t;
                }
            }
        }
        fprintf(stderr, "op-profile-shape: weight = src0 [ne0 x ne1], out = dst [ne0 x ne1 x ne2]\\n");
        for (int i = 0; i < g_op_shape_n; ++i) {
            const struct ggml_op_prof_shape * e = &g_op_shape[i];
            fprintf(stderr, "  %-16s %-5s w=%6lldx%-6lld out=%6lldx%-5lldx%-3lld calls=%6llu %9.1fms avg=%8.1fus\\n",
                       ggml_op_name((enum ggml_op) e->op),
                       ggml_type_name((enum ggml_type) e->type),
                       (long long) e->w0, (long long) e->w1,
                       (long long) e->o0, (long long) e->o1, (long long) e->o2,
                       (unsigned long long) e->calls,
                       (double) e->ns / 1e6,
                       (double) e->ns / (double) e->calls / 1e3);
        }
    }
/*<<<SHAPE_PROFILE_END>>>*/
}
"""

CALL_ANCHOR = """            g_op_ns[prof_op] += ggml_op_prof_now() - prof_t0;
            g_op_calls[prof_op] += 1;
"""

CALL_BODY = """/*<<<SHAPE_PROFILE_BEGIN>>>*/
            const uint64_t prof_dt = ggml_op_prof_now() - prof_t0;
/*<<<SHAPE_PROFILE_END>>>*/
            g_op_ns[prof_op] += prof_dt;
            g_op_calls[prof_op] += 1;
/*<<<SHAPE_PROFILE_BEGIN>>>*/
            ggml_op_prof_shape_add(node, prof_dt);
/*<<<SHAPE_PROFILE_END>>>*/
"""

CALL_PLAIN = """            const uint64_t prof_dt = ggml_op_prof_now() - prof_t0;
            g_op_ns[prof_op] += prof_dt;
            g_op_calls[prof_op] += 1;
            ggml_op_prof_shape_add(node, prof_dt);
"""

INIT_ANCHOR = """        g_op_prof_on = getenv("GGML_OP_PROFILE") != NULL ? 1 : 0;
"""

INIT_BODY = """        g_op_prof_on = getenv("GGML_OP_PROFILE") != NULL ? 1 : 0;
/*<<<SHAPE_PROFILE_BEGIN>>>*/
        g_op_shape_on = getenv("GGML_OP_PROFILE_SHAPE") != NULL ? 1 : 0;
/*<<<SHAPE_PROFILE_END>>>*/
"""

# The plain (unmarked) leftovers from an earlier half-applied run.
PLAIN_DUMP_RE = re.compile(
    r"\n    if \(g_op_shape_on == 1 && g_op_shape_n > 0\) \{.*?\n    \}\n(?=\})", re.S)

PLAIN_TABLE_RE = re.compile(r"// Per-shape breakdown.*?(?=static uint64_t ggml_op_prof_now)", re.S)


def reset(src):
    """Remove every trace of the instrumentation, marked or not."""
    # marked spans
    while True:
        b = src.find(BEGIN)
        if b == -1:
            break
        e = src.find(END, b)
        if e == -1:
            break
        src = src[:b] + src[e + len(END):]
    # plain leftovers
    src = src.replace(CALL_PLAIN, """            g_op_ns[prof_op] += ggml_op_prof_now() - prof_t0;
            g_op_calls[prof_op] += 1;
""")
    src = PLAIN_DUMP_RE.sub("\n", src)
    src = PLAIN_TABLE_RE.sub("", src)
    src = src.replace("""        g_op_shape_on = getenv("GGML_OP_PROFILE_SHAPE") != NULL ? 1 : 0;
""", "")
    # Collapsing the dump block leaves a stray blank line before the function's
    # closing brace; put the original spacing back so the anchors still match.
    src = re.sub(r"/ 1e3\);\n    \}\n\n\}\n", "/ 1e3);\n    }\n}\n", src)
    return src


def main():
    src = open(CPP).read()
    clean = reset(src)

    if "--revert" in sys.argv:
        open(CPP, "w").write(clean)
        print("reverted")
        return 0

    for name, needle in (("table", TABLE_ANCHOR), ("dump", DUMP_ANCHOR),
                         ("call", CALL_ANCHOR), ("init", INIT_ANCHOR)):
        if clean.count(needle) != 1:
            print("%s anchor count %d" % (name, clean.count(needle)))
            return 1

    out = clean.replace(TABLE_ANCHOR, TABLE_ANCHOR + TABLE_BODY, 1)
    out = out.replace(DUMP_ANCHOR, DUMP_BODY, 1)
    out = out.replace(CALL_ANCHOR, CALL_BODY, 1)
    out = out.replace(INIT_ANCHOR, INIT_BODY, 1)
    open(CPP, "w").write(out)
    print("shape profile applied")
    return 0


sys.exit(main())
