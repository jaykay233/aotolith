#!/usr/bin/env python3
"""Make the speculative draft length follow measured acceptance, and switch
speculation off when it is not paying for itself.

Section 30 measured the draft-max sweep on prose instead of on the one short
prompt it had been tuned against:

    draft max    prose tok/s
    none         2.9
    1            2.9
    2            2.8
    3            2.4
    5            2.3
    10           1.1   (acc=0 on most rounds)

`--spec-draft-n-max 10` was tuned on the `"The capital of France is"` control,
which accepts 9 of 10 and reaches 4.1-4.8 tok/s. On ordinary generated text the
same setting is 2.6x slower than not speculating: a round drafts 10, accepts 0,
and still pays a full 11-position target pass.

Draft length cannot be a constant. This applies an AIMD rule per slot, the same
shape as congestion control: grow by one on a fully accepted round, halve on a
round that accepts nothing, otherwise settle just above the acceptance seen.

A clamp-at-1 version was measured first and prose went 1.1 -> 1.5 tok/s with the
Paris control holding at 4.2. 1.5 is still below the 2.9 plain decode reaches,
and that is not a tuning miss: draft 1 is exactly break-even on prose, so a round
that drafts at all costs about what it saves. The only useful outcome is to stop.

So the cap reaches 0, which `get_n_draft_max()` reports as "no draft this round"
and which makes the decode loop take the plain path. Every SPEC_PROBE_INTERVAL
rounds a single token is drafted anyway, so a stretch the draft model *can*
predict gets picked up again at the cost of one extra position when it cannot.

Output cannot change. Speculation only proposes; the accepted stream is whatever
greedy verification of the target model yields, so the draft length changes how
many positions are tested at once, never which token is emitted.

Usage: spec_adaptive_draft.py [--revert]
"""
import sys

CTX = "/home/bianbu/workspace/llama.cpp-omni/tools/server/server-context.cpp"

SLOT_ANCHOR = """    void update_batch(llama_batch & batch) {
        if (spec_draft.empty()) {"""

SLOT_NEW = """    // Adaptive draft length, see spec_adaptive_draft.py. -1 = not initialised;
    // --spec-draft-n-max is the ceiling; 0 = skip speculation this round.
    // Mutable because get_n_draft_max() is const but advances the probe counter.
    mutable int32_t spec_draft_cap = -1;
    mutable int32_t spec_rounds_since_probe = 0;
    static constexpr int32_t SPEC_PROBE_INTERVAL = 8;

    void spec_observe_round(int32_t n_drafted, int32_t n_accepted) {
        if (n_drafted <= 0 || !task) {
            return;
        }
        const int32_t cfg_max = task->params.speculative.draft.n_max;
        if (spec_draft_cap < 0) {
            spec_draft_cap = cfg_max;
        }
        spec_rounds_since_probe = 0;

        if (n_accepted >= n_drafted) {
            spec_draft_cap = std::min(spec_draft_cap + 1, cfg_max);
        } else if (n_accepted == 0) {
            spec_draft_cap = spec_draft_cap <= 1 ? 0 : spec_draft_cap / 2;
        } else {
            spec_draft_cap = std::min(spec_draft_cap, n_accepted + 1);
        }
        SLT_DBG(*this, "draft cap -> %d (accepted %d/%d)\\n", spec_draft_cap, n_accepted, n_drafted);
    }

    int32_t spec_draft_allowance() const {
        if (spec_draft_cap < 0) {
            return -1; // no opinion yet, use the configured max
        }
        if (spec_draft_cap == 0) {
            return ++spec_rounds_since_probe >= SPEC_PROBE_INTERVAL ? 1 : 0;
        }
        return spec_draft_cap;
    }

    void update_batch(llama_batch & batch) {
        if (spec_draft.empty()) {"""

MAX_ANCHOR = """        if (n_remaining > 0) {
            n_draft_max = std::min(n_draft_max, n_remaining - 1);
        }

        SLT_DBG(*this, "max possible draft: %d\\n", n_draft_max);"""

MAX_NEW = """        if (n_remaining > 0) {
            n_draft_max = std::min(n_draft_max, n_remaining - 1);
        }

        // and by what recent rounds have actually been accepting; 0 means no
        // speculation this round
        if (n_draft_max > 0) {
            const int32_t allowance = spec_draft_allowance();
            if (allowance >= 0) {
                n_draft_max = std::min(n_draft_max, (int) allowance);
            }
        }

        SLT_DBG(*this, "max possible draft: %d\\n", n_draft_max);"""

OBS_ANCHOR = """                // update how many tokens out of those tested were accepted
                slot.n_draft_accepted += ids.size() - 1;"""

OBS_NEW = """                // update how many tokens out of those tested were accepted
                slot.n_draft_accepted += ids.size() - 1;

                // and let the next round's draft length follow it
                slot.spec_observe_round((int32_t) n_draft, (int32_t) ids.size() - 1);"""


def main():
    src = open(CTX).read()
    if "--revert" in sys.argv:
        for new, old in ((OBS_NEW, OBS_ANCHOR), (MAX_NEW, MAX_ANCHOR), (SLOT_NEW, SLOT_ANCHOR)):
            src = src.replace(new, old, 1)
        open(CTX, "w").write(src)
        print("reverted")
        return 0

    if SLOT_NEW in src:
        print("already applied")
        return 0
    for name, needle in (("slot", SLOT_ANCHOR), ("max", MAX_ANCHOR), ("obs", OBS_ANCHOR)):
        if src.count(needle) != 1:
            print("%s anchor count %d" % (name, src.count(needle)))
            return 1
    src = src.replace(SLOT_ANCHOR, SLOT_NEW, 1)
    src = src.replace(MAX_ANCHOR, MAX_NEW, 1)
    src = src.replace(OBS_ANCHOR, OBS_NEW, 1)
    open(CTX, "w").write(src)
    print("adaptive draft applied")
    return 0


sys.exit(main())
