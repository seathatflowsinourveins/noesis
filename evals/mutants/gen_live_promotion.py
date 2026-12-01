#!/usr/bin/env python3
"""Build the live_promotion.qnt mutants by exact string replacement.

Usage: gen_live_promotion.py <spec.qnt> <out_dir>

Each mutant replaces one pattern that must occur exactly once in the corrected spec; the
script exits non-zero (loudly) when a pattern is missing, repeated, or the text did not change.
It also writes <out_dir>/manifest.tsv: mutant, module, kind (run|test), property, change.
"""

import pathlib
import sys

# (mutant, old, new, change description, [(module, kind, property), ...])
MUTANTS = [
    (
        "no_live_decay",
        "    e.live == LiveMalformed,\n"
        "    e.live == LivePresent and (e.stepAbove or e.windowTrigger or e.faultSincePromotion),\n"
        "  }\n",
        "    e.live == LiveMalformed,\n  }\n",
        "review m3 (survived v1): demotionTriggered loses the live-decay line (merit.py:2260-2269)",
        [
            ("promotion_pure", "run", "eligibleHasNoActiveDecayTrigger"),
            ("promotion_intended", "run", "latchHoldsWithoutReinit"),
        ],
    ),
    (
        "no_release",
        "if (promotionHeld(e) or not(e.released)) { status: DEMOTED",
        "if (promotionHeld(e)) { status: DEMOTED",
        "review k1: the DEMOTED branch ignores the latch release (merit.py:2245-2246)",
        [
            ("promotion_pure", "run", "demotionIsLatched"),
            ("promotion_intended", "run", "latchHoldsWithoutReinit"),
        ],
    ),
    (
        "no_streak",
        "else if (p.step + 1 < LADDER_LEN and e.streakReached) {",
        "else if (p.step + 1 < LADDER_LEN) {",
        "review k2: the step advances without a reached streak (merit.py:2290-2293)",
        [("promotion_pure", "run", "ladderMovesAtMostOneStepPerCall")],
    ),
    (
        "problem_prior_not_special",
        "    if (p.problem) {\n      // merit.py:2216-2219",
        "    if (false) {\n      // merit.py:2216-2219",
        "a missing/malformed prior is treated as a DEMOTED prior (drops merit.py:2216-2219)",
        [("promotion_pure", "run", "unknownHistoryNeverPromotes")],
    ),
    (
        "hold_ignores_window",
        "not(e.merit) or e.live != LivePresent or e.windowTrigger or e.faultAfterNow",
        "not(e.merit) or e.live != LivePresent or e.faultAfterNow",
        "promotion is not held by an active window trigger (drops merit.py:2235)",
        [("promotion_pure", "run", "noFlapWithoutLateTier3Trip")],
    ),
    (
        "hold_ignores_fault_after_now",
        "not(e.merit) or e.live != LivePresent or e.windowTrigger or e.faultAfterNow",
        "not(e.merit) or e.live != LivePresent or e.windowTrigger",
        "promotion is not held by a tier-3 fault after now (drops merit.py:2236-2237)",
        [("promotion_pure", "run", "eligibleHasNoActiveDecayTrigger")],
    ),
    (
        "live_missing_not_held",
        "{ status: PROMOTED, step: p.step, held: true, transition: TNone }",
        "{ status: PROMOTED, step: p.step, held: false, transition: TNone }",
        "a PROMOTED leg with no live evidence is not held (drops merit.py:2282)",
        [("promotion_pure", "run", "eligibleNeedsMeritAndLiveEvidence")],
    ),
    (
        "missing_file_reads_paper",
        "    if (d.file != Present) PROBLEM_PRIOR ",
        "    if (d.file != Present) { problem: false, status: PAPER, step: 0 } ",
        "absent/unreadable file reads as PAPER instead of PRIOR_STATE_MISSING (merit.py:1512-1513)",
        [
            ("promotion_as_wired", "run", "missingStateIsNeverEligible"),
            ("promotion_intended", "run", "missingStateIsNeverEligible"),
        ],
    ),
    (
        "as_wired_writes_always",
        "    val write = if (PERSIST_ALWAYS) readState else wiredWrite\n",
        "    val write = readState\n",
        "the write guard of execution.py:7126-7130 is replaced by 'write every computed state'",
        [
            ("promotion_as_wired", "run", "promotionNeverPersistedByRepoWriters"),
            ("promotion_as_wired", "run", "ladderStaysAtStepZeroByRepoWriters"),
        ],
    ),
    (
        "intended_drops_persist",
        "  import promotion_core(PERSIST_ALWAYS = true).*\n",
        "  import promotion_core(PERSIST_ALWAYS = false).*\n",
        "the design-reading module wired as main (no promotion persisted)",
        [("promotion_intended", "run", "latchHoldsWithoutReinit")],
    ),
]


def main() -> int:
    if len(sys.argv) != 3:
        print("usage: gen_live_promotion.py <spec.qnt> <out_dir>", file=sys.stderr)
        return 2
    spec = pathlib.Path(sys.argv[1])
    out = pathlib.Path(sys.argv[2])
    src = spec.read_text(encoding="utf-8")
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, old, new, change, targets in MUTANTS:
        n = src.count(old)
        if n != 1:
            print(
                f"FATAL {name}: pattern occurs {n} times (need exactly 1): {old!r}", file=sys.stderr
            )
            return 1
        text = src.replace(old, new, 1)
        if text == src:
            print(f"FATAL {name}: replacement changed nothing", file=sys.stderr)
            return 1
        (out / f"{name}.qnt").write_text(text, encoding="utf-8")
        for module, kind, prop in targets:
            rows.append("\t".join((name, module, kind, prop, change)))
    (out / "manifest.tsv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    print(f"generated {len(MUTANTS)} mutants, {len(rows)} (mutant, property) pairs in {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
