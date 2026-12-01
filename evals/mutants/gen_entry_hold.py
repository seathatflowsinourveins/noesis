#!/usr/bin/env python3
"""Build the mutants of entry_hold.qnt by exact string replacement.

Each mutant names one property (an invariant checked by `quint run`, or a scripted test run
by `quint test`) in one wrapper module that it must make fail. A pattern that is missing, or
present more than once, stops the generator with exit code 2: a mutant is never written from
a spec it does not match.

Usage: gen_entry_hold.py [SPEC] [OUT_DIR]
Writes OUT_DIR/<mutant>.qnt and OUT_DIR/manifest.tsv (mutant, module, kind, property, file,
change).
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SPEC = os.path.join(HERE, "..", "entry_hold.qnt")

# Code changes. Each is a list of (old, new) exact replacements.
CHANGES = {
    # review survivor: the retry timer excuses forever (fail-open)
    "inf_grace": (
        "the retry timer excuses forever (fail-open; review m_inf_grace)",
        [("    if (FIX == 0) nextAttach > now else now <= nextAttach + GRACE\n", "    true\n")],
    ),
    # review survivor: every new price re-anchors, not only the one that ends a wait
    "anchor_any": (
        "candidate re-anchors on every new price, not only the one ending a wait "
        "(fail-open; review m_anchor_any)",
        [
            (
                "else if (FIX == 2 and isNew and waiting and backoff and nextAttach < now) now",
                "else if (FIX == 2 and isNew and backoff and nextAttach < now) now",
            )
        ],
    ),
    # freshness rule: a REST or quote source also widens the price-age bound to 30 s
    "fresh_rest_age": (
        "a REST/REST_QUOTE source widens the price-age bound from 5 s to 30 s (fail-open)",
        [
            (
                "    now - lastPrint <= PRICE_AGE_MAX,\n",
                '    now - lastPrint <= (if (src == "STREAM") PRICE_AGE_MAX else REST_STALE),\n',
            )
        ],
    ),
    # the candidate anchors only the first retry, i.e. behaves as PR #200
    "candidate_as_pr200": (
        "candidate anchors only when next_stop_attach_mono == 0 (= PR #200)",
        [
            (
                "else if (FIX == 2 and isNew and waiting and backoff and nextAttach < now) now",
                "else if (FIX == 2 and isNew and waiting and backoff and nextAttach == 0) now",
            )
        ],
    ),
    # :4527 `<=` turned into `<` (fail-closed: holds half a second earlier)
    "grace_strict": (
        "excuse ends one unit earlier: `now < next + GRACE` instead of `<=` (:4527)",
        [
            (
                "    if (FIX == 0) nextAttach > now else now <= nextAttach + GRACE\n",
                "    if (FIX == 0) nextAttach > now else now < nextAttach + GRACE\n",
            )
        ],
    ),
    # PR #200's anchor removed: PR #200 behaves as main
    "no_pr200_anchor": (
        "PR #200's anchor of the first retry removed (:3544-3547)",
        [("if (FIX == 1 and endsWait and backoff and nextAttach == 0) now", "if (false) now")],
    ),
}

# (mutant id, change, module, kind, property)
MUTANTS = [
    ("m_inf_grace__main", "inf_grace", "entry_hold_main", "run", "failClosedAfterAudit"),
    ("m_inf_grace__pr200", "inf_grace", "entry_hold_pr200", "run", "failClosedAfterAudit"),
    (
        "m_inf_grace__pr200_slow",
        "inf_grace",
        "entry_hold_pr200_slow",
        "run",
        "failClosedAfterAudit",
    ),
    ("m_inf_grace__candidate", "inf_grace", "entry_hold_candidate", "run", "failClosedAfterAudit"),
    (
        "m_inf_grace__candidate_slow",
        "inf_grace",
        "entry_hold_candidate_slow",
        "run",
        "failClosedAfterAudit",
    ),
    (
        "m_inf_grace__candidate_test",
        "inf_grace",
        "entry_hold_candidate",
        "test",
        "graceEdgeHeldTest",
    ),
    (
        "m_anchor_any__candidate",
        "anchor_any",
        "entry_hold_candidate",
        "run",
        "failClosedAfterAudit",
    ),
    (
        "m_anchor_any__candidate_slow",
        "anchor_any",
        "entry_hold_candidate_slow",
        "run",
        "failClosedAfterAudit",
    ),
    (
        "m_anchor_any__candidate_test",
        "anchor_any",
        "entry_hold_candidate",
        "test",
        "boundaryOncePerRefusalTest",
    ),
    (
        "m_fresh_rest_age__pr200",
        "fresh_rest_age",
        "entry_hold_pr200",
        "run",
        "failClosedAfterAudit",
    ),
    (
        "m_fresh_rest_age__pr200_test",
        "fresh_rest_age",
        "entry_hold_pr200",
        "test",
        "staleWhileWaitingTest",
    ),
    (
        "m_candidate_as_pr200__candidate",
        "candidate_as_pr200",
        "entry_hold_candidate",
        "run",
        "noUnexcusedHold",
    ),
    (
        "m_candidate_as_pr200__candidate_slow",
        "candidate_as_pr200",
        "entry_hold_candidate_slow",
        "run",
        "noUnexcusedHold",
    ),
    (
        "m_candidate_as_pr200__candidate_test",
        "candidate_as_pr200",
        "entry_hold_candidate",
        "test",
        "latePrintNoHoldTest",
    ),
    (
        "m_grace_strict__pr200_test",
        "grace_strict",
        "entry_hold_pr200",
        "test",
        "graceEdgeNotHeldTest",
    ),
    ("m_no_pr200_anchor__pr200_test", "no_pr200_anchor", "entry_hold_pr200", "test", "noFlapTest"),
]


def apply(text: str, pairs: list[tuple[str, str]], name: str) -> str:
    for old, new in pairs:
        count = text.count(old)
        if count != 1:
            sys.exit(f"gen_entry_hold: {name}: pattern found {count} times (need 1): {old!r}")
        text = text.replace(old, new)
    return text


def main() -> None:
    spec = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else SPEC)
    out = os.path.abspath(sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, "out"))
    with open(spec, encoding="utf-8") as fh:
        source = fh.read()
    os.makedirs(out, exist_ok=True)
    rows = []
    for mutant, change, module, kind, prop in MUTANTS:
        desc, pairs = CHANGES[change]
        text = apply(source, pairs, mutant)
        if text == source:
            sys.exit(f"gen_entry_hold: {mutant}: replacement left the spec unchanged")
        path = os.path.join(out, f"{mutant}.qnt")
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(text)
        rows.append("\t".join([mutant, module, kind, prop, path, desc]))
    with open(os.path.join(out, "manifest.tsv"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(rows) + "\n")
    print(f"gen_entry_hold: {len(rows)} mutants written to {out}")


if __name__ == "__main__":
    main()
