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

# The feed-state line of quietRelaxed: five mutants change it.
_FEED = '    feedState == "SUPERVISING",\n'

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
    # :10748 `<=` turned into `<` (fail-closed: holds half a second earlier)
    "grace_strict": (
        "excuse ends one unit earlier: `now < next + GRACE` instead of `<=` (:10748)",
        [
            (
                "    if (FIX == 0) nextAttach > now else now <= nextAttach + GRACE\n",
                "    if (FIX == 0) nextAttach > now else now < nextAttach + GRACE\n",
            )
        ],
    ),
    # PR #200's anchor removed: PR #200 behaves as main
    "no_pr200_anchor": (
        "PR #200's anchor of the first retry removed (:8560-8563)",
        [("if (FIX == 1 and endsWait and backoff and nextAttach == 0) now", "if (false) now")],
    ),
    # ---- the quiet book (Item 831): each change is to one line of quietRelaxed ----
    "quiet_under_lagging": (
        "the relaxation applies while the feed reads FEED_LAGGING (fail-open)",
        [
            (
                _FEED,
                '    (feedState == "SUPERVISING" or feedState == "FEED_LAGGING"),\n',
            )
        ],
    ),
    "quiet_under_awaiting": (
        "the relaxation applies while the feed reads AWAITING_MARKET_DATA (fail-open)",
        [
            (
                _FEED,
                '    (feedState == "SUPERVISING" or feedState == "AWAITING_MARKET_DATA"),\n',
            )
        ],
    ),
    "quiet_deny_list": (
        "the feed state is a deny-list of lagging and awaiting, so CLOSED and any unlisted "
        "value relax (fail-open)",
        [
            (
                _FEED,
                '    feedState != "FEED_LAGGING" and feedState != "AWAITING_MARKET_DATA",\n',
            )
        ],
    ),
    "quiet_earlier_status": (
        "the feed state is taken from the status last written, not from the classifier at "
        "the audit (fail-open when that status is stale, a latch when it says ENTRY_HELD)",
        [(_FEED, '    published == "SUPERVISING",\n')],
    ),
    "quiet_withheld": (
        "the relaxation is withheld although the feed state is SUPERVISING and every "
        "condition is met (the 30 s cap restored; fail-closed)",
        [(_FEED, "    false,\n")],
    ),
    "quiet_live_lane": (
        "the relaxation applies on a live lane (fail-open)",
        [('    lane == "PAPER",\n', "    true,\n")],
    ),
    "quiet_in_rth": (
        "the relaxation applies in regular hours (fail-open)",
        [
            (
                '    Set("PRE_MARKET", "AFTER_HOURS", "OVERNIGHT").contains(session),\n',
                "    true,\n",
            )
        ],
    ),
    "quiet_across_switch": (
        "the relaxation applies across the feed-switch window (fail-open)",
        [("    not(switchTouched),\n", "    true,\n")],
    ),
    "quiet_stream_newer": (
        "the relaxation applies although the stream has something newer (fail-open)",
        [("    not(streamNewer),\n", "    true,\n")],
    ),
    "quiet_no_confirm": (
        "the relaxation applies without the 5 s REST confirmation (fail-open)",
        [("    now - lastPrint <= QUIET_CONFIRM,\n", "    true,\n")],
    ),
    "quiet_no_ceiling": (
        "the hard ceiling is dropped (fail-open)",
        [("    now - lastTrade <= quietCeiling,\n", "    true,\n")],
    ),
    "quiet_overnight_ceiling_everywhere": (
        "the overnight ceiling is used in PRE_MARKET and AFTER_HOURS (fail-open)",
        [
            (
                'if (session == "OVERNIGHT") QUIET_CEIL_ON else QUIET_CEIL_EXT',
                "QUIET_CEIL_ON",
            )
        ],
    ),
    "quiet_ext_ceiling_everywhere": (
        "the 180 s ceiling is used overnight as well (fail-closed)",
        [
            (
                'if (session == "OVERNIGHT") QUIET_CEIL_ON else QUIET_CEIL_EXT',
                "QUIET_CEIL_EXT",
            )
        ],
    ),
    "quiet_late_mark": (
        "the relaxation applies while the guard's own stream is marked late (fail-open)",
        [("    not(lateMarked),\n", "    true,\n")],
    ),
    "quiet_late_mark_never_clears": (
        "the guard's late mark never clears by age (fail-closed: one late print would "
        "withhold the relaxation for the whole quiet spell)",
        [
            (
                "  val lateMarked = lateSeenAt > 0 and now - lateSeenAt <= REST_STALE",
                "  val lateMarked = lateSeenAt > 0",
            )
        ],
    ),
    "quiet_heartbeat": (
        "the relaxation applies although the supervisor's heartbeat is stale (fail-open)",
        [("    now - lastBeat <= HEARTBEAT_MAX,\n", "    true,\n")],
    ),
    "quiet_one_sided": (
        "the relaxation applies to a REST quote with one side only (fail-open)",
        [("    twoSided,\n", "    true,\n")],
    ),
    "quiet_any_rest_source": (
        "the relaxation applies to a REST latest trade as well as to a REST quote (fail-open)",
        [('    src == "REST_QUOTE",\n', '    src != "STREAM",\n')],
    ),
}

# The quiet book: (change, the scripted test of entry_hold_pr200 that it must make fail).
# Sampling cannot reach the ceilings, so every one of these is killed by a named test.
_QUIET = [
    ("quiet_under_lagging", "quietLaggingHeldTest"),
    ("quiet_under_awaiting", "quietAwaitingHeldTest"),
    ("quiet_deny_list", "quietClosedHeldTest"),
    ("quiet_deny_list", "quietUnlistedHeldTest"),
    ("quiet_earlier_status", "quietEarlierStatusHeldTest"),
    ("quiet_earlier_status", "quietLatchClearsTest"),
    ("quiet_withheld", "quietCoveredTest"),
    ("quiet_withheld", "quietExtAtCeilingCoveredTest"),
    ("quiet_live_lane", "quietLiveHeldTest"),
    ("quiet_in_rth", "quietRthHeldTest"),
    ("quiet_across_switch", "quietSwitchWindowHeldTest"),
    ("quiet_stream_newer", "quietStreamNewerHeldTest"),
    ("quiet_no_confirm", "quietConfirmLostHeldTest"),
    ("quiet_no_ceiling", "quietExtPastCeilingHeldTest"),
    ("quiet_no_ceiling", "quietOvernightPastCeilingHeldTest"),
    ("quiet_overnight_ceiling_everywhere", "quietExtPastCeilingHeldTest"),
    ("quiet_overnight_ceiling_everywhere", "quietPrePastCeilingHeldTest"),
    ("quiet_ext_ceiling_everywhere", "quietOvernightAtCeilingCoveredTest"),
    ("quiet_late_mark", "quietLateMarkHeldTest"),
    ("quiet_late_mark_never_clears", "quietLateMarkClearsTest"),
    ("quiet_heartbeat", "quietHeartbeatStaleHeldTest"),
    ("quiet_one_sided", "quietOneSidedHeldTest"),
    ("quiet_any_rest_source", "quietRestTradeHeldTest"),
]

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
    *((f"m_{change}__{test}", change, "entry_hold_pr200", "test", test) for change, test in _QUIET),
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
