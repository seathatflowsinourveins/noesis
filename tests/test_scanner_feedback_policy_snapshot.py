"""Offline tests for the per-scan compounding feedback policy snapshot.

One scan reads ``compounding_feedback_policy_manifest.json`` once and judges every symbol
against that read. These tests hold the scanner to three things: the result is the one the
per-symbol reads gave, the next scan reads the file again, and the file is read once.
"""

from __future__ import annotations

import io
import json
import os
from collections import Counter
from collections.abc import Callable, Generator, Mapping
from contextlib import contextmanager
from dataclasses import FrozenInstanceError, dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from tests.last_close_support import ADDED_FIELDS

from tier0_sota.live import compounding_feedback as cf
from tier0_sota.live import scanner

GENERATED_AT = "2026-12-03T15:00:00+00:00"
SCAN_DIGEST = "ab" * 32
QUARANTINE_REASON = "COMPOUNDING_BLEED_QUARANTINE"
LANES: tuple[str | None, ...] = (None, "ALPACA_PA1", "ALPACA_PA2")
_SCAN_BARS = 20


# --------------------------------------------------------------------------------------
# Fixtures: a generated universe and every state the policy file can be in
# --------------------------------------------------------------------------------------


def _symbol(idx: int) -> str:
    return "NVDA" if idx == 0 else f"SY{idx:03d}"


def _candidate(idx: int) -> dict[str, Any]:
    """A generated mover: price, liquidity, spread, side and lane all vary with ``idx``."""
    long = idx % 4 != 3
    row: dict[str, Any] = {
        "symbol": _symbol(idx),
        "exchange": "NASDAQ",
        "last_price": (142.5, 61.0, 24.0, 12.5, 7.4)[idx % 5] + (idx % 7) * 0.25,
        "daily_change_pct": (4.2 + (idx % 5) * 0.3) * (1.0 if long else -1.0),
        "dollar_vol": (450e6, 180e6, 60e6, 22e6, 9e6)[idx % 5],
        "spread_bps": (3.2, 7.5, 14.0)[idx % 3],
        "tod_rvol": 3.8,
        "bar_vol_ratio": 4.6,
        "vol_zscore": 3.9,
        "vol_buildup_ratio": 2.6,
        "hidden_volume_ratio": 2.4,
        "darkpool_trf_ratio": 0.48,
        "vwap_dist_pct": 1.4,
        "natr_pct": 0.015,
        "technical_alignment_score": 88.0,
        "first_hint_uv_ignition": True,
        "mtf_summary": {
            "mtf_alignment_score": 92.0 if long else 8.0,
            "intervals_aligned_long": 5 if long else 0,
            "intervals_aligned_short": 0 if long else 5,
            "intervals_available_count": 5,
        },
        "historical_context": {"historical_edge_tier": "PROVEN_POSITIVE_EDGE"},
    }
    lane = LANES[idx % 3]
    if lane is not None:
        row["lane_account"] = lane
    if idx % 2 == 0:
        row["side"] = "BUY" if long else "SELL"
    return row


def _universe(count: int) -> list[dict[str, Any]]:
    return [_candidate(idx) for idx in range(count)]


def _rule(status: str = "NEUTRAL", multiplier: float = 1.0, **extra: Any) -> dict[str, Any]:
    return {"status": status, "notional_multiplier": multiplier, **extra}


def _policy(rules: Mapping[str, Any]) -> dict[str, Any]:
    return {"schema_version": cf.COMPOUNDING_FEEDBACK_SCHEMA, "symbol_rules": dict(rules)}


def _rich_rules(count: int) -> dict[str, Any]:
    """Every rule kind the gate knows: global, directional and lane quarantine, and bad rules."""
    rules: dict[str, Any] = {}
    for idx in range(count):
        kind = idx % 10
        if kind == 1:
            rules[_symbol(idx)] = _rule("QUARANTINED", 0.0, disarm_reason="BLEED_QUARANTINE")
        elif kind == 2:
            rules[_symbol(idx)] = _rule("STEPPED_DOWN", 0.35)
        elif kind == 3:
            rules[_symbol(idx)] = _rule("PROMOTED_WINNER")
        elif kind == 4:
            rules[_symbol(idx)] = _rule(
                "QUARANTINED",
                0.5,
                quarantine_scope="DIRECTIONAL",
                side_overrides={"LONG": "QUARANTINED", "SHORT": "NEUTRAL"},
            )
        elif kind == 5:
            rules[_symbol(idx)] = _rule(
                lane_overrides={"ALPACA_PA1": "QUARANTINED", "ALPACA_PA2": "PROMOTED_WINNER"}
            )
        elif kind == 6:
            rules[_symbol(idx)] = "not-a-mapping"
        elif kind == 7:
            rules[_symbol(idx)] = {"status": "NEUTRAL"}
    return rules


def _policy_path(manifest_dir: Path) -> Path:
    return manifest_dir / cf.COMPOUNDING_FEEDBACK_MANIFEST_FILENAME


def _write_policy(manifest_dir: Path, doc: Mapping[str, Any]) -> None:
    """Replace the policy file the way its writer does, so its stat signature always changes."""
    manifest_dir.mkdir(parents=True, exist_ok=True)
    cf.atomic_write_json(_policy_path(manifest_dir), doc)


def _write_raw(manifest_dir: Path, text: str) -> None:
    manifest_dir.mkdir(parents=True, exist_ok=True)
    cf.atomic_write_text(_policy_path(manifest_dir), text)


def _dangling_symlink(manifest_dir: Path) -> None:
    manifest_dir.mkdir(parents=True, exist_ok=True)
    _policy_path(manifest_dir).symlink_to(manifest_dir / "no-such-policy-target.json")


def _directory_at_policy_path(manifest_dir: Path) -> None:
    _policy_path(manifest_dir).mkdir(parents=True)


@dataclass(frozen=True)
class _PolicyCase:
    """One state of the policy file, and how many symbols its per-symbol baseline can afford."""

    name: str
    state: str
    prepare: Callable[[Path, int], None]
    # A file that cannot be parsed is retried with sleeps on every load: keep that baseline small.
    baseline_symbols: int = 500


_CASES: tuple[_PolicyCase, ...] = (
    _PolicyCase(
        "valid_rich_rules", "VALID", lambda d, n: _write_policy(d, _policy(_rich_rules(n)))
    ),
    _PolicyCase("valid_empty_rules", "VALID", lambda d, _n: _write_policy(d, _policy({}))),
    _PolicyCase(
        "valid_without_symbol_rules",
        "VALID",
        lambda d, _n: _write_policy(d, {"schema_version": cf.COMPOUNDING_FEEDBACK_SCHEMA}),
    ),
    _PolicyCase("absent_file", "ABSENT", lambda d, _n: d.mkdir(parents=True)),
    _PolicyCase("absent_directory", "ABSENT", lambda _d, _n: None),
    _PolicyCase(
        "corrupt_schema_mismatch",
        "CORRUPT",
        lambda d, _n: _write_policy(
            d, {"schema_version": "tier0.compounding-feedback-policy.v999"}
        ),
    ),
    _PolicyCase(
        "corrupt_symbol_rules_not_mapping",
        "CORRUPT",
        lambda d, _n: _write_policy(
            d, {"schema_version": cf.COMPOUNDING_FEEDBACK_SCHEMA, "symbol_rules": ["NVDA"]}
        ),
    ),
    _PolicyCase("corrupt_json_not_object", "CORRUPT", lambda d, _n: _write_raw(d, "[1, 2, 3]\n")),
    _PolicyCase("corrupt_dangling_symlink", "CORRUPT", lambda d, _n: _dangling_symlink(d)),
    _PolicyCase(
        "corrupt_malformed_json",
        "CORRUPT",
        lambda d, _n: _write_raw(d, "{corrupt-json"),
        baseline_symbols=6,
    ),
    _PolicyCase(
        "corrupt_empty_file", "CORRUPT", lambda d, _n: _write_raw(d, ""), baseline_symbols=6
    ),
    _PolicyCase(
        "corrupt_directory_at_path",
        "CORRUPT",
        lambda d, _n: _directory_at_policy_path(d),
        baseline_symbols=6,
    ),
)
_CASE_PARAMS = [pytest.param(case, id=case.name) for case in _CASES]


def _prepared_dir(tmp_path: Path, case: _PolicyCase, count: int) -> Path:
    manifest_dir = tmp_path / case.name / "manifests"
    case.prepare(manifest_dir, count)
    assert cf.snapshot_compounding_feedback_policy(manifest_dir).state == case.state
    return manifest_dir


def _rank(
    candidates: list[dict[str, Any]],
    tmp_path: Path,
    *,
    manifest_dir: Path | None,
    policy_snapshot: cf.CompoundingFeedbackPolicySnapshot | None = None,
    snap_meta: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """The normal ranking entry point, with nothing of the host in reach and a fixed stamp."""
    return scanner.build_grand_market_ranking(
        candidates,
        snap_meta=snap_meta,
        market_indicator_mtf_sync={"mtf_sync_state": "STRONG_LONG"},
        macro_regime=1,
        active_session="RTH",
        universe_scanned=len(candidates),
        generated_at_utc=GENERATED_AT,
        calibration_study_path=tmp_path / "no_calibration_study.json",
        manifest_dir=manifest_dir,
        top_n=25,
        scan_code_digest=SCAN_DIGEST,
        policy_snapshot=policy_snapshot,
    )


# --------------------------------------------------------------------------------------
# Spies: policy loads, and file-system calls on the policy file itself
# --------------------------------------------------------------------------------------


@dataclass
class _PolicyReads:
    # Gate calls with no manifest directory answer ABSENT without touching a file: not a load.
    status_loads: int = 0
    policy_loads: int = 0
    fs_calls: Counter[str] = field(default_factory=Counter)


@contextmanager
def _counting_policy_reads(
    monkeypatch: pytest.MonkeyPatch, manifest_dir: Path
) -> Generator[_PolicyReads]:
    """Count loader calls and the ``stat``/``lstat``/``open`` calls naming the policy file."""
    reads = _PolicyReads()
    target = os.fspath(_policy_path(manifest_dir))
    real_status = cf._load_compounding_feedback_policy_status
    real_load = cf.load_compounding_feedback_policy
    real_stat, real_lstat, real_open = os.stat, os.lstat, io.open

    def _names_policy(path: Any) -> bool:
        return isinstance(path, (str, os.PathLike)) and os.fspath(path) == target

    def _status(directory: Path | None) -> Any:
        reads.status_loads += directory is not None
        return real_status(directory)

    def _load(directory: Path | None) -> Any:
        reads.policy_loads += 1
        return real_load(directory)

    def _stat(path: Any, *args: Any, **kwargs: Any) -> os.stat_result:
        if _names_policy(path):
            reads.fs_calls["stat"] += 1
        return real_stat(path, *args, **kwargs)

    def _lstat(path: Any, *args: Any, **kwargs: Any) -> os.stat_result:
        if _names_policy(path):
            reads.fs_calls["lstat"] += 1
        return real_lstat(path, *args, **kwargs)

    def _open(path: Any, *args: Any, **kwargs: Any) -> Any:
        if _names_policy(path):
            reads.fs_calls["open"] += 1
        return real_open(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(cf, "_load_compounding_feedback_policy_status", _status)
        patch.setattr(cf, "load_compounding_feedback_policy", _load)
        patch.setattr(os, "stat", _stat)
        patch.setattr(os, "lstat", _lstat)
        patch.setattr(io, "open", _open)
        yield reads


def _one_load_fs_calls(monkeypatch: pytest.MonkeyPatch, manifest_dir: Path) -> Counter[str]:
    """What a single policy load costs on the policy file, once the loader has seen the file."""
    cf.snapshot_compounding_feedback_policy(manifest_dir)
    with _counting_policy_reads(monkeypatch, manifest_dir) as reads:
        cf.snapshot_compounding_feedback_policy(manifest_dir)
    assert reads.status_loads == 1
    assert reads.policy_loads == 1
    assert sum(reads.fs_calls.values()) >= 1
    return reads.fs_calls


@contextmanager
def _reading_per_symbol(monkeypatch: pytest.MonkeyPatch) -> Generator[None]:
    """Run the scanner as it ran before the snapshot: every gate call reads the policy itself."""
    with monkeypatch.context() as patch:
        patch.setattr(scanner, "snapshot_compounding_feedback_policy", lambda _dir: None)
        yield


# --------------------------------------------------------------------------------------
# The snapshot type
# --------------------------------------------------------------------------------------


def test_snapshot_is_frozen_and_its_policy_is_read_only(tmp_path: Path) -> None:
    manifest_dir = tmp_path / "manifests"
    _write_policy(manifest_dir, _policy({"NVDA": _rule("QUARANTINED", 0.0)}))

    snapshot = cf.snapshot_compounding_feedback_policy(manifest_dir)

    assert snapshot.state == "VALID"
    assert snapshot.policy is not None
    assert snapshot.policy["symbol_rules"]["NVDA"]["status"] == "QUARANTINED"
    with pytest.raises(FrozenInstanceError):
        snapshot.state = "ABSENT"  # ty: ignore[invalid-assignment]
    with pytest.raises(FrozenInstanceError):
        snapshot.policy = None  # ty: ignore[invalid-assignment]
    with pytest.raises(TypeError):
        snapshot.policy["symbol_rules"] = {}  # ty: ignore[invalid-assignment]


def test_snapshot_without_a_manifest_dir_is_absent_and_reads_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with _counting_policy_reads(monkeypatch, tmp_path) as reads:
        snapshot = cf.snapshot_compounding_feedback_policy(None)

    assert snapshot == cf.CompoundingFeedbackPolicySnapshot("ABSENT", None)
    assert reads.policy_loads == 0
    assert not reads.fs_calls


@pytest.mark.parametrize(
    ("state", "policy"),
    [
        ("VALID", None),
        ("ABSENT", {"symbol_rules": {}}),
        ("CORRUPT", {"symbol_rules": {}}),
        ("UNKNOWN", None),
        ("valid", {"symbol_rules": {}}),
        ("", None),
    ],
)
def test_snapshot_refuses_a_state_that_would_read_as_no_policy(
    state: str, policy: Mapping[str, Any] | None
) -> None:
    """A VALID snapshot with no policy, or an unknown state, would pass the gate as NEUTRAL."""
    with pytest.raises(ValueError, match="policy"):
        cf.CompoundingFeedbackPolicySnapshot(state, policy)  # ty: ignore[invalid-argument-type]


def test_snapshot_with_a_non_mapping_policy_fails_closed_in_the_gate() -> None:
    snapshot = cf.CompoundingFeedbackPolicySnapshot("VALID", ["NVDA"])  # ty: ignore[invalid-argument-type]

    gate = cf.evaluate_symbol_feedback_gate(None, "NVDA", policy_snapshot=snapshot)

    assert gate["allowed"] is False
    assert gate["status"] == "POLICY_CORRUPT_FAIL_CLOSED"


# --------------------------------------------------------------------------------------
# The gate: a snapshot answers exactly as the file does
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("case", _CASE_PARAMS)
def test_gate_answers_the_same_from_a_snapshot_as_from_the_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: _PolicyCase
) -> None:
    manifest_dir = _prepared_dir(tmp_path, case, 20)
    snapshot = cf.snapshot_compounding_feedback_policy(manifest_dir)
    slow = case.baseline_symbols < 20
    symbols = ["NVDA", "SY001"] if slow else [*(_symbol(i) for i in range(20)), "nvda", "ZZZZ", ""]
    lanes = [None, "ALPACA_PA1"] if slow else [None, "ALPACA_PA1", "alpaca_pa2", "IBKR_DU"]
    sides = [None, "LONG"] if slow else [None, "LONG", "SHORT", "BUY", "SELL", "sideways"]

    for symbol in symbols:
        for lane in lanes:
            for side in sides:
                from_file = cf.evaluate_symbol_feedback_gate(
                    manifest_dir, symbol, lane_account=lane, side=side
                )
                with _counting_policy_reads(monkeypatch, manifest_dir) as reads:
                    from_snapshot = cf.evaluate_symbol_feedback_gate(
                        manifest_dir, symbol, lane_account=lane, side=side, policy_snapshot=snapshot
                    )
                    without_dir = cf.evaluate_symbol_feedback_gate(
                        None, symbol, lane_account=lane, side=side, policy_snapshot=snapshot
                    )
                assert from_snapshot == from_file, (symbol, lane, side)
                assert without_dir == from_file, (symbol, lane, side)
                assert reads.status_loads == 0
                assert not reads.fs_calls


def test_snapshot_never_opens_the_legacy_status_only_path(tmp_path: Path) -> None:
    """A rule with no multiplier is honoured only from a caller's own override, never a file."""
    manifest_dir = tmp_path / "manifests"
    status_only = _policy({"NVDA": {"status": "NEUTRAL"}})
    _write_policy(manifest_dir, status_only)
    snapshot = cf.snapshot_compounding_feedback_policy(manifest_dir)

    from_file = cf.evaluate_symbol_feedback_gate(
        manifest_dir, "NVDA", _allow_legacy_status_only=True
    )
    from_snapshot = cf.evaluate_symbol_feedback_gate(
        manifest_dir, "NVDA", policy_snapshot=snapshot, _allow_legacy_status_only=True
    )
    from_override = cf.evaluate_symbol_feedback_gate(
        manifest_dir, "NVDA", policy_override=status_only, _allow_legacy_status_only=True
    )

    assert from_file["disarm_reason"] == "FEEDBACK_INVALID_NOTIONAL_MULTIPLIER:NVDA"
    assert from_snapshot == from_file
    assert from_override["allowed"] is True


def test_per_call_override_outranks_the_snapshot_and_the_file(tmp_path: Path) -> None:
    manifest_dir = tmp_path / "manifests"
    _write_policy(manifest_dir, _policy({"NVDA": _rule("QUARANTINED", 0.0)}))
    snapshot = cf.snapshot_compounding_feedback_policy(manifest_dir)
    allow = _policy({"NVDA": _rule("PROMOTED_WINNER")})

    quarantined = cf.evaluate_symbol_feedback_gate(manifest_dir, "NVDA", policy_snapshot=snapshot)
    overridden = cf.evaluate_symbol_feedback_gate(
        manifest_dir, "NVDA", policy_override=allow, policy_snapshot=snapshot
    )

    assert quarantined["allowed"] is False
    assert overridden == cf.evaluate_symbol_feedback_gate(
        manifest_dir, "NVDA", policy_override=allow
    )
    assert overridden["status"] == "PROMOTED_WINNER"


# --------------------------------------------------------------------------------------
# The ranking: same result as per-symbol reads, in every state
# --------------------------------------------------------------------------------------


def _decisions(
    candidates: list[dict[str, Any]],
    manifest_dir: Path,
    policy_snapshot: cf.CompoundingFeedbackPolicySnapshot | None,
) -> list[tuple[dict[str, Any], tuple[str, float, bool]]]:
    """Both per-symbol helpers, for every candidate."""
    return [
        (
            scanner.evaluate_decisive_moment_and_quality(
                row,
                mtf_sync={"mtf_sync_state": "STRONG_LONG"},
                manifest_dir=manifest_dir,
                policy_snapshot=policy_snapshot,
            ),
            scanner.classify_symbol_liquidity_quality(
                row, manifest_dir=manifest_dir, policy_snapshot=policy_snapshot
            ),
        )
        for row in candidates
    ]


@pytest.mark.parametrize("case", _CASE_PARAMS)
def test_ranking_matches_per_symbol_reads_in_every_policy_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: _PolicyCase
) -> None:
    count = case.baseline_symbols
    candidates = _universe(count)
    # Not candidates of their own: the builder disarms them by membership, without a gate call.
    snap_meta = {
        f"JUNK{idx}": {"symbol": f"JUNK{idx}", "last_price": 0.8, "dollar_vol": 1e5}
        for idx in range(3)
    }
    manifest_dir = _prepared_dir(tmp_path, case, count)

    with _reading_per_symbol(monkeypatch), _counting_policy_reads(monkeypatch, manifest_dir) as old:
        baseline = _rank(candidates, tmp_path, manifest_dir=manifest_dir, snap_meta=snap_meta)
        baseline_decisions = _decisions(candidates, manifest_dir, None)
    with _counting_policy_reads(monkeypatch, manifest_dir) as new:
        ranked = _rank(candidates, tmp_path, manifest_dir=manifest_dir, snap_meta=snap_meta)
    preloaded_snapshot = cf.snapshot_compounding_feedback_policy(manifest_dir)
    with _counting_policy_reads(monkeypatch, manifest_dir) as none:
        preloaded = _rank(
            candidates,
            tmp_path,
            manifest_dir=manifest_dir,
            policy_snapshot=preloaded_snapshot,
            snap_meta=snap_meta,
        )
        preloaded_decisions = _decisions(candidates, manifest_dir, preloaded_snapshot)

    # The baseline really is the old behaviour: two loads a symbol in the ranking (quality
    # tier, then the gate), then two in the decisive helper and one in the classifier.
    assert old.status_loads == 2 * count + 3 * count
    assert new.status_loads == 1
    assert none.status_loads == 0
    assert not none.fs_calls

    assert ranked == baseline
    assert preloaded == baseline
    assert preloaded_decisions == baseline_decisions
    for key in ("top_candidates", "disarmed_symbols", "disarmed_candidates"):
        assert ranked[key] == baseline[key], key
    assert [r["grand_rank"] for r in ranked["top_candidates"]] == [
        r["grand_rank"] for r in baseline["top_candidates"]
    ]
    for (new_dec, new_tier), (old_dec, old_tier) in zip(
        preloaded_decisions, baseline_decisions, strict=True
    ):
        for key in (
            "symbol_quality_tier",
            "confidence_tier",
            "recommended_cash_alloc_pct",
            "disarm_reasons",
        ):
            assert new_dec[key] == old_dec[key], key
        assert new_tier == old_tier

    quarantined = {
        r["symbol"]
        for r in ranked["disarmed_candidates"]
        if QUARANTINE_REASON in r["disarm_reasons"]
    }
    if case.state == "CORRUPT":
        assert ranked["top_candidates"] == []
        assert quarantined == {r["symbol"] for r in candidates}
    elif case.name == "valid_rich_rules":
        assert ranked["top_candidates"]
        assert quarantined
        assert quarantined < {r["symbol"] for r in candidates}
    else:
        assert ranked["top_candidates"]
        assert quarantined == set()


def test_every_corrupt_file_ranks_500_symbols_the_same_fail_closed_way(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The unparseable files are too slow to read per symbol; hold them to the fast baseline."""
    candidates = _universe(500)
    corrupt = [case for case in _CASES if case.state == "CORRUPT"]
    reference_dir = _prepared_dir(tmp_path, corrupt[0], 500)
    assert corrupt[0].baseline_symbols == 500
    with _reading_per_symbol(monkeypatch):
        reference = _rank(candidates, tmp_path, manifest_dir=reference_dir)

    for case in corrupt:
        manifest_dir = _prepared_dir(tmp_path / "all", case, 500)
        with _counting_policy_reads(monkeypatch, manifest_dir) as reads:
            ranked = _rank(candidates, tmp_path, manifest_dir=manifest_dir)
        assert ranked == reference, case.name
        assert reads.status_loads == 1, case.name
        assert len(ranked["disarmed_symbols"]) == 500, case.name


# --------------------------------------------------------------------------------------
# Read counts: one policy load for a 500-symbol ranking
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "case",
    [
        pytest.param(case, id=case.name)
        for case in _CASES
        if case.name
        in {
            "valid_rich_rules",
            "absent_file",
            "absent_directory",
            "corrupt_schema_mismatch",
            "corrupt_dangling_symlink",
            "corrupt_malformed_json",
        }
    ],
)
def test_500_symbol_ranking_loads_the_policy_exactly_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: _PolicyCase
) -> None:
    candidates = _universe(500)
    manifest_dir = _prepared_dir(tmp_path, case, 500)
    one_load = _one_load_fs_calls(monkeypatch, manifest_dir)

    with _counting_policy_reads(monkeypatch, manifest_dir) as reads:
        ranked = _rank(candidates, tmp_path, manifest_dir=manifest_dir)

    assert ranked["summary"]["total_candidates"] == 500
    assert reads.status_loads == 1
    assert reads.policy_loads == 1
    assert reads.fs_calls == one_load

    if case.baseline_symbols == 500:
        with (
            _reading_per_symbol(monkeypatch),
            _counting_policy_reads(monkeypatch, manifest_dir) as old,
        ):
            _rank(candidates, tmp_path, manifest_dir=manifest_dir)
        assert old.status_loads == 1000
        assert old.policy_loads == 1000
        assert old.fs_calls == Counter({name: n * 1000 for name, n in one_load.items()})


def test_ranking_without_a_manifest_dir_reads_no_policy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with _counting_policy_reads(monkeypatch, tmp_path) as reads:
        ranked = _rank(_universe(40), tmp_path, manifest_dir=None)

    assert reads.policy_loads == 0
    assert not reads.fs_calls
    assert ranked["top_candidates"]


def test_decisive_helper_alone_reads_the_policy_once_not_twice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest_dir = tmp_path / "manifests"
    _write_policy(manifest_dir, _policy({"NVDA": _rule("QUARANTINED", 0.0)}))
    row = _candidate(0)
    override_row = row | {"compounding_feedback_policy": _policy({"NVDA": _rule()})}

    with _reading_per_symbol(monkeypatch), _counting_policy_reads(monkeypatch, manifest_dir) as old:
        baseline = scanner.evaluate_decisive_moment_and_quality(row, manifest_dir=manifest_dir)
    with _counting_policy_reads(monkeypatch, manifest_dir) as new:
        decisive = scanner.evaluate_decisive_moment_and_quality(row, manifest_dir=manifest_dir)
    with _counting_policy_reads(monkeypatch, manifest_dir) as overridden:
        allowed = scanner.evaluate_decisive_moment_and_quality(
            override_row, manifest_dir=manifest_dir
        )
    with _counting_policy_reads(monkeypatch, manifest_dir) as undirected:
        no_dir = scanner.evaluate_decisive_moment_and_quality(row)

    assert old.status_loads == 2
    assert new.status_loads == 1
    assert decisive == baseline
    assert QUARANTINE_REASON in decisive["disarm_reasons"]
    assert decisive["symbol_quality_tier"] == "TIER_3_SMALL_CAP_OR_WIDE_SPREAD"
    assert overridden.policy_loads == 0
    assert QUARANTINE_REASON not in allowed["disarm_reasons"]
    assert undirected.policy_loads == 0
    assert not undirected.fs_calls
    assert QUARANTINE_REASON not in no_dir["disarm_reasons"]


# --------------------------------------------------------------------------------------
# Freshness: the next scan reads the file again
# --------------------------------------------------------------------------------------

_ALLOW_NVDA = _policy({"NVDA": _rule(), "SY002": _rule("STEPPED_DOWN", 0.35)})
_QUARANTINE_NVDA = _policy({"NVDA": _rule("QUARANTINED", 0.0, disarm_reason="NVDA_BLEED")})


def _nvda(doc: Mapping[str, Any]) -> tuple[bool, bool]:
    """(NVDA is ranked, NVDA is disarmed by the feedback quarantine)."""
    ranked = any(r["symbol"] == "NVDA" for r in doc["top_candidates"])
    disarmed = any(
        r["symbol"] == "NVDA" and QUARANTINE_REASON in r["disarm_reasons"]
        for r in doc["disarmed_candidates"]
    )
    assert ranked != ("NVDA" in doc["disarmed_symbols"])
    return ranked, disarmed


def _to_policy(doc: Mapping[str, Any]) -> Callable[[Path], None]:
    return lambda manifest_dir: _write_policy(manifest_dir, doc)


@pytest.mark.parametrize(
    ("before", "after", "ranked_before", "ranked_after"),
    [
        pytest.param(
            _to_policy(_ALLOW_NVDA),
            _to_policy(_QUARANTINE_NVDA),
            True,
            False,
            id="allowed_then_quarantined",
        ),
        pytest.param(
            _to_policy(_ALLOW_NVDA),
            lambda d: _write_raw(d, "{corrupt-json"),
            True,
            False,
            id="allowed_then_corrupt_json",
        ),
        pytest.param(
            _to_policy(_ALLOW_NVDA),
            lambda d: _write_policy(d, {"schema_version": "tier0.other.v1"}),
            True,
            False,
            id="allowed_then_schema_mismatch",
        ),
        pytest.param(
            lambda d: d.mkdir(parents=True),
            _to_policy(_QUARANTINE_NVDA),
            True,
            False,
            id="absent_then_quarantined",
        ),
        pytest.param(
            _to_policy(_QUARANTINE_NVDA),
            lambda d: _policy_path(d).unlink(),
            False,
            True,
            id="quarantined_then_deleted",
        ),
        pytest.param(
            _to_policy(_ALLOW_NVDA),
            lambda d: _policy_path(d).unlink(),
            True,
            True,
            id="allowed_then_deleted",
        ),
        pytest.param(
            lambda d: _write_raw(d, "{corrupt-json"),
            _to_policy(_ALLOW_NVDA),
            False,
            True,
            id="corrupt_then_repaired",
        ),
        pytest.param(
            _to_policy(_QUARANTINE_NVDA),
            _to_policy(_ALLOW_NVDA),
            False,
            True,
            id="quarantined_then_released",
        ),
    ],
)
def test_next_ranking_reads_the_policy_file_again(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    before: Callable[[Path], None],
    after: Callable[[Path], None],
    ranked_before: bool,
    ranked_after: bool,
) -> None:
    """No ranking is admitted on an earlier ranking's read, in either direction."""
    candidates = _universe(12)
    manifest_dir = tmp_path / "manifests"
    before(manifest_dir)

    first_snapshot = cf.snapshot_compounding_feedback_policy(manifest_dir)
    first_state, first_policy = first_snapshot.state, first_snapshot.policy
    first = _rank(candidates, tmp_path, manifest_dir=manifest_dir)
    assert _nvda(first) == (ranked_before, not ranked_before)

    after(manifest_dir)
    with _counting_policy_reads(monkeypatch, manifest_dir) as reads:
        second = _rank(candidates, tmp_path, manifest_dir=manifest_dir)
    assert reads.status_loads == 1
    assert _nvda(second) == (ranked_after, not ranked_after)

    # The second ranking is the one a process that never saw the first policy would build.
    with _reading_per_symbol(monkeypatch):
        assert second == _rank(candidates, tmp_path, manifest_dir=manifest_dir)

    # The first read itself never changes: only a caller that passes it on can still see it.
    assert (first_snapshot.state, first_snapshot.policy) == (first_state, first_policy)
    assert (
        _rank(candidates, tmp_path, manifest_dir=manifest_dir, policy_snapshot=first_snapshot)
        == first
    )
    assert cf.snapshot_compounding_feedback_policy(manifest_dir) is not first_snapshot


def test_no_snapshot_is_kept_in_module_state_between_rankings(tmp_path: Path) -> None:
    manifest_dir = tmp_path / "manifests"
    _write_policy(manifest_dir, _ALLOW_NVDA)
    _rank(_universe(12), tmp_path, manifest_dir=manifest_dir)
    scanner.evaluate_decisive_moment_and_quality(_candidate(0), manifest_dir=manifest_dir)

    def _holds_snapshot(value: Any) -> bool:
        if isinstance(value, cf.CompoundingFeedbackPolicySnapshot):
            return True
        if isinstance(value, Mapping):
            return any(_holds_snapshot(v) for v in (*value.keys(), *value.values()))
        if isinstance(value, (list, tuple, set, frozenset)):
            return any(_holds_snapshot(v) for v in value)
        return False

    for module in (scanner, cf):
        kept = [name for name, value in vars(module).items() if _holds_snapshot(value)]
        assert kept == [], (module.__name__, kept)


# --------------------------------------------------------------------------------------
# Per-row override: still decides for its own row
# --------------------------------------------------------------------------------------


def test_row_override_still_outranks_the_scan_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest_dir = tmp_path / "manifests"
    # On file: NVDA quarantined, SY004 free. Each row's own override says the opposite.
    _write_policy(manifest_dir, _policy({"NVDA": _rule("QUARANTINED", 0.0)}))
    candidates = _universe(12)
    candidates[0]["compounding_feedback_policy"] = _policy({"NVDA": _rule("PROMOTED_WINNER")})
    candidates[4]["compounding_feedback_policy"] = _policy({"SY004": _rule("QUARANTINED", 0.0)})
    # Not a mapping: no override at all, so this row falls back to the file.
    candidates[8]["compounding_feedback_policy"] = "not-a-policy"
    plain = _universe(12)

    with _reading_per_symbol(monkeypatch), _counting_policy_reads(monkeypatch, manifest_dir) as old:
        baseline = _rank(candidates, tmp_path, manifest_dir=manifest_dir)
    with _counting_policy_reads(monkeypatch, manifest_dir) as new:
        ranked = _rank(candidates, tmp_path, manifest_dir=manifest_dir)
    preloaded = _rank(
        candidates,
        tmp_path,
        manifest_dir=manifest_dir,
        policy_snapshot=cf.snapshot_compounding_feedback_policy(manifest_dir),
    )
    without_overrides = _rank(plain, tmp_path, manifest_dir=manifest_dir)

    # The two rows with a real override never read the file; the other ten read it twice each.
    assert old.status_loads == 2 * 10
    assert new.status_loads == 1
    assert ranked == baseline
    assert preloaded == baseline

    def _quarantined(doc: Mapping[str, Any]) -> set[str]:
        return {
            r["symbol"]
            for r in doc["disarmed_candidates"]
            if QUARANTINE_REASON in r["disarm_reasons"]
        }

    assert _quarantined(without_overrides) == {"NVDA"}
    assert _quarantined(ranked) == {"SY004"}
    assert any(r["symbol"] == "NVDA" for r in ranked["top_candidates"])

    for row in (candidates[0], candidates[4]):
        with _counting_policy_reads(monkeypatch, manifest_dir) as reads:
            decisive = scanner.evaluate_decisive_moment_and_quality(
                row,
                manifest_dir=manifest_dir,
                policy_snapshot=cf.CompoundingFeedbackPolicySnapshot("CORRUPT", None),
            )
        assert reads.policy_loads == 0
        assert (QUARANTINE_REASON in decisive["disarm_reasons"]) == (row["symbol"] == "SY004")


# --------------------------------------------------------------------------------------
# The whole scan: one read for its entries, one for its ranking, fresh on every scan
# --------------------------------------------------------------------------------------


def _offline_scanner(
    tmp_path: Path, now_utc: datetime, *, twin: bool = False
) -> scanner.ExtremeMoverScanner:
    """``ExtremeMoverScanner`` over generated bars and snapshots: no broker, no network."""
    # Twenty bars: enough for the scan, and under the count that starts the matrix-profile JIT.
    bars_start = now_utc.replace(second=0, microsecond=0) - timedelta(minutes=_SCAN_BARS)
    bars = [
        SimpleNamespace(
            timestamp=bars_start + timedelta(minutes=i),
            open=115.0 + i * 0.08,
            high=115.2 + i * 0.08,
            low=114.9 + i * 0.08,
            close=115.1 + i * 0.08,
            volume=20_000.0 * (4.0 if i == _SCAN_BARS - 1 else 1.0),
        )
        for i in range(_SCAN_BARS)
    ]

    def _snap(px: float, prev: float, volume: float) -> SimpleNamespace:
        return SimpleNamespace(
            latest_trade=SimpleNamespace(timestamp=now_utc, price=px),
            latest_quote=SimpleNamespace(
                timestamp=now_utc, bid_price=px - 0.02, ask_price=px + 0.02
            ),
            daily_bar=SimpleNamespace(
                timestamp=now_utc,
                open=prev,
                high=px + 0.2,
                low=px - 0.2,
                close=px,
                volume=volume,
                vwap=px,
            ),
            previous_daily_bar=SimpleNamespace(
                close=prev, volume=volume * 0.4, timestamp=now_utc - timedelta(days=1)
            ),
        )

    snaps = {
        "SPY": _snap(580.0, 579.0, 12_000_000.0),
        "QQQ": _snap(500.0, 499.0, 10_000_000.0),
        "SOXX": _snap(230.0, 229.0, 2_000_000.0),
        "RSP": _snap(175.0, 174.8, 1_500_000.0),
        "CBRS": _snap(117.0, 112.0, 4_000_000.0),
    }

    symbols = ("CBRS", "TWIN") if twin else ("CBRS",)
    if twin:
        snaps["TWIN"] = _snap(117.0, 112.0, 4_000_000.0)

    class _Screener:
        def get_market_movers(self, _req: Any) -> SimpleNamespace:
            return SimpleNamespace(
                gainers=[
                    SimpleNamespace(symbol=s, price=117.0, percent_change=4.46) for s in symbols
                ],
                losers=[],
            )

        def get_most_actives(self, _req: Any) -> SimpleNamespace:
            return SimpleNamespace(
                most_actives=[
                    SimpleNamespace(symbol=s, volume=4_000_000.0, trade_count=5000) for s in symbols
                ]
            )

    class _Data:
        def get_stock_snapshot(self, req: Any) -> dict[str, Any]:
            return {s: snaps[s] for s in req.symbol_or_symbols if s in snaps}

        def get_stock_bars(self, req: Any) -> SimpleNamespace:
            return SimpleNamespace(data={s: bars for s in req.symbol_or_symbols if s in snaps})

        def get_stock_trades(self, _req: Any) -> SimpleNamespace:
            return SimpleNamespace(data={})

    class _Trading:
        def _asset(self, symbol: str) -> SimpleNamespace:
            return SimpleNamespace(
                symbol=symbol,
                status="active",
                tradable=True,
                asset_class="us_equity",
                exchange=SimpleNamespace(value="NASDAQ"),
                shortable=True,
                easy_to_borrow=True,
            )

        def get_all_assets(self, _req: Any) -> list[SimpleNamespace]:
            return [self._asset(s) for s in snaps]

        def get_asset(self, symbol: str) -> SimpleNamespace:
            return self._asset(str(symbol).upper())

    return scanner.ExtremeMoverScanner(
        screener_client=_Screener(),
        data_client=_Data(),
        trading_client=_Trading(),
        pin_symbols=symbols,
        enable_sec_pit_catalysts=False,
        universe_cache_path=tmp_path / "u.json",
        split_cache_path=tmp_path / "s.json",
        adv20_cache_path=tmp_path / "a.json",
        multi_interval_manifest_path=tmp_path / "m.json",
    )


def test_scan_reads_the_policy_once_per_loop_and_again_on_the_next_scan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    now_utc = datetime(2026, 12, 1, 14, 35, tzinfo=UTC)
    manifest_dir = tmp_path / "manifests"
    out_file = manifest_dir / "live_whole_market_movers_manifest.json"
    _write_policy(manifest_dir, _policy({"CBRS": _rule()}))
    monkeypatch.setattr(scanner, "_load_persymbol_mtf_playback_lookup", lambda _d=None, **_kw: {})
    monkeypatch.setattr(scanner, "load_historical_edge_bridge", lambda **_kw: ({}, {}))
    sc = _offline_scanner(tmp_path, now_utc)

    def _scan() -> tuple[dict[str, Any], _PolicyReads]:
        with _counting_policy_reads(monkeypatch, manifest_dir) as reads:
            doc = sc.scan(top_k=10, output_path=out_file, now_utc=now_utc)
        return doc, reads

    def _quarantined(doc: Mapping[str, Any]) -> tuple[set[str], set[str]]:
        entries = {
            str(e["symbol"]) for e in doc["entries"] if QUARANTINE_REASON in e["disarm_reasons"]
        }
        ranking = {
            str(r["symbol"])
            for r in doc["grand_market_ranking"]["disarmed_candidates"]
            if QUARANTINE_REASON in r["disarm_reasons"]
        }
        return entries, ranking

    with _reading_per_symbol(monkeypatch):
        baseline, old = _scan()
    allowed, first = _scan()
    entry_symbols = {str(e["symbol"]) for e in allowed["entries"]}
    ranked_rows = int(allowed["grand_market_ranking"]["summary"]["total_candidates"])
    assert "CBRS" in entry_symbols
    assert _quarantined(allowed) == (set(), set())
    # The budgeter's own request counters move with every scan; everything else must match.
    assert {key for key in baseline if allowed[key] != baseline[key]} <= {"market_data_budgeter"}
    assert allowed["entries"] == baseline["entries"]
    assert allowed["grand_market_ranking"] == baseline["grand_market_ranking"]

    # One load for the entries loop and one for the ranking, however many symbols; the
    # per-symbol reads they replace were two a symbol in each. The four other loads resolve
    # the BE+fee bps of the four sessions, once per scan as before.
    assert first.status_loads == 2
    assert first.policy_loads == 2 + 4
    assert old.status_loads == 2 * len(entry_symbols) + 2 * ranked_rows
    assert old.policy_loads == old.status_loads + 4

    _write_policy(manifest_dir, _policy({"CBRS": _rule("QUARANTINED", 0.0)}))
    quarantined, second = _scan()
    assert second.status_loads == 2
    assert _quarantined(quarantined) == ({"CBRS"}, {"CBRS"})

    _write_raw(manifest_dir, "{corrupt-json")
    corrupt, third = _scan()
    assert third.status_loads == 2
    assert _quarantined(corrupt)[0] == entry_symbols
    assert corrupt["grand_market_ranking"]["top_candidates"] == []

    _policy_path(manifest_dir).unlink()
    released, fourth = _scan()
    assert fourth.status_loads == 2
    assert _quarantined(released) == (set(), set())


def test_first_hint_movers_stay_outside_the_feedback_policy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """First-hint discovery has never been gated by the policy file, and still is not."""
    manifest_dir = tmp_path / "manifests"
    candidates = _universe(40)
    _write_policy(
        manifest_dir, _policy({r["symbol"]: _rule("QUARANTINED", 0.0) for r in candidates})
    )

    with _counting_policy_reads(monkeypatch, manifest_dir) as reads:
        movers, anomalies, _summary = scanner.compute_first_hint_unusual_volume_movers(
            candidates,
            market_indicator_mtf_sync={"mtf_sync_state": "STRONG_LONG"},
            playback_manifest_dir=manifest_dir,
            playback_by_symbol={},
        )

    assert reads.policy_loads == 0
    assert not reads.fs_calls
    assert movers or anomalies
    assert all(QUARANTINE_REASON not in r["disarm_reasons"] for r in (*movers, *anomalies))


def test_policy_file_bytes_are_json_the_loader_accepts(tmp_path: Path) -> None:
    """Guard the fixtures themselves: the rich policy is one the real loader calls VALID."""
    manifest_dir = tmp_path / "manifests"
    _write_policy(manifest_dir, _policy(_rich_rules(40)))

    raw = json.loads(_policy_path(manifest_dir).read_text(encoding="utf-8"))

    assert raw["schema_version"] == cf.COMPOUNDING_FEEDBACK_SCHEMA
    assert cf.load_compounding_feedback_policy(manifest_dir) == raw
    assert {type(rule).__name__ for rule in raw["symbol_rules"].values()} == {"dict", "str"}


# Session measurements are checked at the file boundary used by both readers.
def _paper_clock(monkeypatch, now):
    from tests.test_stage400_ranking_contract_and_scanner_clock import _scan_evidence

    from tier0_sota.live import ranking_contract

    def produced(*, generated_at_utc, scan_code_digest, **kwargs):
        return _scan_evidence(generated_at_utc, scan_code_digest)

    observed = ranking_contract.capture_observer_clock_evidence(
        wall_utc=(now + timedelta(milliseconds=102)).isoformat(),
        boot_id="boot-a",
        boottime_ns=10**12 + 100_000_000,
        monotonic_ns=10**12 + 100_000_000,
        clock_resolution_us=1,
        read_host_clock=False,
    )
    monkeypatch.setattr(scanner, "capture_scan_clock_evidence", produced)
    monkeypatch.setattr(ranking_contract, "capture_observer_clock_evidence", lambda: observed)


_READ_LISTS = ("entries", "first_hint_unusual_volume_movers", "early_stage_ignition_movers")


def _session_document(
    tmp_path,
    monkeypatch,
    clock="09:14",
    *,
    prior=112.0,
    price=112.3,
    today=None,
    prior_day="2026-12-18",
    day="2026-12-21",
    split=False,
    sweep=True,
    volume=True,
    budget=None,
    paper=False,
    quiet=False,
    symbol="TWIN",
    climax=None,
    minute_lag=0,
    minute_close=None,
):
    from dataclasses import replace
    from zoneinfo import ZoneInfo

    ny = ZoneInfo("America/New_York")
    midnight = datetime.fromisoformat(day).replace(tzinfo=ny)
    local = datetime.fromisoformat(f"{day}T{clock}").replace(tzinfo=ny)
    if local.hour >= 20:
        local -= timedelta(days=1)
    now = local.astimezone(UTC)
    before = local < midnight.replace(hour=9, minute=30)
    if today is None:
        today = not before
    sc = replace(
        _offline_scanner(tmp_path, now - timedelta(minutes=minute_lag), twin=True),
        pin_symbols=(symbol,),
        enable_full_market_sweep=sweep,
        market_data_budgeter=budget or scanner.AlgoTraderPlusBudgeter(),
    )
    monkeypatch.setattr(scanner, "_load_persymbol_mtf_playback_lookup", lambda *a, **kw: {})
    monkeypatch.setattr(scanner, "load_historical_edge_bridge", lambda **kw: ({}, {}))
    if paper:
        _paper_clock(monkeypatch, now)
    else:
        monkeypatch.setattr(scanner, "resolve_running_code_digest", lambda: SCAN_DIGEST)
    if split:
        monkeypatch.setattr(
            scanner.ExtremeMoverScanner,
            "_load_recent_split_factors",
            lambda *_: {symbol: {"factor": 0.5, "ex_date": day}},
        )
    base = prior * (0.5 if split else 1.0)
    move = round((price / base - 1) * 100, 2)
    stale = prior - 100 if before or not today else move
    assert sc.screener_client is not None and sc.data_client is not None
    sc.screener_client.get_market_movers = lambda req: SimpleNamespace(
        gainers=[
            SimpleNamespace(symbol=symbol, price=prior if before else price, percent_change=stale)
        ],
        losers=[],
    )
    sc.screener_client.get_most_actives = lambda req: SimpleNamespace(most_actives=[])
    snaps = sc.data_client.get_stock_snapshot
    bars = sc.data_client.get_stock_bars
    calls = []

    def daily(stamp, px):
        return SimpleNamespace(timestamp=stamp, open=91.0, close=px, volume=60_000_000, vwap=92.0)

    stamp = datetime.fromisoformat(prior_day).replace(tzinfo=ny) if prior_day else None

    def snapshots(req):
        out = snaps(req)
        for sym in req.symbol_or_symbols:
            if sym == scanner.VIX_PROXY_SYMBOL:
                out[sym] = SimpleNamespace()
            if sym not in out:
                continue
            sn = out[sym]
            sn.latest_trade = SimpleNamespace(timestamp=now, price=price)
            sn.latest_quote = SimpleNamespace(
                timestamp=now, bid_price=price - 0.02, ask_price=price + 0.02
            )
            sn.daily_bar = daily(midnight, price) if today else daily(stamp, prior)
            sn.previous_daily_bar = (
                daily(stamp, prior)
                if today
                else daily(midnight - timedelta(days=6), prior if climax else 100.0)
            )
        return out

    def history(req):
        calls.append(req)
        if req.timeframe.value == scanner.TimeFrame.Hour.value:
            if callable(volume):
                return volume(req)
            # Only the first hour of each feed traded. Missing data is separate.
            return SimpleNamespace(
                data={
                    symbol: [
                        SimpleNamespace(
                            timestamp=req.start.replace(tzinfo=UTC),
                            volume=2_000_000
                            if paper
                            else (700 if req.feed == scanner.DataFeed.BOATS else 300),
                        )
                    ]
                }
                if volume
                else {}
            )
        out = bars(req)
        for seq in out.data.values():
            start = (90 if climax[0] == "LONG" else 110) if climax else base
            for i, bar in enumerate(seq):
                bar.close = start + (price - start) * (i + 1) / len(seq)
                bar.open, bar.high, bar.low = bar.close - 0.01, bar.close + 0.02, bar.close - 0.02
                bar.volume = (
                    200_000 if quiet else 200_000 * (1 + 0.5 * i) * (4 if i == len(seq) - 1 else 1)
                )
            if climax:
                side, ratio, z = climax
                sign = 1 if side == "LONG" else -1
                prior_bar, latest = seq[-2:]
                prior_bar.close = price + sign * 2
                prior_bar.open = prior_bar.close - sign * 0.1
                prior_bar.low = prior_bar.close - 0.2
                prior_bar.high = prior_bar.close + 0.2
                latest.open = price + sign * 0.5
                latest.high = price + (2.5 if sign > 0 else 0.1)
                latest.low = price - (0.1 if sign > 0 else 2.5)
                # One larger observation gives the desired population standard
                # deviation while preserving the prior mean of a million shares.
                n = len(seq) - 2
                delta = round(1_000_000 * (ratio - 1) / (z * n**0.5))
                for previous in seq[:-2]:
                    previous.volume = 1_000_000 - delta
                prior_bar.volume = 1_000_000 + n * delta
                latest.volume = round(1_000_000 * ratio)
        if minute_close is not None and symbol in out.data:
            latest = out.data[symbol][-1]
            latest.close = minute_close
            latest.high = max(latest.high, minute_close)
            latest.low = min(latest.low, minute_close)
        return out

    sc.data_client.get_stock_snapshot = snapshots
    sc.data_client.get_stock_bars = history
    dest = tmp_path / "manifests/live_whole_market_movers_manifest.json"
    sc.scan(now_utc=now, output_path=dest)
    return json.loads(dest.read_text()), calls


def _twin(doc):
    return next(row for row in doc["entries"] if row["symbol"] == "TWIN")


def _check_session_move(tmp_path, monkeypatch, clock, prior, price, move):
    doc, _ = _session_document(
        tmp_path, monkeypatch, clock, prior=prior, price=price, paper=move < 0
    )
    row = _twin(doc)
    assert row["prior_close"] == prior
    assert row["change_pct"] == row["session_move_pct"] == row["daily_change_pct"] == move
    if clock not in {"09:30", "11:00"}:
        if move < 0:
            assert row["sudden_volume_surge"] and row["side"] == "SELL"
        else:
            assert row["side"] == "BUY"
        assert row["rvol_normalized"] < 5


def _check_session_calendar(tmp_path, monkeypatch, day, prior_day):
    doc, _ = _session_document(tmp_path, monkeypatch, day=day, prior_day=prior_day)
    assert _twin(doc)["prior_close"] == 112
    assert _twin(doc)["prior_close_date"] == prior_day


def _check_session_split(tmp_path, monkeypatch, sweep):
    doc, _ = _session_document(tmp_path, monkeypatch, "21:00", price=56.15, split=True, sweep=sweep)
    assert _twin(doc)["prior_close"] == 56
    assert _twin(doc)["change_pct"] == 0.27
    assert _twin(doc)["split_adjusted"]


def _check_session_vix(tmp_path, monkeypatch):
    doc, _ = _session_document(tmp_path, monkeypatch, sweep=False)
    assert doc["macro_regime"]["vix_proxy_daily_pct"] == 0.268
    assert _twin(doc)["prior_close"] == 112


def _check_session_stale_mover_with_today_bar(tmp_path, monkeypatch):
    doc, _ = _session_document(tmp_path, monkeypatch, today=True, prior=90, price=95.4)
    assert _twin(doc)["change_pct"] == 6
    assert _twin(doc)["side"] == "BUY", _twin(doc)["potential_category"]


def _check_session_unknown(tmp_path, monkeypatch, prior_day):
    doc, _ = _session_document(tmp_path, monkeypatch, prior_day=prior_day)
    assert all(row["symbol"] != "TWIN" for name in _READ_LISTS for row in doc[name])
    row = next(r for r in doc["unknown_moves"] if r["symbol"] == "TWIN")
    assert row["reason"] and "side" not in row and "rank" not in row
    assert row["last_price"] == 112.3 and row["minute_bar"]["close"] == 112.3
    assert "TWIN" not in json.dumps(doc["grand_market_ranking"])


def _check_session_funded_document(tmp_path, monkeypatch, volume):
    import time

    monkeypatch.setattr(scanner, "FLAGSHIP_LIQUID_SYMBOLS", ("TWIN",))
    start = time.monotonic()
    doc, calls = _session_document(tmp_path, monkeypatch, price=118.72, volume=volume)
    assert time.monotonic() - start < 90
    row = _twin(doc)
    assert row["session_volume"] == (
        1000 + sum(200_000 * (1 + i * 0.5) * (4 if i == 19 else 1) for i in range(6, 20))
        if volume
        else None
    )
    assert row["volume_source"] == ("session_bars" if volume else "unknown")
    assert row["volume_feeds"] == ["boats", "sip"]
    assert row["last_session_dollar_vol"] == 112 * 60_000_000
    assert row["rvol_baseline_source"] == "same_session_minutes"
    assert row["rvol_normalized"] == 3.51
    ranked = doc["grand_market_ranking"]
    inspected = [*ranked["top_candidates"], *ranked["disarmed_candidates"]]
    assert any(item["symbol"] == "TWIN" for item in inspected)
    for item in inspected:
        assert item["prior_close_date"] == "2026-12-18"
        assert item["volume_breakpoint"]["tod_rvol"] is None
        assert item["volume_feeds"] and item["volume_source"]
    for item in doc["full_market_sweep_summary"]["pure_signed_pct_movers"]["top_gainers"]:
        assert item["prior_close_date"] == "2026-12-18"
        assert item["volume_feeds"] and item["volume_source"]
    hourly = [req for req in calls if req.timeframe.value == scanner.TimeFrame.Hour.value]
    assert len(hourly) == 2
    assert all("TWIN" in req.symbol_or_symbols for req in hourly)
    for key in _READ_LISTS:
        assert doc[key], key
        for item in doc[key]:
            assert item["side"] in {"BUY", "SELL"}
            for name in ("rvol", "rvol_normalized", "prior_close"):
                assert item.get(name) is None or type(item[name]) in (int, float)
            assert item.get("prior_close") is None or item["prior_close"] > 0
            assert item.get("vwap") != 92 and item.get("technicals", {}).get("vwap") != 92
            assert item.get("intraday_from_open_pct") is None
            assert item["prior_close_date"] == "2026-12-18"
            assert item["volume_feeds"] and item["volume_source"]
            assert item.get("daily_rvol") is item.get("tod_rvol") is None


def _check_session_late_first_trade(tmp_path, monkeypatch):
    doc, _ = _session_document(tmp_path, monkeypatch, "09:35", today=False)
    assert _twin(doc)["prior_close"] == 112
    assert _twin(doc)["change_pct"] == 0.27


def _check_session_regular_document(tmp_path, monkeypatch, clock):
    import hashlib

    doc, _ = _session_document(tmp_path, monkeypatch, clock)
    assert _twin(doc)["prior_close"] == 112
    extra = {
        "natr_status",
        "natr_valid_bars",
        "natr_invalid_bars",
        "natr_gaps",
        "natr_cause",
        "ssr_by_symbol",
        "ssr_windows",
        "ssr_status",
        "ssr_source",
        "ssr_symbol",
        "ssr_as_of_utc",
        "ssr_feed",
        "best_bid",
        "best_ask",
        "unknown_moves",
        "prior_close_date",
        *ADDED_FIELDS,
        "last_session_dollar_vol",
        "session_volume",
        "volume_source",
        "volume_feeds",
    }

    def original(value):
        if isinstance(value, list):
            return [original(x) for x in value]
        if isinstance(value, dict):
            return {
                k: original(v)
                for k, v in value.items()
                if k not in extra
                and not (k == "latest_quote_timestamp_utc" and "ssr_windows" in value)
            }
        return value

    doc["full_market_sweep_summary"]["elapsed_secs"] = 0
    # Restore the pre-SSR budget after one daily and two minute pages.
    doc["market_data_budgeter"]["window_used"] -= 3
    doc["market_data_budgeter"]["remaining"] += 3
    payload = json.dumps(original(doc), sort_keys=True).replace(str(tmp_path), "TMP")
    assert (
        hashlib.sha256(payload.encode()).hexdigest()
        == {
            "09:35": "69da3d7ffcd38147b9e69acb0a68a62312665d44bd5d8e4889bae01e36542f1c",
            "11:00": "318e0abf21247acf7d9136ba57f73d49967792715f430c89973a0a9fe7de58fa",
        }[clock]
    )


def _check_session_held_position(tmp_path, monkeypatch, side):
    """The unknown list cannot supply a route, climax row or house-money add."""
    import time
    from decimal import Decimal

    from tests.test_item736_early_below_entry_autosell import _guard, _paper_lane

    from tier0_sota.live import execution, paper_farm

    monkeypatch.setenv(execution.PAPER_EARLY_BELOW_ENTRY_AUTOSELL_ENV, "true")
    known, _ = _session_document(tmp_path / "known", monkeypatch, "11:00")
    unknown, _ = _session_document(tmp_path / "missing", monkeypatch, "11:00", prior_day=None)
    assert _twin(known)
    assert any(r["symbol"] == "TWIN" for r in unknown["unknown_moves"])
    expected = []
    for i, doc in enumerate((known, unknown)):
        reader = execution._merge_scanner_candidate_rows(doc, default_session="RTH")
        rows = paper_farm._paper_scanner_rows(doc, {})
        assert ("TWIN" in rows) == ("TWIN" in reader) == (i == 0)
        lane = _paper_lane(tmp_path / str(i))
        guard = _guard(lane, symbol="TWIN", side=side)
        guard.pyramid_scan_generation = "previous"
        guard.conviction_score = Decimal("0.99")
        generation = doc["generated_at_utc"]
        execution._sync_guard_pyramid_metadata(
            guard, scan_generation=generation, macro_regime=0, row_meta=rows.get("TWIN")
        )
        if not i:
            # With an eligible opposite route, the row itself can trigger a flip.
            opposite = dict(
                symbol="TWIN",
                session="RTH",
                extreme_mover_eligible=True,
                early_ignition_detected=True,
                change_pct=-6 if side == "LONG" else 6,
                side="SELL" if side == "LONG" else "BUY",
                shortable=True,
                easy_to_borrow=True,
                borrow_source="alpaca_paper_asset",
            )
            assert execution.guard_should_flatten_for_flip(
                guard, market_regime=0, rows={"TWIN": opposite}, session="RTH"
            )
        else:
            assert guard.pyramid_scan_generation is guard.conviction_score is None
            assert not execution.guard_should_flatten_for_flip(
                guard, market_regime=0, rows=reader, session="RTH"
            )
            assert guard.reverse_candidate is None and not guard.reverse_flatten
            guard.lock_tier = 1
            lane.margin_snapshot = SimpleNamespace()
            reason, _ = execution._pyramid_in_memory_preflight_reason(
                lane, guard, session="RTH", minute_et=660, scan_generation=generation
            )
            assert reason == "PYRAMID_METADATA_UNAVAILABLE"
            guard.lock_tier = 0
        assert execution.guard_should_flatten_for_flip(
            guard, market_regime=-1 if side == "LONG" else 1, rows=reader, session="RTH"
        )
        entry = guard._reference_entry_price()
        assert entry is not None
        protection = (guard.stop, guard.initial, guard._trail_spec("RTH", entry))
        guard.last_exit_check = time.monotonic()
        for px in ("99.88", "99.87") if side == "LONG" else ("100.12", "100.13"):
            guard.on_price(Decimal(px), "RTH")
        assert guard.triggered and guard.trigger_cause == "ADVERSE_BELOW_ENTRY_CUT"
        assert guard.reverse_candidate is None and not guard.reverse_flatten
        stopped = _guard(lane, symbol="TWIN", side=side)
        execution._sync_guard_pyramid_metadata(
            stopped, scan_generation=generation, macro_regime=0, row_meta=rows.get("TWIN")
        )
        stopped.last_exit_check = time.monotonic()
        stopped.on_price(Decimal("97.90" if side == "LONG" else "102.10"), "RTH")
        assert stopped.triggered and stopped.trigger_cause == "STOP_BREACH"
        expected.append(protection)
    assert expected[0] == expected[1]


def _check_session_held_time_exit(tmp_path, monkeypatch, side):
    from tests.alpaca_sim import FaultInjectingAlpacaSim

    from tier0_sota.live import execution, paper_farm, runner

    now = datetime(2026, 12, 21, 20, 50, tzinfo=UTC)
    for label, prior_day in (("known", "2026-12-18"), ("unknown", None)):
        folder = tmp_path / label
        doc, _ = _session_document(folder, monkeypatch, "15:50", prior_day=prior_day)
        rows = paper_farm._paper_scanner_rows(doc, {})
        sims = {
            a: FaultInjectingAlpacaSim(start=now, session="RTH")
            for a in paper_farm.ALPACA_LANE_PROFILES
        }
        sim = sims["ALPACA_PA1"]
        sim.set_account(equity="100", last_equity="100", multiplier="1")
        sim.set_asset("TWIN", marginable=False)
        sim.set_price("TWIN", "150.00")
        sim.open_position("TWIN", 1 if side == "LONG" else -1, "150.00")
        farm = paper_farm.PaperFarmCoordinator(folder, alpaca_clients=sims)
        runner.refresh_accounts(farm, now, "RTH", publish=False)
        guards = {}
        (guard,) = execution.adopt_unmanaged_broker_positions(
            farm, guards, session="RTH", now_utc=now
        )
        execution._sync_guard_pyramid_metadata(
            guard, scan_generation=doc["generated_at_utc"], row_meta=rows.get("TWIN")
        )
        assert execution.reconcile_eod_regt_trims(farm, guards, session="RTH", now_utc=now) == [
            "ALPACA_PA1:TWIN:REGT_TRIM_FULL_FLATTEN"
        ]
        assert guard.is_regt_trim_flatten and guard.reverse_candidate is None
        guard.last_exit_check = 0.0
        execution.reconcile_eod_regt_trims(farm, guards, session="RTH", now_utc=now)
        sim.advance(1)
        assert sim.inspect_position("TWIN") is None


def _check_session_conflicting_closes(tmp_path, monkeypatch):
    base = scanner._SessionBase.at(datetime(2026, 12, 21, 14, 14, tzinfo=UTC), {})
    stamp = datetime(2026, 12, 18, 5, tzinfo=UTC)
    snapshot = SimpleNamespace(
        daily_bar=SimpleNamespace(timestamp=stamp, close=100),
        previous_daily_bar=SimpleNamespace(timestamp=stamp, close=101),
    )
    assert base.resolve("TWIN", snapshot) is None
    snapshot.previous_daily_bar.close = 100
    assert base.resolve("TWIN", snapshot) == (snapshot.daily_bar, 100, 1)


def _check_session_opening_minutes(tmp_path, monkeypatch):
    # Only the last five of the twenty returned bars belong to the new session.
    doc, _ = _session_document(tmp_path, monkeypatch, "20:05", prior=100, price=106)
    first_open = 100 + 6 * 16 / 20 - 0.01
    assert _twin(doc)["intraday_window_pct"] == round((106 / first_open - 1) * 100, 2)


def _check_session_partial_hour(tmp_path, monkeypatch, lag):
    from concurrent.futures import Future

    # Complete both feeds deterministically so missing hours cannot mask a missing tail.
    def hours(*_):
        result = {}
        for feed in (scanner.DataFeed.BOATS, scanner.DataFeed.SIP):
            future = Future()
            future.set_result({"TWIN": 500.0})
            result[feed] = future
        return result

    monkeypatch.setattr(scanner.ExtremeMoverScanner, "_start_session_volume", hours)
    doc, _ = _session_document(
        tmp_path, monkeypatch, prior=100, price=104, minute_close=106, minute_lag=lag
    )
    row = _twin(doc)
    if lag:
        assert row["session_volume"] is None and row["volume_source"] == "unknown"
    else:
        assert row["session_volume"] > 1000
        # The closed minute and snapshot disagree. The candidate's move is stale.
        assert row["last_price"] == 106
        assert row["change_pct"] == row["session_move_pct"] == 6


def _check_session_optional_transport(tmp_path, monkeypatch, fault):
    import time

    import requests
    from requests.adapters import HTTPAdapter

    now = datetime(2026, 12, 21, 2, tzinfo=UTC)  # 21:00 New York, one completed hour.
    cycle = scanner.ObserverCycle(now, time.monotonic(), [])
    expected = {
        "reset": requests.ConnectionError,
        "read": requests.ReadTimeout,
        "body": requests.Timeout,
        "status": requests.HTTPError,
    }[fault]

    def send(adapter, request, *args):
        assert isinstance(adapter, scanner.ObserverDeadlineHTTPAdapter)
        if fault == "reset":
            raise requests.ConnectionError("reset") from ConnectionResetError()
        if fault == "read":
            raise requests.ReadTimeout("read timeout")
        if fault == "body":
            raise requests.ConnectionError("body timeout") from TimeoutError()
        response = requests.Response()
        response.status_code = 500
        response._content = b"{}"
        response._content_consumed = True
        return response

    monkeypatch.setattr(HTTPAdapter, "send", send)
    errors = []
    with requests.Session() as session:

        def get(path, **kwargs):
            try:
                return session.get("https://fixture.invalid" + path).json()
            except requests.RequestException as exc:
                errors.append(exc)
                raise

        client = SimpleNamespace(_session=session, get=get)
        cycle.mount(client)
        sc = scanner.ExtremeMoverScanner(
            data_client=client,
            observer=cycle,
            market_data_budgeter=scanner.AlgoTraderPlusBudgeter(),
        )

        def required():
            # Only the test waits, forcing the optional error to land during this stage.
            (future,) = sc._start_session_volume(["TWIN"], now).values()
            assert future is not None and future.result(timeout=5) == {}
            assert len(errors) == 1 and isinstance(errors[0], expected)
            cycle.remaining()

        cycle.call("regime_warmup", 10, required)
        assert cycle.status["regime_warmup"] == "ok"

        # A required request must still latch even when the client catches the exception.
        def caught():
            with pytest.raises(expected):
                get("/required")

        with pytest.raises(expected):
            cycle.call("vix", 10, caught)


def _check_session_optional_volume_never_waits(tmp_path, monkeypatch):
    from threading import Event

    blocked, release = Event(), Event()

    def slow(req):
        blocked.set()
        if not release.wait(10):
            raise AssertionError("scan waited for optional volume")
        return SimpleNamespace(data={})

    try:
        doc, _ = _session_document(tmp_path, monkeypatch, volume=slow)
        assert blocked.is_set() and _twin(doc)["session_volume"] is None
    finally:
        release.set()


def _check_session_optional_volume_respects_reserve(tmp_path, monkeypatch):
    budget = scanner.AlgoTraderPlusBudgeter(limit_rpm=1000, safety_floor=1000)
    doc, calls = _session_document(tmp_path, monkeypatch, budget=budget)
    assert not any(req.timeframe.value == scanner.TimeFrame.Hour.value for req in calls)
    assert _twin(doc)["session_volume"] is None
    assert _twin(doc)["rvol"] == 3.51
    assert not budget.throttle_waits


def _check_session_plan(tmp_path, monkeypatch, clock, prior, price, expect, quiet=False):
    from tests.alpaca_sim import FaultInjectingAlpacaSim

    from tier0_sota.live import paper_farm as pf

    doc, _ = _session_document(
        tmp_path, monkeypatch, clock, prior=prior, price=price, paper=True, quiet=quiet
    )
    rows = pf._paper_scanner_rows(doc, {})
    row = rows["TWIN"]
    farm = pf.PaperFarmCoordinator(
        tmp_path / "manifests",
        alpaca_clients={a: FaultInjectingAlpacaSim() for a in pf.ALPACA_LANE_PROFILES},
    )

    def route(item):
        return farm.route_situations(
            item,
            rows | {"TWIN": item},
            session=row["session"],
            macro_regime=1,
            ibkr_ready=False,
            now_s=datetime.fromisoformat(doc["generated_at_utc"]).timestamp(),
            adverse_watch_symbols={},
            market_indicator_mtf_sync=doc["market_indicator_mtf_sync"],
        )

    plan = route(row)
    if not expect:
        if quiet:
            from tests.test_item736_early_below_entry_autosell import _guard, _paper_lane

            from tier0_sota.live import execution

            assert _twin(doc)["side"] == "BUY"
            decisive = pf.evaluate_mtf_decisive_entry(
                row, manifest_dir=tmp_path / "manifests", environment="PAPER", side=row["side"]
            )
            assert not decisive["admitted"]
            guard = _guard(_paper_lane(tmp_path), symbol="TWIN", side="LONG")
            assert not execution.guard_should_flatten_for_flip(
                guard, market_regime=0, rows=rows, session=row["session"]
            )
        assert plan is None
        return
    assert isinstance(plan, pf.PaperLaneEntryPlan)
    assert plan.side == "LONG" and plan.qty > 0
    assert "TOD_RVOL_UNKNOWN" in plan.decisive_warnings
    assert row["volume_breakpoint"]["tod_rvol"] is None

    def confidence(item, **kwargs):
        return pf._extract_opportunity_confidence_from_row(
            item, source="TWIN", side="LONG", session=row["session"], macro_regime=1, **kwargs
        )

    def measured(value):
        return row | {"volume_breakpoint": row["volume_breakpoint"] | {"tod_rvol": value}}

    missing = row | {"volume_breakpoint": dict(row["volume_breakpoint"])}
    del missing["volume_breakpoint"]["tod_rvol"]
    missing.pop("tod_rvol", None)
    assert "TOD_RVOL_UNKNOWN" in route(missing).decisive_warnings
    assert "TOD_RVOL_UNKNOWN" not in route(measured(0)).decisive_warnings
    zero = confidence(measured(0))
    assert zero is not None and not zero.early_extreme_volume_confirmed
    for item in (row, missing):
        assert confidence(item) is None
        assert confidence(item, environment="LIVE") is None
        assert confidence(item, environment="PAPER") == zero
    numeric = confidence(measured(2.5))
    assert numeric is not None
    for env in (None, "PAPER", "LIVE"):
        assert confidence(measured(2.5), environment=env) == numeric
        assert confidence(measured("2.5"), environment=env) == numeric
        for invalid in ("bad", float("nan"), -1, True, False):
            assert confidence(measured(invalid), environment=env) is None


def _check_session_climax(tmp_path, monkeypatch, clock, side, symbol, ratio, z):
    from decimal import Decimal

    from tests.test_item736_early_below_entry_autosell import _guard, _paper_lane

    from tier0_sota import conviction
    from tier0_sota.live import execution, paper_farm

    price = 100
    prior = 106 if side == "LONG" else 94
    doc, _ = _session_document(
        tmp_path,
        monkeypatch,
        clock,
        prior=prior,
        price=price,
        climax=(side, ratio, z),
        symbol=symbol,
        paper=True,
    )
    row = paper_farm._paper_scanner_rows(doc, {})[symbol]
    assert row["volume_breakpoint"]["tod_rvol"] is None
    guard = _guard(_paper_lane(tmp_path), symbol=symbol, side=side)
    guard.parent.filled_avg_price = "90" if side == "LONG" else "110"
    guard.stop = guard.initial = Decimal("88" if side == "LONG" else "112")
    execution._sync_guard_pyramid_metadata(
        guard, row_meta=row, scan_generation=doc["generated_at_utc"]
    )
    level = Decimal(str(row["reversal_convergence"]["reconcile_level_px"]))
    trade = level + Decimal("-0.01" if side == "LONG" else "0.01")
    req = guard._build_extreme_volume_reconcile_input(
        trade, row["session"], now_utc=datetime.fromisoformat(doc["generated_at_utc"])
    )
    assert req is not None
    ok, decision, _ = guard.maybe_trigger_extreme_volume_reconcile_reverse(
        req, now_utc=datetime.fromisoformat(doc["generated_at_utc"])
    )
    assert req.climax_bar_vol_ratio == Decimal(str(ratio))
    assert req.climax_vol_zscore == Decimal(str(z))
    assert req.failed_continuation
    assert req.tod_rvol == 0
    proxy = conviction.VERIFIED_LEVERAGED_PROXY_MAP.get(symbol)
    mapped = bool(proxy and proxy.short_proxy)
    if side == "LONG":
        assert mapped == (symbol == "SOXX")
    if ratio < 3.5 or z < 3:
        assert decision.blocked_reason == "CLIMAX_VOLUME_SHOCK_NOT_MET"
    elif side == "LONG" and not mapped and (req.session == "OVERNIGHT" or not req.etb_available):
        assert decision.blocked_reason in {
            "OVERNIGHT_SHORT_REQUIRES_VERIFIED_INVERSE_HEDGE",
            "SHORT_NOT_ETB_AND_NO_VERIFIED_INVERSE_HEDGE",
        }
        assert guard.is_climax_close_only
    expected = ratio >= 3.5 and z >= 3
    assert ok == guard.reverse_flatten == guard.triggered == expected


def check_session_publications(tmp_path: Path, subtests: pytest.Subtests) -> None:
    """Exercise the scanner's split, prior-close, VWAP, volume and proxy contract."""

    def check(verify, *args: Any) -> None:
        case = verify.__name__.removeprefix("_check_session_")
        folder = tmp_path / case / "-".join(map(str, args)).replace(":", "_")
        with subtests.test(case, inputs=args), pytest.MonkeyPatch.context() as local:
            verify(folder, local, *args)

    for fault in ("reset", "read", "body", "status"):
        check(_check_session_optional_transport, fault)
    check(_check_session_conflicting_closes)
    check(_check_session_opening_minutes)
    for lag in (0, 14):
        check(_check_session_partial_hour, lag)
    for clock in ("21:00", "09:14"):
        for side, symbol in (("LONG", "SOXX"), ("SHORT", "TWIN")):
            for ratio, z in ((3.5, 3.0), (3.5, 2.9), (3.4, 3.0)):
                check(_check_session_climax, clock, side, symbol, ratio, z)
        check(_check_session_climax, clock, "LONG", "TWIN", 3.5, 3.0)
        for price in (108.6, 110.208):
            check(_check_session_plan, clock, 112, price, False, True)
        for prior, price, expect in (
            (100, 106, True),
            (90, 95.4, True),
            (112, 112.3, False),
            (100, 100.3, False),
        ):
            check(_check_session_plan, clock, prior, price, expect)
    for prior, price, move in (
        (112, 112.3, 0.27),
        (112, 108.6, -3.04),
        (90, 95.4, 6.0),
        (100, 106, 6.0),
        (100, 100.3, 0.3),
    ):
        for clock in ("21:00", "09:14", "09:29:59", "09:30", "11:00"):
            check(_check_session_move, clock, prior, price, move)
    for day, prior_day in (
        ("2026-12-21", "2026-12-18"),
        ("2026-09-08", "2026-09-04"),
        ("2026-11-30", "2026-11-27"),
    ):
        check(_check_session_calendar, day, prior_day)
    for sweep in (True, False):
        check(_check_session_split, sweep)
    check(_check_session_vix)
    check(_check_session_stale_mover_with_today_bar)
    for stamp in (None, "2026-12-17"):
        check(_check_session_unknown, stamp)
    for volume in (True, False):
        check(_check_session_funded_document, volume)
    check(_check_session_late_first_trade)
    for clock in ("09:35", "11:00"):
        check(_check_session_regular_document, clock)
    for side in ("LONG", "SHORT"):
        check(_check_session_held_position, side)
        check(_check_session_held_time_exit, side)
    check(_check_session_optional_volume_never_waits)
    check(_check_session_optional_volume_respects_reserve)
