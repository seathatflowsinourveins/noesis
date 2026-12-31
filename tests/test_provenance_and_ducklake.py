"""Tests for BacktestRunManifestV1, MLflow log_input/artifacts, Optuna single-DB,
PREWALL_LAKE_MANIFEST full sizing, canonical dossiers, and OSI DuckLake L11 ledger.
"""

from __future__ import annotations

import copy
import json
import tomllib
from collections.abc import Callable, Mapping
from datetime import UTC, date, datetime
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from zoneinfo import ZoneInfo

import mlflow
import mlflow.tracking._tracking_service.utils as tracking_utils
import mlflow.tracking.fluent as fluent
import numpy as np
import optuna
import polars as pl
import pytest
from pydantic import ValidationError
from tests import test_gate1_fail_closed_and_manifest_v2 as g1m

from tier0_sota import catalyst_feeds as feeds
from tier0_sota import definitions as defs_mod
from tier0_sota import provenance as prov
from tier0_sota import research
from tier0_sota.discovery import PreWallViolationError
from tier0_sota.live import merit

REPO_ROOT = Path(__file__).resolve().parents[1]

_DAY_NS = 86_400_000_000_000
_LABEL_NS = 900_000_000_000
_LOOKBACK_NS = 3 * _DAY_NS
# The pinned 4 bps/side schedule: 8 bps round trip at 1x and 16 bps at 2x.
_COST_1X, _COST_2X = 0.0008, 0.0016
_ISSUERS: dict[str, int | None] = {"ABC": 1001, "XYZ": 1002, "SPY": None}
_ET = ZoneInfo("America/New_York")
_WINDOW_T0 = {
    "FIT": int(datetime(2026, 1, 5, 14, 30, tzinfo=UTC).timestamp()) * 10**9,
    "HOLDOUT": prov.PREWALL_HOLDOUT_START_UTC_NS + 3_600 * 10**9,
}


def _reseal(evidence: dict[str, Any]) -> dict[str, str]:
    """Digests an applicant could compute over its own evidence."""
    ledger = prov.CausalDecisionLedgerV2.model_validate(evidence["decision_ledger"])
    population = prov.EdgarFilingPopulationV2.model_validate(evidence["edgar_population"])
    return {
        "manifest_sha256": evidence["manifest"]["manifest_sha256"],
        "decision_ledger_sha256": prov.compute_causal_document_sha256(ledger),
        "edgar_population_sha256": prov.compute_causal_document_sha256(population),
    }


def _costed(leg: str, return_1x: float) -> dict[str, Any]:
    """Fill prices and both net returns of one trade that earns `return_1x` after 8 bps."""
    gross = return_1x + _COST_1X
    return {
        "entry_fill_price": "100.00",
        "exit_fill_price": f"{100 * (1 + (gross if leg == 'LONG' else -gross)):.12f}",
        "return_1x": return_1x,
        "return_2x": gross - _COST_2X,
    }


def _filing_history() -> list[dict[str, Any]]:
    """Every filing of the study. Both windows observe this one history, each accession once.

    Every filing is accepted at 17:45 ET and becomes public the next morning at 06:00 ET. The first
    four filings numbered from 10 are public before FIT ends, inside the HOLDOUT lookback.
    """
    return [
        {
            "accession_number": f"{cik:010d}-26-{first + i:06d}",
            "cik": cik,
            "form_type": "8-K",
            "items": "2.02,9.01",
            "accepted_at_ns": _WINDOW_T0[window] + (i - 1) * 10 * _DAY_NS - 56_700 * 10**9,
            "disseminated_at_ns": _WINDOW_T0[window] + (i - 1) * 10 * _DAY_NS - 12_600 * 10**9,
        }
        for window, first, count in (("FIT", 0, 8), ("HOLDOUT", 10, 3))
        for i in range(count)
        for cik in (1001, 1002)
    ]


def _known_filings(filings: list[dict[str, Any]], symbol: str, ts: int) -> list[dict[str, Any]]:
    """The filings a decision on `symbol` at `ts` has to cite."""
    return [
        f
        for f in filings
        if f["cik"] == _ISSUERS[symbol] and ts - _LOOKBACK_NS <= f["disseminated_at_ns"] <= ts
    ]


def _in_ledger_order(decisions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    names = ("decision_ts_ns", "strategy_id", "leg", "symbol")
    return sorted(decisions, key=lambda d: tuple(d[name] for name in names))


def _causal_window(
    window: str,
    parent: str | None = None,
    *,
    long_returns: Mapping[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Synthetic evidence for two arms: `primary` passes every leg, `short_fails` only the SHORT.

    The failing SHORT is hidden by a passing COMBINED average and by the passing `primary` arm.
    `long_returns` replaces the LONG returns of an arm.
    """
    t0, step = _WINDOW_T0[window], _DAY_NS if window == "FIT" else 4 * 3_600 * 10**9
    start, end = t0 - 20 * _DAY_NS, prov.PROMOTION_WINDOW_BOUNDS_V2[window][1]
    population = {
        "schema_version": prov.EDGAR_POPULATION_V2_SCHEMA,
        "window": window,
        "universe_sha256": "e" * 64,
        "window_start_ns": start,
        "window_end_ns": end,
        "issuers": dict(_ISSUERS),
        "filings": [f for f in _filing_history() if start <= f["disseminated_at_ns"] <= end],
    }
    noise = 0.0002 + 0.0025 * np.random.default_rng(7).standard_normal(64)
    returns = {
        "primary": {"LONG": g1m._strong_returns(101), "SHORT": g1m._strong_returns(202)},
        "short_fails": {"LONG": g1m._strong_returns(404) - 0.004, "SHORT": noise},
    }
    for arm, series in (long_returns or {}).items():
        returns[arm]["LONG"] = series
    decisions: list[dict[str, Any]] = []
    for a, (arm, by_leg) in enumerate(returns.items()):
        for b, (leg, series) in enumerate(by_leg.items()):
            symbol = "ABC" if leg == "LONG" else "XYZ"
            for i, value in enumerate(series.tolist()):
                ts = t0 + i * step + (2 * a + b) * 10**9
                decisions.append(
                    {
                        "decision_id": f"{window}-{arm}-{leg}-{i:03d}",
                        "strategy_id": arm,
                        "leg": leg,
                        "symbol": symbol,
                        "decision_ts_ns": ts,
                        "label_end_ts_ns": ts + _LABEL_NS,
                        "params_fit_end_ns": None,
                        **_costed(leg, value),
                        "filings": _known_filings(population["filings"], symbol, ts),
                    }
                )
    ledger = {
        "schema_version": prov.CAUSAL_DECISION_LEDGER_V2_SCHEMA,
        "study_id": "causal_two_window_study",
        "window": window,
        "universe_sha256": "e" * 64,
        "filing_lookback_ns": _LOOKBACK_NS,
        "decisions": _in_ledger_order(decisions),
    }
    return {
        "manifest": _honest_manifest(ledger, parent),
        "decision_ledger": ledger,
        "edgar_population": population,
    }


def _honest_manifest(ledger: dict[str, Any], parent: str | None = None) -> dict[str, Any]:
    """The sealed manifest whose claims are exactly what the reported ledger returns give."""
    window, decisions = ledger["window"], ledger["decisions"]
    receipts = {"LONG": g1m._eligible_l1_receipt("BUY"), "SHORT": g1m._eligible_l1_receipt("SELL")}
    payload = g1m._build_full_manifest_v2_payload(
        window=window,
        parent_manifest_sha256=parent,
        l1_buy=receipts["LONG"],
        l1_sell=receipts["SHORT"],
    )
    rng = np.random.default_rng(303)
    trials = [0.001 + 0.0025 * rng.standard_normal(64) for _ in range(7)]
    for arm in ("primary", "short_fails"):
        payload["legs"][arm] = {}
        for leg in prov.PROMOTION_LEGS_V2:
            rows = [
                d for d in decisions if d["strategy_id"] == arm and leg in (d["leg"], "COMBINED")
            ]
            # Decision order alternates LONG and SHORT; SPA and HAC depend on that order.
            r1, r2, ts, ends = (
                np.array([d[name] for d in rows])
                for name in ("return_1x", "return_2x", "decision_ts_ns", "label_end_ts_ns")
            )
            others = [np.repeat(t, 2) for t in trials] if leg == "COMBINED" else trials
            row = payload["legs"][arm][leg] = g1m._build_leg_v2(
                direction=leg,
                returns_1x=r1,
                returns_2x=r2,
                trial_returns=[r1, *others],
                l1_rep=receipts.get(leg),
                combined_gate1=True,
            )
            row["cpcv"] |= research.measure_cpcv_separation(ts, ends)
            for panel in (row["falsification_1x"], row["falsification_2x"]):
                # A constant sample has no higher moments.
                panel |= {k: None for k in ("skew", "kurtosis") if np.isnan(panel[k])}
            row["causality_counts"]["sec_acceptance"]["checked"] = sum(
                len(d["filings"]) for d in rows
            )
    payload["promotion_eligible"] = any(
        all(row["promotion_eligible"] for row in matrix.values())
        for matrix in payload["legs"].values()
    )
    payload["study_id"] = ledger["study_id"]
    payload["universe_selected_at_ns"] = _WINDOW_T0["FIT"]
    payload["generated_at_ns"] = prov.PROMOTION_WINDOW_BOUNDS_V2[window][1]
    et_dates = {datetime.fromtimestamp(d["decision_ts_ns"] // 10**9, _ET).date() for d in decisions}
    for block in payload["joint_spa"].values():
        block["spa_n_dates"] = len(et_dates)
    return prov.build_unified_sota_backtest_manifest_v2(payload)


def _assert_edgar_population_reconciliation(fit: dict[str, Any]) -> None:
    """Every way to hide or relabel a filing the market had not seen yet must be refused."""
    ledger, population = fit["decision_ledger"], fit["edgar_population"]
    trusted = _reseal(fit)

    def reconcile(
        led: dict[str, Any], pop: dict[str, Any], anchors: dict[str, str] | None = None
    ) -> dict[str, Any]:
        # Default: the applicant recomputes both digests, so only the content can refuse it.
        evidence = {**fit, "decision_ledger": led, "edgar_population": pop}
        seals = _reseal(evidence) if anchors is None else anchors
        return prov.reconcile_edgar_population_v2(
            led,
            pop,
            trusted_decision_ledger_sha256=seals["decision_ledger_sha256"],
            trusted_edgar_population_sha256=seals["edgar_population_sha256"],
        )

    good = reconcile(ledger, population, trusted)
    assert good["n_sealed_filings"] == 20 and good["n_decisions"] == 256
    legs = good["filings_checked"]["primary"]
    assert legs["LONG"] > 0 and legs["COMBINED"] == legs["LONG"] + legs["SHORT"]

    # The filing accepted the evening before and released after this decision is not yet known.
    evening = copy.deepcopy(ledger)
    late = next(f for f in population["filings"] if f["accession_number"].endswith("000002"))
    row = next(d for d in evening["decisions"] if d["symbol"] == "ABC")
    row |= {
        "decision_ts_ns": late["accepted_at_ns"] + 1,
        "label_end_ts_ns": late["accepted_at_ns"] + _LABEL_NS,
    }
    assert late["accepted_at_ns"] < row["decision_ts_ns"] < late["disseminated_at_ns"]
    evening["decisions"].sort(key=lambda d: d["decision_ts_ns"])
    row["filings"] = [late]
    with pytest.raises(prov.CausalProvenanceError, match="became public after the decision"):
        reconcile(evening, population)
    row["filings"] = []
    reconcile(evening, population)
    # At the exact public instant the same filing is known, and leaving it out is an omission.
    row |= {
        "decision_ts_ns": late["disseminated_at_ns"],
        "label_end_ts_ns": late["disseminated_at_ns"] + _LABEL_NS,
    }
    evening["decisions"].sort(key=lambda d: d["decision_ts_ns"])
    with pytest.raises(prov.CausalProvenanceError, match="the sealed filings known"):
        reconcile(evening, population)
    row["filings"] = [late]
    reconcile(evening, population)

    index = next(i for i, d in enumerate(ledger["decisions"]) if d["filings"])
    cited = ledger["decisions"][index]["filings"][0]
    other = next(
        f
        for f in population["filings"]
        if f["cik"] != cited["cik"] and f["disseminated_at_ns"] == cited["disseminated_at_ns"]
    )
    for filings, message in (
        ([], "the sealed filings known"),
        ([cited, cited], "the sealed filings known"),
        ([other], "another issuer"),
        ([{**cited, "accession_number": "0000009999-26-000001"}], "unsealed or altered"),
        ([{**cited, "accepted_at_ns": cited["accepted_at_ns"] - 1}], "unsealed or altered"),
        ([{**cited, "form_type": "10-Q"}], "unsealed or altered"),
        # Item 3.02 instead of 2.02 turns a LONG catalyst into a SHORT one.
        ([{**cited, "items": "3.02,9.01"}], "unsealed or altered"),
    ):
        changed = copy.deepcopy(ledger)
        changed["decisions"][index]["filings"] = filings
        with pytest.raises(prov.CausalProvenanceError, match=message):
            reconcile(changed, population)

    unknown = copy.deepcopy(ledger)
    unknown["decisions"][index]["symbol"] = "QQQ"
    with pytest.raises(prov.CausalProvenanceError, match="not in the sealed universe"):
        reconcile(unknown, population)

    # A consistently rewritten population or ledger still differs from the independent anchor.
    pruned_pop = {**population, "filings": [f for f in population["filings"] if f != cited]}
    pruned_led = copy.deepcopy(ledger)
    for d in pruned_led["decisions"]:
        d["filings"] = [f for f in d["filings"] if f != cited]
    reconcile(pruned_led, pruned_pop)
    with pytest.raises(prov.CausalProvenanceError, match="unsealed decision ledger"):
        reconcile(pruned_led, pruned_pop, trusted)
    with pytest.raises(prov.CausalProvenanceError, match="unsealed EDGAR population"):
        reconcile(ledger, pruned_pop, trusted)
    shifted = copy.deepcopy(ledger)
    shifted["decisions"][-1]["decision_ts_ns"] += 1
    with pytest.raises(prov.CausalProvenanceError, match="unsealed decision ledger"):
        reconcile(shifted, population, trusted)
    with pytest.raises(ValueError, match="trusted decision ledger digest"):
        reconcile(ledger, population, {**trusted, "decision_ledger_sha256": ""})
    short_cover = {**population, "window_start_ns": _WINDOW_T0["FIT"]}
    short_cover["filings"] = [
        f for f in population["filings"] if f["disseminated_at_ns"] >= _WINDOW_T0["FIT"]
    ]
    with pytest.raises(prov.CausalProvenanceError, match="does not cover"):
        reconcile(ledger, short_cover)

    # Registrants can share an accession, but not disagree about what it says or when.
    first, second = population["filings"][:2]
    shared = {**first, "cik": second["cik"]}
    for change in (
        {},
        {"items": "3.02,9.01"},
        {"form_type": "8-K/A"},
        {"accepted_at_ns": first["accepted_at_ns"] - 1},
        {"disseminated_at_ns": first["disseminated_at_ns"] + 1},
    ):
        copies = {**population, "filings": [first, shared | change, *population["filings"][2:]]}
        if change:
            with pytest.raises(ValidationError, match="conflicting copies"):
                prov.EdgarFilingPopulationV2.model_validate(copies)
        else:
            prov.EdgarFilingPopulationV2.model_validate(copies)

    # A filing date is not a clock, and both clocks are mandatory and ordered.
    for bad in (
        {k: v for k, v in cited.items() if k != "disseminated_at_ns"},
        {k: v for k, v in cited.items() if k != "accepted_at_ns"},
        {**cited, "disseminated_at_ns": None},
        {**cited, "disseminated_at_ns": float(cited["disseminated_at_ns"])},
        {**cited, "filing_date": "2026-01-06"},
        {**cited, "disseminated_at_ns": cited["accepted_at_ns"] - 1},
        {**cited, "accession_number": "1001-26-1"},
        {k: v for k, v in cited.items() if k != "items"},
        {**cited, "items": ""},
        {**cited, "items": "9.01,2.02"},
        {**cited, "items": "2.02,2.02"},
        {**cited, "items": "earnings"},
        {**cited, "form_type": "8-k"},
    ):
        with pytest.raises(ValidationError):
            prov.EdgarFilingIdentityV2.model_validate(bad)


def _assert_selected_leg_eligibility(fit: dict[str, Any], holdout: dict[str, Any]) -> None:
    """The failed selected SHORT stays failed whatever else passes."""

    def models() -> dict[str, prov.UnifiedSotaBacktestManifestV2 | None]:
        return {
            "FIT": prov.validate_unified_sota_backtest_manifest_v2(fit["manifest"]),
            "HOLDOUT": prov.validate_unified_sota_backtest_manifest_v2(holdout["manifest"]),
        }

    def evaluate(
        manifests: dict[str, prov.UnifiedSotaBacktestManifestV2 | None],
        arm: str = "primary",
        legs: tuple[str, ...] = prov.PROMOTION_LEGS_V2,
    ) -> dict[str, Any]:
        return prov.evaluate_selected_leg_eligibility_v2(
            manifests, selected_strategy_id=arm, selected_legs=legs
        )

    base = models()
    ok = evaluate(base)
    assert ok["eligible"] is True and ok["reasons"] == []

    # Counterexample: the manifest itself is promotable, LONG and the pooled average pass.
    for manifest in base.values():
        assert manifest is not None and manifest.promotion_eligible is True
        arm = manifest.legs["short_fails"]
        assert arm.LONG.promotion_eligible and arm.COMBINED.promotion_eligible
        assert not arm.SHORT.promotion_eligible
    hidden = evaluate(base, "short_fails")
    assert hidden["eligible"] is False
    assert {":".join(r.split(":")[:2]) for r in hidden["reasons"]} == {"FIT:SHORT", "HOLDOUT:SHORT"}
    for window in ("FIT", "HOLDOUT"):
        cells = hidden["windows"][window]
        assert cells["LONG"]["eligible"] and cells["COMBINED"]["eligible"]
        assert cells["SHORT"] == {"1x": False, "2x": False, "eligible": False}
    # Dropping the failed leg from the selection does not rescue the strategy.
    assert evaluate(base, "short_fails", ("LONG", "COMBINED"))["reasons"] == ["SHORT:not_selected"]
    assert evaluate(base, "short_fails", ("SHORT",))["eligible"] is False

    # Each window, leg and cost panel blocks promotion alone.
    for window in ("FIT", "HOLDOUT"):
        for leg in prov.PROMOTION_LEGS_V2:
            for cost in ("1x", "2x"):
                changed = models()
                manifest = changed[window]
                assert manifest is not None
                panel = getattr(getattr(manifest.legs["primary"], leg), f"falsification_{cost}")
                panel.dsr = 0.9499
                result = evaluate(changed)
                assert result["eligible"] is False
                assert result["reasons"] == [f"{window}:{leg}:{cost}:dsr"]
            # A leg can also fail outside its cost panels, for example on Gate 1.
            changed = models()
            manifest = changed[window]
            assert manifest is not None
            row = getattr(manifest.legs["primary"], leg)
            row.gates.gate1 = row.promotion_eligible = False
            result = evaluate(changed)
            assert result["reasons"] == [
                f"{window}:{leg}:gate1",
                f"{window}:{leg}:leg_not_eligible",
            ]
            assert result["windows"][window][leg] == {"1x": True, "2x": True, "eligible": False}
        # Study-level failures (joint SPA, trial count, synthetic data) clear only this flag.
        changed = models()
        manifest = changed[window]
        assert manifest is not None
        manifest.promotion_eligible = False
        assert evaluate(changed)["reasons"] == [f"{window}:manifest_not_promotable"]
        absent = evaluate({**base, window: None})
        assert absent["reasons"] == [f"{window}:manifest_missing"]
    assert evaluate(base, "unregistered")["eligible"] is False
    for legs in ((), ("SHORT", "SHORT"), ("BOTH",)):
        with pytest.raises(prov.CausalProvenanceError, match="distinct legs"):
            evaluate(base, legs=legs)


def _primary(
    change: Callable[[dict[str, Any]], Any], *legs: str
) -> Callable[[dict[str, Any]], Any]:
    """Apply `change` to every ledger decision of `primary`, or only to the named legs."""

    def apply(evidence: dict[str, Any]) -> None:
        for d in evidence["decision_ledger"]["decisions"]:
            if d["strategy_id"] == "primary" and d["leg"] in (legs or ("LONG", "SHORT")):
                change(d)

    return apply


def _assert_test_membership_ignores_labels(
    build: Callable[..., dict[str, Any]], rebuilt: Callable[..., dict[str, dict[str, Any]]]
) -> None:
    """P1-1: no later label duration, and no fit cutoff, can improve an earlier OOS verdict."""
    noise = -0.004 + 0.001 * np.random.default_rng(11).standard_normal(64)
    series = np.r_[np.full(40, 0.012), -0.004, np.full(23, 0.00095)]
    study = {"FIT": _causal_window("FIT", long_returns={"primary": series, "short_fails": noise})}

    def last_label(horizon_ns: int) -> Callable[[dict[str, Any]], Any]:
        def apply(evidence: dict[str, Any]) -> None:
            for leg in ("LONG", "COMBINED"):
                cpcv = evidence["manifest"]["legs"]["primary"][leg]["cpcv"]
                cpcv["label_horizon_ns"] = 36 * 3_600 * 10**9
            longs = [
                d
                for d in evidence["decision_ledger"]["decisions"]
                if d["strategy_id"] == "primary" and d["leg"] == "LONG"
            ]
            longs[-1]["label_end_ts_ns"] = longs[-1]["decision_ts_ns"] + horizon_ns

        return apply

    verdicts = [
        build(rebuilt("FIT", last_label(horizon), study))
        for horizon in (_LABEL_NS, 36 * 3600 * 10**9)
    ]
    # Without the loss at index 40, the first test decision, the 2x mean would be positive.
    assert series[41:].mean() + _COST_1X - _COST_2X > 0.0
    for verdict in verdicts:
        walk = verdict["walk_forward"]["LONG"]
        assert walk["n_oos_obs"] == 24 and walk["oos_mean_bps"]["2x"] < 0.0
        assert verdict["reasons"] == ["HOLDOUT:manifest_missing", "FIT:LONG:walk_forward_oos"]
        assert walk["oos_mean_bps"] == verdicts[0]["walk_forward"]["LONG"]["oos_mean_bps"]

    def fitted(cutoff_index: Callable[[int], int]) -> Callable[[dict[str, Any]], Any]:
        """Declare fitted LONG parameters whose training ends at an earlier decision's label."""

        def apply(evidence: dict[str, Any]) -> None:
            evidence["manifest"]["legs"]["primary"]["LONG"]["cpcv"]["params_fitted"] = ["threshold"]
            longs = [
                d
                for d in evidence["decision_ledger"]["decisions"]
                if d["strategy_id"] == "primary" and d["leg"] == "LONG"
            ]
            ends = [d["label_end_ts_ns"] for d in longs]
            for i, d in enumerate(longs):
                d["params_fit_end_ns"] = ends[cutoff_index(i)] if i else d["decision_ts_ns"] - 1

        return apply

    # Refitting before every decision lets test row 41 use the outcome of test row 40.
    with pytest.raises(ValueError, match="fitted after its training data"):
        build(rebuilt("FIT", fitted(lambda i: i - 1)))
    # Parameters fitted once, before the first test fold, are what the fold claims.
    once = rebuilt("FIT", fitted(lambda i: min(i - 1, 39)))
    assert build({"FIT": once["FIT"]})["reasons"] == ["HOLDOUT:manifest_missing"]


def _assert_simultaneous_decisions_have_no_order(
    build: Callable[..., dict[str, Any]], holdout: dict[str, Any]
) -> None:
    """Renaming decisions made at one instant cannot move a loss across the first test boundary."""
    weak = -0.004 + 0.001 * np.random.default_rng(11).standard_normal(64)
    reports = []
    for tail, ids in ((0.00095, "ABC"), (0.00095, "CBA"), (0.0004, "ABC"), (0.0004, "CBA")):
        series = np.r_[np.full(40, 0.012), -0.004, np.full(23, tail)]
        fit = _causal_window("FIT", long_returns={"primary": series, "short_fails": weak})
        ledger, filings = fit["decision_ledger"], fit["edgar_population"]["filings"]
        by_id = {d["decision_id"]: d for d in ledger["decisions"]}
        win, short, loss = (
            by_id[f"FIT-primary-{name}"] for name in ("LONG-039", "SHORT-039", "LONG-040")
        )
        ts = loss["decision_ts_ns"]
        win["symbol"] = "SPY"
        for d, name in zip((win, short, loss), ids, strict=True):
            d |= {
                "decision_id": name,
                "decision_ts_ns": ts,
                "label_end_ts_ns": ts + _LABEL_NS,
                "filings": _known_filings(filings, d["symbol"], ts),
            }
        by_name = sorted(ledger["decisions"], key=lambda d: (d["decision_ts_ns"], d["decision_id"]))
        with pytest.raises(ValidationError, match="sorted by decision time, arm, leg and symbol"):
            prov.CausalDecisionLedgerV2.model_validate({**ledger, "decisions": by_name})
        ledger["decisions"] = _in_ledger_order(ledger["decisions"])
        fit["manifest"] = _honest_manifest(ledger)
        later = copy.deepcopy(holdout)
        later["manifest"] = _honest_manifest(
            later["decision_ledger"], fit["manifest"]["manifest_sha256"]
        )
        reports.append(build({"FIT": fit, "HOLDOUT": later}))
    for report, renamed in (reports[:2], reports[2:]):
        # Both decisions of the boundary instant are tested, so the loss always counts.
        assert report["walk_forward"]["LONG"]["n_oos_obs"] == 25
        for part in ("walk_forward", "cpcv_selection_diagnostic", "realized_mean_bps", "reasons"):
            assert report[part] == renamed[part]
    assert reports[0]["reasons"] == []
    assert reports[2]["reasons"] == ["FIT:LONG:walk_forward_oos"]


def _assert_returns_reconcile_with_fills(
    build: Callable[..., dict[str, Any]], rebuilt: Callable[..., dict[str, dict[str, Any]]]
) -> None:
    """P1-2 and P1-3: every net return is its fills less the pinned cost, and must be a gain."""
    constant = _primary(lambda d: d.update(_costed(d["leg"], -0.01)))
    # The fixture itself charges the pinned 8 and 16 bps round trips.
    row = rebuilt("HOLDOUT", lambda e: None)["HOLDOUT"]["decision_ledger"]["decisions"][0]
    assert float(row_gross := prov.CausalDecisionV2.model_validate(row).gross_return) == (
        pytest.approx(row["return_1x"] + 0.0008, abs=1e-12)
    )
    assert float(row_gross) == pytest.approx(row["return_2x"] + 0.0016, abs=1e-12)
    for change, message in (
        # Every trade loses the same amount, so no Sharpe ratio exists to be claimed.
        (constant, "claims sharpe"),
        (_primary(lambda d: d.update(return_1x=-0.01, return_2x=-0.0108)), "pinned 8.00 bps"),
        # Doubled 2x returns keep the Sharpe ratio, and so does charging 4 instead of 8 bps more.
        (_primary(lambda d: d.update(return_2x=2 * d["return_2x"])), "pinned 16.00 bps"),
        (_primary(lambda d: d.update(return_2x=d["return_1x"] - 0.0004)), "pinned 16.00 bps"),
        (_primary(lambda d: d.update(return_1x=2 * d["return_1x"])), "pinned 8.00 bps"),
        (_primary(lambda d: d.update(exit_fill_price="101.00")), "pinned 8.00 bps"),
        # The same fills under the SHORT sign convention.
        (_primary(lambda d: d.update(entry_fill_price="101.00"), "SHORT"), "pinned 8.00 bps"),
    ):
        for window in ("FIT", "HOLDOUT"):
            with pytest.raises(prov.CausalProvenanceError, match=message):
                build(rebuilt(window, change))

    # The other pinned schedule is enforced too: 8 bps paid is not 13.74 bps owed.
    def tca(evidence: dict[str, Any]) -> None:
        evidence["manifest"]["cost_table_sha256"] = prov.CANONICAL_COST_TABLE_TCA_SHA256
        for matrix in evidence["manifest"]["legs"].values():
            for leg in matrix.values():
                for panel, side, trip in (("1x", "6.87", "13.74"), ("2x", "13.74", "27.48")):
                    leg[f"falsification_{panel}"] |= {
                        "cost_bps_per_side": side,
                        "cost_bps_round_trip": trip,
                    }

    with pytest.raises(prov.CausalProvenanceError, match="pinned 13.74 bps"):
        build(rebuilt("FIT", tca))

    # The reported returns gain 4e-10 on average after the 16 bps, but their own fills lose. The
    # difference is within the serialization tolerance, and it must not decide the verdict.
    edge = 0.0008 + 0.0048 / 23 + 4e-10
    weak = -0.004 + 0.001 * np.random.default_rng(11).standard_normal(64)
    series = np.r_[np.full(40, 0.012), -0.004, np.full(23, edge)]
    rounded = _causal_window("FIT", long_returns={"primary": series, "short_fails": weak})
    tested = [
        d
        for d in rounded["decision_ledger"]["decisions"]
        if (d["strategy_id"], d["leg"]) == ("primary", "LONG")
    ][40:]
    assert build({"FIT": rounded})["reasons"] == ["HOLDOUT:manifest_missing"]
    for d in tested:
        d["exit_fill_price"] = f"{float(d['exit_fill_price']) - 8e-8:.12f}"
    assert sum(d["return_2x"] for d in tested) > 0.0
    verdict = build({"FIT": rounded})
    assert verdict["reasons"] == ["HOLDOUT:manifest_missing", "FIT:LONG:walk_forward_oos"]
    fills = [
        prov.CausalDecisionV2.model_validate(d).gross_return - Fraction(16, 10_000) for d in tested
    ]
    assert verdict["walk_forward"]["LONG"]["oos_mean_bps"]["2x"] == pytest.approx(
        float(sum(fills) / 24 * 10_000), rel=1e-9
    )
    assert sum(fills) < 0

    # An honest manifest of a constant loss is sound evidence, and it is not a promotion.
    fit = _causal_window("FIT", long_returns={"primary": np.full(64, -0.01)})
    reasons = build({"FIT": fit})["reasons"]
    assert {
        f"FIT:LONG:{cost}:{why}" for cost in ("1x", "2x") for why in ("sharpe", "realized_mean")
    } <= (set(reasons))


def _with_filings(
    change: Callable[[dict[str, Any]], dict[str, Any] | None],
) -> Callable[[dict[str, Any]], Any]:
    """Rewrite or drop filings of a population, with every citation and count to match."""

    def apply(evidence: dict[str, Any]) -> None:
        population, decisions = evidence["edgar_population"], evidence["decision_ledger"]
        kept = [new for f in population["filings"] if (new := change(dict(f))) is not None]
        population["filings"] = kept
        for d in decisions["decisions"]:
            d["filings"] = _known_filings(kept, d["symbol"], d["decision_ts_ns"])
        for arm, matrix in evidence["manifest"]["legs"].items():
            for leg, row in matrix.items():
                row["causality_counts"]["sec_acceptance"]["checked"] = sum(
                    len(d["filings"])
                    for d in decisions["decisions"]
                    if d["strategy_id"] == arm and leg in (d["leg"], "COMBINED")
                )

    return apply


def _assert_holdout_is_frozen(
    build: Callable[..., dict[str, Any]], rebuilt: Callable[..., dict[str, dict[str, Any]]]
) -> None:
    """P1-4: HOLDOUT cannot change any definition, and no manifest predates its evidence."""

    def leg(name: str, block: str | None = None, **values: Any) -> Callable[[dict[str, Any]], Any]:
        def apply(evidence: dict[str, Any]) -> None:
            row = evidence["manifest"]["legs"]["primary"][name]
            (row if block is None else row[block]).update(values)

        return apply

    def top(**values: Any) -> Callable[[dict[str, Any]], Any]:
        return lambda e: e["manifest"].update(values)

    def blind(evidence: dict[str, Any]) -> None:
        """Shrink the lookback until no decision has to cite any filing."""
        evidence["decision_ledger"]["filing_lookback_ns"] = 1
        for d in evidence["decision_ledger"]["decisions"]:
            d["filings"] = []
        for matrix in evidence["manifest"]["legs"].values():
            for row in matrix.values():
                row["causality_counts"]["sec_acceptance"]["checked"] = 0

    universe_ns = _WINDOW_T0["FIT"]
    for change, message in (
        (leg("SHORT", timeframes=["4h"]), "primary.SHORT.timeframes"),
        (leg("SHORT", bar_source="another_feed"), "primary.SHORT.bar_source"),
        (leg("SHORT", truth_definition_id="another_truth"), "primary.SHORT.truth_definition_id"),
        (leg("LONG", by_trigger_timeframe={"4h": 64}), "primary.LONG.trigger_timeframes"),
        (leg("LONG", "cpcv", label_horizon_ns=2 * _LABEL_NS), "primary.LONG.cpcv"),
        (leg("LONG", "falsification_2x", fill_assumption="mid"), "primary.LONG.falsification_2x"),
        (leg("LONG", "risk_invariants", stop_frac="0.0100"), "primary.LONG.risk_invariants"),
        (leg("LONG", "eb_calibration", k_prior=1), "primary.LONG.eb_calibration"),
        (leg("LONG", "l1", queue_model="PowerProbQueueModel(n=3)"), "primary.LONG.l1"),
        (top(universe_selected_at_ns=universe_ns + 1), "universe_selected_at_ns"),
        (top(universe_selected_at_ns=universe_ns - 1), "universe_selected_at_ns"),
        (top(mtf_asof_lag_ns=0), "mtf_asof_lag_ns"),
        (lambda e: e["manifest"]["split_config"].update(purge_gap_trading_days=0), "split_config"),
        (lambda e: e["edgar_population"]["issuers"].update(QQQ=None), "issuers"),
        (blind, "filing_lookback_ns"),
    ):
        with pytest.raises(prov.CausalProvenanceError, match=f"frozen rerun.*{message}"):
            build(rebuilt("HOLDOUT", change))
    # Filings that were public in FIT are the same filings in HOLDOUT, whichever side changes. The
    # citations of 18 HOLDOUT decisions follow this one.
    shared, fit_end = "0000001001-26-000011", prov.PREWALL_FIT_MAX_UTC_NS
    changes: dict[str, Callable[[dict[str, Any]], dict[str, Any] | None]] = {
        "items": lambda f: f | {"items": "3.02,9.01"},
        "deletion": lambda f: None,
        "clock": lambda f: f | {"accepted_at_ns": f["accepted_at_ns"] - 1},
        "number": lambda f: f | {"accession_number": "0000001001-26-000099"},
    }
    for change in changes.values():
        edit = _with_filings(
            lambda f, change=change: change(f) if f["accession_number"] == shared else f
        )
        for window in ("FIT", "HOLDOUT"):
            with pytest.raises(prov.CausalProvenanceError, match=f"frozen rerun.*{shared}"):
                build(rebuilt(window, edit))
    # A filing that became public after FIT belongs to HOLDOUT alone, but not under a used number.
    later, used = "0000001002-26-000012", "0000001002-26-000003"
    build(
        rebuilt("HOLDOUT", _with_filings(lambda f: f if f["accession_number"] != later else None))
    )
    with pytest.raises(prov.CausalProvenanceError, match=f"frozen rerun.*{used}"):
        build(
            rebuilt(
                "HOLDOUT",
                _with_filings(
                    lambda f: (
                        f | {"accession_number": used} if f["accession_number"] == later else f
                    )
                ),
            )
        )

    # A FIT population that stops early leaves nothing to compare those HOLDOUT filings with.
    def cut(evidence: dict[str, Any]) -> None:
        end_ns = evidence["decision_ledger"]["decisions"][-1]["label_end_ts_ns"]
        population = evidence["edgar_population"]
        population["window_end_ns"] = end_ns
        population["filings"] = [
            f for f in population["filings"] if f["disseminated_at_ns"] <= end_ns < fit_end
        ]

    with pytest.raises(prov.CausalProvenanceError, match="frozen rerun.*FIT filing coverage"):
        build(rebuilt("FIT", cut))

    def in_both(*changes: Callable[[dict[str, Any]], Any]) -> dict[str, dict[str, Any]]:
        return rebuilt("HOLDOUT", changes[-1], rebuilt("FIT", changes[0]))

    def purge(sessions: int | None) -> Callable[[dict[str, Any]], Any]:
        return lambda e: e["manifest"]["split_config"].update(purge_gap_trading_days=sessions)

    # 143 sessions open after the last FIT label and close before the first HOLDOUT decision.
    for sessions in (None, 0, 143):
        assert build(in_both(purge(sessions)))["promotion_eligible"] is True
    for sessions in (144, 99_999):
        with pytest.raises(prov.CausalProvenanceError, match=f"={sessions}, but only 143 session"):
            build(in_both(purge(sessions)))
    # Without HOLDOUT the gap is bounded by the end of its window.
    with pytest.raises(prov.CausalProvenanceError, match="=99999, but only 153 session"):
        build({"FIT": rebuilt("FIT", purge(99_999))["FIT"]})

    # JSON tells these values apart, and so must the comparison of open-ended definitions.
    def control(value: Any) -> Callable[[dict[str, Any]], Any]:
        return leg("SHORT", early_entry_control={"rule": [{"enabled": value}]})

    assert build(in_both(control(True)))["promotion_eligible"] is True
    for before, after in ((True, 1), (1, 1.0), (0, False), (True, "true"), (None, False)):
        with pytest.raises(prov.CausalProvenanceError, match="primary.SHORT.early_entry_control"):
            build(in_both(control(before), control(after)))
    for window, (start, end) in prov.PROMOTION_WINDOW_BOUNDS_V2.items():
        for early in (start, end - 1):
            with pytest.raises(prov.CausalProvenanceError, match="earlier than evidence"):
                build(rebuilt(window, top(generated_at_ns=early)))


def _assert_measurements_come_from_the_ledger(
    build: Callable[..., dict[str, Any]], rebuilt: Callable[..., dict[str, dict[str, Any]]]
) -> None:
    """P1-5: sample sizes, separations and test statistics are recomputed, not believed."""

    def spa(cost: str, n_dates: int) -> Callable[[dict[str, Any]], Any]:
        return lambda e: e["manifest"]["joint_spa"][cost].update(spa_n_dates=n_dates)

    def leg(block: str, **values: Any) -> Callable[[dict[str, Any]], Any]:
        return lambda e: e["manifest"]["legs"]["primary"]["LONG"][block].update(values)

    def joint_spa(p_upper: float, **ratios: float) -> Callable[[dict[str, Any]], Any]:
        block = {
            "spa_p_upper": p_upper,
            "spa_p_consistent_to_upper_ratio": 1.0,
            "spa_p_lower_to_consistent_ratio": 1.0,
            **ratios,
        }
        return lambda e: e["manifest"]["joint_spa"]["2x"].update(block)

    def one_trial(evidence: dict[str, Any]) -> None:
        evidence["manifest"]["n_trials_cumulative"] = 1
        evidence["manifest"]["thresholds"]["hlz_t_hurdle"] = research.hlz_t_hurdle(1)

    for change, message in (
        (spa("1x", 99_999), "joint SPA 1x spa_n_dates"),
        (spa("2x", 99_999), "joint SPA 2x spa_n_dates"),
        (spa("1x", 63), "joint SPA 1x spa_n_dates"),
        (leg("cpcv", purge_min_ns=10**18, embargo_min_ns=10**18), "CPCV purge_min_ns"),
        (leg("cpcv", embargo_min_ns=10**18), "CPCV embargo_min_ns"),
        (one_trial, "fewer trials than there are arms"),
        (leg("cpcv", min_test_fold_obs_fraction=0.25), "CPCV min_test_fold_obs_fraction"),
        (leg("falsification_1x", dsr=0.96), "1x claims dsr"),
        (leg("falsification_2x", min_trl_obs_ratio=0.5), "2x claims min_trl"),
        (
            leg("falsification_1x", spa_p_consistent=0.04, spa_p_upper=0.04),
            "1x claims spa_p_consistent",
        ),
        (leg("falsification_1x", spa_p_upper=0.04), "1x claims spa_p_upper"),
        (leg("falsification_2x", hac_t_minus_hlz_hurdle=1.0), "2x claims hac_t"),
        (leg("falsification_1x", sharpe=1.0), "1x claims sharpe"),
        # A PBO counts 56 splits and an SPA p-value 300 replications: these lie between two counts.
        (leg("falsification_1x", pbo=0.4999), "1x claims pbo=0.4999, which is no whole number"),
        (leg("falsification_2x", pbo=0.01), "2x claims pbo=0.01, which is no whole number"),
        (joint_spa(0.0125), "2x claims spa_p_upper=0.0125, which is no whole number"),
        # The consistent value would be 1.5 replications, and the lower one 1.2.
        (joint_spa(0.01, spa_p_consistent_to_upper_ratio=0.5), "claims spa_p_consistent=0.005"),
        (joint_spa(0.01, spa_p_lower_to_consistent_ratio=0.4), "claims spa_p_lower=0.004"),
        # These round a count that fails, 28 of 56 and 15 of 300, to a passing decimal.
        (leg("falsification_1x", pbo=0.49996), "1x claims gate 4"),
        (joint_spa(0.04996), "spa_p_upper=0.04996, which rounds a failing value"),
        (leg("falsification_1x", hac_lags=99_999), "1x claims hac_lags=99999"),
        (leg("falsification_2x", hac_lags=4), "2x claims hac_lags=4"),
        (leg("falsification_1x", skew=-99.0), "1x claims skew=-99.0"),
        (leg("falsification_1x", skew=None), "1x claims skew=None"),
        (leg("falsification_2x", kurtosis=-999.0), "2x claims kurtosis=-999.0"),
        (leg("falsification_1x", sr_trials_std=1000.0), "1x claims sr_trials_std=1000.0"),
        (leg("falsification_2x", dsr_trial_variance=1e-6), "2x claims sr_trials_std"),
        (leg("falsification_2x", dsr_trial_variance=1e-9, sr_trials_std=0.0), "2x claims sr_tri"),
        # The manifest accepts Gate 3 from sample counts alone; this leg loses money.
        (
            lambda e: e["manifest"]["legs"]["short_fails"]["SHORT"]["gates"].update(gate3=True),
            "short_fails.SHORT 1x claims gate 3",
        ),
    ):
        for window in ("FIT", "HOLDOUT"):
            with pytest.raises(prov.CausalProvenanceError, match=message):
                build(rebuilt(window, change))
    # A study can preregister a stricter SPA level than the canonical gate. The measured p-value of
    # 3 replications in 300 fails 0.01, and a claim within the rounding tolerance fails with it.
    canonical = research.falsify_trade_returns
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(
            research,
            "falsify_trade_returns",
            lambda *a, **k: canonical(*a, **k) | {"spa_p": 0.01, "spa_p_upper": 0.01},
        )
        for claimed, refused in ((0.01, False), (0.0099, True)):

            def strict(evidence: dict[str, Any], claimed: float = claimed) -> None:
                manifest = evidence["manifest"]
                manifest["thresholds"]["spa_alpha"] = 0.01
                manifest["promotion_eligible"] = False
                for matrix in manifest["legs"].values():
                    for row in matrix.values():
                        # Gate 5 is claimed only where the claimed p-value passes the level.
                        passes = claimed < 0.01 and row["gates"]["gate5"]
                        row["gates"] |= {
                            "gate5": passes,
                            "all_passed": passes and row["gates"]["all_passed"],
                        }
                        row["promotion_eligible"] &= passes
                        for cost in ("falsification_1x", "falsification_2x"):
                            row[cost] |= {"spa_p_consistent": claimed, "spa_p_upper": claimed}

            study = {"FIT": rebuilt("FIT", strict)["FIT"]}
            if refused:
                with pytest.raises(prov.CausalProvenanceError, match=r"rounds failing \['spa'\]"):
                    build(study)
            else:
                assert "FIT:LONG:1x:spa" in build(study)["reasons"]
    # 27 of 56 is the largest count that passes, reported here to four decimals.
    assert build(rebuilt("HOLDOUT", leg("falsification_1x", pbo=0.4821)))["promotion_eligible"]

    def stress(
        vix: str | None, credit: str | None, *, available: bool = True, regimes: Any = None
    ) -> Callable[[dict[str, Any]], Any]:
        status = "AVAILABLE" if available else "UNAVAILABLE_NO_FIT_VINTAGE"
        return leg(
            "stress_regimes",
            status=status,
            vixcls_vintage=vix,
            baml_hy_oas_vintage=credit,
            regimes=regimes if regimes is not None else {"above": True} if available else {},
        )

    # A vintage is an input: it was public by the last input, or it was not used. FIT ends at
    # midnight UTC on October 1, and HOLDOUT on October 15.
    for window, last, late in (
        ("FIT", "2026-10-01", ("2026-10-02", "2026-10-12")),
        ("HOLDOUT", "2026-10-15", ()),
    ):
        assert build(rebuilt(window, stress(last, "2026-09-30")))["promotion_eligible"] is True
        for vintage in late:
            for pair in ((vintage, last), (last, vintage)):
                with pytest.raises(prov.CausalProvenanceError, match=f"{vintage} was not public"):
                    build(rebuilt(window, stress(*pair)))
        for change in (
            stress(None, last),
            stress(last, None),
            stress(last, last, regimes={}),
            stress(last, None, available=False),
            stress(None, None, available=False, regimes={"above": True}),
        ):
            with pytest.raises(prov.CausalProvenanceError, match="contradicts its status"):
                build(rebuilt(window, change))
        for old in ("0001-01-01", "2023-12-31"):
            with pytest.raises(prov.CausalProvenanceError, match="is older than the study"):
                build(rebuilt(window, stress(last, old)))
        for text in ("soon", "2026-10-16", "2026-13-01"):
            with pytest.raises(ValueError, match="vixcls_vintage|month must be"):
                build(rebuilt(window, stress(text, last)))
    # A study that read its last input earlier cannot hold a later vintage either.
    with pytest.raises(prov.CausalProvenanceError, match="2026-03-10 was not public"):
        build(
            rebuilt(
                "FIT",
                lambda e: (
                    stress("2026-03-10", "2026-03-09")(e),
                    e["manifest"].update(
                        max_input_ts_ns=e["decision_ledger"]["decisions"][-1]["decision_ts_ns"]
                    ),
                ),
            )
        )
    # Rows before the CPCV floor have no splits, so nothing may be claimed for them.
    few = research.measure_cpcv_separation(np.arange(47), np.arange(47) + 1)
    assert set(few.values()) == {0}


def _assert_splitter_faults_and_inexact_bounds_are_refused() -> None:
    """P2-1 and P1-11: score only complete, disjoint splits and only labels that end inside FIT."""
    g = np.random.default_rng(659)
    series = {"a": 0.01 + 0.001 * g.standard_normal(64), "b": 0.003 + 0.001 * g.standard_normal(64)}
    fit_end = prov.PREWALL_FIT_MAX_UTC_NS

    def frame(last_label_ns: int) -> pl.DataFrame:
        ts = last_label_ns - _LABEL_NS - _DAY_NS * np.arange(64)[::-1]
        clocks = {"decision_ts_ns": ts, "label_end_ts_ns": ts + _LABEL_NS}
        return pl.concat(
            pl.DataFrame(
                {"strategy_id": [arm] * 64, **clocks, "return_1x": r, "return_2x": r - 0.0008}
            )
            for arm, r in series.items()
        )

    def stage_a(trades: pl.DataFrame, bound: Any) -> dict[str, Any]:
        return research.walk_forward_oos_validation(
            trades.filter(strategy_id="a"), window_end_ns=bound
        )

    def stage_b(trades: pl.DataFrame, bound: Any) -> dict[str, Any]:
        return research.symmetric_cpcv_selection_diagnostic(
            trades, arms=["a", "b"], window_end_ns=bound
        )

    for stage in (stage_a, stage_b):
        assert stage(frame(fit_end), fit_end)["passed"] is True
        with pytest.raises(ValueError, match="after the window"):
            stage(frame(fit_end + 1), fit_end)
        # The FIT bound rounds to the first HOLDOUT nanosecond as a float.
        for bound in (float(fit_end), float("nan"), float("inf")):
            with pytest.raises(ValueError, match="positive integer"):
                stage(frame(fit_end + 1), bound)
        with pytest.raises(PreWallViolationError, match="past the FIT window"):
            stage(frame(fit_end + 1), fit_end + 1)

    splits = list(research._cpcv().split(np.zeros((64, 1))))
    (first_train, first_tests), (train, tests) = splits[0], splits[-1]
    start, after = int(tests[0][0]), int(first_tests[-1][-1]) + 4
    faults: list[list[Any]] = [
        splits[:-1],
        [*splits[:-1], splits[0]],
        [*splits, splits[0]],
        # An incomplete training set, and test folds that are missing, repeated, cut or thinned.
        [*splits[:-1], (train[1:], tests)],
        [*splits[:-1], (train, tests[:2])],
        [*splits[:-1], (train, [tests[0], tests[1], tests[1]])],
        # A fourth array scores its rows twice, and an empty one is not a fold.
        [*splits[:-1], (train, [*tests, tests[0]])],
        [*splits[:-1], (train, [*tests, tests[0][:0]])],
        [*splits[:-1], (train, [tests[0], tests[1], tests[2][:-1]])],
        [*splits[:-1], (train, [tests[0], tests[1], np.delete(tests[2], 3)])],
        # A test row, a purged row and an embargoed row put back into training.
        [*splits[:-1], (np.append(train, start), tests)],
        [*splits[:-1], (np.union1d(train, [start - 1]), tests)],
        [(np.union1d(first_train, [after]), first_tests), *splits[1:]],
    ]
    trades = frame(fit_end)
    assert research.cpcv_min_samples() == 48  # Cached from the real splitter before patching.
    for fault in faults:
        with pytest.MonkeyPatch.context() as patch:
            splitter = SimpleNamespace(split=lambda _x, fault=fault: iter(fault))
            patch.setattr(research, "_cpcv", lambda splitter=splitter: splitter)
            for score in (
                lambda: stage_b(trades, fit_end),
                lambda: research._compute_cpcv_pbo(list(series.values())),
                lambda: research.falsify_trade_returns(series["a"], n_trials_total=2, pbo=0.0),
                lambda: research.measure_cpcv_separation(np.arange(64), np.arange(64) + 1),
            ):
                with pytest.raises(RuntimeError, match="did not return the 56 distinct"):
                    score()


def _assert_supplied_pbo_cannot_replace_the_trials() -> None:
    """The six-gate report reads PBO from submitted trials, whatever PBO comes with them."""
    g = np.random.default_rng(659)
    a, b = (mean + 0.001 * g.standard_normal(64) for mean in (0.01, 0.003))

    def verdict(**evidence: Any) -> tuple[str, float | None, float | None]:
        report = research.evaluate_six_gate_falsification(
            bars_df=pl.DataFrame(),
            signals_by_ts=None,
            n_trials_total=3,
            precomputed_bt_1x=SimpleNamespace(trade_returns=a, total_return_pct=10.0),
            precomputed_bt_2x=SimpleNamespace(trade_returns=a - 0.0008, total_return_pct=9.0),
            precomputed_l1_markout=g1m._eligible_l1_receipt("BUY"),
            **evidence,
        )
        return (
            report["verdict"],
            report["falsification_1x"]["pbo"],
            report["falsification_2x"]["pbo"],
        )

    for trials, measured in (
        ([a, b, a[:63]], None),
        ([a, 2 * a.mean() - a], 0.5536),
        ([a, b, a.reshape(8, 8)], None),
        ([a[:47], b[:47]], None),
    ):
        for given in (None, 0.0):
            assert verdict(trial_returns=trials, pbo=given) == ("DISCARD", measured, measured)
    assert verdict(trial_returns=[a, b], pbo=0.4821) == ("DISCARD", 0.0, 0.0)
    for evidence in (
        {"trial_returns": [a, b]},
        {"trial_returns": [a, b], "pbo": 0.0},
        {"pbo": 0.0},
    ):
        assert verdict(**evidence) == ("PROMOTE", 0.0, 0.0)


def _assert_causal_provenance_v2() -> None:
    fit = _causal_window("FIT")
    holdout = _causal_window("HOLDOUT", parent=fit["manifest"]["manifest_sha256"])
    _assert_edgar_population_reconciliation(fit)
    _assert_selected_leg_eligibility(fit, holdout)
    _assert_splitter_faults_and_inexact_bounds_are_refused()
    _assert_supplied_pbo_cannot_replace_the_trials()

    def build(
        windows: dict[str, dict[str, Any]],
        arm: str = "primary",
        anchors: dict[str, dict[str, str]] | None = None,
        prereg: str = "b" * 64,
    ) -> dict[str, Any]:
        return prov.build_causal_provenance_v2(
            windows,
            trusted_anchors=anchors or {k: _reseal(v) for k, v in windows.items()},
            trusted_prereg_sha256=prereg,
            selected_strategy_id=arm,
            selected_legs=prov.PROMOTION_LEGS_V2,
        )

    def noise_like(mean: float) -> np.ndarray:
        return mean + 0.001 * np.random.default_rng(11).standard_normal(64)

    both = {"FIT": fit, "HOLDOUT": holdout}
    report = build(both)
    assert report["promotion_eligible"] is True and report["reasons"] == []
    assert report == build(json.loads(json.dumps(both)))
    body = {k: v for k, v in report.items() if k != "report_sha256"}
    assert report["report_sha256"] == prov.compute_canonical_sha256(body)
    for leg in prov.PROMOTION_LEGS_V2:
        assert report["walk_forward"][leg]["forward_oos_evidence"] is True
        assert report["cpcv_selection_diagnostic"][leg]["forward_oos_evidence"] is False
        assert report["cpcv_selection_diagnostic"][leg]["arms"] == ["primary", "short_fails"]
        # Stage A reads the selected arm only; COMBINED pools exactly its two legs.
        assert report["walk_forward"][leg]["n_obs"] == (128 if leg == "COMBINED" else 64)
    # The sealed HOLDOUT is mandatory, and the selected SHORT must pass on its own.
    assert build({"FIT": fit})["reasons"] == ["HOLDOUT:manifest_missing"]
    failed = build(both, "short_fails")
    assert failed["promotion_eligible"] is False
    assert all(r.split(":")[1] == "SHORT" for r in failed["reasons"])

    # Both studies below pass all six v2 gates on every leg of `primary`. Only the causal stages
    # see that the first one stopped covering 2x costs and that the second one's winner is luck.
    long_1x = g1m._strong_returns(101)
    decayed = np.where(np.arange(64) < 40, 0.0055, 0.0004) + (long_1x - 0.012) / 4
    assert 0.0 < decayed[40:].mean() < _COST_2X - _COST_1X
    mirrored = 2 * long_1x.mean() - long_1x
    for series, reason in (
        ({"primary": decayed, "short_fails": noise_like(-0.004)}, "walk_forward_oos"),
        ({"short_fails": mirrored}, "cpcv_selection_stability"),
    ):
        study = _causal_window("FIT", long_returns=series)
        assert study["manifest"]["promotion_eligible"] is True
        legs = study["manifest"]["legs"]["primary"]
        assert all(legs[leg]["gates"]["all_passed"] for leg in prov.PROMOTION_LEGS_V2)
        verdict = build({"FIT": study})
        assert verdict["promotion_eligible"] is False
        assert set(verdict["reasons"]) - {"HOLDOUT:manifest_missing"} == {f"FIT:LONG:{reason}"}

    def rebuilt(
        window: str,
        change: Callable[[dict[str, Any]], Any],
        base: dict[str, dict[str, Any]] = both,
    ) -> dict[str, dict[str, Any]]:
        """Apply one edit and recompute every digest, so only the content can refuse it."""
        evidence = copy.deepcopy(base)
        change(evidence[window])
        for name, row in evidence.items():
            manifest = {k: v for k, v in row["manifest"].items() if k != "manifest_sha256"}
            if name == "HOLDOUT" and window == "FIT":
                manifest["parent_manifest_sha256"] = evidence["FIT"]["manifest"]["manifest_sha256"]
            row["manifest"] = prov.build_unified_sota_backtest_manifest_v2(manifest)
        return evidence

    _assert_test_membership_ignores_labels(build, rebuilt)
    _assert_simultaneous_decisions_have_no_order(build, holdout)
    _assert_returns_reconcile_with_fills(build, rebuilt)
    _assert_holdout_is_frozen(build, rebuilt)
    _assert_measurements_come_from_the_ledger(build, rebuilt)

    def cpcv(leg: str, **values: Any) -> Callable[[dict[str, Any]], Any]:
        return lambda e: e["manifest"]["legs"]["short_fails"][leg]["cpcv"].update(values)

    first_ns = fit["decision_ledger"]["decisions"][0]["decision_ts_ns"]
    for window, change, message in (
        # A retrospective universe, a changed population, and statistics from elsewhere.
        ("FIT", lambda e: e["manifest"].update(universe_selected_at_ns=first_ns + 1), "universe"),
        ("FIT", lambda e: e["decision_ledger"]["decisions"].pop(), "n_obs"),
        ("FIT", lambda e: e["manifest"]["legs"].pop("short_fails"), "the set of arms"),
        ("FIT", cpcv("LONG", purge_min_ns=_LABEL_NS - 1), "CPCV purge_min_ns"),
        ("FIT", cpcv("LONG", embargo_min_ns=0), "CPCV embargo_min_ns"),
        ("FIT", cpcv("LONG", label_horizon_ns=4 * _DAY_NS), "purge is shorter than the label"),
        ("FIT", cpcv("SHORT", label_horizon_ns=_LABEL_NS - 1), "label horizon"),
        # 43 splits and 16 paths satisfy the v2 floors but are not the complete CPCV.
        ("FIT", cpcv("LONG", observed_splits=43, observed_oos_paths=16), "CPCV observed_splits"),
        (
            "FIT",
            lambda e: e["manifest"]["legs"]["short_fails"]["SHORT"].update(
                joint_spa_member_2x=False
            ),
            "missing from the joint SPA",
        ),
        # Fitted parameters need decision-time evidence; HOLDOUT never fits anything.
        ("FIT", cpcv("SHORT", refit_per_fold=True), "refits inside symmetric CPCV"),
        ("FIT", cpcv("SHORT", params_fitted=["threshold"]), "params_fit_end_ns"),
        ("HOLDOUT", cpcv("SHORT", params_fitted=["threshold"]), "fits parameters on HOLDOUT"),
        ("HOLDOUT", lambda e: e["manifest"].update(git_commit="c" * 40), "frozen rerun.*git_comm"),
        (
            "HOLDOUT",
            lambda e: e["manifest"]["legs"]["primary"]["LONG"].update(params_sha256="9" * 64),
            "frozen rerun.*primary.LONG.params_sha256",
        ),
        (
            "HOLDOUT",
            lambda e: e["manifest"].update(parent_manifest_sha256="9" * 64),
            "frozen rerun.*parent_manifest_sha256",
        ),
    ):
        with pytest.raises(prov.CausalProvenanceError, match=message):
            build(rebuilt(window, change))
    with pytest.raises(prov.CausalProvenanceError, match="unsealed FIT manifest"):
        anchors = {k: _reseal(v) for k, v in both.items()}
        anchors["FIT"]["manifest_sha256"] = "0" * 64
        build(both, anchors=anchors)
    with pytest.raises(ValueError, match="prereg_sha256 mismatch"):
        build(both, prereg="c" * 64)
    with pytest.raises(prov.CausalProvenanceError, match="trusted anchors"):
        build(both, anchors={"FIT": _reseal(fit)})
    decision = fit["decision_ledger"]["decisions"][0]
    for bad in (
        {"params_fit_end_ns": decision["decision_ts_ns"] + 1},
        {"label_end_ts_ns": decision["decision_ts_ns"]},
        {"return_1x": float("nan")},
        {"leg": "COMBINED"},
        {"entry_fill_price": 100.0},
        {"entry_fill_price": "0.00"},
        {"exit_fill_price": "-1.00"},
        {"exit_fill_price": "NaN"},
    ):
        with pytest.raises(ValidationError):
            prov.CausalDecisionV2.model_validate({**decision, **bad})
    repeated = copy.deepcopy(fit["decision_ledger"])
    repeated["decisions"].insert(1, {**decision, "decision_id": f"{decision['decision_id']}-again"})
    with pytest.raises(ValidationError, match="twice at one instant"):
        prov.CausalDecisionLedgerV2.model_validate(repeated)
    leaking = copy.deepcopy(fit["decision_ledger"])
    leaking["decisions"][-1]["label_end_ts_ns"] = prov.PREWALL_HOLDOUT_START_UTC_NS
    with pytest.raises(ValidationError, match="lies outside FIT"):
        prov.CausalDecisionLedgerV2.model_validate(leaking)


def _assert_edgar_dissemination_clock(tmp_path: Path) -> None:
    """An 8-K accepted at 17:45 ET is not public until EDGAR releases it the next morning."""
    accepted = int(datetime(2026, 9, 14, 21, 45, tzinfo=UTC).timestamp()) * 10**9
    public = int(datetime(2026, 9, 15, 10, 0, tzinfo=UTC).timestamp()) * 10**9
    symbols, filings = tmp_path / "sec_symbols.parquet", tmp_path / "sec_filings.parquet"
    pl.DataFrame({"cik": [1001], "symbol": ["ABC"], "sic": ["2834"]}).write_parquet(symbols)
    base = {
        "cik": [1001],
        "form": ["8-K"],
        "filed": ["2026-09-15"],
        "items": ["2.02"],
        "accession_number": ["0000001001-26-000001"],
        "accepted": ["2026-09-14T21:45:00Z"],
        "disseminated_at_utc": ["2026-09-15T10:00:00Z"],
    }

    def load(as_of_ns: int, lookback_days: Any = None, **columns: Any) -> Any:
        pl.DataFrame({**base, **columns}).write_parquet(filings)
        return feeds.load_sec_catalyst_schedule(
            sec_filings_path=filings,
            sec_symbols_path=symbols,
            as_of_ns=as_of_ns,
            lookback_days=lookback_days,
        )

    assert load(accepted + 1) == load(public - 1) == []
    (event,) = load(public)
    assert event.known_at_ns == public
    assert event.event_window_start_utc == datetime(2026, 9, 15, 10, 0, tzinfo=UTC)
    assert event.metadata["accepted"].startswith("2026-09-14T21:45")
    assert event.metadata["disseminated"].startswith("2026-09-15T10:00")
    # A one-day lookback counts from the day the filing became public, not from acceptance.
    assert load(public, lookback_days=1) == [event]
    # A feed that observes dissemination may not omit it, or place it before acceptance.
    for clock in (None, "", "bad", "2026-09-14T21:44:59Z"):
        value = pl.Series([clock], dtype=pl.String)
        assert load(public, disseminated_at_utc=value) == []

    def population(frame: dict[str, Any], **bounds: Any) -> dict[str, Any]:
        return feeds.build_edgar_filing_population(
            pl.DataFrame(frame),
            issuers={"ABC": 1001, "SPY": None},
            universe_sha256="e" * 64,
            **{"window_start_ns": accepted - _DAY_NS, "window_end_ns": public, **bounds},
        )

    (sealed,) = population(base)["filings"]
    assert (sealed["accepted_at_ns"], sealed["disseminated_at_ns"]) == (accepted, public)
    assert population(base, window_end_ns=public - 1)["filings"] == []
    assert (sealed["form_type"], sealed["items"]) == ("8-K", "2.02")
    for column in ("cik", "accepted", "disseminated_at_utc", "accession_number", "form", "items"):
        with pytest.raises(ValueError, match="needs column"):
            population({k: v for k, v in base.items() if k != column})
        with pytest.raises(ValueError, match="cannot be sealed as complete"):
            population({**base, column: pl.Series([None], dtype=pl.String)})
    with pytest.raises(PreWallViolationError, match="past the FIT window"):
        population(base, window_end_ns=prov.PREWALL_FIT_MAX_UTC_NS + 1)
    for bound in (float(public), float("nan"), float("inf"), True, 0, None):
        with pytest.raises(ValueError, match="positive integers"):
            population(base, window_end_ns=bound)

    # P1-6: a filing released after FIT cannot influence the FIT population, whatever it contains.
    fit_end = {"window_end_ns": prov.PREWALL_FIT_MAX_UTC_NS}
    expected = population(base, **fit_end)

    def appended(**columns: Any) -> dict[str, Any]:
        later = {
            **base,
            "accession_number": ["0000001001-26-000002"],
            "accepted": ["2026-10-02T10:00:00Z"],
            "disseminated_at_utc": ["2026-10-02T10:00:01Z"],
            "filed": ["2026-10-02"],
            **columns,
        }
        return {name: [*base[name], *later[name]] for name in base}

    for columns in (
        {},
        {"form": [None]},
        {"items": [None]},
        {"cik": [None]},
        {"cik": [-1]},
        {"accession_number": [None]},
        {"filed": ["not a date"]},
        {"accepted": [None]},
        # Accepted after FIT, so it was also released after FIT, even without a usable release time.
        {"disseminated_at_utc": [None]},
        {"disseminated_at_utc": ["2026-10-02T10:00:01"]},
        # A sealed copy of a FIT accession is not evidence about FIT either.
        {"accession_number": base["accession_number"], "items": ["3.02"]},
    ):
        assert population(appended(**columns), **fit_end) == expected
    # A row that might belong to FIT refuses the population.
    for columns in (
        {"accepted": [None], "disseminated_at_utc": [None]},
        {"accepted": ["2026-10-01T10:00:00Z"], "disseminated_at_utc": [None]},
        {"accepted": ["2026-10-01T10:00:00Z"], "disseminated_at_utc": ["2026-10-02T10:00:01"]},
        {"disseminated_at_utc": ["2026-10-01T10:00:00Z"]},
    ):
        with pytest.raises(ValueError, match="cannot be sealed as complete"):
            population(appended(**columns), **fit_end)

    # P1-7: the item that decides LONG or SHORT is sealed, and two versions are never one filing.
    def digest(document: dict[str, Any]) -> str:
        return prov.compute_causal_document_sha256(
            prov.EdgarFilingPopulationV2.model_validate(document)
        )

    (short,) = load(public, items=["3.02"])
    assert (event.direction.value, short.direction.value) == ("LONG", "SHORT")
    assert digest(population(base)) != digest(population({**base, "items": ["3.02"]}))
    twice = {name: [*values, *values] for name, values in base.items()}
    assert (
        population(twice) == population({**twice, "items": ["2.02", " 2.02, "]}) == population(base)
    )
    (many,) = population({**base, "items": ["9.01, 2.02,9.01"]})["filings"]
    assert many["items"] == "2.02,9.01"
    # Forms that the schedule ignores still belong to the population, with or without items.
    ignored = {"form": ["NT 10-K"], "items": pl.Series([None], dtype=pl.String)}
    assert load(public, **ignored) == []
    (other_form,) = population({**base, **ignored})["filings"]
    assert (other_form["form_type"], other_form["items"]) == ("NT 10-K", "")
    for column, other in (
        ("items", "3.02"),
        ("form", "10-Q"),
        ("filed", "2026-09-14"),
        ("accepted", "2026-09-14T21:45:01Z"),
        ("disseminated_at_utc", "2026-09-15T09:59:59Z"),
    ):
        with pytest.raises(ValueError, match="conflicting copies"):
            population({**twice, column: [*base[column], other]})
    for items in (None, "", "2.2", "earnings"):
        with pytest.raises(ValueError, match="cannot be sealed as complete"):
            population({**base, "items": pl.Series([items], dtype=pl.String)})

    # P1-8: an issuer number is never rounded, cast or dropped into another registrant.
    for cik in ([1001.0], ["1001"], ["0000001001"], [" 1001 "]):
        assert population({**base, "cik": cik}) == population(base)
        assert load(public, cik=cik) == [event]
    for cik in (
        [1001.9],
        [float("nan")],
        [0],
        [-1001],
        ["1001.0"],
        ["+1001"],
        ["0"],
        [10**10 + 1001],
    ):
        with pytest.raises(ValueError, match="cannot be sealed as complete"):
            population({**base, "cik": cik})
        assert load(public, cik=cik) == []
    with pytest.raises(ValueError, match="cannot read column 'cik'"):
        feeds.build_edgar_filing_population(
            pl.DataFrame({**base, "cik": [True]}),
            issuers={"ABC": 1},
            universe_sha256="e" * 64,
            window_start_ns=accepted,
            window_end_ns=public,
        )

    # P1-9: the schedule and the population accept and refuse the same clocks.
    noon = int(datetime(2026, 9, 16, 12, 0, tzinfo=UTC).timestamp()) * 10**9
    for columns in (
        {"accepted_at_utc": ["2026-09-14T17:45:00-04:00"]},
        {"acceptanceDateTime": ["2026-09-14T21:45:00.000Z"]},
        {"accepted_at_utc": pl.Series([None], dtype=pl.String)},
        {"accepted": ["20260914174500"]},  # SEC's documented Eastern acceptance stamp.
        {"disseminated_at_utc": [public]},
        {"disseminated_at_utc": [datetime(2026, 9, 15, 10, 0, tzinfo=UTC)]},
        {"filed": ["2026-09-14"]},
        # A filing time may name any instant up to the release. Midnight without a zone is a date.
        {"filed": ["2026-09-15T06:00:00-04:00"]},
        {"filed": ["20260915055959"]},
        {"filed": ["2026-09-15T00:00:00"]},
        {"filed": [datetime(2026, 9, 15, 10, 0, tzinfo=UTC)]},
        {"filing_date": [datetime(2026, 9, 15)]},
        {"date": [date(2026, 9, 15)]},
    ):
        assert len(load(public, **columns)) == 1 and load(public - 1, **columns) == []
        assert population({**base, **columns}) == population(base)
    for columns in (
        {"accepted_at_utc": ["2026-09-15T13:00:00Z"]},
        {"accepted_at_utc": ["2026-09-14T21:45:01Z"]},
        {"accepted_at_utc": ["bad"]},
        {"acceptanceDateTime": ["2026-09-14T17:45:00.000Z"]},
        {"accepted": ["2026-09-14T21:45:00"]},
        {"accepted": [datetime(2026, 9, 14, 21, 45)]},
        {"disseminated_at_utc": ["2026-09-15T10:00:00"]},
        {"disseminated_at_utc": ["20260915060000"]},
        {"disseminated_at_utc": [datetime(2026, 9, 15, 10, 0)]},
        {"disseminated_at_utc": [date(2026, 9, 15)]},
        {"filed": ["2026-09-16"]},
        # A filing time after the release would hide the filing until then, yet date it earlier.
        # Without a zone it could be such a time.
        *({column: ["2026-09-15T14:30:00Z"]} for column in ("filed", "filing_date", "date")),
        {"filed": ["2026-09-15T10:00:00.000000001Z"]},
        {"filed": ["2026-09-15T06:00:01-04:00"]},
        {"filed": ["20260915060001"]},
        {"filed": ["2026-09-15T09:00:00"]},
        {"filing_date": [datetime(2026, 9, 15, 14, 30, tzinfo=UTC)]},
        {"date": [datetime(2026, 9, 15, 9, 0)]},
        {"filing_date": [date(2026, 9, 16)]},
    ):
        assert load(noon, **columns) == []
        with pytest.raises(ValueError, match="cannot be sealed as complete"):
            population({**base, **columns})
    # A feed that learned of the filing later may use it later, but cannot date the population.
    assert load(noon, known_at_ns=[public + 1])[0].known_at_ns == public + 1
    with pytest.raises(ValueError, match="cannot be sealed as complete"):
        population({**base, "known_at_ns": [public + 1]}, **fit_end)

    # One submission is one event, however many registration statements it is filed under.
    for numbers in (["333-002", "333-001"], ["333-001", None], ["333-001", "333-001"]):
        filed_under = {**twice, "file_number": pl.Series(numbers, dtype=pl.String)}
        (one,) = load(public, **filed_under)
        assert one.event_id == event.event_id and one.known_at_ns == public
        assert one.metadata["file_number"] == max(filter(None, numbers))
        assert population(filed_under) == population(base)
    # Without an accession number the file number is what separates two filings.
    unnumbered = {k: v for k, v in twice.items() if k != "accession_number"}
    pl.DataFrame({**unnumbered, "file_number": ["333-001", "333-002"]}).write_parquet(filings)
    assert (
        len(
            feeds.load_sec_catalyst_schedule(
                sec_filings_path=filings, sec_symbols_path=symbols, as_of_ns=public
            )
        )
        == 2
    )

    # A filing released before the window cannot belong to it, whatever else it contains.
    later_start = {"window_start_ns": accepted - _DAY_NS // 2}
    inside = population(base, **later_start)

    def preceded(**columns: Any) -> dict[str, Any]:
        earlier = {
            **base,
            "accession_number": ["0000001001-26-000000"],
            "accepted": ["2026-09-11T21:45:00Z"],
            "disseminated_at_utc": ["2026-09-12T10:00:00Z"],
            "filed": ["2026-09-12"],
            **columns,
        }
        return {name: [*base.get(name, [None]), *earlier[name]] for name in earlier}

    settled: list[dict[str, Any]] = [
        {},
        {"form": [None]},
        {"items": [None]},
        {"items": ["earnings"]},
        {"cik": [None]},
        {"cik": [-1]},
        {"accession_number": [None]},
        {"filed": ["not a date"]},
        {"form": [None], "accepted_at_utc": ["2026-09-11T17:45:00-04:00"]},
    ]
    for columns in settled:
        assert population(preceded(**columns), **later_start) == inside
    # An unknown, disordered or disagreeing clock leaves the release itself in doubt.
    doubtful: list[dict[str, Any]] = [
        {"disseminated_at_utc": [None]},
        {"disseminated_at_utc": ["2026-09-12T10:00:00"]},
        {"accepted": [None]},
        {"accepted": ["2026-09-12T10:00:01Z"]},
        {"filed": ["2026-09-16"]},
        {"filed": ["2026-09-12T14:30:00Z"]},
        {"form": [None], "accepted_at_utc": ["2026-09-15T09:00:00Z"]},
        {"form": [None], "accepted_at_utc": ["bad"]},
    ]
    for columns in doubtful:
        with pytest.raises(ValueError, match="cannot be sealed as complete"):
            population(preceded(**columns), **later_start)
    known = {"known_at_ns": [public, public]}
    with pytest.raises(ValueError, match="cannot be sealed as complete"):
        population({**preceded(), **known}, **later_start)
    # A copy of a filing in the window is evidence about that filing, even if it is malformed or
    # belongs to a registrant outside the universe.
    number = {"accession_number": base["accession_number"]}
    for columns in ({}, {"form": [None]}, {"cik": [None]}, {"cik": [9999]}):
        with pytest.raises(ValueError, match="conflicting copies"):
            population(preceded(**number, **columns), **later_start)
    joint = {**twice, "cik": [1001, 9999]}
    assert population(joint) == population(base)
    for column, other in (("items", "3.02"), ("disseminated_at_utc", "2026-09-15T09:59:59Z")):
        with pytest.raises(ValueError, match="conflicting copies"):
            population({**joint, column: [*base[column], other]})
    with pytest.raises(ValueError, match="cannot be sealed as complete"):
        population({**joint, "items": ["2.02", None]})
    # Another submission of that registrant is not this population's concern.
    foreign = {**joint, "accession_number": [*base["accession_number"], "0000009999-26-000001"]}
    assert population({**foreign, "items": ["2.02", None]}) == population(base)

    # P2-3: a filing dated Friday and released Tuesday is new on Tuesday.
    weekend = {"filed": ["2026-09-11"], "accepted": ["2026-09-11T21:45:00Z"]}
    assert len(load(public, **weekend)) == len(load(public, lookback_days=1, **weekend)) == 1
    assert len(population({**base, **weekend})["filings"]) == 1
    assert load(public + 2 * _DAY_NS, lookback_days=1, **weekend) == []


def test_backtest_run_manifest_v1_strict_validation_and_catalog_snapshot(tmp_path: Path) -> None:
    cat1 = tmp_path / "nautilus-catalog" / "data" / "bar"
    cat2 = tmp_path / "nautilus-catalog-sim-lane" / "data" / "bar"
    cat1.mkdir(parents=True)
    cat2.mkdir(parents=True)
    (cat1 / "nvda.parquet").write_bytes(b"parquet-v1-a")
    (cat2 / "smci.parquet").write_bytes(b"parquet-v1-b")

    snap_out = tmp_path / "manifests" / "nautilus_catalog_snapshot_manifest.json"
    snap1 = prov.snapshot_nautilus_catalog_manifest(tmp_path, write_path=snap_out)
    assert snap_out.is_file()
    assert snap1.schema_version == prov.CATALOG_SNAPSHOT_SCHEMA
    assert [c.name for c in snap1.catalogs] == ["nautilus-catalog", "nautilus-catalog-sim-lane"]
    assert all(c.exists and c.file_count == 1 for c in snap1.catalogs)

    # Adding a file mutates aggregate_snapshot_sha256 deterministically.
    (cat2 / "amd.parquet").write_bytes(b"parquet-v1-c")
    snap2 = prov.snapshot_nautilus_catalog_manifest(tmp_path)
    assert snap2.aggregate_snapshot_sha256 != snap1.aggregate_snapshot_sha256

    df = pl.DataFrame(
        {
            "symbol": ["NVDA", "NVDA"],
            "t_ns": [1_760_000_000_000_000_000, 1_760_000_060_000_000_000],
            "c": [120.5, 121.25],
        }
    )
    bundle = prov.build_provenance_bundle(
        study_id="H112_UNIT_TEST",
        fill_model="UsEquitiesMicrostructureFillModel",
        latency_model="StaticLatencyModel(alpaca_sip_calibrated)",
        cost_table={"cost_1x_bps": 6.87, "cost_2x_bps": 13.74},
        seed=42,
        claim_ceiling="PREWALL_FALSIFICATION_PAPER_ONLY",
        n_trials_cumulative=1764,
        prereg_sha256="a" * 64,
        dataset_frame=df,
        dataset_metadata={"symbol": "NVDA", "window": "2025-01-02..2026-10-15"},
        data_root=tmp_path,
    )
    m = bundle.manifest
    assert m.schema_version == prov.BACKTEST_RUN_MANIFEST_SCHEMA
    assert len(m.compounding_run_id) >= 32
    assert m.risk_kernel_sha256 == prov.EXPECTED_RISK_SHA256
    assert len(m.uv_lock_sha256) == 64
    assert len(m.dataset_digest) == 64
    assert len(m.cost_table_sha256) == 64
    assert m.catalog_snapshot_sha256 == snap2.aggregate_snapshot_sha256
    assert m.engine_versions.nautilus_trader != "not-installed"
    assert m.engine_versions.hftbacktest != "not-installed"
    assert m.engine_versions.duckdb != "not-installed"
    assert m.engine_versions.polars != "not-installed"
    assert m.engine_versions.skfolio != "not-installed"
    assert m.split_config.prewall_cutoff == "2026-10-15"
    assert m.split_config.cpcv_n_folds == 8 and m.split_config.cpcv_n_test_folds == 3
    assert m.split_config.cpcv_min_samples == 48
    assert m.paper_only is True and m.live_execution_enabled is False

    # Strict Pydantic v2 extra="forbid" must reject undeclared keys.
    with pytest.raises(ValidationError):
        prov.BacktestRunManifestV1.model_validate({**m.model_dump(), "unexpected_field": 123})
    _assert_causal_provenance_v2()


def test_mlflow_log_input_and_fail_loud_artifacts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(tracking_utils, "_tracking_uri", tracking_utils._tracking_uri)
    monkeypatch.setattr(fluent, "_active_experiment_id", fluent._active_experiment_id)
    for env_name in ("MLFLOW_TRACKING_URI", "MLFLOW_EXPERIMENT_ID"):
        monkeypatch.setenv(env_name, "")
        monkeypatch.delenv(env_name)
    monkeypatch.setenv("MLFLOW_DISABLE_TELEMETRY", "true")

    db_uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    art_root = (tmp_path / "mlartifacts").as_uri()
    mlflow.set_tracking_uri(db_uri)
    exp_id = mlflow.create_experiment("test-provenance-lineage", artifact_location=art_root)
    mlflow.set_experiment(experiment_id=exp_id)

    bars_df = pl.DataFrame(
        {
            "symbol": ["NVDA", "AMD", "SMCI"],
            "close": [125.0, 160.5, 42.25],
            "volume": [100_000.0, 85_000.0, 150_000.0],
        }
    )
    trades_df = pl.DataFrame({"trade_idx": [0, 1], "return_1x": [0.012, -0.004]})
    eq_df = pl.DataFrame({"step": [0, 1], "equity_multiplier": [1.012, 1.007952]})
    sample_ts = tmp_path / "sample_tearsheet.html"
    sample_ts.write_text("<html><body>tearsheet</body></html>", encoding="utf-8")

    bundle = prov.build_provenance_bundle(
        study_id="UNIT_MLFLOW_LINEAGE",
        fill_model="UsEquitiesMicrostructureFillModel",
        latency_model="StaticLatencyModel",
        cost_table={"cost_1x_bps": 6.87, "cost_2x_bps": 13.74},
        seed=7,
        n_trials_cumulative=1764,
        dataset_frame=bars_df,
    )

    with mlflow.start_run(run_name="prov-test-run") as run:
        receipt = prov.log_mlflow_run_provenance(
            bundle,
            dataset_frame=bars_df,
            dataset_name="unit_prewall_bars",
            dataset_context="prewall_test",
            dossier={"verdict": {"overall_verdict": "DISCARD"}},
            prereg={"hypothesis_id": "H_UNIT"},
            cost_table={"cost_1x_bps": 6.87, "cost_2x_bps": 13.74},
            trades_df=trades_df,
            equity_curve_df=eq_df,
            extra_artifacts=[(sample_ts, "tearsheets")],
        )
        run_id = str(run.info.run_id)

    assert receipt["logged"] is True
    assert receipt["dataset_input_logged"] is True
    client = mlflow.MlflowClient(tracking_uri=db_uri)
    logged_run = client.get_run(run_id)
    assert logged_run.inputs is not None
    assert len(logged_run.inputs.dataset_inputs) == 1
    ds_input = logged_run.inputs.dataset_inputs[0].dataset
    assert ds_input.name == "unit_prewall_bars"
    assert ds_input.digest == bundle.manifest.dataset_digest[:16]
    assert logged_run.data.tags["compounding_run_id"] == bundle.manifest.compounding_run_id

    prov_arts = {a.path for a in client.list_artifacts(run_id, "provenance")}
    assert {
        "provenance/backtest_run_manifest.json",
        "provenance/cost_table.json",
        "provenance/dossier.json",
        "provenance/prereg.json",
        "provenance/trades.parquet",
        "provenance/equity_curve.parquet",
    }.issubset(prov_arts)
    ts_arts = {a.path for a in client.list_artifacts(run_id, "tearsheets")}
    assert "tearsheets/sample_tearsheet.html" in ts_arts

    # Active MLflow artifact errors MUST fail loudly (never silently suppressed).
    def _boom(*_args: object, **_kwargs: object) -> None:
        raise OSError("simulated artifact upload failure")

    monkeypatch.setattr(mlflow, "log_artifact", _boom)
    with mlflow.start_run(run_name="prov-fail-loud"), pytest.raises(OSError, match="simulated"):
        prov.log_mlflow_run_provenance(bundle, dataset_frame=bars_df)

    # Verify study scripts removed silent `suppress(OSError)` around mlflow.log_artifact.
    for script_name in (
        "run_h110_prewall_study.py",
        "run_h111_prewall_study.py",
        "run_h112_prewall_study.py",
        "run_h113_prewall_study.py",
    ):
        src = (REPO_ROOT / "scripts" / script_name).read_text(encoding="utf-8")
        assert "suppress(OSError)" not in src, f"{script_name} still suppresses OSError!"


def test_canonical_dossier_writer_and_merit_resolution(tmp_path: Path) -> None:
    dossier_doc = {
        "schema_version": merit.DOSSIER_SCHEMA,
        "generated_at_utc": "2026-11-29T08:00:00+00:00",
        "dry_run": False,
        "hypothesis_id": "H109_TEST",
    }
    legacy_path = tmp_path / merit.DOSSIER_FILE
    written = prov.write_canonical_dossier(
        dossier_doc,
        manifests_dir=tmp_path,
        study_slug="h109",
        legacy_path=legacy_path,
    )
    canon_path = Path(written["canonical_path"])
    assert canon_path == tmp_path / "dossiers" / "h109_prewall_dossier.json"
    assert canon_path.is_file() and legacy_path.is_file()
    assert canon_path.read_bytes() == legacy_path.read_bytes()

    # Remove legacy top-level file; merit.py MUST resolve `dossiers/h109_prewall_dossier.json`.
    legacy_path.unlink()
    ev = merit._read_evidence(tmp_path)
    assert ev.dossier.found is True
    assert ev.dossier.name == merit.DOSSIER_FILE
    assert ev.dossier.doc is not None and ev.dossier.doc["hypothesis_id"] == "H109_TEST"
    _assert_edgar_dissemination_clock(tmp_path)


def test_lake_rescores_after_another_study_appends(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from scripts import run_compounding_reflection as rcr

    ledger = tmp_path / prov.DEFAULT_TRIAL_LEDGER_FILENAME
    ledger.write_bytes(b'{"K_counted_at_freeze":100}\n')
    monkeypatch.setattr(
        rcr, "_load_lake_prewall_dataset", lambda _, **_kw: rcr._build_offline_prewall_dataset()
    )
    monkeypatch.setattr(rcr, "_http_reachable", lambda *_a, **_kw: False)

    def race(path: Path, **kwargs: Any) -> dict[str, Any]:
        prov.append_trial_ledger_entry(
            path, study_id="other", trials_evaluated=3, prior_k=100, compounding_run_id="other"
        )
        return prov.append_trial_ledger_entry(path, **kwargs)

    monkeypatch.setattr(rcr, "append_trial_ledger_entry", race)
    report = rcr.run_compounding_reflection(manifest_dir=tmp_path)
    assert prov.read_trial_ledger_cumulative_k(ledger) == 106
    assert report["trial_ledger"]["initial_cumulative_k"] == 100
    assert report["trial_ledger"]["prior_cumulative_k"] == 103
    assert report["trial_ledger"]["cumulative_trials_total"] == 106
    assert report["provenance"]["n_trials_cumulative"] == 106
    for score in report["cross_leg_falsification"].values():
        assert score["n_trials_total"] == 106


def test_optuna_single_db_namespacing_and_trial_ledger_cumulative_k(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from scripts import run_compounding_reflection as rcr

    data_root = tmp_path / "sota-data"
    state_root = tmp_path / "state-root"
    canon_manifests = data_root / "manifests"
    canon_manifests.mkdir(parents=True)
    (state_root / "mlflow").mkdir(parents=True)
    (state_root / "inspect-logs").mkdir(parents=True)

    monkeypatch.setenv("TIER0_DATA_ROOT", str(data_root))
    monkeypatch.setenv("TIER0_STATE_ROOT", str(state_root))
    monkeypatch.delenv("TIER0_OPTUNA_STORAGE_URL", raising=False)
    monkeypatch.delenv("TIER0_OPTUNA_STORAGE", raising=False)

    # Pre-seed canonical trial ledger with K=1764 so reflection never undercounts as n_trials=3.
    ledger = canon_manifests / prov.DEFAULT_TRIAL_LEDGER_FILENAME
    ledger.write_text(
        json.dumps({"row_type": "REGISTRATION", "K_counted_at_freeze": 1732, "is_trial": False})
        + "\n"
        + json.dumps(
            {
                "row_type": "TRIAL",
                "study_id": "H113",
                "is_trial": True,
                "counted_in_K": True,
                "trials_evaluated": 32,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    assert prov.read_trial_ledger_cumulative_k(ledger) == 1764

    # The default lake path must discover both the shared ledger and real Parquet scans.
    lake = data_root / "prewall-lake"
    bars, _, quotes, trades, _ = rcr._build_offline_prewall_dataset()
    for frame, rel in (
        (bars, "alpaca-sip/raw/bars-1min/2026-10-01/bars.parquet"),
        (quotes, "published-orb/quotes/NVDA/2026-10-01.parquet"),
        (trades, "published-orb/trades/NVDA/2026-10-01.parquet"),
    ):
        path = lake / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        undated = frame.head(2).with_columns(pl.lit(None, dtype=pl.Int64).alias("t_ns"))
        pl.concat([frame, undated], how="vertical_relaxed").write_parquet(path)

    monkeypatch.setattr(rcr, "_http_reachable", lambda *_a, **_kw: False)
    rep = rcr.run_compounding_reflection()
    assert rep["data_source"] == "prewall_lake_parquet"
    assert rep["dataset_provenance"]["days_loaded"] == ["2026-10-01"]
    assert rep["dataset_provenance"]["undated_rows"] == {"bars": 2, "quotes": 2, "trades": 2}
    assert rep["trial_ledger"]["prior_cumulative_k"] == 1764
    assert rep["trial_ledger"]["ledger_appended"] is True
    assert Path(rep["trial_ledger"]["ledger_path"]) == ledger
    assert prov.read_trial_ledger_cumulative_k(ledger) == 1767
    assert not (data_root / "reflection" / "lake" / ledger.name).exists()
    assert Path(rep["optuna"]["storage_path"]) == state_root / "mlflow" / "optuna.db"
    assert Path(rep["inspect"]["log_dir"]) == state_root / "inspect-logs"
    assert (
        Path(rep["manifest_path"]) == canon_manifests / "compounding_self_reflection_manifest.json"
    )
    assert not (canon_manifests / "compounding_feedback_policy_manifest.json").exists()

    from tier0_sota.openbb_backend import main as cockpit

    monkeypatch.setattr(cockpit, "MANIFEST_DIR", canon_manifests)
    assert any(
        row["source"] == "REFLECTION_LOOP" and row["k_trials"] == 1767
        for row in cockpit.prewall_trial_six_gate_scoreboard()
    )
    assert any(
        row["venue_or_model"].startswith("REFLECTION_L1")
        for row in cockpit.sim_vs_paper_tca_reconciliation()
    )

    # Study name must be namespaced by (mode, data_digest[:8]) with populated user_attrs.
    digest = rep["dataset_provenance"]["dataset_digest"]
    expected_study = f"tier0_sota_trailing_robustness_v2_lake_{digest[:8]}"
    assert rep["optuna"]["study_name"] == expected_study
    assert rep["provenance"]["schema_version"] == prov.BACKTEST_RUN_MANIFEST_SCHEMA
    assert rep["compounding_run_id"] == rep["provenance"]["compounding_run_id"]
    assert rep["cross_leg_falsification"]["COMBINED"]["n_trials_total"] == 1767
    assert rep["provenance"]["n_trials_cumulative"] == 1767

    storage = optuna.storages.RDBStorage(url=rep["optuna"]["storage_url"])
    try:
        loaded_study = optuna.load_study(study_name=expected_study, storage=storage)
        attrs = loaded_study.user_attrs
        assert attrs["mode"] == "lake"
        assert attrs["data_digest"] == digest
        assert attrs["compounding_run_id"] == rep["compounding_run_id"]
        assert "git_commit" in attrs and "split_window" in attrs
    finally:
        storage.engine.dispose()


def test_prewall_lake_manifest_full_size_fixes_19x_undercount(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lake_dir = tmp_path / "prewall-lake"
    (lake_dir / "alpaca-sip" / "raw").mkdir(parents=True)
    (lake_dir / "derived").mkdir(parents=True)
    (tmp_path / "nautilus-catalog-sim-lane").mkdir(parents=True)

    # Legacy manifest reports only tar_bytes (~1.5353 GiB) without alpaca-sip / derived breakdown.
    tar_bytes = 1_648_465_920
    lm_path = lake_dir / "PREWALL_LAKE_MANIFEST.json"
    lm_path.write_text(
        json.dumps({"wall_date": "2026-10-15", "tar_bytes": tar_bytes}),
        encoding="utf-8",
    )
    (lake_dir / "alpaca-sip" / "raw" / "bars.bin").write_bytes(b"x" * (4 * 1024 * 1024))
    (lake_dir / "derived" / "panel.bin").write_bytes(b"y" * (2 * 1024 * 1024))
    (tmp_path / "nautilus-catalog-sim-lane" / "bars.parquet").write_bytes(b"z" * (1 * 1024 * 1024))

    monkeypatch.setenv("TIER0_DATA_ROOT", str(tmp_path))
    rep = defs_mod.frontier_trigger_telemetry()
    assert isinstance(rep, dict)
    storage = rep["prewall_lake_storage"]
    assert isinstance(storage, dict)
    assert storage["schema_version"] == defs_mod.PREWALL_LAKE_MANIFEST_SCHEMA
    assert storage["alpaca_sip_bytes"] == 4 * 1024 * 1024
    assert storage["derived_bytes"] == 2 * 1024 * 1024
    assert storage["nautilus_catalogs_bytes"] == 1 * 1024 * 1024
    # Must NOT short-circuit to tar_bytes alone!
    assert storage["total_lake_bytes"] >= tar_bytes + (7 * 1024 * 1024)
    assert float(rep["prewall_lake_disk_gb"]) > float(rep["prewall_lake_manifest_gb"])

    upgraded = json.loads(lm_path.read_text(encoding="utf-8"))
    assert upgraded["schema_version"] == defs_mod.PREWALL_LAKE_MANIFEST_SCHEMA
    assert "generated_at_utc" in upgraded
    assert upgraded["total_lake_bytes"] == storage["total_lake_bytes"]
    assert "prewall-lake/alpaca-sip" in upgraded["subtrees_bytes"]

    # When published-orb/ is on disk, disk scan measures all subtrees with zero double-count.
    (lake_dir / "published-orb").mkdir(parents=True)
    (lake_dir / "published-orb" / "q.bin").write_bytes(b"q" * (1 * 1024 * 1024))
    full_disk = defs_mod.measure_prewall_lake_storage(tmp_path, write_manifest=False)
    assert full_disk["total_lake_bytes"] == full_disk["disk_total_bytes"]
    assert full_disk["total_lake_bytes"] >= 8 * 1024 * 1024


def test_ducklake_snapshot_ledger_time_travel_and_fallback(tmp_path: Path) -> None:
    m1 = prov.build_provenance_bundle(
        study_id="H111_SNAP",
        fill_model="UsEquitiesMicrostructureFillModel",
        latency_model="StaticLatencyModel",
        cost_table={"cost_1x_bps": 6.87},
        n_trials_cumulative=1752,
    ).manifest
    m2 = prov.build_provenance_bundle(
        study_id="H112_SNAP",
        fill_model="UsEquitiesMicrostructureFillModel",
        latency_model="StaticLatencyModel",
        cost_table={"cost_1x_bps": 6.87},
        n_trials_cumulative=1758,
    ).manifest

    # 1. Native DuckLake (`INSTALL/LOAD ducklake`, `AT (VERSION => n)`) or offline fallback.
    ledger_real = prov.DuckLakeSnapshotLedger(tmp_path / "ducklake_pilot")
    r1 = ledger_real.record_snapshot(m1)
    r2 = ledger_real.record_snapshot(m2)
    assert r1["schema_version"] == prov.DUCKLAKE_SNAPSHOT_SCHEMA
    assert r2["snapshot_version"] > r1["snapshot_version"]
    rows_v1 = ledger_real.query_at_version(r1["snapshot_version"])
    rows_v2 = ledger_real.query_at_version(r2["snapshot_version"])
    assert [r["study_id"] for r in rows_v1] == ["H111_SNAP"]
    assert [r["study_id"] for r in rows_v2] == ["H111_SNAP", "H112_SNAP"]
    assert len(ledger_real.list_snapshots()) >= 2

    # 2. Explicit offline/uncached DuckDB fallback path.
    ledger_fb = prov.DuckLakeSnapshotLedger(tmp_path / "ducklake_fallback", force_fallback=True)
    fb1 = ledger_fb.record_snapshot(m1)
    fb2 = ledger_fb.record_snapshot(m2)
    assert fb1["backend"] == "duckdb_fallback" and fb1["ducklake_available"] is False
    assert fb1["fallback_reason"] == "force_fallback"
    assert [r["study_id"] for r in ledger_fb.query_at_version(fb1["snapshot_version"])] == [
        "H111_SNAP"
    ]
    assert [r["study_id"] for r in ledger_fb.query_at_version(fb2["snapshot_version"])] == [
        "H111_SNAP",
        "H112_SNAP",
    ]
    assert len(ledger_fb.list_snapshots()) == 2


def test_ducklake_l11_watch_admission_and_l10_perspective_hygiene() -> None:
    sota = json.loads(
        (REPO_ROOT / "SOTA_STARRED_AND_BEYOND_MANIFEST.json").read_text(encoding="utf-8")
    )
    l11 = sota["earned_trigger_frontier_l11_to_l15"]["L11"]
    assert "duckdb/ducklake" in l11["graduated_or_admitted_entries"]
    assert "duckdb/ducklake" not in l11["unadmitted_watch_candidates"]
    assert "duckdb/ducklake" in sota["active_winners_by_layer"]["L1"]["winners"]
    dl_cand = next(c for c in l11["candidates"] if c["slug"] == "duckdb/ducklake")
    assert dl_cand["spdx"] == "MIT"
    assert dl_cand["owner"] == "DuckDB Foundation"
    assert dl_cand["status"] == "graduated"
    assert dl_cand["graduated_to"] == "L1"
    assert dl_cand["version"] == "1.1"

    # An optional SDK pin does not make Perspective an active dashboard integration.
    assert "finos/perspective" not in sota["active_winners_by_layer"]["L10"]["winners"]
    assert "finos/perspective" in sota["active_winners_by_layer"]["L10"]["watches"]

    up = tomllib.loads((REPO_ROOT / "upstream-map.toml").read_text(encoding="utf-8"))
    assert "duckdb/ducklake" in up["layers"]["L1"]["winners"]
    assert "duckdb/ducklake" not in up["layers"]["L1"]["watches"]
    assert "duckdb/ducklake" not in up["layers"]["L11"]["watches"]
    assert "perspective" not in up["layers"]["L10"]["winners"]
    assert "perspective" not in up["layers"]["L10"]["watches"]
    project = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    group = "l10-dashboards"
    pin = "perspective-python==5.12.0"
    assert pin in project["dependency-groups"][group]
    assert group not in project["tool"]["uv"]["default-groups"]
    lock = tomllib.loads((REPO_ROOT / "uv.lock").read_text(encoding="utf-8"))
    assert any(f"{p['name']}=={p['version']}" == pin for p in lock["package"])
    for path in ("upstream-map.toml", "docs/adr/ADR-0021.md"):
        record = (REPO_ROOT / path).read_text(encoding="utf-8")
        assert any(pin in line and group in line for line in record.splitlines())
    for adr in ("ADR-0011.md", "ADR-0038.md"):
        record = (REPO_ROOT / "docs/adr" / adr).read_text(encoding="utf-8")
        assert any(
            "tier0-openbb-backend" in line and "16900" in line for line in record.splitlines()
        )

    watches = defs_mod._evaluate_upstream_watch_triggers(today_utc=date(2026, 12, 10))
    dl_watch = watches["ducklake_l11_pilot"]
    assert dl_watch["upstream"] == "duckdb/ducklake"
    assert dl_watch["spdx_license"] == "MIT"
    assert dl_watch["review_due"] is False
    watches_due = defs_mod._evaluate_upstream_watch_triggers(today_utc=date(2027, 3, 5))
    assert watches_due["ducklake_l11_pilot"]["review_due"] is True
