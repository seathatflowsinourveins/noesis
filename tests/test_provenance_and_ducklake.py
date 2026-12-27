"""Tests for BacktestRunManifestV1, MLflow log_input/artifacts, Optuna single-DB,
PREWALL_LAKE_MANIFEST full sizing, canonical dossiers, and OSI DuckLake L11 ledger.
"""

from __future__ import annotations

import copy
import json
import tomllib
from collections.abc import Callable, Mapping
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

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
from tier0_sota.discovery import PreWallViolationError
from tier0_sota.live import merit

REPO_ROOT = Path(__file__).resolve().parents[1]

_DAY_NS = 86_400_000_000_000
_LABEL_NS = 900_000_000_000
_LOOKBACK_NS = 3 * _DAY_NS
_ISSUERS: dict[str, int | None] = {"ABC": 1001, "XYZ": 1002, "SPY": None}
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
    # Every filing is accepted at 17:45 ET and becomes public the next morning at 06:00 ET.
    filings: list[dict[str, Any]] = [
        {
            "accession_number": f"{cik:010d}-26-{i + 1:06d}",
            "cik": cik,
            "form_type": "8-K",
            "accepted_at_ns": t0 + i * 10 * _DAY_NS - 56_700 * 10**9,
            "disseminated_at_ns": t0 + i * 10 * _DAY_NS - 12_600 * 10**9,
        }
        for i in range(-1, 7 if window == "FIT" else 1)
        for cik in (1001, 1002)
    ]
    population = {
        "schema_version": prov.EDGAR_POPULATION_V2_SCHEMA,
        "window": window,
        "universe_sha256": "e" * 64,
        "window_start_ns": t0 - 20 * _DAY_NS,
        "window_end_ns": prov.PROMOTION_WINDOW_BOUNDS_V2[window][1],
        "issuers": dict(_ISSUERS),
        "filings": filings,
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
                        "return_1x": value,
                        "return_2x": value - 0.0004,
                        "filings": [
                            f
                            for f in filings
                            if f["cik"] == _ISSUERS[symbol]
                            and ts - _LOOKBACK_NS <= f["disseminated_at_ns"] <= ts
                        ],
                    }
                )
    decisions.sort(key=lambda d: d["decision_ts_ns"])
    ledger = {
        "schema_version": prov.CAUSAL_DECISION_LEDGER_V2_SCHEMA,
        "study_id": "causal_two_window_study",
        "window": window,
        "universe_sha256": "e" * 64,
        "filing_lookback_ns": _LOOKBACK_NS,
        "decisions": decisions,
    }

    receipts = {"LONG": g1m._eligible_l1_receipt("BUY"), "SHORT": g1m._eligible_l1_receipt("SELL")}
    payload = g1m._build_full_manifest_v2_payload(
        window=window,
        parent_manifest_sha256=parent,
        l1_buy=receipts["LONG"],
        l1_sell=receipts["SHORT"],
    )
    rng = np.random.default_rng(303)
    trials = [0.001 + 0.0025 * rng.standard_normal(64) for _ in range(7)]
    for arm, by_leg in returns.items():
        payload["legs"][arm] = {}
        for leg in prov.PROMOTION_LEGS_V2:
            pooled = leg == "COMBINED"
            r1 = np.concatenate(list(by_leg.values())) if pooled else by_leg[leg]
            others = [np.concatenate([t, t]) for t in trials] if pooled else trials
            payload["legs"][arm][leg] = g1m._build_leg_v2(
                direction=leg,
                returns_1x=r1,
                returns_2x=r1 - 0.0004,
                trial_returns=[r1, *others],
                l1_rep=receipts.get(leg),
                combined_gate1=True,
            )
    payload["study_id"] = ledger["study_id"]
    payload["universe_selected_at_ns"] = _WINDOW_T0["FIT"]
    payload["generated_at_ns"] = prov.PROMOTION_WINDOW_BOUNDS_V2[window][1]
    for arm, matrix in payload["legs"].items():
        for leg, row in matrix.items():
            row["cpcv"] |= {"purge_min_ns": 2 * _DAY_NS, "embargo_min_ns": _DAY_NS}
            row["causality_counts"]["sec_acceptance"]["checked"] = sum(
                len(d["filings"])
                for d in decisions
                if d["strategy_id"] == arm and leg in (d["leg"], "COMBINED")
            )
    return {
        "manifest": prov.build_unified_sota_backtest_manifest_v2(payload),
        "decision_ledger": ledger,
        "edgar_population": population,
    }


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
    assert good["n_sealed_filings"] == 16 and good["n_decisions"] == 256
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

    # A filing date is not a clock, and both clocks are mandatory and ordered.
    for bad in (
        {k: v for k, v in cited.items() if k != "disseminated_at_ns"},
        {k: v for k, v in cited.items() if k != "accepted_at_ns"},
        {**cited, "disseminated_at_ns": None},
        {**cited, "disseminated_at_ns": float(cited["disseminated_at_ns"])},
        {**cited, "filing_date": "2026-01-06"},
        {**cited, "disseminated_at_ns": cited["accepted_at_ns"] - 1},
        {**cited, "accession_number": "1001-26-1"},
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


def _assert_causal_provenance_v2() -> None:
    fit = _causal_window("FIT")
    holdout = _causal_window("HOLDOUT", parent=fit["manifest"]["manifest_sha256"])
    _assert_edgar_population_reconciliation(fit)
    _assert_selected_leg_eligibility(fit, holdout)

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
    # see that the first one stopped earning, and that the second one's winner is arbitrary.
    long_1x = g1m._strong_returns(101)
    decayed = np.where(np.arange(64) < 40, 0.0060, -0.0003) + (long_1x - 0.012) / 4
    assert decayed[40:].mean() < 0.0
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

    def rebuilt(window: str, change: Callable[[dict[str, Any]], Any]) -> dict[str, dict[str, Any]]:
        evidence = copy.deepcopy(both)
        change(evidence[window])
        manifest = {k: v for k, v in evidence[window]["manifest"].items() if k != "manifest_sha256"}
        evidence[window]["manifest"] = prov.build_unified_sota_backtest_manifest_v2(manifest)
        return evidence

    def cpcv(leg: str, **values: Any) -> Callable[[dict[str, Any]], Any]:
        return lambda e: e["manifest"]["legs"]["short_fails"][leg]["cpcv"].update(values)

    first_ns = fit["decision_ledger"]["decisions"][0]["decision_ts_ns"]
    for window, change, message in (
        # A retrospective universe, a changed population, and statistics from elsewhere.
        ("FIT", lambda e: e["manifest"].update(universe_selected_at_ns=first_ns + 1), "universe"),
        ("FIT", lambda e: e["decision_ledger"]["decisions"].pop(), "sec_acceptance|n_obs"),
        ("FIT", lambda e: e["decision_ledger"]["decisions"][5].update(return_2x=0.5), "2x per-tr"),
        ("FIT", lambda e: e["manifest"]["legs"].pop("short_fails"), "the set of arms"),
        ("FIT", cpcv("LONG", purge_min_ns=_LABEL_NS - 1), "CPCV purge"),
        ("FIT", cpcv("LONG", embargo_min_ns=0), "CPCV purge"),
        ("FIT", cpcv("SHORT", label_horizon_ns=_LABEL_NS - 1), "label horizon"),
        # 43 splits and 16 paths satisfy the v2 floors but are not the complete CPCV.
        ("FIT", cpcv("LONG", observed_splits=43, observed_oos_paths=16), "incomplete set of CPCV"),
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
            "frozen rerun.*arm definitions",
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
    ):
        with pytest.raises(ValidationError):
            prov.CausalDecisionV2.model_validate({**decision, **bad})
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

    def load(as_of_ns: int, lookback_days: int | None = None, **columns: Any) -> Any:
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

    def population(frame: dict[str, Any], **bounds: int) -> dict[str, Any]:
        return feeds.build_edgar_filing_population(
            pl.DataFrame(frame),
            issuers={"ABC": 1001, "SPY": None},
            universe_sha256="e" * 64,
            **{"window_start_ns": accepted - _DAY_NS, "window_end_ns": public, **bounds},
        )

    (sealed,) = population(base)["filings"]
    assert (sealed["accepted_at_ns"], sealed["disseminated_at_ns"]) == (accepted, public)
    assert population(base, window_end_ns=public - 1)["filings"] == []
    for column in ("cik", "accepted", "disseminated_at_utc", "accession_number", "form"):
        with pytest.raises(ValueError, match="needs column"):
            population({k: v for k, v in base.items() if k != column})
        with pytest.raises(ValueError, match="cannot be sealed as complete"):
            population({**base, column: pl.Series([None], dtype=pl.String)})
    with pytest.raises(ValueError, match="cannot be sealed as complete"):
        population({**base, "disseminated_at_utc": ["2026-09-15T10:00:00"]})
    with pytest.raises(PreWallViolationError, match="past the FIT window"):
        population(base, window_end_ns=prov.PREWALL_FIT_MAX_UTC_NS + 1)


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
