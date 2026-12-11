"""Focused Wave 13 tests for prompt_cache_bank, pit_seal, decimal_meter & advisory_contract."""

from __future__ import annotations

import ast
import subprocess
import sys
from datetime import UTC, date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
from evals.advisory_contract import (
    ABSTAIN_CHOICE,
    AdvisoryDirective,
    CatalystTriageBrief,
    DecisionCard,
    canonical_sha256,
    compute_salted_commitment,
    verify_salted_commitment,
)
from evals.decimal_meter import (
    DailyBudgetExceededError,
    _assert_projected_spend_within_budget,
    _validate_required_daily_budget_usd,
    canonicalize_genai_model_label,
    compute_prompt_cache_telemetry,
    validate_genai_low_cardinality_model,
)
from evals.dspy_self_reflect import (
    DEFAULT_DIRECT_API_BASE,
    DEFAULT_DIRECT_MODEL,
    _endpoint_reachable,
    build_direct_dspy_lm,
    configure_safe_dspy_cache,
    run_live_dspy_reflection,
    verify_dspy_reflection_module,
)
from evals.pit_seal import (
    FIT_END_DATE,
    PreWallViolationError,
    SealedHoldoutViolationError,
    anonymize_pit_text,
    assert_no_sealed_holdout_evidence,
    assert_pit_holdout_seal,
)
from evals.prompt_cache_bank import (
    DEFAULT_ANTHROPIC_API_BASE,
    DEFAULT_OPENAI_API_BASE,
    OPENAI_SEC_CATALYST_VERIFIER_RESPONSE_FORMAT,
    OPENAI_SEC_CATALYST_VERIFIER_SCHEMA_SHA256,
    EndpointAllowlistError,
    PrefixStabilityError,
    SecFilingDigest,
    build_sec_dilution_catalyst_workload,
    validate_provider_endpoint_url,
    verify_immutable_response_format,
)
from pydantic import ValidationError

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_pit_holdout_seal_admits_fit_and_rejects_oct2_15_and_postwall() -> None:
    assert assert_pit_holdout_seal(date(2026, 10, 1)) == FIT_END_DATE
    assert assert_pit_holdout_seal("2026-09-30T19:59:59Z") == date(2026, 9, 30)

    for bad in ("2026-10-02", "2026-10-08T14:00:00Z", "2026-10-15"):
        with pytest.raises(SealedHoldoutViolationError):
            assert_pit_holdout_seal(bad, allow_postwall_live=False)
        with pytest.raises(PreWallViolationError):
            assert_pit_holdout_seal(bad, allow_postwall_live=True)

    with pytest.raises(SealedHoldoutViolationError):
        assert_pit_holdout_seal("2026-10-20", allow_postwall_live=False)
    assert assert_pit_holdout_seal("2026-10-20", allow_postwall_live=True) == date(2026, 10, 20)


def test_anonymize_pit_text_redacts_ticker_and_dates() -> None:
    out, alias = anonymize_pit_text(
        "NVDA filed an 8-K on 2026-09-24 noting strong data-center demand.",
        ticker="NVDA",
        filing_date=date(2026, 9, 24),
    )
    assert alias.startswith("ISSUER_")
    assert "NVDA" not in out
    assert "2026-09-24" not in out
    assert alias in out


def test_daily_budget_fail_closed_and_exact_decimal_5cat_meter() -> None:
    with pytest.raises(DailyBudgetExceededError):
        _validate_required_daily_budget_usd(None)
    with pytest.raises(DailyBudgetExceededError):
        _validate_required_daily_budget_usd(Decimal("0"))
    assert _validate_required_daily_budget_usd(Decimal("2.50")) == Decimal("2.50")

    tel = compute_prompt_cache_telemetry(
        {
            "input_tokens": 1000,
            "output_tokens": 500,
            "cache_read_input_tokens": 9000,
            "cache_creation_input_tokens": 2000,
            "cache_creation": {
                "ephemeral_1h_input_tokens": 2000,
                "ephemeral_5m_input_tokens": 0,
            },
        },
        provider="anthropic",
        model="claude-opus-5-5",
        is_batch=False,
        cache_ttl="1h",
        daily_budget_usd=Decimal("1.00"),
    )
    assert tel.usage_measured is True
    assert tel.total_input_tokens == 12000
    assert tel.estimated_total_cost_usd is not None
    assert tel.estimated_total_cost_usd > Decimal("0")

    with pytest.raises(DailyBudgetExceededError):
        _assert_projected_spend_within_budget(
            provider="anthropic",
            model="claude-opus-5-5",
            estimated_input_tokens=100_000,
            max_output_tokens=10_000,
            is_batch=False,
            daily_budget_usd=Decimal("0.01"),
        )


def test_endpoint_allowlist_direct_https_only_rejects_omniroute_and_live_ports() -> None:
    anth = validate_provider_endpoint_url(DEFAULT_ANTHROPIC_API_BASE, provider="anthropic")
    assert anth.hostname == "api.anthropic.com"
    oai = validate_provider_endpoint_url(DEFAULT_OPENAI_API_BASE, provider="openai")
    assert oai.hostname == "api.openai.com"

    for bad_url in (
        "http://127.0.0.1:20128/v1",
        "http://127.0.0.1:4001",
        "https://evil.example.com/v1",
        "http://api.anthropic.com",
    ):
        with pytest.raises(EndpointAllowlistError):
            validate_provider_endpoint_url(bad_url, provider="anthropic")


def test_advisory_contract_decision_card_and_salted_commitment() -> None:
    veto = AdvisoryDirective(action="veto", size_multiplier=Decimal("0"))
    assert veto.advisory_only is True
    assert veto.order_eligible is False

    with pytest.raises(ValidationError):
        AdvisoryDirective.model_validate(
            {"action": "none", "size_multiplier": Decimal("1"), "order_eligible": True}
        )
    with pytest.raises(ValidationError, match="veto advisory action requires size_multiplier == 0"):
        AdvisoryDirective(action="veto", size_multiplier=Decimal("0.5"))

    state = {"rsi": 42, "dilution_pct": "25.0"}
    card = DecisionCard(
        case_id="case-1",
        source_identity="sec-8k",
        source_version="v1",
        observation_cutoff_utc=datetime(2026, 9, 20, 14, 0, tzinfo=UTC),
        question="Veto on dilution?",
        choices=("veto", "admit", ABSTAIN_CHOICE),
        feature_state=state,
        feature_state_hash=canonical_sha256(state),
        advisory=veto,
    )
    commit = compute_salted_commitment(card, salt="tier0-secret-salt-01", salt_id="s1")
    assert verify_salted_commitment(card, commit, salt="tier0-secret-salt-01") is True
    assert verify_salted_commitment(card, commit, salt="wrong-secret-salt-99") is False

    with pytest.raises(ValidationError, match="choices must include 'cannot_tell'"):
        DecisionCard(
            case_id="case-2",
            source_identity="sec-8k",
            source_version="v1",
            observation_cutoff_utc=datetime(2026, 9, 20, 14, 0, tzinfo=UTC),
            question="Missing abstain",
            choices=("veto", "admit"),
            feature_state=state,
            feature_state_hash=canonical_sha256(state),
            advisory=veto,
        )

    brief = CatalystTriageBrief(
        cik="0001045810",
        accession="0001045810-26-000100",
        filed_at_utc=datetime(2026, 9, 24, 14, 0, tzinfo=UTC),
        dilution_risk_pct=Decimal("30"),
        going_concern=False,
        triage_verdict="DILUTION_VETO",
        advisory=veto,
        rationale="Severe 424B5 offering dilution.",
    )
    assert brief.advisory.order_eligible is False


def test_sec_workload_schema_and_genai_model_label_ssot() -> None:
    assert (
        verify_immutable_response_format(
            OPENAI_SEC_CATALYST_VERIFIER_RESPONSE_FORMAT,
            OPENAI_SEC_CATALYST_VERIFIER_SCHEMA_SHA256,
        )
        == OPENAI_SEC_CATALYST_VERIFIER_SCHEMA_SHA256
    )
    with pytest.raises(PrefixStabilityError):
        verify_immutable_response_format(
            {"drifted": True}, OPENAI_SEC_CATALYST_VERIFIER_SCHEMA_SHA256
        )

    workload = build_sec_dilution_catalyst_workload(
        [
            SecFilingDigest(
                filing_id="f-1",
                ticker="NVDA",
                form_type="8-K",
                filing_date="2026-09-20",
                excerpt_text="NVDA reported strong revenue on 2026-09-20.",
            )
        ]
    )
    assert len(workload["records"]) == 1
    assert "NVDA" not in workload["records"][0]["excerpt_text"]

    family, canonical = canonicalize_genai_model_label("claude-opus-5-5", provider="anthropic")
    assert family and canonical
    assert validate_genai_low_cardinality_model("claude-opus-5-5", provider="anthropic")


def test_dspy_direct_cleanup_no_omniroute_and_pit_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    import http.client

    assert DEFAULT_DIRECT_API_BASE == "https://api.anthropic.com"
    assert "claude" in DEFAULT_DIRECT_MODEL
    assert configure_safe_dspy_cache() == {"enable_disk_cache": False, "enable_memory_cache": True}
    lm = build_direct_dspy_lm()
    assert lm.model == DEFAULT_DIRECT_MODEL
    # Anthropic Claude 5.x models reject explicit temperature on the Messages API.
    assert lm.kwargs.get("temperature") is None

    # Claude 5.x and OpenAI reasoning models must omit temperature (earlier models keep 0.1).
    for claude5_model in ("anthropic/claude-opus-5-5", "anthropic/claude-sonnet-5-5"):
        c5_lm = build_direct_dspy_lm(model=claude5_model)
        assert c5_lm.kwargs.get("temperature") is None
    claude4_lm = build_direct_dspy_lm(model="anthropic/claude-sonnet-4-6")
    assert claude4_lm.kwargs.get("temperature") == 0.1
    for reasoning_model in ("openai/o3-mini", "openai/gpt-5-mini", "openai/gpt-5.4"):
        r_lm = build_direct_dspy_lm(model=reasoning_model)
        assert r_lm.kwargs.get("temperature") is None
    oai_chat_lm = build_direct_dspy_lm(model="openai/gpt-4o")
    assert oai_chat_lm.kwargs.get("temperature") == 0.1

    with pytest.raises(EndpointAllowlistError):
        build_direct_dspy_lm(api_base="http://127.0.0.1:20128/v1")

    # Static policy cutoff metadata is allowed ONLY under allow_policy_cutoff_mentions=True,
    # while ANY real holdout evidence/sample/trade/filing date in 2026-10-02..2026-10-15 fails.
    policy_snapshot = {
        "sim_ab_benchmark": {
            "prewall_cutoff_iso": "2026-10-15",
            "fit_pit_cutoff_iso": "2026-10-01",
            "sota_closed_loop_v2": {"oos_mean_bps": 12.0},
        },
        "optuna": {},
        "paper_farm": {},
        "inspect": {},
    }
    assert_no_sealed_holdout_evidence(
        policy_snapshot,
        allow_postwall_live=False,
        allow_policy_cutoff_mentions=True,
    )
    with pytest.raises(SealedHoldoutViolationError):
        assert_no_sealed_holdout_evidence(
            policy_snapshot,
            allow_postwall_live=False,
            allow_policy_cutoff_mentions=False,
        )
    ok_offline = run_live_dspy_reflection(policy_snapshot, offline=True)
    assert ok_offline["status"] == "skipped_offline"

    for bad_payload in (
        {"bad_date": "2026-10-08T14:00:00Z"},
        {"filing_date": "2026-10-15"},
        {"sim_ab_benchmark": {"prewall_cutoff_iso": "2026-10-08"}},
        {"sim_ab_benchmark": {"prewall_cutoff_iso": "2026-10-15", "trade_date": "2026-10-15"}},
        {"sim_ab_benchmark": {"prewall_cutoff_iso": "2026-10-15T14:00:00Z"}},
    ):
        with pytest.raises(SealedHoldoutViolationError):
            run_live_dspy_reflection(bad_payload, offline=True)

    # Direct HTTPS provider reachability: 401 on /v1/models is reachable, 503/OSError is not.
    captured_requests: list[tuple[str, str, dict[str, str]]] = []
    status_to_return = [401]

    class _FakeResp:
        def __init__(self, code: int) -> None:
            self.status = code

        def read(self) -> bytes:
            return b"{}"

    class _FakeHTTPSConn:
        def __init__(self, host: str, timeout: float = 2.0) -> None:
            self.host = host
            self.timeout = timeout

        def request(self, method: str, path: str, headers: dict[str, str] | None = None) -> None:
            captured_requests.append((self.host, path, dict(headers or {})))

        def getresponse(self) -> _FakeResp:
            return _FakeResp(status_to_return[0])

        def close(self) -> None:
            return None

    monkeypatch.setattr(http.client, "HTTPSConnection", _FakeHTTPSConn)
    assert _endpoint_reachable("https://api.anthropic.com") is True
    assert captured_requests[-1][0] == "api.anthropic.com"
    assert captured_requests[-1][1] == "/v1/models"
    assert captured_requests[-1][2].get("anthropic-version") == "2023-06-01"

    assert _endpoint_reachable("https://api.openai.com") is True
    assert captured_requests[-1][0] == "api.openai.com"
    assert captured_requests[-1][1] == "/v1/models"

    status_to_return[0] = 503
    assert _endpoint_reachable("https://api.anthropic.com") is False

    assert _endpoint_reachable("http://127.0.0.1:59999/v1") is False

    status = verify_dspy_reflection_module()
    assert status["ok"] is True


def test_cold_import_and_ast_isolation_zero_trading_imports() -> None:
    for rel in (
        "evals/prompt_cache_bank.py",
        "evals/pit_seal.py",
        "evals/decimal_meter.py",
        "evals/advisory_contract.py",
    ):
        tree = ast.parse((REPO_ROOT / rel).read_text(encoding="utf-8"), filename=rel)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith(
                        ("tier0_sota", "nautilus_trader", "alpaca", "ib_insync")
                    )
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith(
                    ("tier0_sota", "nautilus_trader", "alpaca", "ib_insync")
                )

    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import evals.prompt_cache_bank; "
            "assert 'tier0_sota' not in sys.modules; assert 'nautilus_trader' not in sys.modules",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_build_direct_dspy_lm_omits_temperature_for_claude_5_models(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import dspy

    captured: list[dict[str, Any]] = []
    real_lm = dspy.LM

    def _spy_lm(**kwargs: Any) -> dspy.LM:
        captured.append(dict(kwargs))
        return real_lm(**kwargs)

    monkeypatch.setattr(dspy, "LM", _spy_lm)
    lm = build_direct_dspy_lm(model="anthropic/claude-opus-5-5")
    assert "temperature" not in captured[-1]
    assert lm.kwargs.get("temperature") is None

    build_direct_dspy_lm(model="anthropic/claude-sonnet-4-6")
    assert captured[-1]["temperature"] == 0.1
    assert captured[-1]["api_base"] == "https://api.anthropic.com/v1"


def test_dspy_gepa_gap3_v1_base_operational_timestamps_port_and_spend_cap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Gap 3: Anthropic v1 api_base, :15000 MLflow default, operational metadata timestamp
    filtering (strictly preserving Oct 2-15 sealed holdout), and runtime BaseCallback spend cap."""
    import inspect

    import dspy
    import evals.dspy_self_reflect as refl
    from dspy.utils.callback import BaseCallback
    from evals.pit_seal import SealedHoldoutViolationError

    # (b) Anthropic build_direct_dspy_lm passes endpoint.v1_base_url for dspy 3.5.0 lm15.
    captured_lm_kwargs: list[dict[str, Any]] = []
    real_lm = dspy.LM

    def _spy_lm(**kwargs: Any) -> dspy.LM:
        captured_lm_kwargs.append(dict(kwargs))
        return real_lm(**kwargs)

    monkeypatch.setattr(dspy, "LM", _spy_lm)
    build_direct_dspy_lm(model="anthropic/claude-opus-5-5")
    assert captured_lm_kwargs[-1]["api_base"] == "https://api.anthropic.com/v1"

    # (c) compile_gepa_reflection_program defaults mlflow_url to :15000.
    sig = inspect.signature(refl.compile_gepa_reflection_program)
    assert sig.parameters["mlflow_url"].default == "http://127.0.0.1:15000"

    # (a) Post-wall operational metadata timestamps (created_at_utc) do NOT trip holdout guard.
    def _mock_http_ok(
        method: str, url: str, *, payload: dict[str, Any] | None = None, timeout: float = 4.0
    ) -> dict[str, Any] | None:
        del method, payload, timeout
        if "experiments/search" in url:
            return {"experiments": [{"experiment_id": "1"}]}
        if "runs/search" in url:
            return {
                "runs": [
                    {
                        "data": {
                            "metrics": [{"key": "mean_bps", "value": 14.2}],
                            "params": [
                                {"key": "created_at_utc", "value": "2026-11-26T15:50:51-05:00"},
                                {"key": "profile", "value": "core_24x5"},
                            ],
                        }
                    }
                ]
            }
        if "tier0-compounding-lessons" in url:
            return {
                "hits": {
                    "hits": [
                        {
                            "_id": "lesson-2026-11-27T10:00:00Z",
                            "_source": {
                                "created_at_utc": "2026-11-26T15:50:51-05:00",
                                "updated_at_utc": "2026-11-27T09:15:00-05:00",
                                "lesson": "Pre-wall 2026-09-25 mean_bps=12.5 dsr=0.97",
                                "risk_sha256_match": True,
                            },
                        }
                    ]
                }
            }
        return None

    monkeypatch.setattr(refl, "_http_json_request", _mock_http_ok)
    monkeypatch.setattr(refl, "_endpoint_reachable", lambda _url: False)
    receipt = refl.compile_gepa_reflection_program(offline=False)
    assert receipt["status"] == "endpoint_unreachable"
    assert receipt["source_counts"]["xerj_docs"] == 1
    assert receipt["source_counts"]["mlflow_runs"] == 1

    # (a) Sealed Oct 2-15 holdout evidence MUST still fail closed (in body OR created_at_utc).
    for bad_source in (
        {
            "_id": "lesson-holdout-1",
            "_source": {
                "created_at_utc": "2026-10-08T14:00:00Z",
                "lesson": "Sealed holdout timestamp must fail.",
            },
        },
        {
            "_id": "lesson-holdout-2",
            "_source": {
                "created_at_utc": "2026-11-26T15:50:51-05:00",
                "lesson": "Backtest window touched 2026-10-12 holdout data.",
            },
        },
    ):

        def _mock_http_bad(
            method: str,
            url: str,
            *,
            payload: dict[str, Any] | None = None,
            timeout: float = 4.0,
            _hit: dict[str, Any] = bad_source,
        ) -> dict[str, Any] | None:
            del method, payload, timeout
            if "tier0-compounding-lessons" in url:
                return {"hits": {"hits": [_hit]}}
            return None

        monkeypatch.setattr(refl, "_http_json_request", _mock_http_bad)
        with pytest.raises(SealedHoldoutViolationError):
            refl.compile_gepa_reflection_program(offline=False)

    # (c) DailyBudgetSpendCapCallback is a BaseCallback that aborts mid-compile on spend cap breach.
    cb = refl.DailyBudgetSpendCapCallback(
        provider="anthropic",
        model="anthropic/claude-opus-5-5",
        daily_budget_usd=Decimal("0.01"),
    )
    assert isinstance(cb, BaseCallback)
    # Claude Opus 5.5 list price is USD 4.00 / 20.00 per 1M tokens:
    # 1,000 input ($0.004) + 100 output ($0.002) = $0.0060 <= $0.01 -> allowed.
    cb.meter_entry(
        {"uuid": "call-1", "usage": {"input_tokens": 1000, "output_tokens": 100}},
    )
    assert cb.lm_calls == 1
    assert cb.cumulative_spend_usd == Decimal("0.0060")
    # Duplicate metering of same uuid must not double-count.
    cb.meter_entry(
        {"uuid": "call-1", "usage": {"input_tokens": 1000, "output_tokens": 100}},
    )
    assert cb.lm_calls == 1
    # Second call pushes total to $0.012 > $0.01 -> DailyBudgetExceededError.
    with pytest.raises(DailyBudgetExceededError):
        cb.meter_entry(
            {"uuid": "call-2", "usage": {"input_tokens": 1000, "output_tokens": 100}},
        )

    # End-to-end compile_gepa_reflection_program runtime abort via installed LM spend cap.
    monkeypatch.setattr(refl, "_http_json_request", _mock_http_ok)
    monkeypatch.setattr(refl, "_endpoint_reachable", lambda _url: True)

    class _FakeExpensiveLM:
        model = "anthropic/claude-opus-5-5"

        def __init__(self) -> None:
            self.history: list[dict[str, Any]] = []

        def update_history(self, entry: dict[str, Any]) -> None:
            self.history.append(entry)

    fake_lm = _FakeExpensiveLM()
    monkeypatch.setattr(refl, "build_direct_dspy_lm", lambda **_kw: fake_lm)

    def _expensive_forward(
        _self: Any,
        *,
        philosophy_charter: str,
        optuna_trial_summary: str,
        paper_farm_snapshot: str,
    ) -> dspy.Prediction:
        del philosophy_charter, optuna_trial_summary, paper_farm_snapshot
        fake_lm.update_history(
            {
                "uuid": f"run-{len(fake_lm.history)}",
                "usage": {"input_tokens": 10_000, "output_tokens": 5_000},
            }
        )
        return dspy.Prediction(
            lesson_summary="mean_bps=12.4 dsr=0.96 under 1000 rpm scarcity.",
            recommended_action="Keep Nautilus v2 trailing and capital utilization.",
            philosophy_aligned=True,
        )

    monkeypatch.setattr(refl.Tier0SelfReflectionProgram, "forward", _expensive_forward)
    with pytest.raises(DailyBudgetExceededError):
        refl.compile_gepa_reflection_program(
            daily_budget_usd=Decimal("0.05"),
            offline=False,
        )
