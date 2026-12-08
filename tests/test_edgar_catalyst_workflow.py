"""Passing and rejecting offline tests for evals/edgar_catalyst_workflow.py."""

from __future__ import annotations

import ast
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
from evals.advisory_contract import AdvisoryDirective, CatalystTriageBrief
from evals.decimal_meter import DailyBudgetExceededError
from evals.edgar_catalyst_workflow import (
    WorkflowRunConfig,
    compute_filing_idempotency_digest,
    resolve_live_mlflow_tracking_uri,
    run_edgar_catalyst_workflow,
)
from evals.pit_seal import PreWallViolationError
from evals.prompt_cache_bank import SecFilingDigest
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from pydantic import ValidationError

REPO_ROOT = Path(__file__).resolve().parents[1]


def _sample_digest(filing_date: str = "2026-09-24") -> SecFilingDigest:
    return SecFilingDigest(
        filing_id="acc-20260924-001",
        ticker="NVDA",
        form_type="8-K",
        filing_date=filing_date,
        excerpt_text="NVDA filed an 8-K on 2026-09-24 disclosing zero dilution.",
        company_name="NVIDIA Corp",
        cik="0001045810",
        items=("Item 2.02",),
    )


def _mock_brief_args() -> dict[str, Any]:
    return {
        "cik": "0001045810",
        "accession": "acc-20260924-001",
        "filed_at_utc": datetime(2026, 9, 24, 14, 0, tzinfo=UTC).isoformat(),
        "dilution_risk_pct": "0",
        "going_concern": False,
        "triage_verdict": "CLEAR_PASS",
        "advisory": {
            "advisory_only": True,
            "action": "none",
            "size_multiplier": "1",
            "order_eligible": False,
            "alert_eligible": False,
            "broker_eligible": False,
            "live_risk_mutation_allowed": False,
            "l8_integration_enabled": False,
        },
        "rationale": "Clean pre-wall 8-K with no dilution or going concern.",
        "allow_postwall_live": False,
    }


def test_edgar_catalyst_workflow_passing_dbos_testmodel_and_dedup(tmp_path: Path) -> None:
    pytest.importorskip("dbos")
    test_model_cls = pytest.importorskip("pydantic_ai.models.test").TestModel
    exporter = InMemorySpanExporter()
    receipt_path = tmp_path / "out" / "brief_receipt.json"
    cfg = WorkflowRunConfig(
        daily_budget_usd=Decimal("0.50"),
        provider="anthropic",
        model="claude-opus-5-5",
        state_dir=tmp_path / "state",
        mlflow_tracking_uri="http://127.0.0.1:5000",
        emit_live_telemetry=False,
        out_receipt_path=receipt_path,
    )
    mock_model = test_model_cls(custom_output_args=_mock_brief_args())
    digest = _sample_digest()

    res = run_edgar_catalyst_workflow(
        digest,
        cfg,
        model_override=mock_model,
        span_exporter=exporter,
        mlflow_logger=lambda _payload: ("42", "run-abc123"),
        use_dbos=True,
    )
    assert res["status"] == "OK"
    assert res["deduplicated"] is False
    assert res["advisory_only"] is True
    assert res["order_eligible"] is False
    assert res["observability"]["experiment_id"] == "42"
    assert res["observability"]["run_id"] == "run-abc123"
    assert receipt_path.is_file()
    assert (receipt_path.stat().st_mode & 0o777) == 0o444

    spans = exporter.get_finished_spans()
    assert len(spans) == 1
    attrs = dict(spans[0].attributes or {})
    assert attrs["gen_ai.system"] == "anthropic"
    assert attrs["noesis.advisory_only"] is True
    assert attrs["noesis.order_eligible"] is False
    assert attrs["noesis.idempotency_digest_sha256"] == compute_filing_idempotency_digest(
        digest, provider="anthropic", model="claude-opus-5-5"
    )
    assert "gen_ai.cost.usd" in attrs

    # Replay with identical filing must deduplicate without invoking model again.
    replay = run_edgar_catalyst_workflow(
        digest,
        cfg,
        model_override=None,
        use_dbos=True,
    )
    assert replay["deduplicated"] is True
    assert replay["idempotency_digest_sha256"] == res["idempotency_digest_sha256"]


def test_edgar_catalyst_workflow_rejects_budget_fit_mlflow_and_order_eligible(
    tmp_path: Path,
) -> None:
    digest = _sample_digest()

    # Missing or non-positive daily_budget_usd -> DailyBudgetExceededError
    for bad_budget in (None, Decimal("0"), Decimal("-1.00")):
        with pytest.raises(DailyBudgetExceededError):
            run_edgar_catalyst_workflow(
                digest,
                WorkflowRunConfig(daily_budget_usd=bad_budget, state_dir=tmp_path),
                use_dbos=False,
            )

    # Sealed Oct 2-15 and post-FIT dates -> PreWallViolationError
    for bad_date in ("2026-10-02", "2026-10-08", "2026-10-15"):
        with pytest.raises(PreWallViolationError):
            run_edgar_catalyst_workflow(
                _sample_digest(filing_date=bad_date),
                WorkflowRunConfig(daily_budget_usd=Decimal("1.00"), state_dir=tmp_path),
                use_dbos=False,
            )

    # sqlite:// and file:// MLflow URIs -> ValueError
    for bad_uri in ("sqlite:///tmp/mlflow.db", "file:///tmp/mlruns"):
        with pytest.raises(ValueError, match="http\\(s\\)://"):
            resolve_live_mlflow_tracking_uri(bad_uri)
        with pytest.raises(ValueError, match="http\\(s\\)://"):
            run_edgar_catalyst_workflow(
                digest,
                WorkflowRunConfig(
                    daily_budget_usd=Decimal("1.00"),
                    mlflow_tracking_uri=bad_uri,
                    state_dir=tmp_path,
                ),
                use_dbos=False,
            )

    # order_eligible=True fails Pydantic validation
    with pytest.raises(ValidationError):
        AdvisoryDirective.model_validate(
            {"action": "none", "size_multiplier": Decimal("1"), "order_eligible": True}
        )

    with pytest.raises(ValidationError):
        brief_payload = _mock_brief_args()
        CatalystTriageBrief.model_validate(
            {
                **brief_payload,
                "advisory": {**brief_payload["advisory"], "order_eligible": True},
            }
        )


def test_edgar_catalyst_workflow_ast_zero_execution_hotpath_imports() -> None:
    wf_path = REPO_ROOT / "evals" / "edgar_catalyst_workflow.py"
    tree = ast.parse(wf_path.read_text(encoding="utf-8"), filename=str(wf_path))
    banned = ("tier0_sota.engine", "tier0_sota.risk", "tier0_sota", "alpaca", "ib_insync")
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith(banned), f"Banned import: {alias.name}"
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert not node.module.startswith(banned), f"Banned import-from: {node.module}"
