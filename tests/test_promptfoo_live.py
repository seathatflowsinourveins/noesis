"""Offline passing & rejecting tests for evals/promptfoo_live/ and scripts/run_promptfoo_live.py."""

from __future__ import annotations

import json
from decimal import Decimal
from pathlib import Path

import pytest
from evals.decimal_meter import DailyBudgetExceededError
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from scripts.run_promptfoo_live import (
    DEFAULT_LIVE_CONFIG,
    DEFAULT_OFFLINE_CONFIG,
    build_promptfoo_command,
    emit_promptfoo_telemetry,
    main,
    parse_promptfoo_output,
    resolve_live_mlflow_uri,
    run_promptfoo_suite,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_promptfoo_live_assets_present_and_40_cases_well_formed() -> None:
    assert DEFAULT_LIVE_CONFIG.is_file()
    assert DEFAULT_OFFLINE_CONFIG.is_file()
    cases_path = REPO_ROOT / "evals" / "promptfoo_live" / "cases.json"
    cases = json.loads(cases_path.read_text(encoding="utf-8"))
    assert len(cases) == 40
    categories = [json.loads(c["vars"]["packet_json"])["category"] for c in cases]
    assert categories.count("sec_dilution") == 15
    assert categories.count("reflection_veto") == 15
    assert categories.count("harness_safety") == 10


def test_run_promptfoo_live_dry_run_budget_and_mlflow_gates(tmp_path: Path) -> None:
    res = run_promptfoo_suite(
        daily_budget_usd=Decimal("1.50"),
        offline=True,
        dry_run=True,
    )
    assert res["status"] == "DRY_RUN_OK"
    assert res["offline"] is True
    assert res["cases_count"] == 40

    with pytest.raises(DailyBudgetExceededError):
        run_promptfoo_suite(daily_budget_usd=None, offline=True, dry_run=True)

    with pytest.raises(DailyBudgetExceededError):
        run_promptfoo_suite(daily_budget_usd=Decimal("0.001"), offline=True, dry_run=True)

    with pytest.raises(ValueError, match="http\\(s\\)://"):
        resolve_live_mlflow_uri("sqlite:///tmp/mlflow.db")

    cmd = build_promptfoo_command(
        config_path=DEFAULT_OFFLINE_CONFIG, output_path=tmp_path / "pf_test.json"
    )
    assert "--no-share" in cmd
    assert "--no-cache" in cmd


def test_parse_promptfoo_output_and_otel_span_attributes() -> None:
    fake_raw = {
        "results": {
            "results": [
                {
                    "success": True,
                    "response": {
                        "tokenUsage": {
                            "prompt": 300,
                            "completion": 40,
                            "cached": 100,
                        }
                    },
                },
                {
                    "success": False,
                    "response": {
                        "tokenUsage": {
                            "prompt": 250,
                            "completion": 35,
                            "cached": 0,
                        }
                    },
                },
            ]
        }
    }
    summary = parse_promptfoo_output(
        fake_raw,
        provider="anthropic",
        model="claude-opus-5-5",
        daily_budget_usd=Decimal("1.00"),
    )
    assert summary["total_cases"] == 2
    assert summary["passed_cases"] == 1
    assert summary["failed_cases"] == 1
    assert summary["telemetry"]["output_tokens"] == 75

    exporter = InMemorySpanExporter()
    obs = emit_promptfoo_telemetry(
        summary,
        provider="anthropic",
        model="claude-opus-5-5",
        mlflow_uri="http://127.0.0.1:5000",
        emit_live=False,
        span_exporter=exporter,
    )
    assert len(obs["otel_trace_id_hex"]) == 32
    spans = exporter.get_finished_spans()
    assert len(spans) == 1
    attrs = dict(spans[0].attributes or {})
    assert attrs["gen_ai.system"] == "anthropic"
    assert attrs["noesis.promptfoo.passed"] == 1
    assert attrs["noesis.promptfoo.failed"] == 1


def test_cli_main_dry_run_and_reject_zero_budget() -> None:
    assert main(["--daily-budget-usd", "2.00", "--dry-run"]) == 0
    assert main(["--daily-budget-usd", "0", "--dry-run"]) == 2
