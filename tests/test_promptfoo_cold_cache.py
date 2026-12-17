"""Item 825. Only synthetic usage and mocked dispatch, with no provider connection."""

from __future__ import annotations

import json
from decimal import Decimal
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest
import yaml
from evals import decimal_meter as dm
from scripts import run_promptfoo_live as pf


@pytest.fixture
def dispatch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Mock:
    monkeypatch.setattr(pf, "LIVE_LOCK_PATH", tmp_path / "promptfoo.lock", raising=False)
    for name in (dm.POOL_METERED_BALANCE_ENV, dm.POOL_METERED_BALANCE_AS_OF_ENV):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv(dm.POOL_STATIC_HEADROOM_ENV, "20")
    stub = Mock(side_effect=AssertionError("unexpected dispatch"))
    monkeypatch.setattr(pf.subprocess, "run", stub)
    return stub


def _cost(model: str, uncached: int, writes: int, reads: int, output: int) -> Decimal | None:
    return dm.compute_prompt_cache_telemetry(
        {
            "input_tokens": uncached,
            "cache_creation_input_tokens": writes,
            "cache_read_input_tokens": reads,
            "output_tokens": output,
        },
        provider="anthropic",
        model=model,
        cache_ttl="5m",
        is_batch=False,
    ).estimated_total_cost_usd


def test_opus_replay_and_cold_refusal(dispatch: Mock, monkeypatch: pytest.MonkeyPatch) -> None:
    opus = "claude-opus-5-5"
    assert _cost(opus, 160, 7619, 128232, 2632) == Decimal("0.11702140")
    assert _cost(opus, 160, 135851, 0, 2632) == Decimal("0.732535")
    assert _cost(opus, 160, 135851, 0, 20480) == Decimal("1.089495")
    # Synthetic split of the observed total over the 40 requests.
    estimates = [3400] * 39 + [3411]
    estimate = Mock(side_effect=estimates * 2)
    monkeypatch.setattr(pf, "_estimate_prompt_tokens", estimate, raising=False)
    with pytest.raises(dm.DailyBudgetExceededError, match="3.956855"):
        pf.run_promptfoo_suite(offline=False, daily_budget_usd=Decimal("1"))
    dispatch.assert_not_called()
    dry = pf.run_promptfoo_suite(offline=False, dry_run=True, daily_budget_usd=Decimal("3.956855"))
    assert dry["projected_input_tokens"] == 136011
    assert dry["projected_max_output_tokens"] == 163840
    assert Decimal(dry["projected_worst_case_usd"]) == Decimal("3.956855")


@pytest.mark.parametrize(
    ("writes", "reads", "expected"),
    [(0, 99999, "0.001500090"), (1, 99999, "0.007501075"), (0, 100000, "0.007500500")],
)
def test_haiku_tier(writes: int, reads: int, expected: str) -> None:
    assert _cost("claude-haiku-5-5", 1, writes, reads, 1000) == Decimal(expected)


def test_sonnet_hits_and_writes() -> None:
    assert _cost("claude-sonnet-5-5", 1, 1, 1, 1) == Decimal("0.00001460")


def test_haiku_summary_prices_each_request() -> None:
    rows = [
        {"success": True, "response": {"tokenUsage": {"prompt": n, "completion": 1000}}}
        for n in (100000, 100001)
    ]
    summary = pf.parse_promptfoo_output(
        {"results": {"results": rows}},
        model="claude-haiku-5-5",
        daily_budget_usd=Decimal("0.0630005"),
    )
    assert Decimal(summary["telemetry"]["estimated_total_cost_usd"]) == Decimal("0.0630005")


def _config(tmp_path: Path, doc: dict[str, Any]) -> Path:
    cfg = tmp_path / "suite.yaml"
    cfg.write_text(yaml.safe_dump(doc), encoding="utf-8")
    cases = [{"vars": {"packet_json": "x" * size}} for size in (50, 500)]
    (tmp_path / "cases.json").write_text(json.dumps(cases), encoding="utf-8")
    return cfg


def _suite() -> dict[str, Any]:
    return {
        "providers": [{"id": "anthropic:messages:claude-opus-5-5", "config": {"max_tokens": 512}}],
        "prompts": ["Packet: {{packet_json}}"],
        "tests": "file://cases.json",
    }


@pytest.mark.parametrize("missing", ["id", "max_tokens", "prompts", "rate", "vars"])
def test_missing_cost_inputs(tmp_path: Path, dispatch: Mock, missing: str) -> None:
    doc = _suite()
    entry = doc["providers"][0]
    if missing == "rate":
        entry["id"] = "anthropic:messages:unknown"
    elif missing == "vars":
        doc["prompts"] = ["{{absent}}"]
    elif missing == "prompts":
        del doc["prompts"]
    elif missing == "max_tokens":
        del entry["config"]["max_tokens"]
    else:
        del entry["id"]
    cfg = _config(tmp_path, doc)
    for cap in (None, Decimal("1")):
        with pytest.raises(ValueError):
            pf.run_promptfoo_suite(config_path=cfg, offline=False, daily_budget_usd=cap)
    dispatch.assert_not_called()


def test_tool_schema_and_system_overhead(tmp_path: Path, dispatch: Mock) -> None:
    doc = _suite()

    def projection() -> Decimal:
        dry = pf.run_promptfoo_suite(
            config_path=_config(tmp_path, doc),
            offline=False,
            dry_run=True,
            daily_budget_usd=Decimal("2"),
        )
        return Decimal(dry["projected_worst_case_usd"])

    base = projection()
    doc["providers"][0]["config"]["tools"] = [
        {"name": "lookup", "description": "x" * 2000, "input_schema": {"type": "object"}}
    ]
    assert projection() >= base + 2 * (2000 + 286) * Decimal("0.000005")
    dispatch.assert_not_called()


@pytest.mark.parametrize("option", ["batch", "cache_control", "extra_body", "tools"])
def test_unpriced_modes_refuse(tmp_path: Path, dispatch: Mock, option: str) -> None:
    doc = _suite()
    doc["providers"][0]["config"][option] = {
        "batch": True,
        "cache_control": {"type": "ephemeral", "ttl": "1h"},
        "extra_body": {"inference_geo": "us"},
        "tools": "file://unknown.json",
    }[option]
    with pytest.raises(ValueError):
        pf.run_promptfoo_suite(
            config_path=_config(tmp_path, doc), offline=False, daily_budget_usd=Decimal("2")
        )
    dispatch.assert_not_called()


def test_offline_flag_cannot_dispatch_live_config(dispatch: Mock) -> None:
    with pytest.raises(ValueError):
        pf.run_promptfoo_suite(
            config_path=pf.DEFAULT_LIVE_CONFIG, offline=True, daily_budget_usd=Decimal("10")
        )
    dispatch.assert_not_called()


def test_concurrent_live_run_refused_and_lock_released(tmp_path: Path, dispatch: Mock) -> None:
    cfg = _config(tmp_path, _suite())

    def run() -> None:
        pf.run_promptfoo_suite(config_path=cfg, offline=False, daily_budget_usd=Decimal("1"))

    def in_flight(*args: object, **kwargs: object) -> None:
        dispatch.side_effect = AssertionError("concurrent dispatch")
        with pytest.raises(dm.DailyBudgetExceededError, match="in flight"):
            run()
        raise RuntimeError("simulated failure")

    for _ in range(2):
        dispatch.side_effect = in_flight
        with pytest.raises(RuntimeError, match="simulated failure"):
            run()
    assert dispatch.call_count == 2


def test_priced_snapshot_is_dispatched_once(tmp_path: Path, dispatch: Mock) -> None:
    cfg = _config(tmp_path, _suite())

    def inspect_snapshot(command: list[str], **kwargs: object) -> None:
        path = Path(command[command.index("-c") + 1])
        assert path != cfg
        snapshot = json.loads(path.read_text(encoding="utf-8"))
        assert [len(row["vars"]["packet_json"]) for row in snapshot["tests"]] == [50, 500]
        assert snapshot["providers"] == _suite()["providers"]
        raise RuntimeError("mock stop")

    dispatch.side_effect = inspect_snapshot
    with pytest.raises(RuntimeError, match="mock stop"):
        pf.run_promptfoo_suite(config_path=cfg, offline=False, daily_budget_usd=Decimal("1"))
    dispatch.assert_called_once()


def test_haiku_preflight_tiers_requests_separately(
    tmp_path: Path, dispatch: Mock, monkeypatch: pytest.MonkeyPatch
) -> None:
    doc = _suite()
    doc["providers"][0]["id"] = "anthropic:messages:claude-haiku-5-5"
    monkeypatch.setattr(
        pf, "_estimate_prompt_tokens", Mock(side_effect=[100000, 100001]), raising=False
    )
    dry = pf.run_promptfoo_suite(
        config_path=_config(tmp_path, doc),
        offline=False,
        dry_run=True,
        model="claude-haiku-5-5",
        daily_budget_usd=Decimal("1"),
    )
    assert Decimal(dry["projected_worst_case_usd"]) == Decimal("0.076536625")
    dispatch.assert_not_called()


@pytest.mark.parametrize("estimate", [0, None, True, -1])
def test_unknown_estimate_refuses(
    estimate: object, dispatch: Mock, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(pf, "_estimate_prompt_tokens", Mock(return_value=estimate), raising=False)
    with pytest.raises(ValueError, match="prompt tokens"):
        pf.run_promptfoo_suite(offline=False, daily_budget_usd=Decimal("10"))
    dispatch.assert_not_called()
