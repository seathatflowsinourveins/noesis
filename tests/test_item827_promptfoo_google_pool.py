"""Item 827: the funded Google Promptfoo suite behind the pool ledger. One named test per guard.

Every test starts from two fixtures that together make a run that WORKS: `funded_google_pool`
(an opened ledger, the pool label, a dummy key) and `fake_promptfoo` (a stand-in binary that
answers `--version`, honours `--filter-range`, logs each invocation and writes one row per
case). A test then breaks exactly one thing. No test reaches a network: the socket guard fails
any test that tries.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
import scripts.run_promptfoo_live as pf
import yaml
from evals.banked_api_pool_ledger import (
    PoolLedgerCapExceededError,
    PoolLedgerError,
)
from evals.decimal_meter import DailyBudgetExceededError
from tests.item827_support import (
    FAKE_PROMPTFOO_DEFAULT_USAGE,
    FAKE_PROMPTFOO_MODEL,
    POOL_FIXTURE_FORBIDDEN_ENV,
    POOL_FIXTURE_GEMINI_KEY,
    install_fake_promptfoo,
    write_paid_google_suite,
)

pytestmark = pytest.mark.usefixtures("no_live_broker_access")

MODEL = FAKE_PROMPTFOO_MODEL
JOB = pf.POOL_LEDGER_JOB
# The default fake row: 1,500 prompt tokens of which 1,100 cached, 40 completion tokens and 30
# thinking tokens. 400 x 0.30 + 1,100 x 0.03 + (40 + 30) x 2.50, per million.
DEFAULT_ROW_COST = Decimal("0.000328")


def _run(pool: Any, fake: Any, tmp_path: Path, **overrides: Any) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "daily_budget_usd": Decimal("1.00"),
        "offline": False,
        "provider": "google",
        "model": MODEL,
        "config_path": fake.config_path,
        "output_json_path": tmp_path / "out" / "promptfoo.json",
        "promptfoo_bin": str(fake.bin_path),
        "clock": lambda: pool.now,
    }
    kwargs.update(overrides)
    kwargs["output_json_path"].parent.mkdir(parents=True, exist_ok=True)
    return pf.run_promptfoo_suite(**kwargs)


def _worst_cases(fake: Any) -> tuple[Decimal, ...]:
    return pf.load_paid_google_suite(fake.config_path, model=MODEL).case_worst_case_usd


def _reserves(pool: Any) -> list[dict[str, Any]]:
    return [line for line in pool.lines() if line["kind"] == "reserve"]


def _settles(pool: Any) -> list[dict[str, Any]]:
    return [line for line in pool.lines() if line["kind"] == "settle"]


def _assert_nothing_was_spent(pool: Any, fake: Any) -> None:
    """No promptfoo eval ran and the ledger holds nothing but what the fixture wrote."""
    assert fake.eval_invocations() == []
    assert pool.kinds() == ["opening"]


# --- The fixtures themselves: a run that works, so no refusal below is vacuous ------------------


def test_fixture_suite_runs_one_gated_process_per_case(
    funded_google_pool: Any, fake_promptfoo: Any, tmp_path: Path
) -> None:
    pool, fake = funded_google_pool, fake_promptfoo
    result = _run(pool, fake, tmp_path)
    assert result["status"] == "OK"
    assert result["stop"] is None
    assert result["promptfoo_version"] == "0.127.0"
    assert result["provider_id"] == f"google:{MODEL}"
    # One process per case, each narrowed to its case by promptfoo's own filter.
    assert fake.evaluated_ranges() == ["0:1", "1:2", "2:3"]
    assert pool.kinds() == [
        "opening",
        "reserve",
        "settle",
        "reserve",
        "settle",
        "reserve",
        "settle",
    ]
    for reserve, settle, worst in zip(
        _reserves(pool), _settles(pool), _worst_cases(fake), strict=True
    ):
        assert reserve["job"] == JOB
        assert reserve["provider"] == "google"
        assert reserve["model"] == MODEL
        assert Decimal(reserve["amount_usd"]) == worst
        assert settle["reserve_id"] == reserve["entry_id"]
        assert settle["usage_source"] == "provider_usage"
        assert Decimal(settle["amount_usd"]) == DEFAULT_ROW_COST
    ledger = result["pool_ledger"]
    assert ledger["pool"] == pool.label
    assert Decimal(ledger["reserved_usd"]) == sum(_worst_cases(fake))
    assert Decimal(ledger["settled_usd"]) == 3 * DEFAULT_ROW_COST
    assert ledger["unknown_usage_cases"] == 0
    assert ledger["month_total_before_usd"] == "4.84"
    assert result["summary"]["total_cases"] == 3
    assert result["summary"]["passed_cases"] == 3
    assert [case["usage_known"] for case in result["cases"]] == [True, True, True]
    # The combined output keeps every row; the per-case files are gone.
    combined = json.loads((tmp_path / "out" / "promptfoo.json").read_text())
    assert len(combined["results"]["results"]) == 3
    assert sorted(path.name for path in (tmp_path / "out").iterdir()) == ["promptfoo.json"]


def test_each_case_is_reserved_before_its_process_starts(
    funded_google_pool: Any,
    fake_promptfoo: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """At the moment a case's process starts, the last ledger line is that case's reserve."""
    pool, fake = funded_google_pool, fake_promptfoo
    real_run = subprocess.run
    seen: list[tuple[str, list[str]]] = []

    def recording_run(cmd: list[str], **kwargs: Any) -> Any:
        if cmd[1:2] == ["eval"]:
            seen.append((cmd[cmd.index("--filter-range") + 1], pool.kinds()))
        return real_run(cmd, **kwargs)

    monkeypatch.setattr(pf.subprocess, "run", recording_run)
    assert _run(pool, fake, tmp_path)["status"] == "OK"
    assert seen == [
        ("0:1", ["opening", "reserve"]),
        ("1:2", ["opening", "reserve", "settle", "reserve"]),
        ("2:3", ["opening", "reserve", "settle", "reserve", "settle", "reserve"]),
    ]


def test_the_tracked_google_config_passes_the_paid_contract() -> None:
    """The feasibility check of the spec: 40 cases, starvation-proof 5120/3072 bound under $2.00."""
    suite = pf.load_paid_google_suite(pf.DEFAULT_LIVE_CONFIG, model=pf.DEFAULT_GOOGLE_MODEL_ID)
    assert len(suite.cases) == 40
    assert suite.provider_id == "google:gemini-4-hydrogen"
    assert suite.max_output_tokens == 5120
    assert sum(suite.case_input_bound_bytes) == 285_151
    assert suite.suite_worst_case_usd == Decimal("1.9637265")
    assert suite.suite_worst_case_usd < Decimal("2.00")
    # (285,151 x 1.50 + 40 x 5120 x 7.50) / 1,000,000, with every input byte priced as a token.
    assert suite.suite_worst_case_usd == (
        Decimal(285_151) * Decimal("1.50") + Decimal(40 * 5120) * Decimal("7.50")
    ) / Decimal(1_000_000)


def test_the_anthropic_config_is_kept_beside_the_google_default() -> None:
    assert pf.DEFAULT_LIVE_CONFIG.name == "promptfooconfig.live.yaml"
    assert pf.DEFAULT_ANTHROPIC_LIVE_CONFIG.name == "promptfooconfig.live.anthropic.yaml"
    anthropic = yaml.safe_load(pf.DEFAULT_ANTHROPIC_LIVE_CONFIG.read_text())
    assert [entry["id"] for entry in anthropic["providers"]] == [
        "anthropic:messages:claude-opus-5-5"
    ]
    google = yaml.safe_load(pf.DEFAULT_LIVE_CONFIG.read_text())
    # Grading is the same model-independent grader for both providers.
    assert google["defaultTest"]["assert"] == anthropic["defaultTest"]["assert"]
    assert google["tests"] == anthropic["tests"] == "file://cases.json"


# --- No retry, in the config and in the environment --------------------------------------------


def test_retries_are_off_in_the_tracked_config() -> None:
    doc = yaml.safe_load(pf.DEFAULT_LIVE_CONFIG.read_text())
    assert len(doc["providers"]) == 1
    for entry in doc["providers"]:
        assert entry["config"]["maxRetries"] == 0
    # No assertion names a grader provider, so there is no second provider that could retry.
    for assertion in doc["defaultTest"]["assert"]:
        assert set(assertion) == {"type", "value"}
        assert assertion["type"] in {"javascript"}
    # The parsed document, so the header comment that names what is refused does not count.
    text = yaml.safe_dump(doc)
    for forbidden in ("llm-rubric", "model-graded", "apiKey", "apiHost", "passthrough", "stream"):
        assert forbidden not in text


def test_retries_are_off_in_the_environment_and_the_command(
    funded_google_pool: Any, fake_promptfoo: Any, tmp_path: Path
) -> None:
    pool, fake = funded_google_pool, fake_promptfoo
    assert _run(pool, fake, tmp_path)["status"] == "OK"
    calls = fake.eval_invocations()
    assert len(calls) == 3
    for call in calls:
        env, argv = call["env"], call["argv"]
        # The adaptive scheduler would re-send a rate-limited request on its own.
        assert env["PROMPTFOO_DISABLE_ADAPTIVE_SCHEDULER"] == "1"
        assert "PROMPTFOO_RETRY_5XX" not in env
        assert not [name for name in env if "RETRY" in name or "BACKOFF" in name]
        assert "--no-cache" in argv
        assert argv[argv.index("--max-concurrency") + 1] == "1"
        assert "--no-share" in argv
        assert not [arg for arg in argv if "retry" in arg.lower() or arg == "--resume"]


@pytest.mark.parametrize("max_retries", [1, 4, None, True, "0"])
def test_config_contract_refuses_any_retry_count_but_zero(
    funded_google_pool: Any, fake_promptfoo: Any, tmp_path: Path, max_retries: Any
) -> None:
    pool, fake = funded_google_pool, fake_promptfoo
    provider_config: dict[str, Any] = {
        "generationConfig": {
            "maxOutputTokens": 512,
            "thinkingConfig": {"thinkingLevel": "MINIMAL"},
        }
    }
    if max_retries is not None:
        provider_config["maxRetries"] = max_retries
    cfg, _ = write_paid_google_suite(tmp_path / "bad-suite", provider_config=provider_config)
    with pytest.raises(ValueError, match="maxRetries: 0"):
        _run(pool, fake, tmp_path, config_path=cfg)
    _assert_nothing_was_spent(pool, fake)


# --- Stop at the first provider error, with nothing retried -------------------------------------


@pytest.mark.parametrize(
    ("mode", "status"),
    [
        ("http_429", "STOPPED_PROVIDER_HTTP_429"),
        ("http_402", "STOPPED_PROVIDER_HTTP_402"),
        ("http_500", "STOPPED_PROVIDER_ERROR"),
    ],
)
def test_suite_stops_after_the_first_provider_error_case(
    funded_google_pool: Any, fake_promptfoo: Any, tmp_path: Path, mode: str, status: str
) -> None:
    pool, fake = funded_google_pool, fake_promptfoo
    fake.behave(1, mode=mode)
    result = _run(pool, fake, tmp_path)
    assert result["status"] == status
    assert result["stop"]["status"] == status
    assert result["stop"]["case_index"] == 1
    # The failing case ran once and the case after it never started.
    assert fake.evaluated_ranges() == ["0:1", "1:2"]
    assert pool.kinds() == ["opening", "reserve", "settle", "reserve", "settle"]
    first, second = _settles(pool)
    assert first["usage_source"] == "provider_usage"
    # A failed request may still have been billed: its reserve is settled in full.
    assert second["usage_source"] == "reserved_worst_case"
    assert Decimal(second["amount_usd"]) == _worst_cases(fake)[1]
    assert len(result["cases"]) == 2
    assert result["cases"][1]["stop_status"] == status
    # A stopped run is neither a pass nor a regression.
    assert result["status"] not in {"OK", "REGRESSION_FAILED"}


def test_provider_error_label_is_read_from_the_http_status() -> None:
    rate_limited = "API call error: HttpRateLimitError: Rate limit exceeded: HTTP 429 Too Many"
    no_candidates = "Error: No candidates returned in API response.\n\nGot response: "
    assert pf.classify_promptfoo_provider_error(rate_limited) == "429"
    assert (
        pf.classify_promptfoo_provider_error(
            no_candidates + '{"error":{"code":402,"status":"RESOURCE_EXHAUSTED"}}'
        )
        == "402"
    )
    # The status string is the same for a 429 and a 402, so it decides nothing.
    assert (
        pf.classify_promptfoo_provider_error(
            no_candidates + '{"error":{"code":429,"status":"RESOURCE_EXHAUSTED"}}'
        )
        == "429"
    )
    assert pf.classify_promptfoo_provider_error('{"error":{"status":"RESOURCE_EXHAUSTED"}}') == (
        "other"
    )
    assert pf.classify_promptfoo_provider_error(no_candidates + '{"error":{"code":503}}') == "other"
    assert pf.classify_promptfoo_provider_error('{"code":4290}') == "other"
    assert pf.classify_promptfoo_provider_error(None) == "other"


def test_exit_100_is_still_parsed_and_settled(
    funded_google_pool: Any, fake_promptfoo: Any, tmp_path: Path
) -> None:
    """Exit 100 is a graded failure, not a crash: its row is priced and the suite goes on."""
    pool, fake = funded_google_pool, fake_promptfoo
    fake.behave(0, mode="assert_fail")
    result = _run(pool, fake, tmp_path)
    assert result["cases"][0]["exit_code"] == 100
    assert result["cases"][0]["stop_status"] is None
    assert result["cases"][0]["usage_known"] is True
    assert fake.evaluated_ranges() == ["0:1", "1:2", "2:3"]
    assert [settle["usage_source"] for settle in _settles(pool)] == ["provider_usage"] * 3
    assert Decimal(_settles(pool)[0]["amount_usd"]) == DEFAULT_ROW_COST
    assert result["status"] == "REGRESSION_FAILED"
    assert result["stop"] is None
    assert result["summary"]["failed_cases"] == 1
    assert result["summary"]["passed_cases"] == 2


@pytest.mark.parametrize(
    ("behaviour", "status"),
    [
        ({"mode": "ok", "exit": 1}, "STOPPED_PROMPTFOO_EXIT"),
        ({"mode": "no_output"}, "STOPPED_OUTPUT_MISSING"),
        ({"mode": "malformed_output"}, "STOPPED_OUTPUT_MALFORMED"),
        ({"mode": "two_rows"}, "STOPPED_ROW_COUNT"),
        ({"mode": "no_rows"}, "STOPPED_ROW_COUNT"),
        ({"mode": "ok", "row_vars": {"packet_json": "{}"}}, "STOPPED_ROW_NOT_THIS_CASE"),
        ({"mode": "ok", "provider_id": "google:gemini-3.8-flash"}, "STOPPED_ROW_PROVIDER"),
        ({"mode": "ok", "cached": True}, "STOPPED_CACHED_RESPONSE"),
        ({"mode": "ok", "model_version": "gemini-3.8-flash"}, "STOPPED_SERVED_MODEL_MISMATCH"),
        ({"mode": "ok", "drop_raw": True}, "STOPPED_SERVED_MODEL_MISMATCH"),
        ({"mode": "ok", "service_tier": "priority"}, "STOPPED_SERVICE_TIER_NOT_STANDARD"),
        ({"mode": "ok", "service_tier": "flex"}, "STOPPED_SERVICE_TIER_NOT_STANDARD"),
    ],
)
def test_anything_but_one_clean_row_stops_the_suite_at_the_worst_case(
    funded_google_pool: Any,
    fake_promptfoo: Any,
    tmp_path: Path,
    behaviour: dict[str, Any],
    status: str,
) -> None:
    pool, fake = funded_google_pool, fake_promptfoo
    fake.behave(0, **behaviour)
    result = _run(pool, fake, tmp_path)
    assert result["status"] == status
    assert result["stop"]["case_index"] == 0
    assert fake.evaluated_ranges() == ["0:1"]
    assert pool.kinds() == ["opening", "reserve", "settle"]
    settle = _settles(pool)[0]
    assert settle["usage_source"] == "reserved_worst_case"
    assert Decimal(settle["amount_usd"]) == _worst_cases(fake)[0]


def test_exactly_one_result_row_is_required(
    funded_google_pool: Any, fake_promptfoo: Any, tmp_path: Path
) -> None:
    pool, fake = funded_google_pool, fake_promptfoo
    fake.behave(1, mode="two_rows")
    result = _run(pool, fake, tmp_path)
    assert result["status"] == "STOPPED_ROW_COUNT"
    assert "2 result rows" in result["stop"]["detail"]
    assert fake.evaluated_ranges() == ["0:1", "1:2"]


def test_a_case_that_times_out_settles_at_the_worst_case_and_stops(
    funded_google_pool: Any, fake_promptfoo: Any, tmp_path: Path
) -> None:
    pool, fake = funded_google_pool, fake_promptfoo
    fake.behave(0, mode="sleep", seconds=60)
    result = _run(pool, fake, tmp_path, case_timeout_seconds=1.5)
    assert result["status"] == "STOPPED_CASE_TIMEOUT"
    assert fake.evaluated_ranges() == ["0:1"]
    settle = _settles(pool)[0]
    assert settle["usage_source"] == "reserved_worst_case"
    assert Decimal(settle["amount_usd"]) == _worst_cases(fake)[0]


def test_a_stale_output_file_is_never_read_as_this_run(
    funded_google_pool: Any, fake_promptfoo: Any, tmp_path: Path
) -> None:
    """A leftover per-case file with a passing row is removed before the case runs."""
    pool, fake = funded_google_pool, fake_promptfoo
    out_file = tmp_path / "out" / "promptfoo.json"
    out_file.parent.mkdir(parents=True)
    leftover = out_file.with_name(f"{out_file.name}.case-0000.json")
    # A real passing output for case 0, produced by a first run and put back in place.
    assert _run(pool, fake, tmp_path / "first")["status"] == "OK"
    first_out = tmp_path / "first" / "out" / "promptfoo.json"
    row = json.loads(first_out.read_text())["results"]["results"][0]
    leftover.write_text(json.dumps({"results": {"results": [row]}}))
    lines_before = len(pool.lines())
    fake.behave(0, mode="no_output")
    result = _run(pool, fake, tmp_path)
    assert result["status"] == "STOPPED_OUTPUT_MISSING"
    assert not leftover.exists()
    new_settle = pool.lines()[lines_before + 1]
    assert new_settle["usage_source"] == "reserved_worst_case"


def test_a_rendered_prompt_above_its_priced_bound_stops_the_suite(
    funded_google_pool: Any,
    fake_promptfoo: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pool, fake = funded_google_pool, fake_promptfoo
    real_load = pf.load_paid_google_suite

    def shrunk(cfg: Path, *, model: str, as_of: Any = None) -> Any:
        from dataclasses import replace

        suite = real_load(cfg, model=model, as_of=as_of)
        return replace(suite, case_input_bound_bytes=tuple(10 for _ in suite.cases))

    monkeypatch.setattr(pf, "load_paid_google_suite", shrunk)
    result = _run(pool, fake, tmp_path)
    assert result["status"] == "STOPPED_PROMPT_ABOVE_BOUND"
    assert fake.evaluated_ranges() == ["0:1"]


def test_the_priced_bound_covers_the_prompt_promptfoo_renders(
    funded_google_pool: Any, fake_promptfoo: Any, tmp_path: Path
) -> None:
    pool, fake = funded_google_pool, fake_promptfoo
    result = _run(pool, fake, tmp_path)
    assert result["status"] == "OK"
    suite = pf.load_paid_google_suite(fake.config_path, model=MODEL)
    rows = json.loads((tmp_path / "out" / "promptfoo.json").read_text())["results"]["results"]
    for row, bound in zip(rows, suite.case_input_bound_bytes, strict=True):
        assert 0 < len(row["prompt"]["raw"].encode("utf-8")) <= bound


# --- Usage: unknown is never zero, and thinking is output --------------------------------------


@pytest.mark.parametrize(
    "usage",
    [
        None,
        {},
        {"prompt": 0, "completion": 0, "cached": 0},
        {"prompt": 1500, "completion": 0, "cached": 0},
        {"prompt": 0, "completion": 40},
        {"prompt": 100, "completion": 40, "cached": 200},
        {"prompt": 1500.5, "completion": 40},
        {"prompt": True, "completion": 40},
        {"prompt": -5, "completion": 40},
        {"prompt": 100, "completion": 40, "numRequests": 2},
    ],
)
def test_unknown_usage_settles_at_the_worst_case_not_at_zero(
    funded_google_pool: Any, fake_promptfoo: Any, tmp_path: Path, usage: Any
) -> None:
    pool, fake = funded_google_pool, fake_promptfoo
    fake.behave(1, mode="ok", usage=usage)
    result = _run(pool, fake, tmp_path)
    # Unknown usage does not stop the suite: its reserve stands in for it.
    assert result["stop"] is None
    assert fake.evaluated_ranges() == ["0:1", "1:2", "2:3"]
    sources = [settle["usage_source"] for settle in _settles(pool)]
    assert sources == ["provider_usage", "reserved_worst_case", "provider_usage"]
    assert Decimal(_settles(pool)[1]["amount_usd"]) == _worst_cases(fake)[1]
    assert Decimal(_settles(pool)[1]["amount_usd"]) > Decimal("0")
    assert result["cases"][1]["usage_known"] is False
    assert result["pool_ledger"]["unknown_usage_cases"] == 1
    assert result["summary"]["missing_usage_rows"] == 1


def test_thinking_tokens_are_billed_as_output(
    funded_google_pool: Any, fake_promptfoo: Any, tmp_path: Path
) -> None:
    """Promptfoo's `completion` leaves thinking out; it is added back at the output price."""
    pool, fake = funded_google_pool, fake_promptfoo
    no_thinking = json.loads(json.dumps(FAKE_PROMPTFOO_DEFAULT_USAGE))
    no_thinking["completionDetails"]["reasoning"] = 0
    heavy_thinking = json.loads(json.dumps(FAKE_PROMPTFOO_DEFAULT_USAGE))
    heavy_thinking["completionDetails"]["reasoning"] = 400
    fake.behave(0, mode="ok", usage=no_thinking)
    fake.behave(2, mode="ok", usage=heavy_thinking)
    assert _run(pool, fake, tmp_path)["status"] == "OK"
    none, default, heavy = (Decimal(settle["amount_usd"]) for settle in _settles(pool))
    output_price = Decimal("2.50") / Decimal(1_000_000)
    assert default - none == 30 * output_price
    assert heavy - none == 400 * output_price
    assert none == Decimal("0.000253")
    assert pf._google_row_usage(FAKE_PROMPTFOO_DEFAULT_USAGE) == (400, 70, 1100)


def test_thinking_only_output_is_known_usage() -> None:
    usage = {"prompt": 900, "completion": 0, "completionDetails": {"reasoning": 512}}
    assert pf._google_row_usage(usage) == (900, 512, 0)


def test_a_settle_above_the_reserve_is_written_as_spent_and_stops_the_suite(
    funded_google_pool: Any, fake_promptfoo: Any, tmp_path: Path
) -> None:
    pool, fake = funded_google_pool, fake_promptfoo
    runaway = {"prompt": 1500, "completion": 100_000, "cached": 0}
    fake.behave(0, mode="ok", usage=runaway)
    result = _run(pool, fake, tmp_path)
    assert result["status"] == "STOPPED_SETTLE_ABOVE_RESERVE"
    assert fake.evaluated_ranges() == ["0:1"]
    settle = _settles(pool)[0]
    spent = (Decimal(1500) * Decimal("0.30") + Decimal(100_000) * Decimal("2.50")) / 1_000_000
    assert Decimal(settle["amount_usd"]) == spent > _worst_cases(fake)[0]
    assert result["cases"][0]["settle_above_reserve"] is True


# --- Output cap and thinking bound ---------------------------------------------------------------


def test_a_paid_config_without_an_output_cap_is_refused(
    funded_google_pool: Any, fake_promptfoo: Any, tmp_path: Path
) -> None:
    pool, fake = funded_google_pool, fake_promptfoo
    cfg, _ = write_paid_google_suite(
        tmp_path / "no-cap",
        provider_config={
            "maxRetries": 0,
            "generationConfig": {"thinkingConfig": {"thinkingLevel": "MINIMAL"}},
        },
    )
    with pytest.raises(ValueError, match="maxOutputTokens is missing"):
        _run(pool, fake, tmp_path, config_path=cfg)
    _assert_nothing_was_spent(pool, fake)


def test_a_google_config_that_only_names_max_tokens_is_refused(
    funded_google_pool: Any, fake_promptfoo: Any, tmp_path: Path
) -> None:
    """`max_tokens` is the other providers' key: the Google provider would not apply it."""
    pool, fake = funded_google_pool, fake_promptfoo
    cfg, _ = write_paid_google_suite(
        tmp_path / "wrong-cap-key", provider_config={"maxRetries": 0, "max_tokens": 512}
    )
    with pytest.raises(ValueError, match="outside the paid contract"):
        _run(pool, fake, tmp_path, config_path=cfg)
    _assert_nothing_was_spent(pool, fake)


def test_a_paid_run_of_another_provider_needs_its_own_output_cap(tmp_path: Path) -> None:
    """No sibling config and no default stands in for a missing cap on a paid run."""
    suite = tmp_path / "anthropic-no-cap"
    suite.mkdir()
    (suite / "cases.json").write_text(json.dumps([{"vars": {"q": "x"}}]))
    cfg = suite / "promptfooconfig.other.yaml"
    cfg.write_text(
        yaml.safe_dump(
            {
                "providers": [{"id": "anthropic:messages:claude-opus-5-5", "config": {}}],
                "prompts": ["{{q}}"],
                "tests": "file://cases.json",
            }
        )
    )
    # A sibling live config that does name a cap must not be borrowed for a paid run.
    (suite / "promptfooconfig.live.yaml").write_text(
        yaml.safe_dump({"providers": [{"id": "x", "config": {"max_tokens": 64}}]})
    )
    with pytest.raises(ValueError, match="max_tokens must be a positive int"):
        pf._resolve_promptfoo_preflight_spec(
            cfg, offline=False, provider="anthropic", model=pf.DEFAULT_MODEL_ID
        )


@pytest.mark.parametrize(
    "generation",
    [
        {"maxOutputTokens": 512},
        {"maxOutputTokens": 512, "thinkingConfig": {"thinkingLevel": "HIGH"}},
        {"maxOutputTokens": 512, "thinkingConfig": {"thinkingLevel": "LOW"}},
        {"maxOutputTokens": 512, "thinkingConfig": {"thinkingBudget": -1}},
        {
            "maxOutputTokens": 512,
            "thinkingConfig": {"thinkingLevel": "MINIMAL", "thinkingBudget": 24576},
        },
        {"maxOutputTokens": 512, "thinkingConfig": {}},
    ],
)
def test_a_config_whose_thinking_is_not_at_the_lowest_level_is_refused(
    funded_google_pool: Any, fake_promptfoo: Any, tmp_path: Path, generation: dict[str, Any]
) -> None:
    pool, fake = funded_google_pool, fake_promptfoo
    cfg, _ = write_paid_google_suite(
        tmp_path / "thinking", provider_config={"maxRetries": 0, "generationConfig": generation}
    )
    with pytest.raises(ValueError, match="thinkingConfig must be exactly thinkingLevel: MINIMAL"):
        _run(pool, fake, tmp_path, config_path=cfg)
    _assert_nothing_was_spent(pool, fake)


def test_an_output_cap_above_the_model_limit_bounds_nothing_and_is_refused(
    funded_google_pool: Any, fake_promptfoo: Any, tmp_path: Path
) -> None:
    pool, fake = funded_google_pool, fake_promptfoo
    cfg, _ = write_paid_google_suite(
        tmp_path / "huge-cap",
        provider_config={
            "maxRetries": 0,
            "generationConfig": {
                "maxOutputTokens": 65_537,
                "thinkingConfig": {"thinkingLevel": "MINIMAL"},
            },
        },
    )
    with pytest.raises(ValueError, match="above the output limit"):
        _run(pool, fake, tmp_path, config_path=cfg)
    _assert_nothing_was_spent(pool, fake)


def test_a_model_without_a_price_row_or_thinking_bound_is_refused(
    funded_google_pool: Any, fake_promptfoo: Any, tmp_path: Path
) -> None:
    pool, fake = funded_google_pool, fake_promptfoo
    with pytest.raises(ValueError):
        _run(pool, fake, tmp_path, model="gemini-3.8-flash")
    _assert_nothing_was_spent(pool, fake)


# --- The config contract: only what is listed is allowed ----------------------------------------


def _suite_with(tmp_path: Path, mutate: Any) -> Path:
    cfg, _ = write_paid_google_suite(tmp_path / "contract")
    doc = yaml.safe_load(cfg.read_text())
    mutate(doc)
    cfg.write_text(yaml.safe_dump(doc, sort_keys=False))
    return cfg


def _add_second_provider(doc: dict[str, Any]) -> None:
    doc["providers"].append(dict(doc["providers"][0]))


@pytest.mark.parametrize(
    ("mutate", "match"),
    [
        (lambda d: d["providers"][0]["config"].update(apiKey="k"), "outside the paid contract"),
        (
            lambda d: d["providers"][0]["config"].update(apiHost="127.0.0.1"),
            "outside the paid contract",
        ),
        (
            lambda d: d["providers"][0]["config"].update(apiBaseUrl="http://x"),
            "outside the paid contract",
        ),
        (
            lambda d: d["providers"][0]["config"].update(passthrough={"a": 1}),
            "outside the paid contract",
        ),
        (
            lambda d: d["providers"][0].update(env={"GOOGLE_API_KEY": "k"}),
            "outside the paid contract",
        ),
        (lambda d: d.update(env={"GOOGLE_API_HOST": "x"}), "outside the paid contract"),
        (
            lambda d: d.update(commandLineOptions={"envPath": ".env"}),
            "outside the paid contract",
        ),
        (lambda d: d.update(evaluateOptions={"maxConcurrency": 8}), "outside the paid contract"),
        (_add_second_provider, "exactly one provider"),
        (lambda d: d["providers"][0].update(id="google:gemini-3.8-flash"), "provider id must be"),
        (
            lambda d: d["providers"][0].update(id=f"vertex:{MODEL}"),
            "provider id must be",
        ),
        (
            lambda d: d["defaultTest"].update(assert_=[]) or d["defaultTest"].pop("assert"),
            "outside the paid contract",
        ),
        (
            lambda d: d["defaultTest"].update({"assert": [{"type": "llm-rubric", "value": "ok"}]}),
            "not computed locally",
        ),
        (
            lambda d: d["defaultTest"]["assert"][0].update(provider="google:gemini-3.8-flash"),
            "outside the paid contract",
        ),
        (
            lambda d: d["defaultTest"].update(options={"provider": "openai:gpt-5"}),
            "outside the paid contract",
        ),
        (lambda d: d.update(prompts=["file://prompt.txt"]), "must be inline"),
        (lambda d: d.update(prompts=["a {{packet_json}}", "b {{packet_json}}"]), "one inline"),
        (lambda d: d.update(tests=[{"vars": {"packet_json": "{}"}}]), "file:// reference"),
    ],
)
def test_config_contract_refuses_everything_outside_it(
    funded_google_pool: Any, fake_promptfoo: Any, tmp_path: Path, mutate: Any, match: str
) -> None:
    pool, fake = funded_google_pool, fake_promptfoo
    cfg = _suite_with(tmp_path, mutate)
    with pytest.raises(ValueError, match=match):
        _run(pool, fake, tmp_path, config_path=cfg)
    _assert_nothing_was_spent(pool, fake)


@pytest.mark.parametrize(
    ("case", "match"),
    [
        ({"vars": {"packet_json": "{}"}, "options": {"provider": "x"}}, "outside the paid"),
        ({"vars": {"packet_json": "{}"}, "assert": [{"type": "llm-rubric"}]}, "outside the paid"),
        ({"vars": {"packet_json": "{{ env.GEMINI_API_KEY }}"}}, "template syntax"),
        ({"vars": {"packet_json": "{% include 'x' %}"}}, "template syntax"),
        ({"vars": {"packet_json": ["a", "b"]}}, "not a scalar"),
        ({"vars": {"packet_json": {"nested": 1}}}, "not a scalar"),
        ({"vars": {}}, "has no vars"),
        ({"description": "no vars at all"}, "has no vars"),
    ],
)
def test_config_contract_refuses_a_case_that_is_more_than_scalar_vars(
    funded_google_pool: Any, fake_promptfoo: Any, tmp_path: Path, case: Any, match: str
) -> None:
    pool, fake = funded_google_pool, fake_promptfoo
    cfg, _ = write_paid_google_suite(tmp_path / "bad-case")
    (cfg.parent / "cases.json").write_text(json.dumps([case]))
    with pytest.raises(ValueError, match=match):
        _run(pool, fake, tmp_path, config_path=cfg)
    _assert_nothing_was_spent(pool, fake)


# --- Which key is billed ------------------------------------------------------------------------


@pytest.mark.parametrize("name", POOL_FIXTURE_FORBIDDEN_ENV)
@pytest.mark.parametrize("value", ["another-key", ""])
def test_run_refuses_each_forbidden_key_variable(
    funded_google_pool: Any,
    fake_promptfoo: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    value: str,
) -> None:
    pool, fake = funded_google_pool, fake_promptfoo
    monkeypatch.setenv(name, value)
    with pytest.raises(PermissionError, match=name) as raised:
        _run(pool, fake, tmp_path)
    # Only the name is reported, never a value.
    assert "another-key" not in str(raised.value)
    assert POOL_FIXTURE_GEMINI_KEY not in str(raised.value)
    assert fake.invocations() == []
    assert pool.kinds() == ["opening"]


@pytest.mark.parametrize("value", [None, "", "   "])
def test_run_refuses_without_the_gemini_key(
    funded_google_pool: Any,
    fake_promptfoo: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    value: str | None,
) -> None:
    pool, fake = funded_google_pool, fake_promptfoo
    if value is None:
        monkeypatch.delenv("GEMINI_API_KEY")
    else:
        monkeypatch.setenv("GEMINI_API_KEY", value)
    with pytest.raises(PermissionError, match="GEMINI_API_KEY"):
        _run(pool, fake, tmp_path)
    assert fake.invocations() == []
    assert pool.kinds() == ["opening"]


def test_subprocess_environment_is_an_allowlist(
    funded_google_pool: Any,
    fake_promptfoo: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Nothing reaches promptfoo but PATH, HOME, the fixed flags and the one key."""
    pool, fake = funded_google_pool, fake_promptfoo
    leaks = {
        "ANTHROPIC_API_KEY": "leak-anthropic",
        "OPENAI_API_KEY": "leak-openai",
        "GOOGLE_API_HOST": "leak.example",
        "GOOGLE_API_BASE_URL": "http://leak.example",
        "GOOGLE_GEMINI_BASE_URL": "http://leak.example",
        "PALM_API_HOST": "leak.example",
        "PROMPTFOO_RETRY_5XX": "leak-retry",
        "PROMPTFOO_CACHE_ENABLED": "leak-cache",
        "PROMPTFOO_REQUEST_BACKOFF_MS": "leak-backoff",
        "HTTPS_PROXY": "http://leak.example:3128",
        "NODE_OPTIONS": "--require ./leak.js",
        "APCA_API_KEY_ID": "leak-broker",
        "DOTENV_PATH": "leak.env",
    }
    for name, value in leaks.items():
        monkeypatch.setenv(name, value)
    assert _run(pool, fake, tmp_path)["status"] == "OK"
    calls = fake.invocations()
    # The version probe runs under the same environment and folder as the evals.
    assert [call["argv"][0] for call in calls] == ["--version", "eval", "eval", "eval"]
    allowed = {
        "PATH",
        "HOME",
        "PROMPTFOO_DISABLE_TELEMETRY",
        "PROMPTFOO_DISABLE_UPDATE",
        "PROMPTFOO_DISABLE_ADAPTIVE_SCHEDULER",
        "DOTENV_PATH",
        "DOTENV_CONFIG_PATH",
        "GEMINI_API_KEY",
    }
    # Check the exact process environment before the interpreter can add platform keys.
    assert (
        set(pf.build_promptfoo_subprocess_env(provider="google", api_key=POOL_FIXTURE_GEMINI_KEY))
        == allowed
    )
    startup_keys = {"LC_CTYPE"}
    if sys.platform == "darwin":
        startup_keys.add("__CF_USER_TEXT_ENCODING")
    for call in calls:
        env = call["env"]
        assert set(env) - startup_keys == allowed
        assert env["GEMINI_API_KEY"] == POOL_FIXTURE_GEMINI_KEY
        assert env["PATH"] == os.environ["PATH"]
        assert env["HOME"] == os.environ["HOME"]
        # No `.env` file is loaded: both names promptfoo's loader reads point at the null device.
        assert env["DOTENV_PATH"] == os.devnull
        assert env["DOTENV_CONFIG_PATH"] == os.devnull
        assert not set(leaks.values()) & set(env.values())
        assert call["cwd"] == str(pf.REPO_ROOT)


def test_subprocess_environment_builder_adds_one_key_and_nothing_else() -> None:
    parent = {
        "PATH": "/usr/bin",
        "HOME": "/home/someone",
        "GEMINI_API_KEY": "parent-gemini",
        "ANTHROPIC_API_KEY": "parent-anthropic",
        "GOOGLE_API_KEY": "parent-google",
        "PROMPTFOO_RETRY_5XX": "1",
    }
    offline = pf.build_promptfoo_subprocess_env(parent_env=parent)
    assert set(offline) == {"PATH", "HOME", *pf.PROMPTFOO_ENV_FLAGS}
    google = pf.build_promptfoo_subprocess_env(
        provider="google", api_key="explicit", parent_env=parent
    )
    assert set(google) == {"PATH", "HOME", *pf.PROMPTFOO_ENV_FLAGS, "GEMINI_API_KEY"}
    assert google["GEMINI_API_KEY"] == "explicit"
    anthropic = pf.build_promptfoo_subprocess_env(
        provider="anthropic", api_key="explicit", parent_env=parent
    )
    assert set(anthropic) == {"PATH", "HOME", *pf.PROMPTFOO_ENV_FLAGS, "ANTHROPIC_API_KEY"}
    assert set(pf.PROMPTFOO_ENV_FLAGS) == {
        "PROMPTFOO_DISABLE_TELEMETRY",
        "PROMPTFOO_DISABLE_UPDATE",
        "PROMPTFOO_DISABLE_ADAPTIVE_SCHEDULER",
        "DOTENV_PATH",
        "DOTENV_CONFIG_PATH",
    }


# --- The promptfoo version ------------------------------------------------------------------------


@pytest.mark.parametrize("version", ["0.126.0", "0.127.1", "0.128.0", "1.0.0", "0.127.0-beta"])
def test_run_refuses_an_unpinned_promptfoo_version(
    funded_google_pool: Any, fake_promptfoo: Any, tmp_path: Path, version: str
) -> None:
    pool, fake = funded_google_pool, fake_promptfoo
    fake.set_version(version)
    with pytest.raises(RuntimeError, match="needs exactly 0.127.0"):
        _run(pool, fake, tmp_path)
    _assert_nothing_was_spent(pool, fake)


def test_run_refuses_when_the_promptfoo_version_cannot_be_read(
    funded_google_pool: Any, fake_promptfoo: Any, tmp_path: Path
) -> None:
    pool, fake = funded_google_pool, fake_promptfoo
    with pytest.raises(RuntimeError, match="could not be run"):
        _run(pool, fake, tmp_path, promptfoo_bin=str(tmp_path / "no-such-promptfoo"))
    _assert_nothing_was_spent(pool, fake)


def test_docstrings_and_help_name_the_pinned_version() -> None:
    assert pf.PINNED_PROMPTFOO_VERSION == "0.127.0"
    source = Path(pf.__file__).read_text()
    assert "0.126.0" not in source
    assert "0.127.0" in (pf.run_promptfoo_suite.__doc__ or "")


# --- The ledger gate: the cap, the daily budget and every ledger refusal -------------------------


def test_no_invocation_when_the_monthly_cap_is_reached(
    funded_google_pool: Any, fake_promptfoo: Any, tmp_path: Path
) -> None:
    pool, fake = funded_google_pool, fake_promptfoo
    suite_worst = sum(_worst_cases(fake))
    # One ten-millionth of a dollar too little headroom for the whole suite.
    target = Decimal("25.00") - suite_worst + Decimal("0.0000001")
    pool.ledger.adjust(
        amount_usd=target - Decimal("4.84"), reason="test: near the cap", now=pool.now
    )
    before = pool.ledger.path.read_bytes()
    with pytest.raises(PoolLedgerCapExceededError, match="would pass the monthly cap"):
        _run(pool, fake, tmp_path)
    # Not even the version probe ran.
    assert fake.invocations() == []
    assert pool.ledger.path.read_bytes() == before


def test_the_suite_runs_when_it_fits_the_cap_exactly(
    funded_google_pool: Any, fake_promptfoo: Any, tmp_path: Path
) -> None:
    pool, fake = funded_google_pool, fake_promptfoo
    suite_worst = sum(_worst_cases(fake))
    pool.ledger.adjust(
        amount_usd=Decimal("25.00") - suite_worst - Decimal("4.84"),
        reason="test: exactly at the cap after the suite",
        now=pool.now,
    )
    assert _run(pool, fake, tmp_path)["status"] == "OK"
    assert fake.evaluated_ranges() == ["0:1", "1:2", "2:3"]


def test_a_ledger_refusal_between_cases_stops_before_the_next_process(
    funded_google_pool: Any,
    fake_promptfoo: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Other spend lands on the pool while case 0 runs: case 1 is refused and never starts."""
    pool, fake = funded_google_pool, fake_promptfoo
    real_run = subprocess.run

    def run_then_spend_elsewhere(cmd: list[str], **kwargs: Any) -> Any:
        proc = real_run(cmd, **kwargs)
        if cmd[1:2] == ["eval"] and "0:1" in cmd:
            pool.ledger.adjust(
                amount_usd=Decimal("20.16"), reason="test: other use of the key", now=pool.now
            )
        return proc

    monkeypatch.setattr(pf.subprocess, "run", run_then_spend_elsewhere)
    result = _run(pool, fake, tmp_path)
    assert result["status"] == "STOPPED_POOL_LEDGER_REFUSED"
    assert result["stop"]["case_index"] == 1
    assert "monthly cap" in result["stop"]["detail"]
    assert fake.evaluated_ranges() == ["0:1"]
    assert pool.kinds() == ["opening", "reserve", "adjustment", "settle"]


def test_run_refuses_when_today_plus_the_whole_suite_passes_the_daily_budget(
    funded_google_pool: Any, fake_promptfoo: Any, tmp_path: Path
) -> None:
    pool, fake = funded_google_pool, fake_promptfoo
    suite_worst = sum(_worst_cases(fake))
    budget = Decimal("1.00")
    # An earlier run today that never settled counts in full.
    pool.ledger.reserve(
        job=JOB,
        provider="google",
        model=MODEL,
        worst_case_usd=budget - suite_worst + Decimal("0.0000001"),
        now=pool.now,
    )
    before = pool.ledger.path.read_bytes()
    with pytest.raises(DailyBudgetExceededError, match="exceeds daily_budget_usd"):
        _run(pool, fake, tmp_path, daily_budget_usd=budget)
    assert fake.invocations() == []
    assert pool.ledger.path.read_bytes() == before


def test_daily_budget_counts_only_this_job_and_only_today(
    funded_google_pool: Any, fake_promptfoo: Any, tmp_path: Path
) -> None:
    from datetime import timedelta

    pool, fake = funded_google_pool, fake_promptfoo
    # The other job's spend today, and this job's spend yesterday, leave today's budget whole.
    pool.ledger.reserve(
        job="edgar_catalyst",
        provider="google",
        model=MODEL,
        worst_case_usd=Decimal("0.50"),
        now=pool.now,
    )
    pool.ledger.reserve(
        job=JOB,
        provider="google",
        model=MODEL,
        worst_case_usd=Decimal("0.99"),
        now=pool.now - timedelta(days=1),
    )
    result = _run(pool, fake, tmp_path)
    assert result["status"] == "OK"
    assert result["pool_ledger"]["job_day_total_before_usd"] == "0"
    assert result["pool_ledger"]["month_total_before_usd"] == "6.33"


def test_run_refuses_a_suite_whose_worst_case_alone_passes_the_daily_budget(
    funded_google_pool: Any, fake_promptfoo: Any, tmp_path: Path
) -> None:
    pool, fake = funded_google_pool, fake_promptfoo
    with pytest.raises(DailyBudgetExceededError, match="whole-suite worst case"):
        _run(pool, fake, tmp_path, daily_budget_usd=Decimal("0.001"))
    _assert_nothing_was_spent(pool, fake)


def test_run_refuses_without_a_ledger(
    funded_google_pool: Any, fake_promptfoo: Any, tmp_path: Path
) -> None:
    pool, fake = funded_google_pool, fake_promptfoo
    pool.ledger.path.unlink()
    with pytest.raises(PoolLedgerError, match="does not exist"):
        _run(pool, fake, tmp_path)
    assert fake.invocations() == []
    assert not pool.ledger.path.exists()


@pytest.mark.parametrize("label", [None, "unlabeled"])
def test_run_refuses_without_a_pool_label(
    funded_google_pool: Any,
    fake_promptfoo: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    label: str | None,
) -> None:
    pool, fake = funded_google_pool, fake_promptfoo
    if label is None:
        monkeypatch.delenv("TIER0_BANKED_API_POOL_LABEL")
    else:
        monkeypatch.setenv("TIER0_BANKED_API_POOL_LABEL", label)
    with pytest.raises(PoolLedgerError, match="TIER0_BANKED_API_POOL_LABEL"):
        _run(pool, fake, tmp_path)
    _assert_nothing_was_spent(pool, fake)


def test_run_refuses_a_ledger_it_cannot_vouch_for(
    funded_google_pool: Any, fake_promptfoo: Any, tmp_path: Path
) -> None:
    pool, fake = funded_google_pool, fake_promptfoo
    pool.ledger.path.chmod(0o644)
    with pytest.raises(PoolLedgerError, match="it must be 0600"):
        _run(pool, fake, tmp_path)
    assert fake.invocations() == []


def test_the_floor_variables_still_apply_when_an_operator_sets_them(
    funded_google_pool: Any,
    fake_promptfoo: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pool, fake = funded_google_pool, fake_promptfoo
    # Not required for Google: the fixture leaves them unset and the suite runs.
    assert _run(pool, fake, tmp_path / "unset")["status"] == "OK"
    lines_before = len(pool.lines())
    evals_before = len(fake.eval_invocations())
    monkeypatch.setenv("TIER0_BANKED_API_POOL_REMAINING_ABOVE_FLOOR_USD", "0.0001")
    with pytest.raises(DailyBudgetExceededError, match="remaining headroom"):
        _run(pool, fake, tmp_path)
    assert len(pool.lines()) == lines_before
    assert len(fake.eval_invocations()) == evals_before


# --- The settle is written whatever happens after the call ---------------------------------------


def test_settle_is_written_when_the_case_runner_raises(
    funded_google_pool: Any,
    fake_promptfoo: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pool, fake = funded_google_pool, fake_promptfoo

    def boom(**_kwargs: Any) -> Any:
        raise RuntimeError("the case runner broke after the reserve")

    monkeypatch.setattr(pf, "_run_one_paid_google_case", boom)
    with pytest.raises(RuntimeError, match="the case runner broke"):
        _run(pool, fake, tmp_path)
    assert pool.kinds() == ["opening", "reserve", "settle"]
    settle = _settles(pool)[0]
    assert settle["usage_source"] == "reserved_worst_case"
    assert Decimal(settle["amount_usd"]) == _worst_cases(fake)[0]
    assert pool.ledger.read().unsettled_reserves() == ()


def test_every_settle_is_written_before_telemetry_can_fail(
    funded_google_pool: Any,
    fake_promptfoo: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pool, fake = funded_google_pool, fake_promptfoo
    kinds_at_telemetry: list[list[str]] = []

    def failing_telemetry(*_args: Any, **_kwargs: Any) -> Any:
        kinds_at_telemetry.append(pool.kinds())
        raise ConnectionError("tracking server is down")

    monkeypatch.setattr(pf, "emit_promptfoo_telemetry", failing_telemetry)
    result = _run(pool, fake, tmp_path)
    assert result["status"] == pf.TELEMETRY_FAILED_STATUS
    assert kinds_at_telemetry == [["opening", *["reserve", "settle"] * 3]]
    assert Decimal(result["pool_ledger"]["settled_usd"]) == 3 * DEFAULT_ROW_COST


# --- The meter receipt ---------------------------------------------------------------------------


def test_google_observations_are_not_published_to_the_meter_receipt(
    funded_google_pool: Any, fake_promptfoo: Any, tmp_path: Path
) -> None:
    pool, fake = funded_google_pool, fake_promptfoo
    receipt_dir = tmp_path / "meter-receipts"
    result = _run(pool, fake, tmp_path, genai_meter_receipt_dir=receipt_dir)
    assert result["status"] == "OK"
    assert result["genai_meter_receipt"] == {
        "written": False,
        "status": "skipped",
        "skipped_reason": "google_provider_not_accepted_by_live_meter_receipt",
        "observation_count": 0,
        "error": None,
    }
    assert not receipt_dir.exists()
    assert list(pool.data_root.rglob("genai_otel_meter_receipt*")) == []
    assert list(tmp_path.rglob("genai_otel_meter_receipt*")) == []


def test_google_observations_are_not_published_on_the_single_invocation_path(
    funded_google_pool: Any, tmp_path: Path
) -> None:
    """The offline path can be given `provider='google'` too; it publishes nothing either."""
    pool = funded_google_pool
    fake = install_fake_promptfoo(tmp_path, config_path=pf.DEFAULT_LIVE_CONFIG)
    receipt_dir = tmp_path / "meter-receipts"
    result = _run(
        pool,
        fake,
        tmp_path,
        offline=True,
        config_path=pf.DEFAULT_OFFLINE_CONFIG,
        genai_meter_receipt_dir=receipt_dir,
    )
    assert result["status"] == "OK"
    assert result["genai_meter_receipt"]["written"] is False
    assert result["genai_meter_receipt"]["skipped_reason"] == (
        "google_provider_not_accepted_by_live_meter_receipt"
    )
    assert list(tmp_path.rglob("genai_otel_meter_receipt*")) == []
    # An offline run is not a paid run: it holds no key and touches no ledger.
    assert [call["argv"][0] for call in fake.invocations()] == ["eval"]
    assert "GEMINI_API_KEY" not in fake.invocations()[0]["env"]
    assert pool.kinds() == ["opening"]


# --- Dry run and command line ---------------------------------------------------------------------


def test_dry_run_prices_the_suite_and_invokes_nothing(
    funded_google_pool: Any,
    fake_promptfoo: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pool, fake = funded_google_pool, fake_promptfoo
    monkeypatch.delenv("GEMINI_API_KEY")
    result = _run(pool, fake, tmp_path, dry_run=True)
    assert result["status"] == "DRY_RUN_OK"
    assert Decimal(result["projected_worst_case_usd"]) == sum(_worst_cases(fake))
    assert result["command"][-4:-2] == ["--filter-range", "0:1"]
    assert fake.invocations() == []
    assert pool.kinds() == ["opening"]


def test_command_narrows_to_one_case_with_promptfoos_own_filter(tmp_path: Path) -> None:
    cmd = pf.build_promptfoo_command(
        config_path=tmp_path / "c.yaml", output_path=tmp_path / "o.json", case_index=7
    )
    assert cmd[cmd.index("--filter-range") + 1] == "7:8"
    whole = pf.build_promptfoo_command(config_path=tmp_path / "c.yaml", output_path=tmp_path / "o")
    assert "--filter-range" not in whole
    for bad in (-1, True, 1.0):
        with pytest.raises(ValueError, match="case_index"):
            pf.build_promptfoo_command(
                config_path=tmp_path / "c.yaml",
                output_path=tmp_path / "o",
                case_index=bad,  # ty: ignore[invalid-argument-type]
            )


def test_row_vars_are_matched_by_json_value() -> None:
    case_vars = {"expected_case_id": "c-1", "packet_json": '{"a": 5.0, "b": [1, 2]}'}
    # Promptfoo 0.127.0 writes a JSON-valued var back in JavaScript's spelling.
    assert pf._vars_match(
        {"expected_case_id": "c-1", "packet_json": '{"a":5,"b":[1,2]}'}, case_vars
    )
    assert not pf._vars_match(
        {"expected_case_id": "c-1", "packet_json": '{"a":6,"b":[1,2]}'}, case_vars
    )
    assert not pf._vars_match({"expected_case_id": "c-2", "packet_json": '{"a":5}'}, case_vars)
    assert not pf._vars_match({"packet_json": '{"a": 5.0, "b": [1, 2]}'}, case_vars)
    assert not pf._vars_match(None, case_vars)


def _main_args(
    fake: Any,
    tmp_path: Path,
    *,
    model: str | None = None,
    config_path: Path | None = None,
    daily_budget_usd: str = "1.00",
) -> list[str]:
    args = [
        "--daily-budget-usd",
        daily_budget_usd,
        "--live",
        "--config",
        str(config_path or fake.config_path),
        "--output-json",
        str(tmp_path / "cli-out.json"),
    ]
    if model is not None:
        args.extend(["--model", model])
    return args


def test_cli_defaults_to_google_and_exits_zero_on_a_clean_run(
    funded_google_pool: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    pool = funded_google_pool
    fake = install_fake_promptfoo(tmp_path, config_path=pf.DEFAULT_LIVE_CONFIG)
    monkeypatch.setattr(pf, "_require_google_http_status", lambda: None)
    monkeypatch.setenv("PATH", f"{fake.bin_path.parent}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setattr(pf, "_utc_now", lambda: pool.now)
    assert (
        pf.main(
            _main_args(
                fake,
                tmp_path,
                config_path=pf.DEFAULT_LIVE_CONFIG,
                daily_budget_usd="2.50",
            )
        )
        == 0
    )
    printed = capsys.readouterr().out
    result = json.loads(printed)
    assert result["status"] == "OK"
    assert result["provider_id"] == "google:gemini-4-hydrogen"
    assert POOL_FIXTURE_GEMINI_KEY not in printed
    assert len(fake.evaluated_ranges()) == 40


def test_cli_exits_non_zero_when_the_suite_stops(
    funded_google_pool: Any,
    fake_promptfoo: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    pool, fake = funded_google_pool, fake_promptfoo
    monkeypatch.setenv("PATH", f"{fake.bin_path.parent}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setattr(pf, "_utc_now", lambda: pool.now)
    fake.behave(0, mode="http_429")
    assert pf.main(_main_args(fake, tmp_path, model=MODEL)) == 1
    assert json.loads(capsys.readouterr().out)["status"] == "STOPPED_PROVIDER_HTTP_429"


def test_cli_exits_two_on_a_refusal_and_prints_no_key(
    funded_google_pool: Any,
    fake_promptfoo: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    pool, fake = funded_google_pool, fake_promptfoo
    monkeypatch.setenv("PATH", f"{fake.bin_path.parent}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("GOOGLE_API_KEY", "another-key-value")
    assert pf.main(_main_args(fake, tmp_path, model=MODEL)) == 2
    captured = capsys.readouterr()
    assert "GOOGLE_API_KEY" in captured.err
    assert "another-key-value" not in captured.err + captured.out
    assert POOL_FIXTURE_GEMINI_KEY not in captured.err + captured.out
    _assert_nothing_was_spent(pool, fake)


def test_promptfoo_suite_honors_200_monthly_cap_soft_alert_and_transport_guard(
    funded_google_pool: Any,
    fake_promptfoo: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pool, fake = funded_google_pool, fake_promptfoo
    monkeypatch.setenv("TIER0_BANKED_API_POOL_MONTHLY_CAP_USD", "200.00")
    # Spend $165.00 (> legacy $25 cap, > 80% soft alert of $160.00, < $200.00 frontier cap).
    pool.ledger.adjust(amount_usd=Decimal("160.16"), reason="test: 82.5% util", now=pool.now)
    result = _run(pool, fake, tmp_path)
    assert result["status"] == "OK"
    assert result["pool_ledger"]["monthly_cap_usd"] == "200.00"
    assert result["pool_ledger"]["soft_alert_threshold_usd"] == "160.00"
    assert result["pool_ledger"]["soft_alert_triggered"] is True

    # Fail closed on omniroute-direct without OMNIROUTE_EMERGENCY_FALLBACK=false.
    monkeypatch.setenv("BANKED_API_TRANSPORT", "omniroute-direct")
    monkeypatch.delenv("OMNIROUTE_EMERGENCY_FALLBACK", raising=False)
    with pytest.raises(PermissionError, match="OMNIROUTE_EMERGENCY_FALLBACK=false"):
        _run(pool, fake, tmp_path)

    # Even with OMNIROUTE_EMERGENCY_FALLBACK=false, live Promptfoo refuses silent direct fallback.
    monkeypatch.setenv("OMNIROUTE_EMERGENCY_FALLBACK", "false")
    with pytest.raises(PermissionError, match="no silent direct fallback"):
        _run(pool, fake, tmp_path)
