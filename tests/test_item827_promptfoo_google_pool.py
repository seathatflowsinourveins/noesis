"""Google Promptfoo planning, refusal and offline environment contracts."""

from __future__ import annotations

import json
import os
import sys
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
import scripts.run_promptfoo_live as pf
import time_machine
import yaml
from evals.decimal_meter import DailyBudgetExceededError
from tests.item827_support import (
    FAKE_PROMPTFOO_DEFAULT_USAGE,
    FAKE_PROMPTFOO_MODEL,
    POOL_FIXTURE_GEMINI_KEY,
    install_fake_promptfoo,
    write_paid_google_suite,
)

pytestmark = pytest.mark.usefixtures("no_live_broker_access")

MODEL = FAKE_PROMPTFOO_MODEL


def _run(pool: Any, fake: Any, tmp_path: Path, **overrides: Any) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "daily_budget_usd": Decimal("1.00"),
        "offline": False,
        "dry_run": True,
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


def _assert_nothing_was_spent(pool: Any, fake: Any) -> None:
    """No promptfoo eval ran and the ledger holds nothing but what the fixture wrote."""
    assert fake.eval_invocations() == []
    assert pool.kinds() == ["opening"]


@time_machine.travel("2026-12-11T20:00:00+00:00", tick=False)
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


@time_machine.travel("2027-01-12T00:00:00+00:00", tick=False)
def test_from_12_january_the_tracked_google_config_exceeds_two_dollars() -> None:
    """Google then charges 1.25 times the input price for writing its cache."""
    suite = pf.load_paid_google_suite(pf.DEFAULT_LIVE_CONFIG, model=pf.DEFAULT_GOOGLE_MODEL_ID)
    assert suite.suite_worst_case_usd == Decimal("2.070658125")
    with pytest.raises(DailyBudgetExceededError, match="whole-suite worst case USD 2.070658125"):
        pf.run_promptfoo_suite(
            daily_budget_usd=Decimal("2.00"),
            offline=False,
            dry_run=True,
            provider="google",
            model=pf.DEFAULT_GOOGLE_MODEL_ID,
        )


def test_the_anthropic_config_is_kept_beside_the_google_default() -> None:
    assert pf.DEFAULT_LIVE_CONFIG.name == "promptfooconfig.live.yaml"
    assert pf.DEFAULT_ANTHROPIC_LIVE_CONFIG.name == "promptfooconfig.live.anthropic.yaml"
    anthropic = yaml.safe_load(pf.DEFAULT_ANTHROPIC_LIVE_CONFIG.read_text())
    assert [entry["id"] for entry in anthropic["providers"]] == [
        "anthropic:messages:claude-opus-5-6"
    ]
    google = yaml.safe_load(pf.DEFAULT_LIVE_CONFIG.read_text())
    # Grading is the same model-independent grader for both providers.
    assert google["defaultTest"]["assert"] == anthropic["defaultTest"]["assert"]
    assert google["tests"] == anthropic["tests"] == "file://cases.json"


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
    argv = _run(pool, fake, tmp_path)["command"]
    env = pf.build_promptfoo_subprocess_env()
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


def test_the_priced_bound_covers_the_prompt_promptfoo_renders(
    funded_google_pool: Any, fake_promptfoo: Any, tmp_path: Path
) -> None:
    pool, fake = funded_google_pool, fake_promptfoo
    result = _run(pool, fake, tmp_path)
    assert result["status"] == "DRY_RUN_OK"
    suite = pf.load_paid_google_suite(fake.config_path, model=MODEL)
    for case, bound in zip(suite.cases, suite.case_input_bound_bytes, strict=True):
        rendered = suite.prompt_template
        for name, value in case["vars"].items():
            rendered = rendered.replace("{{" + name + "}}", json.dumps(str(value))[1:-1])
        assert 0 < len(rendered.encode("utf-8")) <= bound
    _assert_nothing_was_spent(pool, fake)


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
def test_unknown_usage_is_not_zero(usage: Any) -> None:
    assert pf._google_row_usage(usage) is None


def test_thinking_tokens_are_counted_as_output() -> None:
    no_thinking = json.loads(json.dumps(FAKE_PROMPTFOO_DEFAULT_USAGE))
    no_thinking["completionDetails"]["reasoning"] = 0
    heavy_thinking = json.loads(json.dumps(FAKE_PROMPTFOO_DEFAULT_USAGE))
    heavy_thinking["completionDetails"]["reasoning"] = 400
    assert pf._google_row_usage(no_thinking) == (400, 40, 1100)
    assert pf._google_row_usage(heavy_thinking) == (400, 440, 1100)
    assert pf._google_row_usage(FAKE_PROMPTFOO_DEFAULT_USAGE) == (400, 70, 1100)


def test_thinking_only_output_is_known_usage() -> None:
    usage = {"prompt": 900, "completion": 0, "completionDetails": {"reasoning": 512}}
    assert pf._google_row_usage(usage) == (900, 512, 0)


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
                "providers": [{"id": "anthropic:messages:claude-opus-5-6", "config": {}}],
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
    ids=[
        "provider-config-api-key",
        "provider-config-api-host",
        "provider-config-api-base-url",
        "provider-config-passthrough",
        "provider-env-api-key",
        "top-level-env-api-host",
        "command-line-options-env-path",
        "evaluate-options-max-concurrency",
        "second-provider",
        "provider-id-non-contract-google",
        "provider-id-vertex",
        "default-test-remove-assert",
        "default-test-llm-rubric",
        "default-test-assert-provider",
        "default-test-options-provider",
        "prompt-file-reference",
        "multiple-inline-prompts",
        "inline-tests-not-file-reference",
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


def test_subprocess_environment_is_an_allowlist(
    funded_google_pool: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only PATH, HOME and fixed flags reach the offline process."""
    pool = funded_google_pool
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
    fake = install_fake_promptfoo(tmp_path / "offline", config_path=pf.DEFAULT_LIVE_CONFIG)
    assert (
        _run(
            pool, fake, tmp_path, offline=True, dry_run=False, config_path=pf.DEFAULT_OFFLINE_CONFIG
        )["status"]
        == "OK"
    )
    calls = fake.invocations()
    assert [call["argv"][0] for call in calls] == ["eval"]
    allowed = {
        "PATH",
        "HOME",
        "PROMPTFOO_DISABLE_TELEMETRY",
        "PROMPTFOO_DISABLE_UPDATE",
        "PROMPTFOO_DISABLE_ADAPTIVE_SCHEDULER",
        "DOTENV_PATH",
        "DOTENV_CONFIG_PATH",
    }
    # Check the exact process environment before the interpreter can add platform keys.
    assert set(pf.build_promptfoo_subprocess_env()) == allowed
    startup_keys = {"LC_CTYPE"}
    if sys.platform == "darwin":
        startup_keys.add("__CF_USER_TEXT_ENCODING")
    for call in calls:
        env = call["env"]
        assert set(env) - startup_keys == allowed
        assert env["PATH"] == os.environ["PATH"]
        assert env["HOME"] == os.environ["HOME"]
        # No `.env` file is loaded: both names promptfoo's loader reads point at the null device.
        assert env["DOTENV_PATH"] == os.devnull
        assert env["DOTENV_CONFIG_PATH"] == os.devnull
        assert not set(leaks.values()) & set(env.values())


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


def test_docstrings_and_help_name_the_pinned_version() -> None:
    assert pf.PINNED_PROMPTFOO_VERSION == "0.127.0"
    source = Path(pf.__file__).read_text()
    assert "0.126.0" not in source
    assert "0.127.0" in (pf.run_promptfoo_suite.__doc__ or "")


def test_run_refuses_a_suite_whose_worst_case_alone_passes_the_daily_budget(
    funded_google_pool: Any, fake_promptfoo: Any, tmp_path: Path
) -> None:
    pool, fake = funded_google_pool, fake_promptfoo
    with pytest.raises(DailyBudgetExceededError, match="whole-suite worst case"):
        _run(pool, fake, tmp_path, daily_budget_usd=Decimal("0.001"))
    _assert_nothing_was_spent(pool, fake)


def test_the_floor_variables_still_apply_when_an_operator_sets_them(
    funded_google_pool: Any,
    fake_promptfoo: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pool, fake = funded_google_pool, fake_promptfoo
    # Not required for Google: the fixture leaves them unset and the suite runs.
    assert _run(pool, fake, tmp_path / "unset")["status"] == "DRY_RUN_OK"
    lines_before = len(pool.lines())
    evals_before = len(fake.eval_invocations())
    monkeypatch.setenv("TIER0_BANKED_API_POOL_REMAINING_ABOVE_FLOOR_USD", "0.0001")
    with pytest.raises(DailyBudgetExceededError, match="remaining headroom"):
        _run(pool, fake, tmp_path)
    assert len(pool.lines()) == lines_before
    assert len(fake.eval_invocations()) == evals_before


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
        dry_run=False,
        config_path=pf.DEFAULT_OFFLINE_CONFIG,
        genai_meter_receipt_dir=receipt_dir,
    )
    assert result["status"] == "OK"
    assert result["genai_meter_receipt"]["written"] is False
    assert result["genai_meter_receipt"]["skipped_reason"] == "no_receipt_dir"
    assert list(tmp_path.rglob("genai_otel_meter_receipt*")) == []
    # An offline run is not a paid run: it holds no key and touches no ledger.
    assert [call["argv"][0] for call in fake.invocations()] == ["eval"]
    assert "GEMINI_API_KEY" not in fake.invocations()[0]["env"]
    assert pool.kinds() == ["opening"]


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
    assert "GOOGLE_HTTP_STATUS_UNAVAILABLE" in captured.err
    assert "another-key-value" not in captured.err + captured.out
    assert POOL_FIXTURE_GEMINI_KEY not in captured.err + captured.out
    _assert_nothing_was_spent(pool, fake)


def test_google_promptfoo_refuses_proxy_even_with_fallback_disabled(
    funded_google_pool: Any,
    fake_promptfoo: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pool, fake = funded_google_pool, fake_promptfoo
    # Fail closed on omniroute-direct without OMNIROUTE_EMERGENCY_FALLBACK=false.
    monkeypatch.setenv("BANKED_API_TRANSPORT", "omniroute-direct")
    monkeypatch.delenv("OMNIROUTE_EMERGENCY_FALLBACK", raising=False)
    with pytest.raises(PermissionError, match="OMNIROUTE_EMERGENCY_FALLBACK=false"):
        _run(pool, fake, tmp_path, dry_run=False)

    # Even with OMNIROUTE_EMERGENCY_FALLBACK=false, live Promptfoo refuses silent direct fallback.
    monkeypatch.setenv("OMNIROUTE_EMERGENCY_FALLBACK", "false")
    with pytest.raises(PermissionError, match="no silent direct fallback"):
        _run(pool, fake, tmp_path, dry_run=False)
    _assert_nothing_was_spent(pool, fake)
