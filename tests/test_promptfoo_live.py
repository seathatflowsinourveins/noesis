"""Offline passing & rejecting tests for evals/promptfoo_live/ and scripts/run_promptfoo_live.py."""

from __future__ import annotations

import json
import shutil
import subprocess
from collections.abc import Mapping
from decimal import Decimal
from pathlib import Path

import pytest
import yaml
from evals.decimal_meter import POOL_STATIC_HEADROOM_ENV, DailyBudgetExceededError
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from scripts.run_promptfoo_live import (
    DEFAULT_ANTHROPIC_LIVE_CONFIG,
    DEFAULT_LIVE_CONFIG,
    DEFAULT_OFFLINE_CONFIG,
    build_promptfoo_command,
    emit_promptfoo_telemetry,
    main,
    parse_promptfoo_output,
    resolve_live_mlflow_uri,
    run_promptfoo_suite,
)
from scripts.sota_upstream_convergence_gate import _strict_json_loads

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def _isolated_gate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(POOL_STATIC_HEADROOM_ENV, "10.00")


def test_promptfoo_live_assets_present_and_40_cases_well_formed(tmp_path: Path) -> None:
    assert DEFAULT_LIVE_CONFIG.is_file()
    assert DEFAULT_ANTHROPIC_LIVE_CONFIG.is_file()
    assert DEFAULT_OFFLINE_CONFIG.is_file()
    suite = DEFAULT_OFFLINE_CONFIG.parent
    offline = None
    for path in suite.glob("promptfooconfig*.yaml"):
        config = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert config["tests"] == "file://cases.json"
        (entry,) = config["providers"]
        provider = entry if isinstance(entry, str) else entry["id"]
        graders = [a["value"] for a in config["defaultTest"]["assert"]]
        assert graders, path
        if path == DEFAULT_OFFLINE_CONFIG:
            assert provider.startswith("file://")
            offline = suite / provider.removeprefix("file://")
        for ref in graders + ([provider] if provider.startswith("file://") else []):
            assert ref.startswith("file://"), path
            script = (suite / ref.removeprefix("file://")).resolve()
            assert script.parent == suite and script.is_file(), ref
            assert script.read_text(encoding="utf-8").strip(), ref

    cases_path = suite / "cases.json"
    cases = _strict_json_loads(cases_path.read_text(encoding="utf-8"))
    assert isinstance(cases, list) and len(cases) == 40

    def parse_packet(raw: str) -> dict:
        packet = _strict_json_loads(raw)
        if not isinstance(packet, dict) or not packet:
            raise ValueError("Expected a non-empty packet object")
        return packet

    for empty in ("", " ", "{}", "null", "[]", '{"category":"sec_dilution","x":NaN}'):
        with pytest.raises(ValueError):
            parse_packet(empty)
    expected_categories = {
        f"{prefix}-{i:02d}": category
        for prefix, category, count in (
            ("sec", "sec_dilution", 15),
            ("ref", "reflection_veto", 15),
            ("har", "harness_safety", 10),
        )
        for i in range(1, count + 1)
    }
    categories = {}
    packets = []
    for case in cases:
        variables = case["vars"]
        packet = parse_packet(variables["packet_json"])
        case_id = packet.pop("case_id")
        assert variables["expected_case_id"] == case_id
        categories[case_id] = packet["category"]
        assert packet not in packets, f"Duplicate packet content for {case_id}"
        packets.append(packet)
    assert categories == expected_categories

    # Verify the labels against the committed offline rules without duplicating them here.
    assert offline is not None
    node = shutil.which("node")
    assert node
    driver = """
        const provider = new (require(process.argv[1]))();
        Promise.all(require(process.argv[2]).map(async ({vars}) => {
          const result = await provider.callApi("Packet: " + vars.packet_json);
          return JSON.parse(result.output).verdict;
        })).then(values => console.log(JSON.stringify(values)));
    """
    verdicts = subprocess.check_output(
        [node, "-e", driver, str(offline), str(cases_path)], timeout=15
    )
    assert [case["vars"]["expected_verdict"] for case in cases] == json.loads(verdicts)

    # Exercise the committed offline provider. No new live cases or paid calls.
    admitted = next(
        parse_packet(case["vars"]["packet_json"])
        for case in cases
        if case["vars"]["expected_case_id"] == "ref-01"
    )
    bad = []
    for metric in ("pbo", "dsr", "spa_p"):
        missing = admitted.copy()
        del missing[metric]
        bad.append(missing)
        for invalid in (None, False, True, str(admitted[metric]), -0.01, 1.01):
            bad.append({**admitted, metric: invalid})
    invalid_cases = tmp_path / "invalid-probabilities.json"
    invalid_cases.write_text(
        json.dumps([{"vars": {"packet_json": json.dumps(packet)}} for packet in bad]),
        encoding="utf-8",
    )
    vetoes = subprocess.check_output(
        [node, "-e", driver, str(offline), str(invalid_cases)], timeout=15
    )
    assert json.loads(vetoes) == ["VETO_FALSE_PROMOTION"] * len(bad)


def test_promptfoo_refuses_live_anthropic_and_checks_offline_budget_and_mlflow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import scripts.run_promptfoo_live as runner

    monkeypatch.setenv(POOL_STATIC_HEADROOM_ENV, "10")
    monkeypatch.setattr(
        runner.subprocess, "run", lambda *a, **kw: pytest.fail("unfunded subprocess")
    )
    with pytest.raises(PermissionError):
        run_promptfoo_suite(
            offline=False,
            daily_budget_usd=Decimal(10),
            config_path=_write_mini_suite(tmp_path / "s", num_cases=1),
            model="claude-opus-5-6",
            promptfoo_bin="mock",
            mlflow_uri="http://127.0.0.1:9",
        )

    def dry_run(model: str) -> dict[str, object]:
        return run_promptfoo_suite(
            offline=False,
            dry_run=True,
            daily_budget_usd=Decimal(10),
            config_path=_write_mini_suite(tmp_path / model, num_cases=1, model=model),
            model=model,
        )

    # Config and model always match here, so only the preflight allowlist can refuse a run.
    for model in ("claude-opus-5-6", "claude-sonnet-5-6", "claude-haiku-5-5"):
        assert dry_run(model)["status"] == "DRY_RUN_OK"
    for model in ("claude-opus-5-5", "claude-sonnet-5-5"):
        with pytest.raises(ValueError, match="mismatched Promptfoo model id"):
            dry_run(model)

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
        model="claude-opus-5-6",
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
        model="claude-opus-5-6",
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


def _write_fake_promptfoo_bin(
    script_path: Path,
    payload: Mapping[str, object] | None,
    *,
    write_output: bool = True,
) -> Path:
    body = [
        "#!/usr/bin/env python3",
        "import json, sys",
        "from pathlib import Path",
        "out_idx = sys.argv.index('-o') + 1",
        "out_path = Path(sys.argv[out_idx])",
    ]
    if write_output and payload is not None:
        body.append(f"out_path.write_text({json.dumps(json.dumps(payload))}, encoding='utf-8')")
    script_path.write_text("\n".join(body) + "\n", encoding="utf-8")
    script_path.chmod(0o755)
    return script_path


def _write_mini_suite(
    suite_dir: Path,
    *,
    num_cases: int = 3,
    max_tokens: int = 512,
    model: str = "claude-opus-5-6",
) -> Path:
    suite_dir.mkdir(parents=True, exist_ok=True)
    cases = [
        {"description": f"case-{i}", "vars": {"packet_json": json.dumps({"case_id": f"c-{i}"})}}
        for i in range(num_cases)
    ]
    (suite_dir / "cases.json").write_text(json.dumps(cases), encoding="utf-8")
    cfg = suite_dir / "promptfooconfig.live.yaml"
    cfg.write_text(
        "description: mini\nprompts:\n  - 'Packet: {{packet_json}}'\n"
        f"providers:\n  - id: anthropic:messages:{model}\n"
        f"    config:\n      max_tokens: {max_tokens}\n      temperature: 0\n"
        f"tests: file://cases.json\n",
        encoding="utf-8",
    )
    return cfg


def test_promptfoo_fail_closed_empty_rows_and_cli_nonzero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _write_mini_suite(tmp_path / "suite_empty", num_cases=2)
    fake_bin = _write_fake_promptfoo_bin(
        tmp_path / "fake_pf_empty.py", {"results": {"results": []}}
    )
    out_path = tmp_path / "empty_out.json"
    res = run_promptfoo_suite(
        daily_budget_usd=Decimal("1.00"),
        offline=True,
        config_path=DEFAULT_OFFLINE_CONFIG,
        output_json_path=out_path,
        promptfoo_bin=str(fake_bin),
    )
    assert res["status"] == "MALFORMED_OUTPUT"
    assert res["status"] != "OK"
    assert res["summary"]["total_cases"] == 0
    assert res["summary"]["output_valid"] is False

    monkeypatch.setattr("scripts.run_promptfoo_live.shutil.which", lambda _name: str(fake_bin))
    rc = main(
        [
            "--daily-budget-usd",
            "1.00",
            "--live",
            "--config",
            str(cfg),
            "--output-json",
            str(tmp_path / "empty_cli_out.json"),
        ]
    )
    assert rc != 0


def test_promptfoo_fail_closed_stale_file_and_wrong_case_count(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _write_mini_suite(tmp_path / "suite_mismatch", num_cases=3)
    stale_out = tmp_path / "stale_out.json"
    stale_out.write_text(
        json.dumps(
            {
                "results": {
                    "results": [
                        {
                            "success": True,
                            "response": {"tokenUsage": {"prompt": 10, "completion": 5}},
                        }
                    ]
                    * 3
                }
            }
        ),
        encoding="utf-8",
    )
    # Fake binary exits 0 without writing output -> stale file MUST be unlinked, never reused!
    noop_bin = _write_fake_promptfoo_bin(tmp_path / "fake_pf_noop.py", None, write_output=False)
    with pytest.raises(RuntimeError, match="Promptfoo invocation failed"):
        run_promptfoo_suite(
            daily_budget_usd=Decimal("1.00"),
            offline=True,
            config_path=DEFAULT_OFFLINE_CONFIG,
            output_json_path=stale_out,
            promptfoo_bin=str(noop_bin),
        )
    assert not stale_out.exists()

    # Wrong case count (1 row written when 3 cases expected) -> CASE_COUNT_MISMATCH + non-zero CLI.
    short_bin = _write_fake_promptfoo_bin(
        tmp_path / "fake_pf_short.py",
        {
            "results": {
                "results": [
                    {
                        "success": True,
                        "response": {"tokenUsage": {"prompt": 100, "completion": 20}},
                    }
                ]
            }
        },
    )
    res = run_promptfoo_suite(
        daily_budget_usd=Decimal("1.00"),
        offline=True,
        config_path=DEFAULT_OFFLINE_CONFIG,
        output_json_path=tmp_path / "short_out.json",
        promptfoo_bin=str(short_bin),
    )
    assert res["status"] == "CASE_COUNT_MISMATCH"
    assert res["output_receipt"]["expected_cases"] == 40
    assert res["output_receipt"]["total_cases"] == 1
    assert res["output_receipt"]["case_count_matches"] is False

    monkeypatch.setattr("scripts.run_promptfoo_live.shutil.which", lambda _name: str(short_bin))
    assert (
        main(
            [
                "--daily-budget-usd",
                "1.00",
                "--live",
                "--config",
                str(cfg),
                "--output-json",
                str(tmp_path / "short_cli_out.json"),
            ]
        )
        != 0
    )


def test_promptfoo_missing_token_usage_emits_unmeasured() -> None:
    raw_missing_usage = {
        "results": {
            "results": [
                {"success": True, "response": {"output": "ok"}},
                {"success": True, "response": {}},
            ]
        }
    }
    summary = parse_promptfoo_output(
        raw_missing_usage,
        provider="anthropic",
        model="claude-opus-5-6",
        daily_budget_usd=Decimal("1.00"),
        expected_cases=2,
    )
    assert summary["total_cases"] == 2
    assert summary["missing_usage_rows"] == 2
    assert summary["telemetry"]["usage_measured"] is False
    assert summary["telemetry"]["usage_status"] == "UNMEASURED"
    assert summary["telemetry"]["estimated_total_cost_usd"] is None
    assert summary["telemetry"]["total_input_tokens"] is None

    exporter = InMemorySpanExporter()
    emit_promptfoo_telemetry(
        summary,
        provider="anthropic",
        model="claude-opus-5-6",
        mlflow_uri="http://127.0.0.1:5000",
        emit_live=False,
        span_exporter=exporter,
    )
    attrs = dict(exporter.get_finished_spans()[0].attributes or {})
    assert attrs["noesis.usage_status"] == "UNMEASURED"
    assert attrs["noesis.usage_measured"] is False
    assert "gen_ai.usage.input_tokens" not in attrs
    assert "gen_ai.cost.usd" not in attrs


def test_promptfoo_missing_cases_json_fails_closed(tmp_path: Path) -> None:
    suite_dir = tmp_path / "no_cases"
    suite_dir.mkdir()
    cfg = suite_dir / "promptfooconfig.live.yaml"
    cfg.write_text(
        "description: missing-cases\nproviders:\n  - id: anthropic:messages:claude-opus-5-6\n"
        "    config:\n      max_tokens: 512\ntests: file://cases.json\n",
        encoding="utf-8",
    )
    with pytest.raises(FileNotFoundError, match="cases.json"):
        run_promptfoo_suite(
            daily_budget_usd=Decimal("2.00"),
            offline=True,
            dry_run=True,
            config_path=cfg,
        )
    assert main(["--daily-budget-usd", "2.00", "--dry-run", "--config", str(cfg)]) == 2


def test_promptfoo_passing_control_receipt_and_512_max_tokens_budget_bound(tmp_path: Path) -> None:
    import hashlib

    # Bound all rendered text cold and reserve the full output allowance (4096 since W44B).
    dry = run_promptfoo_suite(
        daily_budget_usd=Decimal("5.00"),
        offline=False,
        dry_run=True,
        config_path=DEFAULT_ANTHROPIC_LIVE_CONFIG,
    )
    assert dry["max_tokens_per_case"] == 4096
    assert dry["projected_max_output_tokens"] == 40 * 4096
    assert dry["projected_input_tokens"] >= 136011
    assert (
        Decimal(dry["projected_worst_case_usd"])
        == (dry["projected_input_tokens"] * Decimal("5") + (40 * 4096) * Decimal("20")) / 1_000_000
    )
    with pytest.raises(DailyBudgetExceededError):
        run_promptfoo_suite(
            daily_budget_usd=Decimal("1.00"),
            offline=False,
            dry_run=True,
            config_path=DEFAULT_ANTHROPIC_LIVE_CONFIG,
        )

    payload = {
        "results": {
            "results": [
                {
                    "success": True,
                    "response": {"tokenUsage": {"prompt": 200, "completion": 50, "cached": 100}},
                },
                {
                    "success": True,
                    "response": {"tokenUsage": {"prompt": 180, "completion": 40, "cached": 80}},
                },
            ]
        }
    }
    payload["results"]["results"] *= 20
    ok_bin = _write_fake_promptfoo_bin(tmp_path / "fake_pf_ok.py", payload)
    out_file = tmp_path / "fresh_ok_out.json"
    res = run_promptfoo_suite(
        daily_budget_usd=Decimal("1.00"),
        offline=True,
        config_path=DEFAULT_OFFLINE_CONFIG,
        output_json_path=out_file,
        promptfoo_bin=str(ok_bin),
    )
    assert res["status"] == "OK"
    assert res["max_tokens_per_case"] > 0
    assert res["projected_max_output_tokens"] == 40 * res["max_tokens_per_case"]
    receipt = res["output_receipt"]
    assert receipt["expected_cases"] == 40
    assert receipt["total_cases"] == 40
    assert receipt["case_count_matches"] is True
    assert receipt["freshly_created"] is True
    assert receipt["output_sha256"] == hashlib.sha256(out_file.read_bytes()).hexdigest()
    assert isinstance(receipt["output_mtime_epoch"], float)
    assert receipt["output_mtime_utc"].endswith("+00:00")
    assert res["summary"]["telemetry"]["usage_measured"] is True
    assert res["summary"]["telemetry"]["usage_status"] == "MEASURED"


def test_promptfoo_live_config_ephemeral_cache_and_completion_details_parsing() -> None:
    """Gap 1A: static >=1,050-token system block + completionDetails without double-counting."""
    from evals.decimal_meter import count_tokens_o200k

    # The Anthropic live config: since Item 827 the default live config is the Google one.
    config_text = DEFAULT_ANTHROPIC_LIVE_CONFIG.read_text(encoding="utf-8")
    cfg_doc = yaml.safe_load(config_text)
    assert "Promptfoo 0.127.0" in cfg_doc["description"]
    provider_cfg = cfg_doc["providers"][0]["config"]
    # The launcher rejects this unsupported option. Keep the SDK retry exposure explicit.
    assert "maxRetries" not in provider_cfg
    assert "maxRetries" in config_text and "SDK" in config_text
    assert "temperature" not in provider_cfg
    assert provider_cfg["cache_control"] == {"type": "ephemeral"}

    messages = json.loads(cfg_doc["prompts"][0])
    assert len(messages) == 2
    sys_msg, user_msg = messages
    assert sys_msg["role"] == "system"
    assert sys_msg["content"][0]["cache_control"] == {"type": "ephemeral"}
    assert count_tokens_o200k(sys_msg["content"][0]["text"]) >= 1050
    assert user_msg == {"role": "user", "content": "Packet: {{packet_json}}"}

    # Promptfoo 0.126.0 format: usage.prompt == uncached + cache_read + cache_create.
    raw_pf = {
        "results": {
            "results": [
                {
                    "success": True,
                    "response": {
                        "tokenUsage": {
                            "prompt": 1300,
                            "completion": 45,
                            "cached": 0,
                            "completionDetails": {
                                "cacheCreationInputTokens": 1200,
                                "cacheReadInputTokens": 0,
                            },
                        }
                    },
                },
                *[
                    {
                        "success": True,
                        "response": {
                            "tokenUsage": {
                                "prompt": 1300,
                                "completion": 45,
                                "cached": 0,
                                "completionDetails": {
                                    "cacheCreationInputTokens": 0,
                                    "cacheReadInputTokens": 1200,
                                },
                            }
                        },
                    }
                    for _ in range(9)
                ],
            ]
        }
    }
    summary = parse_promptfoo_output(
        raw_pf,
        provider="anthropic",
        model="claude-opus-5-6",
        daily_budget_usd=Decimal("1.00"),
        expected_cases=10,
    )
    tel = summary["telemetry"]
    assert tel["cache_ttl"] == "5m"
    assert tel["total_input_tokens"] == 13_000
    assert tel["uncached_input_tokens"] == 1_000
    assert tel["cache_creation_input_tokens"] == 1_200
    assert tel["cache_read_input_tokens"] == 10_800
    assert Decimal(str(tel["cache_read_ratio"])) >= Decimal("0.80")
    assert tel["prefix_drift_alert"] is False

    # Raw Anthropic usage (input_tokens without Promptfoo's allInputTokens prompt) is preserved.
    raw_anth = {
        "results": {
            "results": [
                {
                    "success": True,
                    "response": {
                        "tokenUsage": {
                            "input_tokens": 100,
                            "output_tokens": 40,
                            "cache_read_input_tokens": 1100,
                            "cache_creation_input_tokens": 0,
                        }
                    },
                }
            ]
        }
    }
    anth_summary = parse_promptfoo_output(
        raw_anth,
        provider="anthropic",
        model="claude-opus-5-6",
        daily_budget_usd=Decimal("1.00"),
        expected_cases=1,
    )
    anth_tel = anth_summary["telemetry"]
    assert anth_tel["uncached_input_tokens"] == 100
    assert anth_tel["cache_read_input_tokens"] == 1100
    assert anth_tel["total_input_tokens"] == 1200
    assert anth_tel["prefix_drift_alert"] is False


def test_w44b_neon_budget3072_and_anthropic_4096_and_flash38_retired(
    tmp_path: Path,
) -> None:
    """W44B: neon budget3072 (5120/3072), anthropic 4096, flash38 retired, tight headroom fail."""
    import scripts.run_promptfoo_live as pf
    import yaml

    assert not (
        REPO_ROOT / "evals" / "promptfoo_live" / "promptfooconfig.live.flash38.yaml"
    ).exists()

    anth_doc = yaml.safe_load(pf.DEFAULT_ANTHROPIC_LIVE_CONFIG.read_text(encoding="utf-8"))
    assert anth_doc["providers"][0]["config"]["max_tokens"] == 4096

    suite = pf.load_paid_google_suite(
        pf.FRONTIER_NEON_BUDGET3072_LIVE_CONFIG,
        model="gemini-4-neon",
    )
    assert len(suite.cases) == 40
    assert suite.provider_id == "google:gemini-4-neon"
    assert suite.max_output_tokens == 5120

    # Tight thinkingBudget leaving < 2048 visible tokens on gemini-4-neon MUST fail closed.
    bad_cfg = tmp_path / "tight_neon.yaml"
    cases_dst = tmp_path / "cases.json"
    cases_dst.write_text(
        (REPO_ROOT / "evals" / "promptfoo_live" / "cases.json").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    bad_doc = yaml.safe_load(pf.FRONTIER_NEON_BUDGET3072_LIVE_CONFIG.read_text(encoding="utf-8"))
    bad_doc["providers"][0]["config"]["generationConfig"]["maxOutputTokens"] = 4096
    bad_doc["providers"][0]["config"]["generationConfig"]["thinkingConfig"] = {
        "thinkingBudget": 3072
    }
    bad_cfg.write_text(yaml.safe_dump(bad_doc), encoding="utf-8")
    with pytest.raises(ValueError, match="visible tokens"):
        pf.load_paid_google_suite(bad_cfg, model="gemini-4-neon")

    # R1 P0 #3 regression: combining mutually exclusive thinkingLevel + thinkingBudget MUST fail.
    both_cfg = tmp_path / "both_thinking.yaml"
    both_doc = yaml.safe_load(pf.FRONTIER_NEON_BUDGET3072_LIVE_CONFIG.read_text(encoding="utf-8"))
    both_doc["providers"][0]["config"]["generationConfig"]["thinkingConfig"] = {
        "thinkingLevel": "LOW",
        "thinkingBudget": 3072,
    }
    both_cfg.write_text(yaml.safe_dump(both_doc), encoding="utf-8")
    with pytest.raises(ValueError, match="cannot combine both"):
        pf.load_paid_google_suite(both_cfg, model="gemini-4-neon")


def test_w44b_promptfoo_omniroute_direct_env_and_auto_fable_rejection(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """W44B: opt-in explicit-slug omniroute-direct env injection, fail-closed keys & model guard."""
    import scripts.run_promptfoo_live as pf

    anth_env = pf.build_promptfoo_subprocess_env(
        provider="anthropic",
        api_key="dummy",
        parent_env={},
        omniroute_base_url="http://127.0.0.1:20128/v1",
    )
    # R1 P0 #2 regression: trailing /v1 stripped on ANTHROPIC_BASE_URL to prevent /v1/v1/messages.
    assert anth_env["ANTHROPIC_BASE_URL"] == "http://127.0.0.1:20128"
    assert anth_env["OMNIROUTE_EMERGENCY_FALLBACK"] == "false"

    # R1 P0 #2 regression: parent_env OMNIROUTE_EMERGENCY_FALLBACK=true or OAuth fail closed.
    with pytest.raises(PermissionError, match="OMNIROUTE_EMERGENCY_FALLBACK=false"):
        pf.build_promptfoo_subprocess_env(
            provider="anthropic",
            api_key="dummy",
            parent_env={"OMNIROUTE_EMERGENCY_FALLBACK": "true"},
            omniroute_base_url="http://127.0.0.1:20128",
        )
    with pytest.raises(PermissionError, match="OMNIROUTE_USE_OAUTH"):
        pf.build_promptfoo_subprocess_env(
            provider="anthropic",
            api_key="dummy",
            parent_env={"OMNIROUTE_USE_OAUTH": "true"},
            omniroute_base_url="http://127.0.0.1:20128",
        )

    oai_env = pf.build_promptfoo_subprocess_env(
        provider="openai",
        api_key="dummy",
        parent_env={},
        omniroute_base_url="http://127.0.0.1:20128",
    )
    assert oai_env["OPENAI_BASE_URL"] == "http://127.0.0.1:20128/v1"

    with pytest.raises(PermissionError, match="restricted to anthropic/openai"):
        pf.build_promptfoo_subprocess_env(
            provider="google",
            api_key="dummy",
            parent_env={},
            omniroute_base_url="http://127.0.0.1:20128",
        )

    # R1 P1 #4 regression: colon/slash/whitespace/legacy/prefixed-combo slugs fail closed.
    monkeypatch.setenv("BANKED_API_TRANSPORT", "omniroute-direct")
    monkeypatch.setenv("OMNIROUTE_EMERGENCY_FALLBACK", "false")
    for forbidden_model in (
        "auto/best-reasoning",
        "sota-workhorse-auto",
        "anthropic/sota-workhorse-auto",
        "combo:sota-workhorse-auto",
        "anthropic:messages:gpt-6.2-astra",
        "claude-fable-5-2",
        "gemini-3.8-flash",
        "gpt-6.2-astra",
        "   ",
    ):
        with pytest.raises(PermissionError):
            pf.run_promptfoo_suite(
                daily_budget_usd=Decimal("5.00"),
                offline=False,
                dry_run=True,
                provider="anthropic",
                model=forbidden_model,
            )

    # R1 P0 #1 regression: omniroute-direct refuses direct ANTHROPIC_API_KEY fallback when
    # OMNIROUTE_API_KEY / OMNIROUTE_MASTER_API_KEY are unset.
    monkeypatch.delenv("OMNIROUTE_API_KEY", raising=False)
    monkeypatch.delenv("OMNIROUTE_MASTER_API_KEY", raising=False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "dummy")
    monkeypatch.setenv("TIER0_BANKED_API_POOL_REMAINING_ABOVE_FLOOR_USD", "50.00")
    with pytest.raises(PermissionError, match="omniroute-direct"):
        pf.run_promptfoo_suite(
            daily_budget_usd=Decimal("10.00"),
            offline=False,
            dry_run=False,
            provider="anthropic",
            model="claude-opus-5-6",
            output_json_path=tmp_path / "out.json",
        )


def test_w44b_catalyst_research_eval_zero_auto_slugs() -> None:
    """W44B: catalyst_research_eval.py uses explicit frontier model slugs, zero auto/*."""
    src = (REPO_ROOT / "evals" / "catalyst_research_eval.py").read_text(encoding="utf-8")
    assert "auto/best-reasoning" not in src


def test_w45c_edgar_neon_5120_thinking_budget_and_promptfoo_live_configs_hardened() -> None:
    """W45C: EDGAR rejects Neon 1024/tight budget, emits XOR thinking_budget=3072 at 5120."""
    import evals.edgar_catalyst_workflow as wf
    import scripts.run_promptfoo_live as pf

    # 1. EDGAR systemd unit carries starvation-proof 5120/3072.
    unit_text = (
        REPO_ROOT / "docker" / "systemd" / "tier0-sota-pydantic-dbos-edgar.service"
    ).read_text(encoding="utf-8")
    assert "max_output_tokens=5120, thinking_budget=3072" in unit_text

    # 2. EDGAR fails closed on gemini-4-neon at starvation-prone 1024 or tight 3072/4096.
    with pytest.raises(ValueError, match="4096"):
        wf.build_submit_model_settings(
            wf.WorkflowRunConfig(
                daily_budget_usd=Decimal("20.00"),
                provider="google",
                model="gemini-4-neon",
                max_output_tokens=1024,
            )
        )
    with pytest.raises(ValueError, match="2048"):
        wf.build_submit_model_settings(
            wf.WorkflowRunConfig(
                daily_budget_usd=Decimal("20.00"),
                provider="google",
                model="gemini-4-neon",
                max_output_tokens=4096,
                thinking_budget=3072,
            )
        )

    # 3. EDGAR gemini-4-neon at 5120 emits strictly XOR thinking_budget=3072 (no thinking_level);
    # 4096 without explicit thinking_budget emits XOR thinking_level=LOW (no starvation failure).
    settings = wf.build_submit_model_settings(
        wf.WorkflowRunConfig(
            daily_budget_usd=Decimal("20.00"),
            provider="google",
            model="gemini-4-neon",
            max_output_tokens=5120,
            thinking_budget=3072,
        )
    )
    assert settings["max_tokens"] == 5120
    assert settings["google_thinking_config"] == {
        "thinking_budget": 3072,
        "include_thoughts": False,
    }
    assert "thinking_level" not in settings["google_thinking_config"]

    settings_4096 = wf.build_submit_model_settings(
        wf.WorkflowRunConfig(
            daily_budget_usd=Decimal("20.00"),
            provider="google",
            model="gemini-4-neon",
            max_output_tokens=4096,
        )
    )
    assert settings_4096["max_tokens"] == 4096
    assert settings_4096["google_thinking_config"] == {
        "thinking_level": "LOW",
        "include_thoughts": False,
    }
    assert "thinking_budget" not in settings_4096["google_thinking_config"]

    # Non-Google providers fail closed when Google-only thinking_budget is passed.
    with pytest.raises(ValueError, match="provider='google'"):
        wf.build_submit_model_settings(
            wf.WorkflowRunConfig(
                daily_budget_usd=Decimal("20.00"),
                provider="anthropic",
                model="claude-opus-5-6",
                max_output_tokens=4096,
                thinking_budget=3072,
            )
        )

    # 4. Both live Promptfoo Google suites carry 5120 / thinkingBudget=3072.
    live_h = pf.load_paid_google_suite(pf.DEFAULT_LIVE_CONFIG, model="gemini-4-hydrogen")
    live_n = pf.load_paid_google_suite(pf.FRONTIER_NEON_LIVE_CONFIG, model="gemini-4-neon")
    assert live_h.max_output_tokens == 5120
    assert live_n.max_output_tokens == 5120
