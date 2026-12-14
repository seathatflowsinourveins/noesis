"""Item 827: what the shared fixtures of the two funded Google jobs are built from.

`tests/conftest.py` holds the fixtures themselves (`funded_google_pool`, `fake_promptfoo`). This
module holds their parts, so a test module can import the same constants and builders.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

# Every refusal test starts from a state in which the job WOULD run: an opened pool ledger, the
# pool label, a dummy key and none of the variables that would select another key. A test then
# breaks exactly one thing, so it cannot pass because some earlier refusal fired first.

POOL_FIXTURE_LABEL = "TEST-G01"
POOL_FIXTURE_OPENING_USD = "4.84"
POOL_FIXTURE_GEMINI_KEY = "test-gemini-key-not-real"
POOL_FIXTURE_FORBIDDEN_ENV = (
    "GOOGLE_API_KEY",
    "PALM_API_KEY",
    "VERTEX_API_KEY",
    "GOOGLE_GENAI_USE_VERTEXAI",
)
POOL_FIXTURE_FLOOR_ENV = (
    "TIER0_BANKED_API_POOL_METERED_BALANCE_USD",
    "TIER0_BANKED_API_POOL_METERED_BALANCE_AS_OF_UTC",
    "TIER0_BANKED_API_POOL_REMAINING_ABOVE_FLOOR_USD",
)


@dataclass
class FundedGooglePool:
    """What ``funded_google_pool`` yields: the opened ledger and the clock it was opened at."""

    ledger: Any
    data_root: Path
    label: str
    now: Any

    def lines(self) -> list[dict[str, Any]]:
        return [json.loads(line) for line in self.ledger.path.read_text().splitlines()]

    def kinds(self) -> list[str]:
        return [str(line["kind"]) for line in self.lines()]


# A stand-in for the promptfoo 0.127.0 CLI. It answers `--version`, honours `--filter-range`,
# logs every invocation with its argv, environment and working directory, and writes one result
# row per selected case. The rows have the shape the real 0.127.0 google provider produced
# against a loopback stub (success, graded failure, a 429 and a 402), so the runner is tested
# against real row text, not a guess at it.
_FAKE_PROMPTFOO_SOURCE = r"""
import json, os, sys, time
from pathlib import Path

here = Path(__file__)
control = json.loads(here.with_suffix(".control.json").read_text())
argv = sys.argv[1:]
with here.with_suffix(".invocations.jsonl").open("a") as fh:
    fh.write(json.dumps({"argv": argv, "env": dict(os.environ), "cwd": os.getcwd()}) + "\n")
if argv == ["--version"]:
    print(control.get("version", "0.127.0"))
    sys.exit(0)
out_path = Path(argv[argv.index("-o") + 1])
if "--filter-range" in argv:
    start, end = (int(part) for part in argv[argv.index("--filter-range") + 1].split(":"))
else:
    start, end = 0, len(control["cases"])
cases = control["cases"][start:end]
model = control["model"]
rows, exit_code = [], 0
for offset, case in enumerate(cases):
    behaviour = control.get("behaviours", {}).get(str(start + offset), {})
    mode = behaviour.get("mode", "ok")
    case_vars = case["vars"]
    rendered = control["prompt_template"]
    for name, value in case_vars.items():
        rendered = rendered.replace("{{" + name + "}}", json.dumps(str(value))[1:-1])
    row = {
        "id": f"row-{start + offset}", "promptIdx": 0, "testIdx": offset, "latencyMs": 2,
        "namedScores": {}, "prompt": {"raw": rendered, "label": "fake"},
        "provider": {"id": behaviour.get("provider_id", control["provider_id"]), "label": ""},
        "testCase": dict(case), "vars": behaviour.get("row_vars", case_vars), "metadata": {},
    }
    if mode == "sleep":
        time.sleep(float(behaviour["seconds"]))
    if mode in ("http_429", "http_402", "http_500"):
        no_candidates = "Error: No candidates returned in API response.\n\nGot response: "
        error = {
            "http_429": "API call error: HttpRateLimitError: Rate limit exceeded: "
            "HTTP 429 Too Many Requests",
            "http_402": no_candidates
            + '{"error":{"code":402,"message":"billing","status":"RESOURCE_EXHAUSTED"}}',
            "http_500": no_candidates
            + '{"error":{"code":500,"message":"backend","status":"INTERNAL"}}',
        }[mode]
        row.update(success=False, score=0, failureReason=2, error=error, gradingResult=None,
                   cost=0, response={"error": error})
        exit_code = 100
    else:
        usage = behaviour.get("usage", control["usage"])
        response = {
            "output": json.dumps({"case_id": case_vars.get("expected_case_id")}),
            "tokenUsage": usage, "cost": 0.000328, "cached": behaviour.get("cached", False),
            "raw": {"modelVersion": behaviour.get("model_version", model),
                    "usageMetadata": {"serviceTier": behaviour.get("service_tier", "standard")}},
            "metadata": {"serviceTier": behaviour.get("service_tier", "standard")},
        }
        if behaviour.get("drop_raw"):
            response.pop("raw")
        passed = mode != "assert_fail"
        row.update(success=passed, score=1 if passed else 0, failureReason=0 if passed else 1,
                   gradingResult={"pass": passed}, cost=0.000328, response=response)
        if not passed:
            row["error"] = "mismatch got=... expected_verdict=..."
            exit_code = 100
    rows.append(row)
    if mode == "two_rows":
        rows.append(dict(row, id="row-extra"))
    if mode == "no_rows":
        rows.clear()
last = control.get("behaviours", {}).get(str(start), {})
if last.get("mode") == "no_output":
    sys.exit(int(last.get("exit", 0)))
if last.get("mode") == "malformed_output":
    out_path.write_text("{not json", encoding="utf-8")
    sys.exit(0)
out_path.write_text(json.dumps({
    "evalId": "fake", "results": {"version": 3, "prompts": [], "results": rows, "stats": {}},
    "config": {}, "shareableUrl": None,
    "metadata": {"promptfooVersion": control.get("version", "0.127.0")},
}), encoding="utf-8")
sys.exit(int(last.get("exit", exit_code)))
"""

# What the real google provider reported for one request: `prompt` includes the cached tokens,
# and thinking tokens are in `completionDetails.reasoning`, not in `completion`.
FAKE_PROMPTFOO_DEFAULT_USAGE: dict[str, Any] = {
    "prompt": 1500,
    "completion": 40,
    "cached": 1100,
    "total": 1570,
    "numRequests": 1,
    "completionDetails": {
        "reasoning": 30,
        "acceptedPrediction": 0,
        "rejectedPrediction": 0,
        "cacheReadInputTokens": 0,
        "cacheCreationInputTokens": 0,
    },
}


@dataclass
class FakePromptfoo:
    """What ``fake_promptfoo`` yields: the binary, the suite it serves and its invocation log."""

    bin_path: Path
    config_path: Path
    cases: list[dict[str, Any]]
    control: dict[str, Any]

    def _write_control(self) -> None:
        self.bin_path.with_suffix(".control.json").write_text(json.dumps(self.control))

    def behave(self, index: int, **behaviour: Any) -> None:
        """Set what the binary does for the case at ``index`` (default: a passing row)."""
        self.control.setdefault("behaviours", {})[str(index)] = behaviour
        self._write_control()

    def set_version(self, version: str) -> None:
        self.control["version"] = version
        self._write_control()

    def invocations(self) -> list[dict[str, Any]]:
        log = self.bin_path.with_suffix(".invocations.jsonl")
        if not log.is_file():
            return []
        return [json.loads(line) for line in log.read_text().splitlines()]

    def eval_invocations(self) -> list[dict[str, Any]]:
        return [call for call in self.invocations() if call["argv"][:1] == ["eval"]]

    def evaluated_ranges(self) -> list[str]:
        return [
            call["argv"][call["argv"].index("--filter-range") + 1]
            for call in self.eval_invocations()
        ]


FAKE_PROMPTFOO_MODEL = "gemini-3.5-flash-lite"
FAKE_PROMPTFOO_PROMPT = (
    '[{"role": "system", "content": "Classify the packet."},'
    ' {"role": "user", "content": "Packet: {{packet_json}}"}]'
)


def write_paid_google_suite(
    suite_dir: Path,
    *,
    num_cases: int = 3,
    provider_config: Any = None,
    extra_top_level: Mapping[str, Any] | None = None,
    assertions: Any = None,
) -> tuple[Path, list[dict[str, Any]]]:
    """Write a funded Google suite that passes the runner's contract; return config and cases."""
    suite_dir.mkdir(parents=True, exist_ok=True)
    cases = [
        {
            "description": f"case-{i}",
            "vars": {
                "expected_case_id": f"c-{i}",
                "packet_json": json.dumps({"case_id": f"c-{i}", "dilution_risk_pct": 5.0}),
            },
        }
        for i in range(num_cases)
    ]
    (suite_dir / "cases.json").write_text(json.dumps(cases), encoding="utf-8")
    doc: dict[str, Any] = {
        "description": "mini funded google suite",
        "providers": [
            {
                "id": f"google:{FAKE_PROMPTFOO_MODEL}",
                "config": provider_config
                if provider_config is not None
                else {
                    "maxRetries": 0,
                    "generationConfig": {
                        "maxOutputTokens": 512,
                        "thinkingConfig": {"thinkingLevel": "MINIMAL"},
                    },
                },
            }
        ],
        "prompts": [FAKE_PROMPTFOO_PROMPT],
        "defaultTest": {
            "assert": assertions
            if assertions is not None
            else [{"type": "javascript", "value": "file://grade.cjs"}]
        },
        "tests": "file://cases.json",
        **dict(extra_top_level or {}),
    }
    cfg = suite_dir / "promptfooconfig.live.yaml"
    cfg.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
    return cfg, cases


def install_fake_promptfoo(tmp_path: Path, *, config_path: Path | None = None) -> FakePromptfoo:
    """Write the fake binary and the suite it serves, every row passing.

    Without `config_path` it serves a three-case funded Google suite written beside it. With one
    (the tracked live config, for a test of the whole job) it serves that config's own cases.
    """
    if config_path is None:
        cfg, cases = write_paid_google_suite(tmp_path / "paid-suite")
        prompt_template, provider_id = FAKE_PROMPTFOO_PROMPT, f"google:{FAKE_PROMPTFOO_MODEL}"
    else:
        cfg = config_path
        doc = yaml.safe_load(cfg.read_text(encoding="utf-8"))
        cases_file = cfg.parent / str(doc["tests"]).removeprefix("file://")
        cases = json.loads(cases_file.read_text(encoding="utf-8"))
        prompt_template, provider_id = doc["prompts"][0], doc["providers"][0]["id"]
    # Named `promptfoo`, so a test can also put its folder on PATH and let the runner find it.
    bin_path = tmp_path / "fake-promptfoo" / "promptfoo"
    bin_path.parent.mkdir(parents=True, exist_ok=True)
    # The interpreter running the tests, so the fake needs nothing from PATH.
    bin_path.write_text(f"#!{sys.executable}\n{_FAKE_PROMPTFOO_SOURCE}", encoding="utf-8")
    bin_path.chmod(0o755)
    fake = FakePromptfoo(
        bin_path=bin_path,
        config_path=cfg,
        cases=cases,
        control={
            "version": "0.127.0",
            "model": provider_id.removeprefix("google:"),
            "provider_id": provider_id,
            "prompt_template": prompt_template,
            "cases": cases,
            "usage": FAKE_PROMPTFOO_DEFAULT_USAGE,
            "behaviours": {},
        },
    )
    fake._write_control()
    return fake
