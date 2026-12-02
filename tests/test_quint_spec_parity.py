"""Keep the bounded Quint models tied to the Python decisions they characterize."""

import ast
import inspect
import json
import re
import tomllib
from datetime import timedelta
from pathlib import Path

import yaml
from tests import test_live_merit as evidence

from tier0_sota.live import execution, merit

ROOT = Path(__file__).resolve().parents[1]
EVALS = ROOT / "evals"


def test_promotion_domain_matches_merit() -> None:
    model = (EVALS / "live_promotion.qnt").read_text(encoding="utf-8")
    status = re.search(r"^  type Status = (.+)$", model, re.MULTILINE)
    assert status
    # _prior_leg owns the status domain as an inline tuple in its validation predicate.
    (accepted,) = [
        ast.literal_eval(node.comparators[0])
        for node in ast.walk(ast.parse(inspect.getsource(merit._prior_leg)))
        if isinstance(node, ast.Compare)
        and isinstance(node.left, ast.Name)
        and node.left.id == "status"
        and isinstance(node.ops[0], ast.NotIn)
    ]
    assert set(status[1].split(" | ")) == set(accepted)
    ladder = re.search(r"^  pure val LADDER_LEN = (\d+)\s*(?://.*)?$", model, re.MULTILINE)
    assert ladder and int(ladder[1]) == len(merit.CAPITAL_LADDER)


def test_entry_hold_seconds_match_execution() -> None:
    model = (EVALS / "entry_hold.qnt").read_text(encoding="utf-8")
    # Each declaration multiplies seconds by U (model time units per second).
    seconds = dict(
        re.findall(r"^  pure val (\w+) = (\d+) \* U[ \t]*(?://.*)?$", model, re.MULTILINE)
    )
    for name, live in {
        "GRACE": execution.CROSSED_STOP_RETRY_GRACE_SECS,
        "BACKOFF_BASE": execution.STOP_ATTACH_BACKOFF_BASE_SECS,
        "BACKOFF_MAX": execution.STOP_ATTACH_BACKOFF_MAX_SECS,
        "PRICE_AGE_MAX": execution.SYNTHETIC_PRICE_AGE_MAX_SECS,
        "REST_STALE": execution.GUARD_DATA_STALE_SECS,
        "MIN_GAP": execution.STOP_COVERAGE_RECONCILE_SECS,
        "REST_FALLBACK": execution.GUARD_PRICE_REST_FALLBACK_SECS,
    }.items():
        assert int(seconds[name]) == live, name


def test_eligible_call_from_paper_leaves_state_file_unchanged(tmp_path: Path) -> None:
    now = evidence.NOW
    plan = evidence._base_plan(before=now)
    plan["dossier"] = evidence._dossier(long_pass=True, short_pass=False)
    evidence_dir = evidence._write_plan(tmp_path, plan, now=now)
    live_dir = tmp_path / "live" / "manifests"
    state_path = live_dir / execution.LIVE_PROMOTION_STATE_FILENAME
    prior = merit.initial_promotion_state(now_utc=now - timedelta(days=30))
    assert prior["legs"]["LONG"]["status"] == "PAPER"
    state_path.write_text(json.dumps(prior), encoding="utf-8")
    (live_dir / execution.LIVE_PROMOTION_EVIDENCE_FILENAME).write_text(
        json.dumps({**evidence.QUIET, "as_of_utc": now.isoformat()}), encoding="utf-8"
    )
    before = state_path.read_bytes()

    eligible, detail = execution.evaluate_live_tier3_leg_merit(
        evidence_dir, live_dir, "LONG", now_utc=now, thresholds=evidence.SMALL
    )

    assert eligible and detail["state"]["legs"]["LONG"]["status"] == "PROMOTED"
    assert state_path.read_bytes() == before


def test_ci_installs_locked_quint_and_runs_spec() -> None:
    tool = "github:quint-co/quint"
    mise = tomllib.loads((ROOT / "mise.toml").read_text(encoding="utf-8"))
    assert mise["tools"][tool] == "0.34"
    workflow = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8"))
    steps = workflow["jobs"]["safety-evals-and-containers"]["steps"]
    (install,) = [s for s in steps if s.get("uses", "").startswith("jdx/mise-action@")]
    assert {"--locked", "just", tool} <= set(install["with"]["install_args"].split())
    (crosshair,) = [i for i, step in enumerate(steps) if "crosshair check" in step.get("run", "")]
    assert steps[crosshair + 1]["run"] == "time just spec"
