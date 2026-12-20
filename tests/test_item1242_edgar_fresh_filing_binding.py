"""Item 1242: Fresh EDGAR success binding across workflow, systemd, and Dagster (offline).

Proves that before publishing `OK` for a fresh run (`deduplicated == False`), workflow,
systemd (under both regular `python` and `python -O`), and Dagster enforce ALL FOUR invariants:
  a. requested filing (`filing_id == requested_filing_id`);
  b. meaningful authenticated brief with `expected_filing_id` set to the requested filing;
  c. expected idempotency digest (`idempotency_digest_sha256`);
  d. current invocation (`run_id` / invocation binding).

Also proves that a bad/mismatched response never publishes `OK`, never triggers a second
paid call or reservation, keeps exactly one paid-call record, and never settles twice.
"""

from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import sys
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import evals.edgar_catalyst_workflow as wf
import pytest
from evals.prompt_cache_bank import SecFilingDigest
from tests.test_item827_google_meter_and_jobs import (
    _EDGAR_SERVICE,
    _job_env,
    _unit,
    _unit_inline_python,
    _write_test_filing,
)

import tier0_sota.definitions as defs

pytestmark = pytest.mark.usefixtures("no_live_broker_access")

REPO_ROOT = Path(__file__).resolve().parents[1]
SCHEDULED_FILING_ID = "acc-20260924-scheduled-ref-001"
MISMATCHED_FILING_ID = "acc-20260924-001"
NOW = datetime(2026, 12, 16, 18, 0, 0, tzinfo=UTC)


def _digest(filing_id: str = SCHEDULED_FILING_ID) -> SecFilingDigest:
    return SecFilingDigest(
        filing_id=filing_id,
        ticker="NVDA",
        form_type="8-K",
        filing_date="2026-09-24",
        excerpt_text=(
            "Pre-wall FIT reference 8-K filed 2026-09-24 reporting quarterly operational "
            "results with no equity dilution, no ATM shelf expansion, and no going-concern notice."
        ),
        company_name="NVIDIA Corp",
        cik="0001045810",
        items=("Item 2.02",),
    )


def _brief(accession: str = SCHEDULED_FILING_ID, **overrides: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "cik": "0001045810",
        "accession": accession,
        "filed_at_utc": "2026-09-24T14:00:00+00:00",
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
        "rationale": "Clean pre-wall 8-K with zero dilution or going-concern risk.",
        "allow_postwall_live": False,
    }
    payload.update(overrides)
    return payload


def _valid_fresh_receipt(
    *,
    filing_id: str = SCHEDULED_FILING_ID,
    run_id: str = "run-item1242-001",
    brief_accession: str | None = None,
    idem_digest: str | None = None,
    **overrides: Any,
) -> dict[str, Any]:
    resolved_idem = (
        idem_digest
        if idem_digest is not None
        else wf.compute_filing_idempotency_digest(
            _digest(filing_id), provider="google", model="gemini-3.5-flash-lite"
        )
    )
    payload: dict[str, Any] = {
        "schema_version": "tier0.edgar-catalyst-workflow.v2",
        "status": "OK",
        "deduplicated": False,
        "filing_id": filing_id,
        "run_id": run_id,
        "idempotency_digest_sha256": resolved_idem,
        "dbos_workflow_id": resolved_idem,
        "advisory_only": True,
        "order_eligible": False,
        "brief": _brief(filing_id if brief_accession is None else brief_accession),
        "stop_flags": [],
        "pool_ledger": {"settled_usd": "0.000645"},
        "observability": {},
        "telemetry": {"estimated_total_cost_usd": "0.000645"},
    }
    payload.update(overrides)
    return payload


def _install_offline_funded_google_response(
    monkeypatch: pytest.MonkeyPatch,
    *,
    brief_payload: dict[str, Any],
    model_name: str = "gemini-3.5-flash-lite",
) -> list[int]:
    """Install offline funded Google model + spy agent returning `brief_payload`."""
    calls: list[int] = []

    def _fake_build_live_google(
        config: wf.WorkflowRunConfig, api_key: str | None, *, max_request_bytes: int
    ) -> tuple[Any, wf.SingleRequestGuard]:
        del config, api_key
        return object(), wf.SingleRequestGuard(
            max_request_bytes=max_request_bytes,
            sent=1,
            raw_model_version=model_name,
        )

    class _SpyAgent:
        def __init__(self, **_kwargs: Any) -> None:
            pass

        def run_sync(self, *_args: Any, **_kwargs: Any) -> Any:
            calls.append(1)
            return SimpleNamespace(
                output=wf.CatalystTriageBrief.model_validate(brief_payload),
                usage=SimpleNamespace(
                    requests=1,
                    input_tokens=900,
                    output_tokens=150,
                    cache_read_tokens=0,
                    cache_write_tokens=0,
                    unmeasured_requests=0,
                    details={"thoughts_tokens": 30},
                ),
                response=SimpleNamespace(
                    model_name=model_name,
                    provider_details={"finish_reason": "STOP", "service_tier": "standard"},
                    provider_response_id="resp-item1242-1",
                    timestamp=NOW,
                ),
            )

    orig_import = wf.importlib.import_module
    monkeypatch.setattr(wf, "_build_live_google_model", _fake_build_live_google)
    monkeypatch.setattr(
        wf.importlib,
        "import_module",
        lambda name, pkg=None: (
            SimpleNamespace(
                Agent=_SpyAgent,
                PromptedOutput=lambda cls: cls,
                UsageLimits=lambda **_kw: None,
                UsageExtractionFailedWarning=UserWarning,
            )
            if name == "pydantic_ai"
            else orig_import(name, pkg)
        ),
    )
    return calls


def _run_systemd_inline(
    *,
    data_root: Path,
    pool_label: str,
    optimize: bool,
    wrapper_body: str,
) -> subprocess.CompletedProcess[str]:
    unit_code = _unit_inline_python(_unit(_EDGAR_SERVICE))
    _write_test_filing(data_root)
    env = {
        "PATH": os.environ.get("PATH", ""),
        "PYTHONPATH": f"{REPO_ROOT}{os.pathsep}{REPO_ROOT / 'src'}",
        "TIER0_DATA_ROOT": str(data_root),
        "TIER0_BANKED_API_POOL_LABEL": pool_label,
        "TIER0_EDGAR_CATALYST_DAILY_BUDGET_USD": "0.50",
        "TIER0_EDGAR_CATALYST_MODEL": "gemini-3.5-flash-lite",
        "GEMINI_API_KEY": "test-gemini-key-not-real",
        "LIVE_EXECUTION_ENABLED": "false",
        "TIKTOKEN_CACHE_DIR": os.environ.get("TIKTOKEN_CACHE_DIR", str(data_root / "tiktoken")),
    }
    script = f"{wrapper_body}\nexec({unit_code!r}, {{}})\n"
    argv = [sys.executable, *(["-O"] if optimize else []), "-B", "-c", script]
    return subprocess.run(  # noqa: S603
        argv,
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


# ---------------------------------------------------------------------------
# 1. Workflow fresh-brief binding (negative + single settlement + zero retry)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("case", "bad_brief", "expected_status", "expected_flag"),
    [
        (
            "mismatched_accession_pre_abec537a",
            _brief(MISMATCHED_FILING_ID),
            "STOPPED_BRIEF_FILING_MISMATCH",
            "brief_filing_mismatch",
        ),
        (
            "blank_accession",
            _brief("   "),
            "STOPPED_BRIEF_FILING_MISMATCH",
            "brief_filing_mismatch",
        ),
        (
            "blank_rationale",
            _brief(SCHEDULED_FILING_ID, rationale="   "),
            "STOPPED_BRIEF_AUTHENTICATION_FAILED",
            "brief_authentication_failed",
        ),
        (
            "blank_cik",
            _brief(SCHEDULED_FILING_ID, cik="   "),
            "STOPPED_BRIEF_AUTHENTICATION_FAILED",
            "brief_authentication_failed",
        ),
        (
            "postwall_brief_in_prewall_run",
            _brief(
                SCHEDULED_FILING_ID,
                filed_at_utc="2026-10-20T14:00:00+00:00",
                allow_postwall_live=True,
            ),
            "STOPPED_BRIEF_AUTHENTICATION_FAILED",
            "brief_authentication_failed",
        ),
    ],
)
def test_item1242_workflow_funded_bad_brief_stops_once_never_ok_and_no_second_call(
    funded_google_pool: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    case: str,
    bad_brief: dict[str, Any],
    expected_status: str,
    expected_flag: str,
) -> None:
    pool = funded_google_pool
    calls = _install_offline_funded_google_response(monkeypatch, brief_payload=bad_brief)
    state_dir = tmp_path / f"state-{case}"
    out_path = tmp_path / f"out-{case}" / "brief.json"
    digest = _digest(SCHEDULED_FILING_ID)
    cfg = wf.WorkflowRunConfig(
        daily_budget_usd=Decimal("0.50"),
        provider="google",
        model="gemini-3.5-flash-lite",
        state_dir=state_dir,
        out_receipt_path=out_path,
        run_id=f"run-{case}-1",
    )

    first = wf.run_edgar_catalyst_workflow(
        digest,
        cfg,
        mlflow_logger=lambda _p: ("1", f"mlflow-{case}"),
        use_dbos=False,
        clock=lambda: NOW,
    )
    assert first["status"] == expected_status
    assert first["deduplicated"] is False
    assert expected_flag in first["stop_flags"]
    assert calls == [1]
    assert pool.kinds() == ["opening", "reserve", "settle"]
    (settle,) = [ln for ln in pool.lines() if ln["kind"] == "settle"]
    assert settle["usage_source"] == "reserved_worst_case"
    assert out_path.is_file()
    assert json.loads(out_path.read_text(encoding="utf-8"))["status"] == expected_status

    db_path = state_dir / "idempotency_register.sqlite"
    with sqlite3.connect(db_path) as conn:
        rows = conn.execute(
            "SELECT status, receipt_json FROM edgar_catalyst_idempotency"
        ).fetchall()
    assert len(rows) == 1
    assert rows[0][0] == "COMPLETED"
    assert json.loads(rows[0][1])["status"] == expected_status

    # Tick 2: zero second paid call, zero second reservation, zero second settle, never OK.
    ledger_before_tick2 = pool.ledger.path.read_bytes()
    second = wf.run_edgar_catalyst_workflow(
        digest,
        replace(cfg, run_id=f"run-{case}-2"),
        mlflow_logger=lambda _p: ("1", f"mlflow-{case}-2"),
        use_dbos=False,
        clock=lambda: NOW + timedelta(minutes=5),
    )
    assert second["deduplicated"] is True
    assert second["status"] == expected_status
    assert second["request_count"] == 0 and second["dedup_cost_usd"] == "0"
    assert calls == [1]
    assert pool.ledger.path.read_bytes() == ledger_before_tick2
    assert pool.kinds() == ["opening", "reserve", "settle"]
    with sqlite3.connect(db_path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM edgar_catalyst_idempotency").fetchone()[0] == 1


def test_item1242_workflow_rejects_blank_run_id_and_rogue_fresh_receipt(
    funded_google_pool: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pool = funded_google_pool
    digest = _digest(SCHEDULED_FILING_ID)
    ledger_before = pool.ledger.path.read_bytes()

    # Blank run_id is rejected fail-closed before any reservation or call.
    with pytest.raises(ValueError, match="run_id"):
        wf.run_edgar_catalyst_workflow(
            digest,
            wf.WorkflowRunConfig(
                daily_budget_usd=Decimal("0.50"),
                provider="google",
                model="gemini-3.5-flash-lite",
                state_dir=tmp_path / "blank-run-id",
                run_id="   ",
            ),
            use_dbos=False,
            clock=lambda: NOW,
        )
    assert pool.ledger.path.read_bytes() == ledger_before
    assert pool.kinds() == ["opening"]

    # Rogue step/DBOS return claiming OK with stale run_id must be rejected before returning OK.
    _install_offline_funded_google_response(monkeypatch, brief_payload=_brief(SCHEDULED_FILING_ID))
    rogue_receipt = _valid_fresh_receipt(
        filing_id=SCHEDULED_FILING_ID, run_id="stale-other-invocation-run-id"
    )
    monkeypatch.setattr(wf, "_run_emit_step_impl", lambda _tok, _sub: rogue_receipt)
    with pytest.raises(RuntimeError, match="run_id"):
        wf.run_edgar_catalyst_workflow(
            digest,
            wf.WorkflowRunConfig(
                daily_budget_usd=Decimal("0.50"),
                provider="google",
                model="gemini-3.5-flash-lite",
                state_dir=tmp_path / "rogue-run-id",
                run_id="current-invocation-run-id",
            ),
            use_dbos=False,
            clock=lambda: NOW,
        )
    # Ledger settled exactly once (no double settle).
    assert pool.kinds() == ["opening", "reserve", "settle"]


# ---------------------------------------------------------------------------
# 2. Schedule-layer fresh-success binding (a, b, c, d) across systemd & Dagster
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("label", "mutator"),
    [
        ("a_missing_filing_id", lambda r: r.pop("filing_id", None)),
        ("a_blank_filing_id", lambda r: r.__setitem__("filing_id", "   ")),
        ("a_wrong_filing_id", lambda r: r.__setitem__("filing_id", MISMATCHED_FILING_ID)),
        (
            "a_suffixed_filing_id_on_fresh",
            lambda r: r.__setitem__("filing_id", f"{SCHEDULED_FILING_ID}-run-abcdef012345"),
        ),
        ("b_missing_brief", lambda r: r.pop("brief", None)),
        ("b_none_brief", lambda r: r.__setitem__("brief", None)),
        ("b_empty_brief", lambda r: r.__setitem__("brief", {})),
        (
            "b_mismatched_brief_accession",
            lambda r: r.__setitem__("brief", _brief(MISMATCHED_FILING_ID)),
        ),
        (
            "b_blank_brief_rationale",
            lambda r: r.__setitem__("brief", _brief(SCHEDULED_FILING_ID, rationale="  ")),
        ),
        (
            "b_postwall_brief_on_prewall_schedule",
            lambda r: r.__setitem__(
                "brief",
                _brief(
                    SCHEDULED_FILING_ID,
                    filed_at_utc="2026-10-20T14:00:00+00:00",
                    allow_postwall_live=True,
                ),
            ),
        ),
        ("c_missing_idempotency_digest", lambda r: r.pop("idempotency_digest_sha256", None)),
        (
            "c_malformed_idempotency_digest",
            lambda r: r.__setitem__("idempotency_digest_sha256", "not-a-sha256"),
        ),
        (
            "c_wrong_idempotency_digest",
            lambda r: r.__setitem__("idempotency_digest_sha256", "0" * 64),
        ),
        (
            "c_conflicting_dbos_workflow_id",
            lambda r: r.__setitem__("dbos_workflow_id", "f" * 64),
        ),
        ("d_missing_run_id", lambda r: r.pop("run_id", None)),
        ("d_blank_run_id", lambda r: r.__setitem__("run_id", "   ")),
        ("d_wrong_run_id", lambda r: r.__setitem__("run_id", "other-invocation-run-id")),
        ("schema_missing", lambda r: r.pop("schema_version", None)),
        ("schema_unsupported", lambda r: r.__setitem__("schema_version", "tier0.bogus.v99")),
    ],
)
def test_item1242_fresh_success_rejects_all_four_invariants_in_dagster_and_systemd(
    funded_google_pool: Any,
    monkeypatch: pytest.MonkeyPatch,
    label: str,
    mutator: Any,
) -> None:
    pool = funded_google_pool
    _job_env(monkeypatch)
    receipt_path = (
        pool.data_root / "manifests" / "weekday_pydantic_dbos_edgar_catalyst_receipt.json"
    )
    ledger_before = pool.ledger.path.read_bytes()

    # 1. Dagster op must reject fail-closed without writing any receipt.
    def _dagster_mock(digest: Any, config: Any, *, use_dbos: bool = True) -> dict[str, Any]:
        del use_dbos
        rec = _valid_fresh_receipt(filing_id=digest.filing_id, run_id=str(config.run_id))
        mutator(rec)
        return rec

    monkeypatch.setattr(wf, "run_edgar_catalyst_workflow", _dagster_mock)
    with pytest.raises(RuntimeError):
        defs.pydantic_dbos_edgar_catalyst_job.execute_in_process()
    assert not receipt_path.exists(), f"Dagster published manifest for {label}"
    assert pool.ledger.path.read_bytes() == ledger_before

    # 2. Systemd inline unit must reject under BOTH normal python and python -O.
    sample_mutated = _valid_fresh_receipt(
        filing_id=SCHEDULED_FILING_ID, run_id="__CURRENT_RUN_ID__"
    )
    mutator(sample_mutated)
    wrapper = (
        "import copy, evals.edgar_catalyst_workflow as _wf\n"
        f"_tpl = {sample_mutated!r}\n"
        "def _mock_wf(digest, cfg, *, use_dbos=True):\n"
        "    rec = copy.deepcopy(_tpl)\n"
        "    if rec.get('run_id') == '__CURRENT_RUN_ID__':\n"
        "        rec['run_id'] = cfg.run_id\n"
        "    return rec\n"
        "_wf.run_edgar_catalyst_workflow = _mock_wf\n"
    )
    for optimize in (False, True):
        proc = _run_systemd_inline(
            data_root=pool.data_root,
            pool_label=pool.label,
            optimize=optimize,
            wrapper_body=wrapper,
        )
        mode = "python -O" if optimize else "python"
        assert proc.returncode != 0, f"systemd accepted {label} under {mode}: {proc.stdout!r}"
        assert '"status": "OK"' not in proc.stdout, proc.stdout
        assert '"status": "REUSED"' not in proc.stdout, proc.stdout
        assert not receipt_path.exists(), f"systemd wrote manifest for {label} under {mode}"
    assert pool.ledger.path.read_bytes() == ledger_before


def test_item1242_end_to_end_systemd_and_dagster_mismatched_brief_and_positive_control(
    funded_google_pool: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Offline end-to-end (real workflow + ledger + SQLite) negative & matched positive controls."""
    pool = funded_google_pool
    _job_env(monkeypatch)

    # A. Negative control in systemd under BOTH python and python -O with real workflow + spy agent.
    for optimize in (False, True):
        sub_root = tmp_path / f"sys-neg-opt-{int(optimize)}"
        (sub_root / "manifests").mkdir(parents=True, exist_ok=True)
        sub_ledger = sub_root / "manifests" / pool.ledger.path.name
        sub_ledger.write_bytes(pool.ledger.path.read_bytes())
        sub_ledger.chmod(0o600)
        sub_receipt = sub_root / "manifests" / "weekday_pydantic_dbos_edgar_catalyst_receipt.json"
        sub_db = sub_root / "manifests" / "edgar_catalyst_state" / "idempotency_register.sqlite"

        bad_brief = _brief(MISMATCHED_FILING_ID)
        wrapper = (
            "from dataclasses import replace\n"
            "from datetime import UTC, datetime\n"
            "from types import SimpleNamespace\n"
            "import evals.edgar_catalyst_workflow as _wf\n"
            f"_bad_brief = {bad_brief!r}\n"
            "_orig_import = _wf.importlib.import_module\n"
            "class _SpyAgent:\n"
            "    def __init__(self, **_kw): pass\n"
            "    def run_sync(self, *_a, **_k):\n"
            "        return SimpleNamespace(\n"
            "            output=_wf.CatalystTriageBrief.model_validate(_bad_brief),\n"
            "            usage=SimpleNamespace(requests=1, input_tokens=900, output_tokens=150,\n"
            "                cache_read_tokens=0, cache_write_tokens=0, unmeasured_requests=0,\n"
            "                details={'thoughts_tokens': 30}),\n"
            "            response=SimpleNamespace(model_name='gemini-3.5-flash-lite',\n"
            "                provider_details={'finish_reason': 'STOP',\n"
            "                    'service_tier': 'standard'},\n"
            "                provider_response_id='resp-sys-neg',\n"
            "                timestamp=datetime.now(UTC)),\n"
            "        )\n"
            "_wf.importlib.import_module = lambda name, pkg=None: (\n"
            "    SimpleNamespace(Agent=_SpyAgent, PromptedOutput=lambda c: c,\n"
            "        UsageLimits=lambda **_k: None, UsageExtractionFailedWarning=UserWarning)\n"
            "    if name == 'pydantic_ai' else _orig_import(name, pkg)\n"
            ")\n"
            "_wf._build_live_google_model = lambda cfg, key, *, max_request_bytes: (\n"
            "    object(), _wf.SingleRequestGuard(max_request_bytes=max_request_bytes,\n"
            "        sent=1, raw_model_version='gemini-3.5-flash-lite')\n"
            ")\n"
            "_orig_run = _wf.run_edgar_catalyst_workflow\n"
            "_wf.run_edgar_catalyst_workflow = lambda d, c, *, use_dbos=True: _orig_run(\n"
            "    d, replace(c, emit_live_telemetry=False), use_dbos=False\n"
            ")\n"
        )
        proc1 = _run_systemd_inline(
            data_root=sub_root, pool_label=pool.label, optimize=optimize, wrapper_body=wrapper
        )
        assert proc1.returncode != 0, proc1.stdout
        assert '"status": "OK"' not in proc1.stdout
        assert not sub_receipt.exists()
        ledger_after_1 = sub_ledger.read_bytes()
        ledger_lines_1 = [json.loads(ln)["kind"] for ln in ledger_after_1.decode().splitlines()]
        assert ledger_lines_1 == ["opening", "reserve", "settle"]
        with sqlite3.connect(sub_db) as conn:
            assert (
                conn.execute("SELECT COUNT(*) FROM edgar_catalyst_idempotency").fetchone()[0] == 1
            )

        # Tick 2: still non-zero, zero new reserve/settle, 1 SQLite row, no manifest.
        proc2 = _run_systemd_inline(
            data_root=sub_root, pool_label=pool.label, optimize=optimize, wrapper_body=wrapper
        )
        assert proc2.returncode != 0, proc2.stdout
        assert '"status": "OK"' not in proc2.stdout and '"status": "REUSED"' not in proc2.stdout
        assert not sub_receipt.exists()
        assert sub_ledger.read_bytes() == ledger_after_1
        with sqlite3.connect(sub_db) as conn:
            assert (
                conn.execute("SELECT COUNT(*) FROM edgar_catalyst_idempotency").fetchone()[0] == 1
            )

    # B. Positive two-tick control in Dagster: genuine matching brief -> OK then REUSED (zero cost).
    dag_root = tmp_path / "dag-pos-root"
    (dag_root / "manifests").mkdir(parents=True, exist_ok=True)
    _write_test_filing(dag_root)
    dag_ledger = dag_root / "manifests" / pool.ledger.path.name
    dag_ledger.write_bytes(pool.ledger.path.read_bytes())
    dag_ledger.chmod(0o600)
    monkeypatch.setenv("TIER0_DATA_ROOT", str(dag_root))
    calls = _install_offline_funded_google_response(
        monkeypatch,
        brief_payload=_brief(SCHEDULED_FILING_ID),
        model_name=wf.DEFAULT_GOOGLE_MODEL_ID,
    )
    orig_run = wf.run_edgar_catalyst_workflow
    monkeypatch.setattr(
        wf,
        "run_edgar_catalyst_workflow",
        lambda d, c, *, use_dbos=True: orig_run(
            d,
            replace(c, emit_live_telemetry=False),
            mlflow_logger=lambda _p: ("1", "run-dag-pos"),
            use_dbos=False,
            clock=lambda: datetime.now(UTC),
        ),
    )

    assert defs.pydantic_dbos_edgar_catalyst_job.execute_in_process().success is True
    dag_receipt_path = dag_root / "manifests" / "weekday_pydantic_dbos_edgar_catalyst_receipt.json"
    first_manifest = json.loads(dag_receipt_path.read_text(encoding="utf-8"))
    assert first_manifest["status"] == "OK"
    assert first_manifest["filing_id"] == SCHEDULED_FILING_ID
    assert first_manifest["run_id"] == first_manifest["workflow_receipt"]["run_id"]
    assert calls == [1]
    ledger_after_pos_1 = dag_ledger.read_bytes()
    assert [json.loads(ln)["kind"] for ln in ledger_after_pos_1.decode().splitlines()] == [
        "opening",
        "reserve",
        "settle",
    ]

    # Tick 2: authenticated zero-cost REUSED!
    assert defs.pydantic_dbos_edgar_catalyst_job.execute_in_process().success is True
    second_manifest = json.loads(dag_receipt_path.read_text(encoding="utf-8"))
    assert second_manifest["status"] == "REUSED"
    assert second_manifest["deduplicated"] is True
    assert second_manifest["request_count"] == 0 and second_manifest["dedup_cost_usd"] == "0"
    assert second_manifest["filing_id"] == SCHEDULED_FILING_ID
    assert (
        second_manifest["original_receipt_id"]
        == first_manifest["workflow_receipt"]["idempotency_digest_sha256"]
    )
    assert calls == [1]
    assert dag_ledger.read_bytes() == ledger_after_pos_1
