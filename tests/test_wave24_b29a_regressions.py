"""Offline failing-first regressions and passing controls for PR #429 B29a P1 findings (F1-F4)."""

from __future__ import annotations

import ast
import json
import os
import sqlite3
import subprocess
import sys
from dataclasses import replace
from datetime import UTC, datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import evals.banked_api_pool_ledger as ledger_mod
import evals.decimal_meter as dm
import evals.edgar_catalyst_workflow as wf
import pytest
import scripts.run_promptfoo_live as pf
from evals.banked_api_pool_ledger import PoolLedger, PoolLedgerCapExceededError, PoolLedgerError
from evals.prompt_cache_bank import SecFilingDigest
from tests.item827_support import (
    install_fake_promptfoo,
    write_paid_google_suite,
)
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
MILLION = Decimal("1000000")
PRE_WINDOW_2027_01_11 = datetime(2027, 1, 11, 12, 0, 0, tzinfo=UTC)
PRE_2027_01_12 = datetime(2027, 1, 11, 23, 59, 59, tzinfo=UTC)
POST_2027_01_12 = datetime(2027, 1, 12, 0, 0, 0, tzinfo=UTC)
POST_2027_01_12_PLUS_1S = datetime(2027, 1, 12, 0, 0, 1, tzinfo=UTC)
POST_2027_01_12_EST = datetime(2027, 1, 11, 20, 0, 0, tzinfo=timezone(timedelta(hours=-5)))
NOW = datetime(2026, 12, 16, 12, 0, 0, tzinfo=UTC)


def _valid_brief(accession: str = "acc-20260924-scheduled-ref-001") -> dict[str, Any]:
    return {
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
        "rationale": "Clean pre-wall 8-K with zero equity dilution or going-concern risk.",
        "allow_postwall_live": False,
    }


def _digest(filing_id: str = "acc-20260924-scheduled-ref-001") -> SecFilingDigest:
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


def _valid_receipt(
    *,
    filing_id: str,
    idem_digest: str,
    status: str = "OK",
    run_id: str | None = "run-orig-001",
    brief: Any = "DEFAULT",
    advisory_only: Any = True,
    order_eligible: Any = False,
    stop_flags: Any = None,
    dbos_workflow_id: str | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "schema_version": "tier0.edgar-catalyst-workflow.v2",
        "status": status,
        "deduplicated": False,
        "filing_id": filing_id,
        "idempotency_digest_sha256": idem_digest,
        "dbos_workflow_id": idem_digest if dbos_workflow_id is None else dbos_workflow_id,
        "advisory_only": advisory_only,
        "order_eligible": order_eligible,
        "brief": _valid_brief(filing_id) if brief == "DEFAULT" else brief,
        "stop_flags": [] if stop_flags is None else stop_flags,
        "request_count": 1,
        "telemetry": {"estimated_total_cost_usd": "0.000645"},
        "pool_ledger": {"settled_usd": "0.000645"},
    }
    if run_id is not None:
        payload["run_id"] = run_id
    return payload


def _seed_sqlite_row(
    db_path: Path,
    *,
    key: str,
    db_status: str,
    receipt_json: str,
    updated_at_utc: str,
) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS edgar_catalyst_idempotency (
                idempotency_digest_sha256 TEXT PRIMARY KEY,
                status TEXT NOT NULL,
                receipt_json TEXT NOT NULL,
                updated_at_utc TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            INSERT OR REPLACE INTO edgar_catalyst_idempotency
            (idempotency_digest_sha256, status, receipt_json, updated_at_utc)
            VALUES (?, ?, ?, ?)
            """,
            (key, db_status, receipt_json, updated_at_utc),
        )
        conn.commit()


def _run_edgar_unit_under_python_o(
    *,
    data_root: Path,
    pool_label: str,
    mock_receipt: Any | None = None,
    use_real_workflow: bool = False,
    optimize: bool = True,
) -> subprocess.CompletedProcess[str]:
    """Execute the exact inline code from tier0-sota-pydantic-dbos-edgar.service.

    When `optimize=True` runs under `python -O`; when `optimize=False` runs under normal `python`.
    """
    _write_test_filing(data_root)
    unit_code = _unit_inline_python(_unit(_EDGAR_SERVICE))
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
    if use_real_workflow:
        wrapper = (
            "import evals.edgar_catalyst_workflow as _wf\n"
            "def _never(*_a, **_k):\n"
            "    raise AssertionError('unexpected live model build')\n"
            "_wf._build_live_google_model = _never\n"
            "_wf._build_live_pydantic_ai_model = _never\n"
            f"exec({unit_code!r}, {{}})\n"
        )
    else:
        wrapper = (
            "import copy, evals.edgar_catalyst_workflow as _wf\n"
            f"_mock = {mock_receipt!r}\n"
            "def _mock_run(_digest, _cfg, *, use_dbos=True):\n"
            "    if isinstance(_mock, dict):\n"
            "        rec = copy.deepcopy(_mock)\n"
            "        if rec.get('run_id') == '__CURRENT_RUN_ID__':\n"
            "            rec['run_id'] = _cfg.run_id\n"
            "        return rec\n"
            "    return _mock\n"
            "_wf.run_edgar_catalyst_workflow = _mock_run\n"
            f"exec({unit_code!r}, {{}})\n"
        )
    argv = [sys.executable, *(["-O"] if optimize else []), "-B", "-c", wrapper]
    return subprocess.run(  # noqa: S603
        argv,
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


# ---------------------------------------------------------------------------
# F1: docker/systemd/tier0-sota-pydantic-dbos-edgar.service:61 under python -O
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("label", "broken_receipt"),
    [
        (
            "meter_failed_dedup",
            {
                "status": "METER_FAILED",
                "deduplicated": True,
                "advisory_only": True,
                "order_eligible": False,
            },
        ),
        (
            "stopped_service_tier",
            {
                "status": "STOPPED_SERVICE_TIER_NOT_STANDARD",
                "deduplicated": False,
                "advisory_only": True,
                "order_eligible": False,
            },
        ),
        (
            "stopped_model_mismatch_dedup",
            {
                "status": "STOPPED_SERVED_MODEL_MISMATCH",
                "deduplicated": True,
                "advisory_only": True,
                "order_eligible": False,
            },
        ),
        (
            "telemetry_failed",
            {
                "status": "TELEMETRY_FAILED",
                "deduplicated": False,
                "advisory_only": True,
                "order_eligible": False,
            },
        ),
        (
            "unsafe_order_eligible_true",
            {
                "status": "OK",
                "deduplicated": False,
                "advisory_only": True,
                "order_eligible": True,
            },
        ),
        (
            "unsafe_advisory_only_false",
            {
                "status": "OK",
                "deduplicated": False,
                "advisory_only": False,
                "order_eligible": False,
            },
        ),
        (
            "deduplicated_none",
            {
                "status": "OK",
                "deduplicated": None,
                "advisory_only": True,
                "order_eligible": False,
            },
        ),
        (
            "deduplicated_int",
            {
                "status": "OK",
                "deduplicated": 1,
                "advisory_only": True,
                "order_eligible": False,
            },
        ),
        (
            "deduplicated_str",
            {
                "status": "OK",
                "deduplicated": "true",
                "advisory_only": True,
                "order_eligible": False,
            },
        ),
        (
            "deduplicated_missing",
            {
                "status": "OK",
                "advisory_only": True,
                "order_eligible": False,
            },
        ),
        (
            "ok_with_stop_flags",
            {
                "status": "OK",
                "deduplicated": False,
                "advisory_only": True,
                "order_eligible": False,
                "stop_flags": ["served_model_mismatch"],
            },
        ),
        ("non_dict_none", None),
    ],
)
def test_f1_edgar_service_fails_closed_under_python_o(
    funded_google_pool: Any, label: str, broken_receipt: Any
) -> None:
    receipt_path = (
        funded_google_pool.data_root
        / "manifests"
        / "weekday_pydantic_dbos_edgar_catalyst_receipt.json"
    )
    for optimize in (False, True):
        proc = _run_edgar_unit_under_python_o(
            data_root=funded_google_pool.data_root,
            pool_label=funded_google_pool.label,
            mock_receipt=broken_receipt,
            optimize=optimize,
        )
        mode = "python -O" if optimize else "python"
        assert proc.returncode != 0, f"{label} unexpectedly exited 0 under {mode}: {proc.stdout!r}"
        assert '"status": "OK"' not in proc.stdout, proc.stdout
        assert '"status": "REUSED"' not in proc.stdout, proc.stdout
        assert not receipt_path.exists(), f"{label} must never write an outer receipt under {mode}"
    unit_code = _unit_inline_python(_unit(_EDGAR_SERVICE))
    tree = ast.parse(unit_code)
    assert not any(isinstance(node, ast.Assert) for node in ast.walk(tree)), (
        "systemd inline script must not rely on bare assert"
    )


def test_f1_edgar_service_valid_controls_pass_under_python_o(funded_google_pool: Any) -> None:
    from tier0_sota import definitions

    with pytest.raises(FileNotFoundError):
        definitions._load_prewall_edgar_digest(funded_google_pool.data_root)

    receipt_path = (
        funded_google_pool.data_root
        / "manifests"
        / "weekday_pydantic_dbos_edgar_catalyst_receipt.json"
    )
    fresh_idem = wf.compute_filing_idempotency_digest(
        _digest("acc-20260924-scheduled-ref-001"),
        provider="google",
        model="gemini-3.5-flash-lite",
    )
    fresh = {
        "schema_version": "tier0.edgar-catalyst-workflow.v2",
        "status": "OK",
        "deduplicated": False,
        "advisory_only": True,
        "order_eligible": False,
        "filing_id": "acc-20260924-scheduled-ref-001",
        "run_id": "__CURRENT_RUN_ID__",
        "idempotency_digest_sha256": fresh_idem,
        "dbos_workflow_id": fresh_idem,
        "brief": _valid_brief("acc-20260924-scheduled-ref-001"),
        "stop_flags": [],
        "pool_ledger": {"settled_usd": "0.000645"},
        "observability": {},
        "telemetry": {},
    }
    orig_ts = datetime.now(UTC).isoformat().replace("+00:00", "Z")
    dedup = {
        "schema_version": "tier0.edgar-catalyst-workflow.v2",
        "status": "OK",
        "deduplicated": True,
        "advisory_only": True,
        "order_eligible": False,
        "filing_id": "acc-20260924-scheduled-ref-001",
        "idempotency_digest_sha256": fresh_idem,
        "dbos_workflow_id": fresh_idem,
        "run_id": "__CURRENT_RUN_ID__",
        "original_receipt": _valid_receipt(
            filing_id=fresh["filing_id"], idem_digest=fresh_idem, run_id="run-orig-f1"
        ),
        "original_updated_at_utc": orig_ts,
        "original_run_id": "run-orig-f1",
        "brief": _valid_brief("acc-20260924-scheduled-ref-001"),
        "stop_flags": [],
        "request_count": 0,
        "dedup_cost_usd": "0",
        "pool_ledger": {"settled_usd": "0.000645"},
        "provider_response_id": "prior-resp-f1",
    }
    for inconsistent in (
        {"idempotency_digest_sha256": "f" * 64},
        {"original_run_id": "wrong"},
        {"run_id": "wrong"},
        {"request_count": False},
        {"dedup_cost_usd": "1"},
        {"pool_ledger": {"settled_usd": "1"}},
        {"original_receipt": {**dedup["original_receipt"], "telemetry": {}}},
        {"original_receipt": {**dedup["original_receipt"], "offline": True}},
    ):
        with pytest.raises(RuntimeError):
            definitions._validate_edgar_workflow_receipt_for_schedule(
                {**dedup, **inconsistent},
                expected_filing_id=fresh["filing_id"],
                expected_idempotency_digest=fresh_idem,
                expected_run_id=fresh["run_id"],
            )
    for optimize in (False, True):
        if receipt_path.exists():
            receipt_path.unlink()
        proc_fresh = _run_edgar_unit_under_python_o(
            data_root=funded_google_pool.data_root,
            pool_label=funded_google_pool.label,
            mock_receipt=fresh,
            optimize=optimize,
        )
        assert proc_fresh.returncode == 0, proc_fresh.stderr
        out_fresh = json.loads(proc_fresh.stdout)
        manifest_fresh = json.loads(receipt_path.read_text(encoding="utf-8"))
        assert out_fresh["status"] == "OK" and out_fresh["deduplicated"] is False
        assert manifest_fresh["status"] == "OK"

        proc_dedup = _run_edgar_unit_under_python_o(
            data_root=funded_google_pool.data_root,
            pool_label=funded_google_pool.label,
            mock_receipt=dedup,
            optimize=optimize,
        )
        assert proc_dedup.returncode == 0, proc_dedup.stderr
        out_dedup = json.loads(proc_dedup.stdout)
        manifest_dedup_raw = receipt_path.read_text(encoding="utf-8")
        manifest_dedup = json.loads(manifest_dedup_raw)
        assert out_dedup["status"] == "REUSED" and out_dedup["deduplicated"] is True
        assert out_dedup["request_count"] == 0 and out_dedup["dedup_cost_usd"] == "0"
        assert out_dedup["filing_id"] == dedup["filing_id"]
        assert out_dedup["original_receipt_id"] == dedup["idempotency_digest_sha256"]
        assert out_dedup["original_updated_at_utc"] == orig_ts
        assert manifest_dedup["status"] == "REUSED" and manifest_dedup["deduplicated"] is True
        assert manifest_dedup["request_count"] == 0 and manifest_dedup["dedup_cost_usd"] == "0"
        assert manifest_dedup["filing_id"] == dedup["filing_id"]
        assert manifest_dedup["original_receipt_id"] == dedup["idempotency_digest_sha256"]
        assert manifest_dedup["original_updated_at_utc"] == orig_ts
        assert manifest_dedup["original_status"] == "OK"
        assert "settled_usd" not in manifest_dedup_raw
        assert "prior-resp-f1" not in manifest_dedup_raw


def test_f1_edgar_service_real_sqlite_replay_reports_reused_both_modes(
    funded_google_pool: Any,
) -> None:
    from tier0_sota import definitions

    digest = _digest()
    replay = _valid_receipt(filing_id=digest.filing_id, idem_digest="1" * 64)
    replay.update(
        deduplicated=True,
        original_updated_at_utc=datetime.now(UTC).isoformat(),
        request_count=7,
        dedup_cost_usd="9",
    )
    with pytest.raises(RuntimeError):
        definitions._validate_edgar_workflow_receipt_for_schedule(
            replay,
            expected_filing_id=digest.filing_id,
            expected_idempotency_digest="2" * 64,
            expected_run_id=replay["run_id"],
        )

    pool = funded_google_pool
    manifests_dir = pool.data_root / "manifests"
    state_dir = manifests_dir / "edgar_catalyst_state"
    db_path = state_dir / "idempotency_register.sqlite"
    receipt_path = manifests_dir / "weekday_pydantic_dbos_edgar_catalyst_receipt.json"
    _write_test_filing(pool.data_root)
    digest = defs._load_prewall_edgar_digest(manifests_dir)
    idem = wf.compute_filing_idempotency_digest(
        digest, provider="google", model="gemini-3.5-flash-lite"
    )
    orig_ts = datetime.now(UTC).isoformat().replace("+00:00", "Z")
    stored_rec = _valid_receipt(
        filing_id=digest.filing_id,
        idem_digest=idem,
        run_id="run-original-sqlite-001",
    )
    _seed_sqlite_row(
        db_path,
        key=idem,
        db_status="COMPLETED",
        receipt_json=json.dumps(stored_rec),
        updated_at_utc=orig_ts,
    )
    ledger_before = pool.ledger.path.read_bytes()

    for optimize in (False, True):
        if receipt_path.exists():
            receipt_path.unlink()
        proc = _run_edgar_unit_under_python_o(
            data_root=pool.data_root,
            pool_label=pool.label,
            use_real_workflow=True,
            optimize=optimize,
        )
        assert proc.returncode == 0, proc.stderr
        out = json.loads(proc.stdout)
        manifest = json.loads(receipt_path.read_text(encoding="utf-8"))
        assert out["status"] == "REUSED" and out["deduplicated"] is True
        assert out["request_count"] == 0 and out["dedup_cost_usd"] == "0"
        assert out["filing_id"] == digest.filing_id
        assert out["original_receipt_id"] == idem
        assert out["original_updated_at_utc"] == orig_ts
        assert manifest["status"] == "REUSED" and manifest["deduplicated"] is True
        assert manifest["request_count"] == 0 and manifest["dedup_cost_usd"] == "0"
        assert manifest["filing_id"] == digest.filing_id
        assert manifest["original_receipt_id"] == idem
        assert manifest["original_updated_at_utc"] == orig_ts
        assert manifest["original_run_id"] == "run-original-sqlite-001"
        assert pool.ledger.path.read_bytes() == ledger_before
        assert pool.kinds() == ["opening"]


def test_f1_dagster_rejects_missing_and_non_bool_deduplicated(
    funded_google_pool: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    _job_env(monkeypatch)
    receipt_path = (
        funded_google_pool.data_root
        / "manifests"
        / "weekday_pydantic_dbos_edgar_catalyst_receipt.json"
    )
    bad_payloads: list[dict[str, Any]] = [
        {"status": "OK", "advisory_only": True, "order_eligible": False},
        {"status": "OK", "deduplicated": None, "advisory_only": True, "order_eligible": False},
        {"status": "OK", "deduplicated": 1, "advisory_only": True, "order_eligible": False},
        {"status": "OK", "deduplicated": 0, "advisory_only": True, "order_eligible": False},
        {"status": "OK", "deduplicated": "false", "advisory_only": True, "order_eligible": False},
        {"status": "OK", "deduplicated": "true", "advisory_only": True, "order_eligible": False},
    ]
    for bad in bad_payloads:
        monkeypatch.setattr(wf, "run_edgar_catalyst_workflow", lambda *_a, _b=bad, **_k: _b)
        with pytest.raises(RuntimeError):
            defs.pydantic_dbos_edgar_catalyst_job.execute_in_process()
        assert not receipt_path.exists(), f"Dagster wrote receipt for invalid payload: {bad!r}"

    # Passing control: explicit strict bool False with bound fresh receipt succeeds with status OK.
    def _good_fresh(digest: Any, cfg: Any, *, use_dbos: bool = True) -> dict[str, Any]:
        del use_dbos
        idem = wf.compute_filing_idempotency_digest(
            digest, provider=cfg.provider, model=cfg.model, allow_postwall_live=False
        )
        return {
            "schema_version": "tier0.edgar-catalyst-workflow.v2",
            "status": "OK",
            "deduplicated": False,
            "filing_id": digest.filing_id,
            "run_id": cfg.run_id,
            "idempotency_digest_sha256": idem,
            "dbos_workflow_id": idem,
            "advisory_only": True,
            "order_eligible": False,
            "brief": _valid_brief(digest.filing_id),
            "stop_flags": [],
        }

    monkeypatch.setattr(wf, "run_edgar_catalyst_workflow", _good_fresh)
    assert defs.pydantic_dbos_edgar_catalyst_job.execute_in_process().success is True
    assert json.loads(receipt_path.read_text(encoding="utf-8"))["status"] == "OK"


# ---------------------------------------------------------------------------
# F2: Authenticate original SQLite record, never overwrite, check both entries
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "schema_mode",
    ["wrong_columns", "wrong_table_only", "view_instead_of_table", "corrupt_bytes"],
)
def test_f2_rejects_corrupt_or_tampered_sqlite_schema_with_zero_charge(
    funded_google_pool: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    schema_mode: str,
) -> None:
    pool = funded_google_pool
    state_dir = tmp_path / f"state-{schema_mode}"
    state_dir.mkdir(parents=True, exist_ok=True)
    db_path = state_dir / "idempotency_register.sqlite"
    if schema_mode == "corrupt_bytes":
        db_path.write_bytes(b"not-a-sqlite-database-at-all")
    elif schema_mode == "wrong_columns":
        with sqlite3.connect(db_path) as conn:
            conn.execute("CREATE TABLE edgar_catalyst_idempotency (id TEXT, payload TEXT)")
            conn.commit()
    elif schema_mode == "wrong_table_only":
        with sqlite3.connect(db_path) as conn:
            conn.execute("CREATE TABLE unrelated_table (x TEXT)")
            conn.commit()
    else:
        with sqlite3.connect(db_path) as conn:
            conn.execute("CREATE TABLE backing (a TEXT, b TEXT, c TEXT, d TEXT)")
            conn.execute(
                "CREATE VIEW edgar_catalyst_idempotency AS "
                "SELECT a AS idempotency_digest_sha256, b AS status, "
                "c AS receipt_json, d AS updated_at_utc FROM backing"
            )
            conn.commit()

    monkeypatch.setattr(
        wf,
        "_build_live_google_model",
        lambda *_a, **_k: pytest.fail("must never build model on bad schema"),
    )
    ledger_before = pool.ledger.path.read_bytes()
    cfg = wf.WorkflowRunConfig(
        daily_budget_usd=Decimal("0.50"),
        provider="google",
        model="gemini-3.5-flash-lite",
        state_dir=state_dir,
    )
    with pytest.raises((RuntimeError, sqlite3.DatabaseError)):
        wf.run_edgar_catalyst_workflow(_digest(), cfg, use_dbos=False, clock=lambda: NOW)
    assert pool.ledger.path.read_bytes() == ledger_before
    assert pool.kinds() == ["opening"]


@pytest.mark.parametrize(
    "case",
    [
        "stale_48h",
        "future_skew_1h",
        "bad_timestamp",
        "empty_brief_none",
        "empty_brief_dict",
        "stub_brief_only_accession",
        "whitespace_rationale",
        "wrong_filing_id",
        "missing_filing_id",
        "wrong_idempotency_digest",
        "missing_idempotency_digest",
        "unsafe_order_eligible_true",
        "unsafe_advisory_only_false",
        "db_meter_failed_json_ok",
        "db_completed_json_meter_failed",
        "db_completed_json_reserved",
        "db_completed_ok_with_stop_flags",
        "db_unknown_status",
        "non_dict_json",
    ],
)
def test_f2_workflow_rejects_unauthenticated_record_without_retry_or_charge(
    funded_google_pool: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    case: str,
) -> None:
    pool = funded_google_pool
    digest = _digest("acc-f2-001")
    state_dir = tmp_path / f"state-{case}"
    cfg = wf.WorkflowRunConfig(
        daily_budget_usd=Decimal("0.50"),
        provider="google",
        model="gemini-3.5-flash-lite",
        state_dir=state_dir,
    )
    idem = wf.compute_filing_idempotency_digest(
        digest, provider="google", model="gemini-3.5-flash-lite"
    )
    fresh_ts = NOW.isoformat().replace("+00:00", "Z")
    db_status = "COMPLETED"
    updated_at = fresh_ts
    receipt: Any = _valid_receipt(filing_id=digest.filing_id, idem_digest=idem)

    if case == "stale_48h":
        updated_at = (NOW - timedelta(hours=48)).isoformat().replace("+00:00", "Z")
    elif case == "future_skew_1h":
        updated_at = (NOW + timedelta(hours=1)).isoformat().replace("+00:00", "Z")
    elif case == "bad_timestamp":
        updated_at = "not-a-timestamp"
    elif case == "empty_brief_none":
        receipt["brief"] = None
    elif case == "empty_brief_dict":
        receipt["brief"] = {}
    elif case == "stub_brief_only_accession":
        receipt["brief"] = {"accession": digest.filing_id}
    elif case == "whitespace_rationale":
        receipt["brief"]["rationale"] = "   "
    elif case == "wrong_filing_id":
        receipt["filing_id"] = "acc-WRONG-OTHER-999"
    elif case == "missing_filing_id":
        receipt.pop("filing_id")
    elif case == "wrong_idempotency_digest":
        receipt["idempotency_digest_sha256"] = "0" * 64
    elif case == "missing_idempotency_digest":
        receipt.pop("idempotency_digest_sha256")
    elif case == "unsafe_order_eligible_true":
        receipt["order_eligible"] = True
    elif case == "unsafe_advisory_only_false":
        receipt["advisory_only"] = False
    elif case == "db_meter_failed_json_ok":
        db_status = "METER_FAILED"
        receipt["status"] = "OK"
    elif case == "db_completed_json_meter_failed":
        db_status = "COMPLETED"
        receipt["status"] = "METER_FAILED"
    elif case == "db_completed_json_reserved":
        db_status = "COMPLETED"
        receipt["status"] = "RESERVED"
    elif case == "db_completed_ok_with_stop_flags":
        receipt["stop_flags"] = ["served_model_mismatch"]
    elif case == "db_unknown_status":
        db_status = "CORRUPT_STATUS"
    elif case == "non_dict_json":
        receipt = ["not", "an", "object"]

    db_path = state_dir / "idempotency_register.sqlite"
    _seed_sqlite_row(
        db_path,
        key=idem,
        db_status=db_status,
        receipt_json=json.dumps(receipt),
        updated_at_utc=updated_at,
    )

    reserve_calls: list[str] = []
    orig_reserve = wf.IdempotencyRegister.reserve

    def _spy_reserve(self: wf.IdempotencyRegister, key: str, *a: Any, **k: Any) -> bool:
        reserve_calls.append(key)
        return orig_reserve(self, key, *a, **k)

    monkeypatch.setattr(wf.IdempotencyRegister, "reserve", _spy_reserve)
    monkeypatch.setattr(
        wf,
        "_build_live_google_model",
        lambda *_a, **_k: pytest.fail("must never retry or call provider"),
    )
    ledger_before = pool.ledger.path.read_bytes()

    with pytest.raises(RuntimeError):
        wf.run_edgar_catalyst_workflow(digest, cfg, use_dbos=False, clock=lambda: NOW)

    assert reserve_calls == []
    assert pool.ledger.path.read_bytes() == ledger_before
    assert pool.kinds() == ["opening"]
    with sqlite3.connect(db_path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM edgar_catalyst_idempotency").fetchone()[0] == 1


@pytest.mark.parametrize(
    "bad_case",
    [
        "stale",
        "empty_brief",
        "wrong_filing_id",
        "wrong_digest",
        "unsafe_order_eligible",
        "conflicting_status",
    ],
)
def test_f2_rejects_bad_sqlite_records_at_both_systemd_and_dagster_entries(
    funded_google_pool: Any,
    monkeypatch: pytest.MonkeyPatch,
    bad_case: str,
) -> None:
    pool = funded_google_pool
    _job_env(monkeypatch)
    manifests_dir = pool.data_root / "manifests"
    state_dir = manifests_dir / "edgar_catalyst_state"
    db_path = state_dir / "idempotency_register.sqlite"
    receipt_path = manifests_dir / "weekday_pydantic_dbos_edgar_catalyst_receipt.json"
    digest = defs._load_prewall_edgar_digest(manifests_dir)
    idem = wf.compute_filing_idempotency_digest(
        digest, provider="google", model="gemini-3.5-flash-lite"
    )
    now_wall = datetime.now(UTC)
    updated_at = now_wall.isoformat().replace("+00:00", "Z")
    db_status = "COMPLETED"
    rec = _valid_receipt(filing_id=digest.filing_id, idem_digest=idem)
    if bad_case == "stale":
        updated_at = (now_wall - timedelta(hours=48)).isoformat().replace("+00:00", "Z")
    elif bad_case == "empty_brief":
        rec["brief"] = None
    elif bad_case == "wrong_filing_id":
        rec["filing_id"] = "acc-WRONG-999"
    elif bad_case == "wrong_digest":
        rec["idempotency_digest_sha256"] = "1" * 64
    elif bad_case == "unsafe_order_eligible":
        rec["order_eligible"] = True
    elif bad_case == "conflicting_status":
        db_status = "METER_FAILED"
        rec["status"] = "OK"

    _seed_sqlite_row(
        db_path,
        key=idem,
        db_status=db_status,
        receipt_json=json.dumps(rec),
        updated_at_utc=updated_at,
    )
    ledger_before = pool.ledger.path.read_bytes()

    # 1. Systemd entry under python -O must fail closed, write no receipt, make zero charges.
    proc = _run_edgar_unit_under_python_o(
        data_root=pool.data_root,
        pool_label=pool.label,
        use_real_workflow=True,
    )
    assert proc.returncode != 0, proc.stdout
    assert '"status": "OK"' not in proc.stdout
    assert not receipt_path.exists()
    assert pool.ledger.path.read_bytes() == ledger_before

    # 2. Dagster entry must also reject fail-closed, write no receipt, make zero charges.
    monkeypatch.setattr(
        wf,
        "_build_live_google_model",
        lambda *_a, **_k: pytest.fail("Dagster must never call provider after bad record"),
    )
    with pytest.raises(RuntimeError):
        defs.pydantic_dbos_edgar_catalyst_job.execute_in_process()
    assert not receipt_path.exists()
    assert pool.ledger.path.read_bytes() == ledger_before
    assert pool.kinds() == ["opening"]


@pytest.mark.parametrize(
    ("label", "overrides"),
    [
        ("unsafe_order_eligible", {"order_eligible": True}),
        ("unsafe_advisory_false", {"advisory_only": False}),
        ("missing_advisory_flags", {"advisory_only": None, "order_eligible": None}),
        ("failed_meter_status", {"status": "METER_FAILED"}),
        ("failed_stopped_status", {"status": "STOPPED_SERVED_MODEL_MISMATCH"}),
        ("empty_brief", {"brief": None}),
        ("wrong_filing_id", {"filing_id": "acc-OTHER-FILING"}),
        ("invalid_digest", {"idempotency_digest_sha256": "not-a-sha256"}),
        (
            "stale_updated_at",
            {
                "original_updated_at_utc": (datetime.now(UTC) - timedelta(hours=48))
                .isoformat()
                .replace("+00:00", "Z")
            },
        ),
    ],
)
def test_f2_dagster_dedup_path_enforces_safety_and_never_writes_reused_on_reject(
    funded_google_pool: Any,
    monkeypatch: pytest.MonkeyPatch,
    label: str,
    overrides: dict[str, Any],
) -> None:
    _job_env(monkeypatch)
    base_dedup: dict[str, Any] = {
        "schema_version": "tier0.edgar-catalyst-workflow.v2",
        "status": "OK",
        "deduplicated": True,
        "filing_id": "acc-20260924-scheduled-ref-001",
        "idempotency_digest_sha256": "a" * 64,
        "original_updated_at_utc": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "advisory_only": True,
        "order_eligible": False,
        "brief": _valid_brief("acc-20260924-scheduled-ref-001"),
        "stop_flags": [],
        "request_count": 0,
        "dedup_cost_usd": "0",
    }
    bad = {**base_dedup, **overrides}
    monkeypatch.setattr(wf, "run_edgar_catalyst_workflow", lambda *_a, **_k: bad)
    receipt_path = (
        funded_google_pool.data_root
        / "manifests"
        / "weekday_pydantic_dbos_edgar_catalyst_receipt.json"
    )
    with pytest.raises(RuntimeError):
        defs.pydantic_dbos_edgar_catalyst_job.execute_in_process()
    assert not receipt_path.exists(), f"Dagster wrote REUSED receipt for rejected case {label}"
    assert funded_google_pool.kinds() == ["opening"]


@pytest.mark.parametrize(
    "bypass",
    [
        "different_brief_accession",
        "missing_schema_version",
        "bogus_schema_version",
        "non_str_schema_version",
        "stored_deduplicated_str_false",
        "stored_deduplicated_str_true",
        "stored_deduplicated_int_one",
        "stored_deduplicated_int_zero",
        "stored_deduplicated_null",
        "stored_deduplicated_missing",
        "arbitrary_matching_legacy_key_exact",
        "arbitrary_matching_legacy_key_suffixed",
    ],
)
def test_f2_rejects_round2_bypasses_across_workflow_systemd_and_dagster(
    funded_google_pool: Any,
    monkeypatch: pytest.MonkeyPatch,
    bypass: str,
) -> None:
    pool = funded_google_pool
    _job_env(monkeypatch)
    manifests_dir = pool.data_root / "manifests"
    state_dir = manifests_dir / "edgar_catalyst_state"
    db_path = state_dir / "idempotency_register.sqlite"
    receipt_path = manifests_dir / "weekday_pydantic_dbos_edgar_catalyst_receipt.json"
    digest = defs._load_prewall_edgar_digest(manifests_dir)
    cfg = wf.WorkflowRunConfig(
        daily_budget_usd=Decimal("0.50"),
        provider="google",
        model="gemini-3.5-flash-lite",
        state_dir=state_dir,
    )
    v2_idem = wf.compute_filing_idempotency_digest(
        digest, provider="google", model="gemini-3.5-flash-lite"
    )
    now_wall = datetime.now(UTC)
    updated_at = now_wall.isoformat().replace("+00:00", "Z")
    row_key = v2_idem
    rec = _valid_receipt(filing_id=digest.filing_id, idem_digest=v2_idem)

    if bypass == "different_brief_accession":
        rec["brief"] = _valid_brief("acc-COMPLETELY-OTHER-FILING-999")
    elif bypass == "missing_schema_version":
        rec.pop("schema_version")
    elif bypass == "bogus_schema_version":
        rec["schema_version"] = "tier0.edgar-catalyst-workflow.v999"
    elif bypass == "non_str_schema_version":
        rec["schema_version"] = 2
    elif bypass == "stored_deduplicated_str_false":
        rec["deduplicated"] = "false"
    elif bypass == "stored_deduplicated_str_true":
        rec["deduplicated"] = "true"
    elif bypass == "stored_deduplicated_int_one":
        rec["deduplicated"] = 1
    elif bypass == "stored_deduplicated_int_zero":
        rec["deduplicated"] = 0
    elif bypass == "stored_deduplicated_null":
        rec["deduplicated"] = None
    elif bypass == "stored_deduplicated_missing":
        rec.pop("deduplicated")
    elif bypass == "arbitrary_matching_legacy_key_exact":
        row_key = "b" * 64
        rec = _valid_receipt(filing_id=digest.filing_id, idem_digest=row_key, run_id=None)
    elif bypass == "arbitrary_matching_legacy_key_suffixed":
        row_key = "c" * 64
        rec = _valid_receipt(
            filing_id=f"{digest.filing_id}-run-abcdef012345",
            idem_digest=row_key,
            run_id=None,
        )

    _seed_sqlite_row(
        db_path,
        key=row_key,
        db_status="COMPLETED",
        receipt_json=json.dumps(rec),
        updated_at_utc=updated_at,
    )
    ledger_before = pool.ledger.path.read_bytes()

    # 1. Workflow entry must reject with zero reservations, zero charges, zero retries.
    reserve_calls: list[str] = []
    orig_reserve = wf.IdempotencyRegister.reserve

    def _spy_reserve(self: wf.IdempotencyRegister, key: str, *a: Any, **k: Any) -> bool:
        reserve_calls.append(key)
        return orig_reserve(self, key, *a, **k)

    monkeypatch.setattr(wf.IdempotencyRegister, "reserve", _spy_reserve)
    monkeypatch.setattr(
        wf,
        "_build_live_google_model",
        lambda *_a, **_k: pytest.fail(f"{bypass}: must never retry or invoke provider"),
    )
    with pytest.raises(RuntimeError):
        wf.run_edgar_catalyst_workflow(digest, cfg, use_dbos=False, clock=lambda: now_wall)
    assert reserve_calls == []
    assert pool.ledger.path.read_bytes() == ledger_before
    assert pool.kinds() == ["opening"]
    with sqlite3.connect(db_path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM edgar_catalyst_idempotency").fetchone()[0] == 1

    # 2. Systemd entry must reject under BOTH normal python and python -O.
    for optimize in (False, True):
        proc = _run_edgar_unit_under_python_o(
            data_root=pool.data_root,
            pool_label=pool.label,
            use_real_workflow=True,
            optimize=optimize,
        )
        assert proc.returncode != 0, f"{bypass} (optimize={optimize}): {proc.stdout!r}"
        assert '"status": "OK"' not in proc.stdout
        assert '"status": "REUSED"' not in proc.stdout
        assert not receipt_path.exists()
        assert pool.ledger.path.read_bytes() == ledger_before

    # 3. Dagster entry must reject fail-closed with no receipt and zero charges.
    with pytest.raises(RuntimeError):
        defs.pydantic_dbos_edgar_catalyst_job.execute_in_process()
    assert not receipt_path.exists()
    assert pool.ledger.path.read_bytes() == ledger_before
    assert pool.kinds() == ["opening"]


@pytest.mark.parametrize(
    "label",
    [
        "different_brief_accession",
        "missing_schema_version",
        "bogus_schema_version",
        "missing_deduplicated",
        "deduplicated_str_true",
        "deduplicated_int_one",
        "deduplicated_null",
    ],
)
def test_f2_dagster_and_systemd_reject_direct_mock_bypasses(
    funded_google_pool: Any,
    monkeypatch: pytest.MonkeyPatch,
    label: str,
) -> None:
    _job_env(monkeypatch)
    receipt_path = (
        funded_google_pool.data_root
        / "manifests"
        / "weekday_pydantic_dbos_edgar_catalyst_receipt.json"
    )
    bad: dict[str, Any] = {
        "schema_version": "tier0.edgar-catalyst-workflow.v2",
        "status": "OK",
        "deduplicated": True,
        "filing_id": "acc-20260924-scheduled-ref-001",
        "idempotency_digest_sha256": "a" * 64,
        "original_updated_at_utc": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "advisory_only": True,
        "order_eligible": False,
        "brief": _valid_brief("acc-20260924-scheduled-ref-001"),
        "stop_flags": [],
        "request_count": 0,
        "dedup_cost_usd": "0",
    }
    if label == "different_brief_accession":
        bad["brief"] = _valid_brief("acc-MISMATCHED-999")
    elif label == "missing_schema_version":
        bad.pop("schema_version", None)
    elif label == "bogus_schema_version":
        bad["schema_version"] = "tier0.bogus.v9"
    elif label == "missing_deduplicated":
        bad.pop("deduplicated", None)
    elif label == "deduplicated_str_true":
        bad["deduplicated"] = "true"
    elif label == "deduplicated_int_one":
        bad["deduplicated"] = 1
    elif label == "deduplicated_null":
        bad["deduplicated"] = None

    # Dagster rejects without writing receipt.
    monkeypatch.setattr(wf, "run_edgar_catalyst_workflow", lambda *_a, **_k: bad)
    with pytest.raises(RuntimeError):
        defs.pydantic_dbos_edgar_catalyst_job.execute_in_process()
    assert not receipt_path.exists(), f"Dagster accepted direct mock bypass {label}"

    # Systemd rejects under both normal python and python -O without writing receipt.
    for optimize in (False, True):
        proc = _run_edgar_unit_under_python_o(
            data_root=funded_google_pool.data_root,
            pool_label=funded_google_pool.label,
            mock_receipt=bad,
            optimize=optimize,
        )
        assert proc.returncode != 0, (
            f"systemd accepted {label} (optimize={optimize}): {proc.stdout}"
        )
        assert '"status": "OK"' not in proc.stdout
        assert '"status": "REUSED"' not in proc.stdout
        assert not receipt_path.exists()
    assert funded_google_pool.kinds() == ["opening"]


def test_f2_legacy_funded_replay_refuses_missing_run_id(
    tmp_path: Path,
) -> None:
    digest = _digest("acc-legacy-001")
    cfg = wf.WorkflowRunConfig(
        daily_budget_usd=Decimal("0.50"),
        provider="google",
        model="gemini-4-neon",
        max_output_tokens=5120,
        state_dir=tmp_path / "suffixed",
    )
    v2_idem = wf.compute_filing_idempotency_digest(digest, provider="google", model="gemini-4-neon")
    legacy_filing_id = "acc-legacy-001-run-abcdef012345"
    legacy_key = wf._legacy_invocation_digest(replace(digest, filing_id=legacy_filing_id), cfg)
    assert legacy_key != v2_idem
    legacy_receipt = _valid_receipt(
        filing_id=legacy_filing_id,
        idem_digest=legacy_key,
        run_id=None,
    )
    _seed_sqlite_row(
        tmp_path / "suffixed" / "idempotency_register.sqlite",
        key=legacy_key,
        db_status="COMPLETED",
        receipt_json=json.dumps(legacy_receipt),
        updated_at_utc=NOW.isoformat().replace("+00:00", "Z"),
    )

    with pytest.raises(RuntimeError, match="run_id"):
        wf.run_edgar_catalyst_workflow(digest, cfg, use_dbos=False, clock=lambda: NOW)


def test_f2_never_overwrites_original_filing_id_or_digest_on_legacy_replay(
    tmp_path: Path,
) -> None:
    digest = _digest("acc-legacy-001")
    cfg = wf.WorkflowRunConfig(
        daily_budget_usd=Decimal("0.50"),
        provider="google",
        model="gemini-4-neon",
        max_output_tokens=5120,
        state_dir=tmp_path / "suffixed",
    )
    v2_idem = wf.compute_filing_idempotency_digest(digest, provider="google", model="gemini-4-neon")
    legacy_filing_id = "acc-legacy-001-run-abcdef012345"
    legacy_key = wf._legacy_invocation_digest(replace(digest, filing_id=legacy_filing_id), cfg)
    assert legacy_key != v2_idem
    legacy_receipt = _valid_receipt(
        filing_id=legacy_filing_id,
        idem_digest=legacy_key,
        run_id="legacy-run",
    )
    _seed_sqlite_row(
        tmp_path / "suffixed" / "idempotency_register.sqlite",
        key=legacy_key,
        db_status="COMPLETED",
        receipt_json=json.dumps(legacy_receipt),
        updated_at_utc=NOW.isoformat().replace("+00:00", "Z"),
    )

    replay = wf.run_edgar_catalyst_workflow(digest, cfg, use_dbos=False, clock=lambda: NOW)
    assert replay["deduplicated"] is True
    assert replay["status"] == "OK"
    assert replay["filing_id"] == legacy_filing_id
    assert replay["idempotency_digest_sha256"] == legacy_key
    assert replay["original_receipt"] == legacy_receipt

    # Valid model-rotated v1 record: original run used gemini-3.5-flash-lite, now gemini-4-neon.
    old_cfg = replace(cfg, model="gemini-3.5-flash-lite", state_dir=tmp_path / "rotated")
    rotated_key = wf._legacy_invocation_digest(replace(digest, filing_id=legacy_filing_id), old_cfg)
    rotated_receipt = _valid_receipt(
        filing_id=legacy_filing_id,
        idem_digest=rotated_key,
        run_id="legacy-run",
    )
    rotated_receipt["telemetry"] = {
        "provider": "google",
        "model": "gemini-3.5-flash-lite",
        "estimated_total_cost_usd": "0.000645",
    }
    _seed_sqlite_row(
        tmp_path / "rotated" / "idempotency_register.sqlite",
        key=rotated_key,
        db_status="COMPLETED",
        receipt_json=json.dumps(rotated_receipt),
        updated_at_utc=NOW.isoformat().replace("+00:00", "Z"),
    )
    rotated_replay = wf.run_edgar_catalyst_workflow(
        digest, replace(cfg, state_dir=tmp_path / "rotated"), use_dbos=False, clock=lambda: NOW
    )
    assert rotated_replay["deduplicated"] is True and rotated_replay["status"] == "OK"
    assert rotated_replay["filing_id"] == legacy_filing_id
    assert rotated_replay["idempotency_digest_sha256"] == rotated_key


def test_f2_preserves_meter_failed_reserved_two_tick_and_fresh_controls(
    funded_google_pool: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pool = funded_google_pool
    cfg = wf.WorkflowRunConfig(
        daily_budget_usd=Decimal("0.50"),
        provider="google",
        model="gemini-3.5-flash-lite",
        state_dir=tmp_path / "controls",
    )
    reg = wf.IdempotencyRegister(tmp_path / "controls" / "idempotency_register.sqlite")

    # 1. Exact and suffixed legacy METER_FAILED refusal preserved.
    exact_d = _digest("acc-ctrl-mf-exact")
    exact_k = wf._legacy_invocation_digest(exact_d, cfg)
    exact_rec = {
        "schema_version": "tier0.edgar-catalyst-receipt.v1",
        "status": "METER_FAILED",
        "filing_id": exact_d.filing_id,
        "advisory_only": True,
        "order_eligible": False,
        "stop_flags": ["METER_PUBLISH_FAILED"],
    }
    assert reg.reserve(exact_k, {"filing_id": exact_d.filing_id})
    reg.mark_completed(exact_k, exact_rec)

    suff_d = _digest("acc-ctrl-mf-suff")
    suff_k = "e" * 64
    suff_rec = {
        "schema_version": "tier0.edgar-catalyst-receipt.v1",
        "status": "METER_FAILED",
        "filing_id": f"{suff_d.filing_id}-run-0123456789ab",
        "advisory_only": True,
        "order_eligible": False,
        "stop_flags": ["METER_PUBLISH_FAILED"],
    }
    assert reg.reserve(suff_k, {"filing_id": suff_rec["filing_id"]})
    reg.mark_completed(suff_k, suff_rec)

    for target, expected_key, expected_fid in (
        (exact_d, exact_k, exact_d.filing_id),
        (suff_d, suff_k, suff_rec["filing_id"]),
    ):
        replay = wf.run_edgar_catalyst_workflow(target, cfg, use_dbos=False, clock=lambda: NOW)
        assert replay["deduplicated"] is True
        assert replay["status"] == "METER_FAILED"
        assert replay["idempotency_digest_sha256"] == expected_key
        assert replay["filing_id"] == expected_fid
        assert replay["request_count"] == 0 and replay["dedup_cost_usd"] == "0"

    # 2. Active RESERVED stays separated and refuses double-submit.
    res_d = _digest("acc-ctrl-reserved")
    res_k = wf.compute_filing_idempotency_digest(
        res_d, provider="google", model="gemini-3.5-flash-lite"
    )
    assert reg.reserve(res_k, {"filing_id": res_d.filing_id})
    with pytest.raises(RuntimeError, match="reservation already active"):
        wf.run_edgar_catalyst_workflow(res_d, cfg, use_dbos=False, clock=lambda: NOW)

    # 3. Valid fresh run + valid two-tick dedup control (offline mock agent).
    fresh_d = _digest("acc-ctrl-fresh")
    call_count = 0

    class _SpyAgent:
        def __init__(self, **_kw: Any) -> None:
            pass

        def run_sync(self, *_a: Any, **_k: Any) -> Any:
            nonlocal call_count
            call_count += 1
            return SimpleNamespace(
                output=wf.CatalystTriageBrief.model_validate(_valid_brief(fresh_d.filing_id)),
                usage=SimpleNamespace(
                    requests=1,
                    input_tokens=500,
                    output_tokens=100,
                    cache_read_tokens=0,
                    cache_write_tokens=0,
                    unmeasured_requests=0,
                    details={"thoughts_tokens": 10},
                ),
                response=SimpleNamespace(
                    model_name="gemini-3.5-flash-lite",
                    provider_details={"finish_reason": "STOP", "service_tier": "standard"},
                    provider_response_id="resp-ctrl-1",
                    timestamp=NOW,
                ),
            )

    orig_import = wf.importlib.import_module
    monkeypatch.setattr(
        wf.importlib,
        "import_module",
        lambda name, pkg=None: (
            SimpleNamespace(
                Agent=_SpyAgent,
                PromptedOutput=lambda cls: cls,
                UsageLimits=lambda **_kw: None,
            )
            if name == "pydantic_ai"
            else orig_import(name, pkg)
        ),
    )

    first = wf.run_edgar_catalyst_workflow(
        fresh_d,
        cfg,
        model_override=pytest.importorskip("pydantic_ai.models.test").TestModel(),
        mlflow_logger=lambda _p: ("1", "run-ctrl-1"),
        use_dbos=False,
        clock=lambda: NOW,
    )
    assert first["status"] == "OK" and first["deduplicated"] is False
    assert call_count == 1

    second = wf.run_edgar_catalyst_workflow(
        fresh_d,
        replace(cfg, run_id="tick-2-run-id"),
        model_override=pytest.importorskip("pydantic_ai.models.test").TestModel(),
        use_dbos=False,
        clock=lambda: NOW + timedelta(minutes=5),
    )
    assert second["status"] == "OK" and second["deduplicated"] is True
    assert second["filing_id"] == first["filing_id"]
    assert second["idempotency_digest_sha256"] == first["idempotency_digest_sha256"]
    assert second["original_receipt"] == first
    assert call_count == 1
    assert pool.kinds() == ["opening"]


# ---------------------------------------------------------------------------
# F3: Aggregate UTC-day cap bounded by min($20.00, monthly_cap, stricter_override)
# ---------------------------------------------------------------------------


def test_f3_daily_cap_hard_breaker_clamps_high_overrides_on_every_entry(tmp_path: Path) -> None:
    env_high = {
        "TIER0_DATA_ROOT": str(tmp_path),
        "TIER0_BANKED_API_POOL_LABEL": "WSL-G01",
        "TIER0_BANKED_API_POOL_MONTHLY_CAP_USD": "200.00",
        "TIER0_BANKED_API_POOL_DAILY_CAP_USD": "150.00",
    }
    assert ledger_mod.resolve_pool_daily_cap_usd(env=env_high) == Decimal("20.00")
    assert ledger_mod.resolve_pool_daily_cap_usd(
        override=Decimal("150.00"), monthly_cap_usd=Decimal("200.00")
    ) == Decimal("20.00")

    ledger = PoolLedger.from_env(env=env_high, pool_daily_cap_usd=Decimal("150.00"))
    ledger.open(month_to_date_spend_usd=Decimal("0"), reason="f3 test", now=NOW)
    assert ledger.pool_daily_cap_usd == Decimal("20.00")
    assert ledger.summarize(now=NOW)["pool_daily_cap_usd"] == "20.00"

    with pytest.raises(PoolLedgerCapExceededError, match="daily cap of USD 20.00"):
        ledger.check_daily_cap(
            {},
            Decimal("50.00"),
            pool_daily_cap_usd=Decimal("150.00"),
            monthly_cap_usd=Decimal("200.00"),
        )

    before = ledger.path.read_bytes()
    with pytest.raises(PoolLedgerCapExceededError, match="daily cap of USD 20.00"):
        ledger.reserve(
            job="edgar_catalyst",
            provider="google",
            model="gemini-4-neon",
            worst_case_usd=Decimal("50.00"),
            now=NOW,
            monthly_cap_usd=Decimal("200.00"),
            job_daily_budget_usd=Decimal("150.00"),
            pool_daily_cap_usd=Decimal("150.00"),
        )
    assert ledger.path.read_bytes() == before

    # Direct constructor entry cannot bypass the $20.00 breaker either.
    direct = PoolLedger(
        path=ledger.path,
        pool=ledger.pool,
        monthly_cap_usd=Decimal("200.00"),
        pool_daily_cap_usd=Decimal("150.00"),
    )
    assert direct.pool_daily_cap_usd == Decimal("20.00")
    assert direct.summarize(now=NOW)["pool_daily_cap_usd"] == "20.00"
    with pytest.raises(PoolLedgerCapExceededError, match="daily cap of USD 20.00"):
        direct.reserve(
            job="promptfoo_regression",
            provider="google",
            model="gemini-4-neon",
            worst_case_usd=Decimal("50.00"),
            now=NOW,
            monthly_cap_usd=Decimal("200.00"),
            pool_daily_cap_usd=Decimal("150.00"),
        )
    assert ledger.path.read_bytes() == before


def test_f3_stricter_overrides_and_exact_20_aggregate_control(tmp_path: Path) -> None:
    ledger = PoolLedger.from_env(
        env={
            "TIER0_DATA_ROOT": str(tmp_path),
            "TIER0_BANKED_API_POOL_LABEL": "WSL-G01",
            "TIER0_BANKED_API_POOL_MONTHLY_CAP_USD": "200.00",
        }
    )
    ledger.open(month_to_date_spend_usd=Decimal("0"), reason="f3 controls", now=NOW)

    # Stricter override ($10) wins over $20 default.
    assert ledger_mod.resolve_pool_daily_cap_usd(
        override=Decimal("10.00"), monthly_cap_usd=Decimal("200.00")
    ) == Decimal("10.00")
    # Monthly cap ($12) wins over $20 default and $15 override.
    assert ledger_mod.resolve_pool_daily_cap_usd(
        override=Decimal("15.00"), monthly_cap_usd=Decimal("12.00")
    ) == Decimal("12.00")
    # Invalid overrides still fail closed.
    for bad in (Decimal("0"), Decimal("-1"), Decimal("NaN"), Decimal("Infinity")):
        with pytest.raises(PoolLedgerError):
            ledger_mod.resolve_pool_daily_cap_usd(override=bad, monthly_cap_usd=Decimal("200.00"))

    # Exact $20.00 aggregate across two jobs succeeds; +$0.01 fails even with $150 override.
    ledger.reserve(
        job="edgar_catalyst",
        provider="google",
        model="gemini-4-neon",
        worst_case_usd=Decimal("12.00"),
        now=NOW,
        monthly_cap_usd=Decimal("200.00"),
        pool_daily_cap_usd=Decimal("150.00"),
    )
    ledger.reserve(
        job="promptfoo_regression",
        provider="google",
        model="gemini-4-neon",
        worst_case_usd=Decimal("8.00"),
        now=NOW,
        monthly_cap_usd=Decimal("200.00"),
        pool_daily_cap_usd=Decimal("150.00"),
    )
    with pytest.raises(PoolLedgerCapExceededError, match="daily cap of USD 20.00"):
        ledger.reserve(
            job="edgar_catalyst",
            provider="google",
            model="gemini-4-neon",
            worst_case_usd=Decimal("0.01"),
            now=NOW,
            monthly_cap_usd=Decimal("200.00"),
            pool_daily_cap_usd=Decimal("150.00"),
        )


# ---------------------------------------------------------------------------
# F4: Gemini 4 1.25x cache-write rate from 2027-01-12 (reserve + settle)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("model", "in_rate", "out_rate", "cached_rate", "batch_cached_rate"),
    [
        ("gemini-4-neon", "3.00", "15.00", "0.15", "0.075"),
        ("gemini-4-carbon", "4.00", "20.00", "0.20", "0.10"),
        ("gemini-4-hydrogen", "1.50", "7.50", "0.075", "0.0375"),
    ],
)
def test_f4_gemini4_cache_write_1_25x_from_2027_01_12_reserve_and_settle(
    model: str,
    in_rate: str,
    out_rate: str,
    cached_rate: str,
    batch_cached_rate: str,
) -> None:
    in_dec = Decimal(in_rate)
    out_dec = Decimal(out_rate)
    cached_dec = Decimal(cached_rate)
    batch_cached_dec = Decimal(batch_cached_rate)

    # 1. Reservation: pre-2027-01-12 preserves 1.00x; on/after 2027-01-12 UTC applies 1.25x.
    pre_expected_res = (Decimal(1000) * in_dec + Decimal(100) * out_dec) / MILLION
    post_expected_res = (
        Decimal(1000) * in_dec * Decimal("1.25") + Decimal(100) * out_dec
    ) / MILLION
    assert (
        dm.project_google_worst_case_usd(
            model=model, input_bound_bytes=1000, max_output_tokens=100, as_of=PRE_2027_01_12
        )
        == pre_expected_res
    )
    for post_moment in (POST_2027_01_12, POST_2027_01_12_EST):
        assert (
            dm.project_google_worst_case_usd(
                model=model, input_bound_bytes=1000, max_output_tokens=100, as_of=post_moment
            )
            == post_expected_res
        )

    # 2. Budget preflight agrees with reservation and rejects a 1.00x-only cap post-cutoff.
    assert (
        dm._assert_projected_spend_within_budget(
            provider="google",
            model=model,
            estimated_input_tokens=1000,
            max_output_tokens=100,
            is_batch=False,
            daily_budget_usd=pre_expected_res,
            as_of=PRE_2027_01_12,
        )
        == pre_expected_res
    )
    with pytest.raises(dm.DailyBudgetExceededError):
        dm._assert_projected_spend_within_budget(
            provider="google",
            model=model,
            estimated_input_tokens=1000,
            max_output_tokens=100,
            is_batch=False,
            daily_budget_usd=pre_expected_res,
            as_of=POST_2027_01_12,
        )
    assert (
        dm._assert_projected_spend_within_budget(
            provider="google",
            model=model,
            estimated_input_tokens=1000,
            max_output_tokens=100,
            is_batch=False,
            daily_budget_usd=post_expected_res,
            as_of=POST_2027_01_12,
        )
        == post_expected_res
    )

    # 3. Settlement without cache_write_tokens: pre-cutoff = 1.00x; post-cutoff = conservative
    #    1.25x on non-cached tokens WITHOUT inventing cache_creation or uncached counts.
    usage = {
        "input_tokens": 2000,
        "output_tokens": 500,
        "input_tokens_details": {"cached_tokens": 1000},
    }
    pre_tel = dm.compute_prompt_cache_telemetry(
        usage,
        provider="google",
        model=model,
        is_batch=False,
        cache_ttl="implicit",
        as_of=PRE_2027_01_12,
    )
    assert pre_tel.estimated_total_cost_usd == (
        (Decimal(1000) * in_dec + Decimal(1000) * cached_dec + Decimal(500) * out_dec) / MILLION
    )
    assert pre_tel.uncached_input_tokens == 1000
    assert pre_tel.cache_creation_input_tokens is None

    post_tel = dm.compute_prompt_cache_telemetry(
        usage,
        provider="google",
        model=model,
        is_batch=False,
        cache_ttl="implicit",
        as_of=POST_2027_01_12,
    )
    assert post_tel.estimated_total_cost_usd == (
        (
            Decimal(1000) * in_dec * Decimal("1.25")
            + Decimal(1000) * cached_dec
            + Decimal(500) * out_dec
        )
        / MILLION
    )
    assert post_tel.cache_creation_input_tokens is None
    assert post_tel.uncached_input_tokens is None
    assert post_tel.cache_read_input_tokens == 1000
    assert post_tel.total_input_tokens == 2000
    assert post_tel.output_tokens == 500

    # 4. Batch post-cutoff applies batch discount once on conservative 1.25x write bound.
    post_batch = dm.compute_prompt_cache_telemetry(
        usage,
        provider="google",
        model=model,
        is_batch=True,
        cache_ttl="implicit",
        as_of=POST_2027_01_12,
    )
    assert post_batch.estimated_total_cost_usd == (
        (
            Decimal(1000) * in_dec * Decimal("1.25") * Decimal("0.50")
            + Decimal(1000) * batch_cached_dec
            + Decimal(500) * out_dec * Decimal("0.50")
        )
        / MILLION
    )
    assert post_batch.cache_creation_input_tokens is None
    assert post_batch.uncached_input_tokens is None

    # 5. Explicit cache_write_tokens reported post-cutoff is exact (never double-counted).
    split_usage = {
        "input_tokens": 2000,
        "output_tokens": 500,
        "input_tokens_details": {"cached_tokens": 1000, "cache_write_tokens": 400},
    }
    split_tel = dm.compute_prompt_cache_telemetry(
        split_usage,
        provider="google",
        model=model,
        is_batch=False,
        cache_ttl="implicit",
        as_of=POST_2027_01_12,
    )
    assert split_tel.estimated_total_cost_usd == (
        (
            Decimal(600) * in_dec
            + Decimal(400) * in_dec * Decimal("1.25")
            + Decimal(1000) * cached_dec
            + Decimal(500) * out_dec
        )
        / MILLION
    )
    assert split_tel.uncached_input_tokens == 600
    assert split_tel.cache_creation_input_tokens == 400
    assert split_tel.cache_creation_5m_input_tokens == 400


def test_f4_edgar_and_promptfoo_thread_clock_into_gemini4_reserve_and_settle(
    tmp_path: Path,
) -> None:
    digest = _digest("acc-f4-clock")
    cfg = wf.WorkflowRunConfig(
        daily_budget_usd=Decimal("5.00"),
        provider="google",
        model="gemini-4-neon",
        max_output_tokens=5120,
        state_dir=tmp_path,
    )
    pf_pre = wf._preflight_validate(digest, cfg, now=PRE_WINDOW_2027_01_11)
    pf_straddle = wf._preflight_validate(digest, cfg, now=PRE_2027_01_12)
    pf_post = wf._preflight_validate(digest, cfg, now=POST_2027_01_12)
    assert Decimal(pf_post["projected_worst_case_usd"]) > Decimal(
        pf_pre["projected_worst_case_usd"]
    )
    # A request starting 1s before midnight UTC straddles the 2027-01-12 cutoff and reserves 1.25x.
    assert Decimal(pf_straddle["projected_worst_case_usd"]) == Decimal(
        pf_post["projected_worst_case_usd"]
    )
    in_bytes = int(pf_post["google_request_bound_bytes"])
    assert (
        Decimal(pf_post["projected_worst_case_usd"]) - Decimal(pf_pre["projected_worst_case_usd"])
        == (Decimal(in_bytes) * Decimal("0.25") * Decimal("3.00")) / MILLION
    )

    fake_result = SimpleNamespace(
        response=SimpleNamespace(
            model_name="gemini-4-neon",
            provider_details={"finish_reason": "STOP", "service_tier": "standard"},
        ),
        usage=SimpleNamespace(
            requests=1,
            input_tokens=in_bytes,
            output_tokens=5120,
            cache_read_tokens=0,
            cache_write_tokens=0,
            unmeasured_requests=0,
            details={"thoughts_tokens": 10},
        ),
    )
    guard = wf.SingleRequestGuard(
        max_request_bytes=in_bytes, sent=1, raw_model_version="gemini-4-neon"
    )
    settle_post, source_post, flags_post, _u, _f, _telemetry = wf._assess_google_response(
        fake_result,
        config=cfg,
        guard=guard,
        reserved_usd=Decimal(pf_post["projected_worst_case_usd"]),
        as_of=POST_2027_01_12,
    )
    assert source_post == "provider_usage" and flags_post == []
    assert settle_post == Decimal(pf_post["projected_worst_case_usd"])

    # Promptfoo suite loader also reflects 1.25x post-cutoff for Gemini 4.
    suite_pre = pf.load_paid_google_suite(
        pf.FRONTIER_NEON_LIVE_CONFIG, model="gemini-4-neon", as_of=PRE_2027_01_12
    )
    suite_post = pf.load_paid_google_suite(
        pf.FRONTIER_NEON_LIVE_CONFIG, model="gemini-4-neon", as_of=POST_2027_01_12
    )
    assert suite_post.suite_worst_case_usd > suite_pre.suite_worst_case_usd


def _install_offline_funded_google_edgar(
    monkeypatch: pytest.MonkeyPatch,
    *,
    digest: SecFilingDigest,
    input_tokens: int,
    output_tokens: int,
    cached_tokens: int = 0,
    on_call: Any | None = None,
) -> list[int]:
    calls: list[int] = []

    class _FundedSpyAgent:
        def __init__(self, **_kw: Any) -> None:
            pass

        def run_sync(self, *_a: Any, **_k: Any) -> Any:
            calls.append(1)
            if on_call is not None:
                on_call()
            return SimpleNamespace(
                output=wf.CatalystTriageBrief.model_validate(_valid_brief(digest.filing_id)),
                usage=SimpleNamespace(
                    requests=1,
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    cache_read_tokens=cached_tokens,
                    cache_write_tokens=0,
                    unmeasured_requests=0,
                    details={"thoughts_tokens": 10},
                ),
                response=SimpleNamespace(
                    model_name="gemini-4-neon",
                    provider_details={"finish_reason": "STOP", "service_tier": "standard"},
                    provider_response_id="resp-f4-neon",
                    timestamp=POST_2027_01_12_PLUS_1S,
                ),
            )

    orig_import = wf.importlib.import_module
    monkeypatch.setattr(
        wf.importlib,
        "import_module",
        lambda name, pkg=None: (
            SimpleNamespace(
                Agent=_FundedSpyAgent,
                PromptedOutput=lambda cls: cls,
                UsageLimits=lambda **_kw: None,
                UsageExtractionFailedWarning=UserWarning,
            )
            if name == "pydantic_ai"
            else orig_import(name, pkg)
        ),
    )
    monkeypatch.setattr(
        wf,
        "_build_live_google_model",
        lambda _cfg, _key, *, max_request_bytes: (
            "offline-funded-neon",
            wf.SingleRequestGuard(
                max_request_bytes=max_request_bytes,
                sent=1,
                raw_model_version="gemini-4-neon",
            ),
        ),
    )
    return calls


def test_f4_edgar_boundary_straddle_refuses_tight_cap_before_invocation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TIER0_DATA_ROOT", str(tmp_path))
    monkeypatch.setenv("TIER0_BANKED_API_POOL_LABEL", "F4-EDGAR")
    monkeypatch.setenv("TIER0_BANKED_API_POOL_MONTHLY_CAP_USD", "200.00")
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key-not-real")
    ledger = PoolLedger.from_env()
    ledger.open(
        month_to_date_spend_usd=Decimal("0"),
        reason="f4 boundary straddle",
        now=PRE_WINDOW_2027_01_11,
    )

    digest = _digest("acc-f4-straddle-refuse")
    probe_cfg = wf.WorkflowRunConfig(
        daily_budget_usd=Decimal("5.00"),
        provider="google",
        model="gemini-4-neon",
        max_output_tokens=5120,
        state_dir=tmp_path / "state-straddle",
    )
    in_bytes = int(
        wf._preflight_validate(digest, probe_cfg, now=PRE_WINDOW_2027_01_11)[
            "google_request_bound_bytes"
        ]
    )
    pre_only_cap = dm.project_google_worst_case_usd(
        model="gemini-4-neon",
        input_bound_bytes=in_bytes,
        max_output_tokens=5120,
        as_of=PRE_2027_01_12,
    )
    post_bound = dm.project_google_worst_case_usd(
        model="gemini-4-neon",
        input_bound_bytes=in_bytes,
        max_output_tokens=5120,
        as_of=POST_2027_01_12,
    )
    assert post_bound > pre_only_cap

    # 1. Starting at 2027-01-11T23:59:59Z with a 1.00x-only cap MUST refuse before invocation.
    calls = _install_offline_funded_google_edgar(
        monkeypatch, digest=digest, input_tokens=in_bytes, output_tokens=5120
    )
    ledger_before = ledger.path.read_bytes()
    tight_cfg = replace(probe_cfg, daily_budget_usd=pre_only_cap)
    with pytest.raises(dm.DailyBudgetExceededError):
        wf.run_edgar_catalyst_workflow(
            digest,
            tight_cfg,
            mlflow_logger=lambda _p: ("1", "run-f4"),
            use_dbos=False,
            clock=lambda: PRE_2027_01_12,
        )
    assert calls == []
    assert ledger.path.read_bytes() == ledger_before

    # 2. Clock advances from pre-window (12:00Z) at preflight to 23:59:59Z before gate/reserve:
    #    must still refuse before invocation without leaving a ledger or SQLite reservation.
    ticks = iter([PRE_WINDOW_2027_01_11, PRE_2027_01_12, PRE_2027_01_12, POST_2027_01_12_PLUS_1S])

    def _advancing_to_gate() -> datetime:
        return next(ticks, POST_2027_01_12_PLUS_1S)

    with pytest.raises(dm.DailyBudgetExceededError):
        wf.run_edgar_catalyst_workflow(
            _digest("acc-f4-advance-at-gate"),
            replace(tight_cfg, state_dir=tmp_path / "state-advance-gate"),
            mlflow_logger=lambda _p: ("1", "run-f4"),
            use_dbos=False,
            clock=_advancing_to_gate,
        )
    assert calls == []
    assert ledger.path.read_bytes() == ledger_before

    # 3. Genuine control well before cutoff (12:00Z): 1.00x cap succeeds cleanly.
    ctrl_digest = _digest("acc-f4-pre-window-ctrl")
    ctrl_calls = _install_offline_funded_google_edgar(
        monkeypatch, digest=ctrl_digest, input_tokens=in_bytes, output_tokens=5120
    )
    ctrl_res = wf.run_edgar_catalyst_workflow(
        ctrl_digest,
        replace(tight_cfg, state_dir=tmp_path / "state-pre-ctrl"),
        mlflow_logger=lambda _p: ("1", "run-f4-ctrl"),
        use_dbos=False,
        clock=lambda: PRE_WINDOW_2027_01_11,
    )
    assert ctrl_calls == [1]
    assert ctrl_res["status"] == "OK"
    meter = ctrl_res["genai_meter_receipt"]
    assert meter["written"] and meter["provider_time_used"] is False
    assert meter["provider_time_rejected_reason"] == "after_settlement"
    saved = json.loads((tmp_path / "manifests" / meter["filename"]).read_text())
    assert saved["provider_event_at_utc"] is None
    assert datetime.fromisoformat(saved["source_generated_at_utc"]) == PRE_WINDOW_2027_01_11
    assert ctrl_res["pool_ledger"]["settle_above_reserve"] is False
    assert Decimal(ctrl_res["pool_ledger"]["settled_usd"]) == pre_only_cap
    assert Decimal(ctrl_res["telemetry"]["estimated_total_cost_usd"]) == pre_only_cap


def test_f4_edgar_advancing_clock_settlement_and_telemetry_agree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TIER0_DATA_ROOT", str(tmp_path))
    monkeypatch.setenv("TIER0_BANKED_API_POOL_LABEL", "F4-EDGAR-CLOCK")
    monkeypatch.setenv("TIER0_BANKED_API_POOL_MONTHLY_CAP_USD", "200.00")
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key-not-real")
    ledger = PoolLedger.from_env()
    ledger.open(
        month_to_date_spend_usd=Decimal("0"),
        reason="f4 settlement telemetry consistency",
        now=PRE_WINDOW_2027_01_11,
    )

    # Direction A: request starts at 23:59:59Z, provider completes at 00:00:01Z ->
    # conservative 1.25x reserve covers 1.25x settlement, telemetry matches ledger exactly,
    # and no uncached/cache_creation counts are invented.
    digest_a = _digest("acc-f4-straddle-call")
    cfg_a = wf.WorkflowRunConfig(
        daily_budget_usd=Decimal("1.00"),
        provider="google",
        model="gemini-4-neon",
        max_output_tokens=5120,
        state_dir=tmp_path / "state-dir-a",
    )
    in_bytes_a = int(
        wf._preflight_validate(digest_a, cfg_a, now=PRE_WINDOW_2027_01_11)[
            "google_request_bound_bytes"
        ]
    )
    phase_a = {"now": PRE_2027_01_12}

    def _cross_midnight_during_call() -> None:
        phase_a["now"] = POST_2027_01_12_PLUS_1S

    _install_offline_funded_google_edgar(
        monkeypatch,
        digest=digest_a,
        input_tokens=in_bytes_a,
        output_tokens=5120,
        cached_tokens=0,
        on_call=_cross_midnight_during_call,
    )
    res_a = wf.run_edgar_catalyst_workflow(
        digest_a,
        cfg_a,
        mlflow_logger=lambda _p: ("1", "run-f4-a"),
        use_dbos=False,
        clock=lambda: phase_a["now"],
    )
    expected_125 = dm.project_google_worst_case_usd(
        model="gemini-4-neon",
        input_bound_bytes=in_bytes_a,
        max_output_tokens=5120,
        as_of=POST_2027_01_12,
    )
    assert res_a["status"] == "OK"
    assert res_a["pool_ledger"]["settle_above_reserve"] is False
    assert Decimal(res_a["pool_ledger"]["reserved_worst_case_usd"]) == expected_125
    assert Decimal(res_a["pool_ledger"]["settled_usd"]) == expected_125
    assert Decimal(res_a["telemetry"]["estimated_total_cost_usd"]) == expected_125
    assert res_a["telemetry"]["cache_creation_input_tokens"] is None
    assert res_a["telemetry"]["uncached_input_tokens"] is None

    # Direction B: request starts and settles at 23:59:59Z (1.00x), THEN clock advances to
    # 00:00:01Z before emit runs -> telemetry MUST still agree with the 1.00x ledger settlement!
    monkeypatch.setenv("TIER0_DATA_ROOT", str(tmp_path / "data-dir-b"))
    ledger_b = PoolLedger.from_env()
    ledger_b.open(
        month_to_date_spend_usd=Decimal("0"),
        reason="f4 settlement telemetry consistency dir B",
        now=PRE_WINDOW_2027_01_11,
    )
    digest_b = _digest("acc-f4-straddle-emit")
    cfg_b = replace(cfg_a, state_dir=tmp_path / "state-dir-b")
    in_bytes_b = int(
        wf._preflight_validate(digest_b, cfg_b, now=PRE_WINDOW_2027_01_11)[
            "google_request_bound_bytes"
        ]
    )
    phase_b = {"now": PRE_2027_01_12}
    orig_settle = PoolLedger.settle

    def _advance_after_settle(self: PoolLedger, *a: Any, **k: Any) -> Any:
        settled = orig_settle(self, *a, **k)
        phase_b["now"] = POST_2027_01_12_PLUS_1S
        return settled

    monkeypatch.setattr(PoolLedger, "settle", _advance_after_settle)
    _install_offline_funded_google_edgar(
        monkeypatch,
        digest=digest_b,
        input_tokens=in_bytes_b,
        output_tokens=5120,
        cached_tokens=0,
    )
    res_b = wf.run_edgar_catalyst_workflow(
        digest_b,
        cfg_b,
        mlflow_logger=lambda _p: ("1", "run-f4-b"),
        use_dbos=False,
        clock=lambda: phase_b["now"],
    )
    expected_100_b = dm.project_google_worst_case_usd(
        model="gemini-4-neon",
        input_bound_bytes=in_bytes_b,
        max_output_tokens=5120,
        as_of=PRE_2027_01_12,
    )
    expected_125_b = dm.project_google_worst_case_usd(
        model="gemini-4-neon",
        input_bound_bytes=in_bytes_b,
        max_output_tokens=5120,
        as_of=POST_2027_01_12,
    )
    assert res_b["status"] == "OK"
    assert res_b["pool_ledger"]["settle_above_reserve"] is False
    assert Decimal(res_b["pool_ledger"]["reserved_worst_case_usd"]) == expected_125_b
    assert Decimal(res_b["pool_ledger"]["settled_usd"]) == expected_100_b
    assert Decimal(res_b["telemetry"]["estimated_total_cost_usd"]) == expected_100_b
    assert res_b["telemetry"]["uncached_input_tokens"] == in_bytes_b
    assert res_b["telemetry"]["cache_creation_input_tokens"] is None


def _write_neon_promptfoo_suite(suite_dir: Path, *, num_cases: int = 2) -> Path:
    cfg, _ = write_paid_google_suite(
        suite_dir,
        num_cases=num_cases,
        provider_config={
            "maxRetries": 0,
            "generationConfig": {
                "maxOutputTokens": 512,
                "thinkingConfig": {"thinkingLevel": "LOW"},
            },
        },
    )
    text = cfg.read_text(encoding="utf-8").replace(
        "google:gemini-3.5-flash-lite", "google:gemini-4-neon"
    )
    cfg.write_text(text, encoding="utf-8")
    return cfg


def test_f4_promptfoo_boundary_straddle_and_single_settlement_clock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TIER0_DATA_ROOT", str(tmp_path / "data"))
    monkeypatch.setenv("TIER0_BANKED_API_POOL_LABEL", "F4-PROMPTFOO")
    monkeypatch.setenv("TIER0_BANKED_API_POOL_MONTHLY_CAP_USD", "200.00")
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key-not-real")
    monkeypatch.setattr(pf, "_require_google_http_status", lambda: None)
    monkeypatch.setattr(
        pf, "emit_promptfoo_telemetry", lambda *_a, **_k: {"otel_flush_ok": True, "stubbed": True}
    )
    ledger = PoolLedger.from_env()
    ledger.open(
        month_to_date_spend_usd=Decimal("0"),
        reason="f4 promptfoo boundary",
        now=PRE_WINDOW_2027_01_11,
    )

    neon_cfg = _write_neon_promptfoo_suite(tmp_path / "neon-suite", num_cases=2)
    fake = install_fake_promptfoo(tmp_path / "fake-bin", config_path=neon_cfg)
    pre_suite = pf.load_paid_google_suite(neon_cfg, model="gemini-4-neon", as_of=PRE_2027_01_12)
    post_suite = pf.load_paid_google_suite(neon_cfg, model="gemini-4-neon", as_of=POST_2027_01_12)
    assert post_suite.suite_worst_case_usd > pre_suite.suite_worst_case_usd
    # Give each case exact worst-case Gemini 4 usage (prompt == byte bound, output == 512)
    # so any stale 1.00x reserve would immediately trigger STOPPED_SETTLE_ABOVE_RESERVE!
    for idx, bound_bytes in enumerate(post_suite.case_input_bound_bytes):
        fake.behave(
            idx,
            mode="ok",
            usage={
                "prompt": bound_bytes,
                "completion": 462,
                "cached": 0,
                "total": bound_bytes + 512,
                "numRequests": 1,
                "completionDetails": {
                    "reasoning": 50,
                    "acceptedPrediction": 0,
                    "rejectedPrediction": 0,
                    "cacheReadInputTokens": 0,
                    "cacheCreationInputTokens": 0,
                },
            },
        )

    # 1. Tight 1.00x cap at 2027-01-11T23:59:59Z MUST refuse BEFORE invoking Promptfoo.
    ledger_before = ledger.path.read_bytes()
    with pytest.raises(dm.DailyBudgetExceededError):
        pf.run_promptfoo_suite(
            daily_budget_usd=pre_suite.suite_worst_case_usd,
            offline=False,
            provider="google",
            model="gemini-4-neon",
            config_path=neon_cfg,
            output_json_path=tmp_path / "out-refuse" / "pf.json",
            promptfoo_bin=str(fake.bin_path),
            clock=lambda: PRE_2027_01_12,
        )
    assert fake.eval_invocations() == []
    assert ledger.path.read_bytes() == ledger_before

    # 2. Advancing clock across 23:59:59Z -> 00:00:01Z during case 0:
    #    - reserves conservatively at 1.25x (zero settle_above_reserve),
    #    - ledger settlement and summary telemetry agree EXACTLY on the 1.25x total,
    #    - never invents cache_creation_input_tokens or uncached_input_tokens.
    phase = {"now": PRE_2027_01_12}
    real_run = pf.subprocess.run

    def _advance_during_eval(cmd: list[str], **kwargs: Any) -> Any:
        res = real_run(cmd, **kwargs)
        if len(cmd) >= 2 and cmd[1] == "eval":
            phase["now"] = POST_2027_01_12_PLUS_1S
        return res

    monkeypatch.setattr(pf.subprocess, "run", _advance_during_eval)
    straddle_out = tmp_path / "out-straddle" / "pf.json"
    straddle_out.parent.mkdir(parents=True, exist_ok=True)
    result = pf.run_promptfoo_suite(
        daily_budget_usd=Decimal("5.00"),
        offline=False,
        provider="google",
        model="gemini-4-neon",
        config_path=neon_cfg,
        output_json_path=straddle_out,
        promptfoo_bin=str(fake.bin_path),
        clock=lambda: phase["now"],
    )
    assert result["status"] == "OK"
    assert all(not c["settle_above_reserve"] for c in result["cases"])
    assert Decimal(result["pool_ledger"]["reserved_usd"]) == post_suite.suite_worst_case_usd
    assert Decimal(result["pool_ledger"]["settled_usd"]) == post_suite.suite_worst_case_usd
    assert Decimal(result["summary"]["telemetry"]["estimated_total_cost_usd"]) == (
        post_suite.suite_worst_case_usd
    )
    assert result["summary"]["telemetry"]["cache_creation_input_tokens"] is None
    assert result["summary"]["telemetry"]["uncached_input_tokens"] is None

    # 3. Mixed boundary suite: case 0 settles at 23:59:59Z (1.00x), case 1 settles at 00:00:01Z
    #    (1.25x) -> ledger total and telemetry total MUST still match to the exact Decimal!
    monkeypatch.setenv("TIER0_DATA_ROOT", str(tmp_path / "data-mixed"))
    mixed_ledger = PoolLedger.from_env()
    mixed_ledger.open(
        month_to_date_spend_usd=Decimal("0"),
        reason="f4 promptfoo mixed boundary",
        now=PRE_WINDOW_2027_01_11,
    )
    mixed_now = PRE_2027_01_12
    mixed_evals = 0

    def _advance_on_second_eval(cmd: list[str], **kwargs: Any) -> Any:
        nonlocal mixed_now, mixed_evals
        res = real_run(cmd, **kwargs)
        if len(cmd) >= 2 and cmd[1] == "eval":
            mixed_evals += 1
            if mixed_evals >= 2:
                mixed_now = POST_2027_01_12_PLUS_1S
        return res

    monkeypatch.setattr(pf.subprocess, "run", _advance_on_second_eval)
    mixed_out = tmp_path / "out-mixed" / "pf.json"
    mixed_out.parent.mkdir(parents=True, exist_ok=True)
    mixed_result = pf.run_promptfoo_suite(
        daily_budget_usd=Decimal("5.00"),
        offline=False,
        provider="google",
        model="gemini-4-neon",
        config_path=neon_cfg,
        output_json_path=mixed_out,
        promptfoo_bin=str(fake.bin_path),
        clock=lambda: mixed_now,
    )
    expected_mixed = pre_suite.case_worst_case_usd[0] + post_suite.case_worst_case_usd[1]
    assert mixed_result["status"] == "OK"
    assert all(not c["settle_above_reserve"] for c in mixed_result["cases"])
    assert Decimal(mixed_result["pool_ledger"]["settled_usd"]) == expected_mixed
    assert Decimal(mixed_result["summary"]["telemetry"]["estimated_total_cost_usd"]) == (
        expected_mixed
    )
    assert mixed_result["summary"]["telemetry"]["cache_creation_input_tokens"] is None
    assert mixed_result["summary"]["telemetry"]["uncached_input_tokens"] is None

    # 4. Pre-window control (12:00Z): tight 1.00x cap runs cleanly with exact 1.00x agreement.
    monkeypatch.setattr(pf.subprocess, "run", real_run)
    ctrl_ledger_dir = tmp_path / "data-ctrl"
    monkeypatch.setenv("TIER0_DATA_ROOT", str(ctrl_ledger_dir))
    ctrl_ledger = PoolLedger.from_env()
    ctrl_ledger.open(
        month_to_date_spend_usd=Decimal("0"),
        reason="f4 promptfoo pre-window ctrl",
        now=PRE_WINDOW_2027_01_11,
    )
    ctrl_out = tmp_path / "out-ctrl" / "pf.json"
    ctrl_out.parent.mkdir(parents=True, exist_ok=True)
    ctrl_result = pf.run_promptfoo_suite(
        daily_budget_usd=pre_suite.suite_worst_case_usd,
        offline=False,
        provider="google",
        model="gemini-4-neon",
        config_path=neon_cfg,
        output_json_path=ctrl_out,
        promptfoo_bin=str(fake.bin_path),
        clock=lambda: PRE_WINDOW_2027_01_11,
    )
    assert ctrl_result["status"] == "OK"
    assert Decimal(ctrl_result["pool_ledger"]["reserved_usd"]) == pre_suite.suite_worst_case_usd
    assert Decimal(ctrl_result["pool_ledger"]["settled_usd"]) == pre_suite.suite_worst_case_usd
    assert Decimal(ctrl_result["summary"]["telemetry"]["estimated_total_cost_usd"]) == (
        pre_suite.suite_worst_case_usd
    )
    assert ctrl_result["summary"]["telemetry"]["uncached_input_tokens"] == sum(
        pre_suite.case_input_bound_bytes
    )


@pytest.mark.parametrize("model", ["gemini-3.5-flash-lite", "gemini-3.8-flash"])
def test_f4_gemini3_and_embedding_unaffected_after_2027_01_12_and_naive_rejected(
    model: str,
) -> None:
    assert dm.project_google_worst_case_usd(
        model=model, input_bound_bytes=1000, max_output_tokens=100, as_of=PRE_2027_01_12
    ) == dm.project_google_worst_case_usd(
        model=model, input_bound_bytes=1000, max_output_tokens=100, as_of=POST_2027_01_12
    )
    usage = {
        "input_tokens": 2000,
        "output_tokens": 500,
        "input_tokens_details": {"cached_tokens": 1000},
    }
    pre_tel = dm.compute_prompt_cache_telemetry(
        usage, provider="google", model=model, cache_ttl="implicit", as_of=PRE_2027_01_12
    )
    post_tel = dm.compute_prompt_cache_telemetry(
        usage, provider="google", model=model, cache_ttl="implicit", as_of=POST_2027_01_12
    )
    assert pre_tel.estimated_total_cost_usd == post_tel.estimated_total_cost_usd
    assert post_tel.uncached_input_tokens == 1000

    emb_post = dm.compute_prompt_cache_telemetry(
        {"input_tokens": 1000},
        provider="google",
        model="gemini-embedding-2",
        cache_ttl="implicit",
        as_of=POST_2027_01_12,
    )
    assert emb_post.estimated_total_cost_usd == Decimal("0.0002")

    with pytest.raises(ValueError, match="timezone-aware"):
        dm.project_google_worst_case_usd(
            model="gemini-4-neon",
            input_bound_bytes=1000,
            max_output_tokens=100,
            as_of=datetime(2027, 1, 12, 0, 0),
        )
