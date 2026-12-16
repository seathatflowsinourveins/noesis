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
from tests.test_item827_google_meter_and_jobs import (
    _EDGAR_SERVICE,
    _job_env,
    _unit,
    _unit_inline_python,
)

import tier0_sota.definitions as defs

pytestmark = pytest.mark.usefixtures("no_live_broker_access")

REPO_ROOT = Path(__file__).resolve().parents[1]
MILLION = Decimal("1000000")
PRE_2027_01_12 = datetime(2027, 1, 11, 23, 59, 59, tzinfo=UTC)
POST_2027_01_12 = datetime(2027, 1, 12, 0, 0, 0, tzinfo=UTC)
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
) -> subprocess.CompletedProcess[str]:
    """Execute the exact inline code from tier0-sota-pydantic-dbos-edgar.service under python -O."""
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
            "import evals.edgar_catalyst_workflow as _wf\n"
            f"_mock = {mock_receipt!r}\n"
            "_wf.run_edgar_catalyst_workflow = lambda *_a, **_k: _mock\n"
            f"exec({unit_code!r}, {{}})\n"
        )
    return subprocess.run(  # noqa: S603
        [sys.executable, "-O", "-B", "-c", wrapper],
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
    proc = _run_edgar_unit_under_python_o(
        data_root=funded_google_pool.data_root,
        pool_label=funded_google_pool.label,
        mock_receipt=broken_receipt,
    )
    assert proc.returncode != 0, f"{label} unexpectedly exited 0 under python -O: {proc.stdout!r}"
    assert '"status": "OK"' not in proc.stdout, proc.stdout
    receipt_path = (
        funded_google_pool.data_root
        / "manifests"
        / "weekday_pydantic_dbos_edgar_catalyst_receipt.json"
    )
    assert not receipt_path.exists(), f"{label} must never write an outer OK receipt"
    unit_code = _unit_inline_python(_unit(_EDGAR_SERVICE))
    tree = ast.parse(unit_code)
    assert not any(isinstance(node, ast.Assert) for node in ast.walk(tree)), (
        "systemd inline script must not rely on bare assert"
    )


def test_f1_edgar_service_valid_controls_pass_under_python_o(funded_google_pool: Any) -> None:
    fresh = {
        "status": "OK",
        "deduplicated": False,
        "advisory_only": True,
        "order_eligible": False,
        "filing_id": "acc-20260924-scheduled-ref-001",
        "pool_ledger": {"settled_usd": "0.000645"},
        "observability": {},
        "telemetry": {},
    }
    proc_fresh = _run_edgar_unit_under_python_o(
        data_root=funded_google_pool.data_root,
        pool_label=funded_google_pool.label,
        mock_receipt=fresh,
    )
    assert proc_fresh.returncode == 0, proc_fresh.stderr
    out_fresh = json.loads(proc_fresh.stdout)
    assert out_fresh["status"] == "OK" and out_fresh["deduplicated"] is False

    dedup = {
        "status": "OK",
        "deduplicated": True,
        "advisory_only": True,
        "order_eligible": False,
        "filing_id": "acc-20260924-scheduled-ref-001",
        "idempotency_digest_sha256": "a" * 64,
        "brief": _valid_brief("acc-20260924-scheduled-ref-001"),
        "request_count": 0,
        "dedup_cost_usd": "0",
    }
    proc_dedup = _run_edgar_unit_under_python_o(
        data_root=funded_google_pool.data_root,
        pool_label=funded_google_pool.label,
        mock_receipt=dedup,
    )
    assert proc_dedup.returncode == 0, proc_dedup.stderr
    out_dedup = json.loads(proc_dedup.stdout)
    assert out_dedup["status"] == "OK" and out_dedup["deduplicated"] is True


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


def test_f2_never_overwrites_original_filing_id_or_digest_on_legacy_replay(
    tmp_path: Path,
) -> None:
    digest = _digest("acc-legacy-001")
    cfg = wf.WorkflowRunConfig(
        daily_budget_usd=Decimal("0.50"),
        provider="google",
        model="gemini-4-neon",
        state_dir=tmp_path,
    )
    v2_idem = wf.compute_filing_idempotency_digest(digest, provider="google", model="gemini-4-neon")
    legacy_key = "b" * 64
    assert legacy_key != v2_idem
    legacy_filing_id = "acc-legacy-001-run-abcdef012345"
    legacy_receipt = _valid_receipt(
        filing_id=legacy_filing_id,
        idem_digest=legacy_key,
        run_id=None,
    )
    _seed_sqlite_row(
        tmp_path / "idempotency_register.sqlite",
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
        model_override="offline-spy",
        mlflow_logger=lambda _p: ("1", "run-ctrl-1"),
        use_dbos=False,
        clock=lambda: NOW,
    )
    assert first["status"] == "OK" and first["deduplicated"] is False
    assert call_count == 1

    second = wf.run_edgar_catalyst_workflow(
        fresh_d,
        replace(cfg, run_id="tick-2-run-id"),
        model_override="offline-spy",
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
        max_output_tokens=1024,
        state_dir=tmp_path,
    )
    pf_pre = wf._preflight_validate(digest, cfg, now=PRE_2027_01_12)
    pf_post = wf._preflight_validate(digest, cfg, now=POST_2027_01_12)
    assert Decimal(pf_post["projected_worst_case_usd"]) > Decimal(
        pf_pre["projected_worst_case_usd"]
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
            output_tokens=1024,
            cache_read_tokens=0,
            cache_write_tokens=0,
            unmeasured_requests=0,
            details={"thoughts_tokens": 10},
        ),
    )
    guard = wf.SingleRequestGuard(max_request_bytes=in_bytes, sent=1)
    settle_post, source_post, flags_post, _u, _f = wf._assess_google_response(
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
