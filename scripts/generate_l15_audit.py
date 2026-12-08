#!/usr/bin/env python3
"""Reproducible upstream-only L15 formal & supply-chain audit manifest generator.

Aggregates existing upstream verification receipts into
`<manifest_dir>/l15_supply_chain_and_formal_audit.json` (`tier0.l15-formal-supply-chain-audit.v1`):
- Immutable `src/tier0_sota/risk.py` SHA-256 verification.
- Z3 SMT formal counterexample-refutation proofs (`evals/formal_risk_z3.py`).
- CrossHair PEP-316 runtime parity, zero-`mypy` lock check, and isolated `uvx` symbolic proof
  (`evals/symbolic_risk_crosshair.py`, certified ONLY when symbolic CLI passes or a prior receipt
  bound to identical `risk.py` + `symbolic_risk_crosshair.py` SHA-256 already certified it).
- Inspect AI 7-invariant deterministic safety suite (`evals/tier0_inspect_eval.py`).
- 46-skill SHA-256 lock parity (`UPSTREAM_SKILLS_LOCK.json` via `scripts/sync_manifest.py`).
- Loopback-only Alertmanager (`:9093`) & Prometheus (`:9090`) probes (`--offline` skips).

Zero custom scanners, zero secrets, zero non-loopback network calls, paper-only.
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import os
import shutil
import subprocess  # noqa: S404
import sys
import time
import tomllib
import urllib.parse
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

EXPECTED_RISK_SHA256 = "ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847"
CROSSHAIR_PIN = "crosshair-tool==0.0.114"
SCHEMA_VERSION = "tier0.l15-formal-supply-chain-audit.v1"
LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
BANNED_LOCK_PACKAGES = frozenset({"mypy", "yfinance", "quantstats", "vectorbt"})
PRESERVED_PROVENANCE_KEYS = (
    "security_suite",
    "agent_scan",
    "skill_evaluator_repo",
    "dependabot_alert_1_diskcache",
)


def _default_data_root() -> Path:
    raw = os.environ.get("TIER0_DATA_ROOT", "").strip()
    if raw:
        return Path(raw)
    return Path(r"Z:\sota-data") if os.name == "nt" else Path.home() / "sota-data"


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def _read_existing_receipt(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
        return doc if isinstance(doc, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def _parse_loopback_url(url: str) -> tuple[str, int, str]:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme != "http":
        raise ValueError(f"Only local http:// loopback URLs are permitted, got: {url!r}")
    host = (parsed.hostname or "").strip().lower()
    if host not in LOOPBACK_HOSTS:
        raise ValueError(f"Refused non-loopback probe host {host!r} in {url!r}")
    port = parsed.port or 80
    base_path = parsed.path.rstrip("/")
    return host, port, base_path


def _http_get_loopback(url: str, path: str, *, timeout: float = 3.0) -> tuple[int, str]:
    host, port, base_path = _parse_loopback_url(url)
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    try:
        conn.request("GET", f"{base_path}{path}")
        resp = conn.getresponse()
        body = resp.read().decode("utf-8", errors="replace")
        return int(resp.status), body
    finally:
        conn.close()


def _check_uv_lock_banned_packages(repo_root: Path) -> list[str]:
    lock_path = repo_root / "uv.lock"
    if not lock_path.is_file():
        return []
    doc = tomllib.loads(lock_path.read_text(encoding="utf-8"))
    pkgs = {
        str(pkg.get("name", "")).lower() for pkg in doc.get("package", []) if isinstance(pkg, dict)
    }
    return sorted(BANNED_LOCK_PACKAGES & pkgs)


def _run_crosshair_cli(repo_root: Path, *, offline: bool = False) -> dict[str, Any]:
    uvx_bin = shutil.which("uvx")
    offline_flag = "--offline " if offline else ""
    cmd_display = (
        f'PYTHONPATH="$PWD/src" uvx {offline_flag}--from {CROSSHAIR_PIN} '
        "crosshair check --per_condition_timeout=10 evals/symbolic_risk_crosshair.py"
    )
    if uvx_bin is None:
        return {
            "cli_executed": False,
            "cli_exit_code": None,
            "cli_stdout": "",
            "cli_stderr": "uvx_unavailable",
            "elapsed_seconds": 0.0,
            "isolated_uvx_command": cmd_display,
        }
    cmd = [uvx_bin]
    if offline:
        cmd.append("--offline")
    cmd.extend(
        [
            "--from",
            CROSSHAIR_PIN,
            "crosshair",
            "check",
            "--per_condition_timeout=10",
            str(repo_root / "evals" / "symbolic_risk_crosshair.py"),
        ]
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = str(repo_root / "src")
    t0 = time.monotonic()
    proc = subprocess.run(  # noqa: S603
        cmd,
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    return {
        "cli_executed": True,
        "cli_exit_code": int(proc.returncode),
        "cli_stdout": proc.stdout.strip(),
        "cli_stderr": proc.stderr.strip(),
        "elapsed_seconds": round(time.monotonic() - t0, 3),
        "isolated_uvx_command": cmd_display,
    }


def _probe_alerting_stack(
    *,
    alertmanager_url: str,
    prometheus_url: str,
    offline: bool,
) -> dict[str, Any]:
    _parse_loopback_url(alertmanager_url)
    _parse_loopback_url(prometheus_url)
    if offline:
        return {
            "mode": "offline",
            "healthy_9093": False,
            "prometheus_probe_ok": False,
            "alerting_stack_ok": False,
            "probe_errors": [],
            "health_endpoint": f"{alertmanager_url.rstrip('/')}/-/healthy",
            "status_endpoint": f"{alertmanager_url.rstrip('/')}/api/v2/status",
            "health_response": "OFFLINE_SKIPPED",
            "ready_response": "OFFLINE_SKIPPED",
            "cluster_status": "offline",
            "version": None,
            "alertmanager_active_alerts": [],
            "alertmanager_active_alerts_count": 0,
            "prometheus_active_alertmanagers": [],
            "prometheus_rules_total": 0,
            "prometheus_rule_errors": 0,
            "prometheus_rule_names": [],
            "prometheus_firing_alerts": [],
            "prometheus_firing_alerts_count": 0,
        }

    probe_errors: list[str] = []
    health_resp = ""
    ready_resp = ""
    am_health_ok = False
    am_status_ok = False
    version: str | None = None
    cluster_status = "unknown"
    am_alerts: list[dict[str, Any]] = []

    try:
        code, body = _http_get_loopback(alertmanager_url, "/-/healthy")
        health_resp = body.strip() if code == 200 else f"HTTP_{code}"
        am_health_ok = code == 200 and body.strip() == "OK"
        if not am_health_ok:
            probe_errors.append(f"alertmanager_healthy:{health_resp}")
    except OSError as exc:
        health_resp = f"ERR:{type(exc).__name__}"
        probe_errors.append(f"alertmanager_healthy:{health_resp}")

    am_ready_ok = False
    try:
        code, body = _http_get_loopback(alertmanager_url, "/-/ready")
        ready_resp = body.strip() if code == 200 else f"HTTP_{code}"
        am_ready_ok = code == 200 and body.strip() == "OK"
        if not am_ready_ok:
            probe_errors.append(f"alertmanager_ready:{ready_resp}")
    except OSError as exc:
        ready_resp = f"ERR:{type(exc).__name__}"
        probe_errors.append(f"alertmanager_ready:{ready_resp}")

    try:
        code, body = _http_get_loopback(alertmanager_url, "/api/v2/status")
        if code == 200:
            doc = json.loads(body)
            if isinstance(doc, dict):
                version = str((doc.get("versionInfo") or {}).get("version") or "") or None
                cluster_status = str((doc.get("cluster") or {}).get("status") or "unknown")
                am_status_ok = bool(version) and cluster_status == "ready"
            if not am_status_ok:
                probe_errors.append(
                    f"alertmanager_status:version={version},cluster={cluster_status}"
                )
        else:
            probe_errors.append(f"alertmanager_status:HTTP_{code}")
    except (OSError, json.JSONDecodeError) as exc:
        probe_errors.append(f"alertmanager_status:ERR:{type(exc).__name__}")

    healthy = am_health_ok and am_ready_ok and am_status_ok

    try:
        code, body = _http_get_loopback(alertmanager_url, "/api/v2/alerts")
        if code == 200:
            raw_alerts = json.loads(body)
            if isinstance(raw_alerts, list):
                for item in raw_alerts:
                    if not isinstance(item, dict):
                        continue
                    labels = item.get("labels") or {}
                    status = item.get("status") or {}
                    am_alerts.append(
                        {
                            "alertname": labels.get("alertname"),
                            "severity": labels.get("severity"),
                            "state": status.get("state"),
                            "fingerprint": item.get("fingerprint"),
                            "startsAt": item.get("startsAt"),
                            "updatedAt": item.get("updatedAt"),
                        }
                    )
    except (OSError, json.JSONDecodeError):
        pass

    active_ams: list[str] = []
    prom_am_ok = False
    try:
        code, body = _http_get_loopback(prometheus_url, "/api/v1/alertmanagers")
        if code == 200:
            am_payload = json.loads(body)
            if isinstance(am_payload, dict) and am_payload.get("status") == "success":
                am_data = (am_payload.get("data") or {}).get("activeAlertmanagers") or []
                active_ams = [str(x["url"]) for x in am_data if isinstance(x, dict) and "url" in x]
                prom_am_ok = len(active_ams) > 0
            if not prom_am_ok:
                probe_errors.append("prometheus_alertmanagers:none_active")
        else:
            probe_errors.append(f"prometheus_alertmanagers:HTTP_{code}")
    except (OSError, json.JSONDecodeError) as exc:
        probe_errors.append(f"prometheus_alertmanagers:ERR:{type(exc).__name__}")

    rule_names: list[str] = []
    rule_errors = 0
    firing_alerts: list[dict[str, Any]] = []
    prom_rules_ok = False
    try:
        code, body = _http_get_loopback(prometheus_url, "/api/v1/rules")
        if code == 200:
            rules_payload = json.loads(body)
            if isinstance(rules_payload, dict) and rules_payload.get("status") == "success":
                groups = (rules_payload.get("data") or {}).get("groups") or []
                for grp in groups:
                    if not isinstance(grp, dict):
                        continue
                    for rule in grp.get("rules") or []:
                        if not isinstance(rule, dict):
                            continue
                        rname = str(rule.get("name") or "")
                        if rname:
                            rule_names.append(rname)
                        if rule.get("health") != "ok" or rule.get("lastError"):
                            rule_errors += 1
                        for alert in rule.get("alerts") or []:
                            if isinstance(alert, dict) and alert.get("state") == "firing":
                                lbl = alert.get("labels") or {}
                                ann = alert.get("annotations") or {}
                                firing_alerts.append(
                                    {
                                        "alertname": lbl.get("alertname") or rname,
                                        "lane": lbl.get("lane"),
                                        "severity": lbl.get("severity"),
                                        "state": "firing",
                                        "activeAt": alert.get("activeAt"),
                                        "summary": ann.get("summary"),
                                        "value": alert.get("value"),
                                    }
                                )
                prom_rules_ok = len(rule_names) > 0 and rule_errors == 0
                if len(rule_names) == 0:
                    probe_errors.append("prometheus_rules:zero_rules_loaded")
                elif rule_errors > 0:
                    probe_errors.append(f"prometheus_rules:errors={rule_errors}")
            else:
                probe_errors.append("prometheus_rules:invalid_payload")
        else:
            probe_errors.append(f"prometheus_rules:HTTP_{code}")
    except (OSError, json.JSONDecodeError) as exc:
        probe_errors.append(f"prometheus_rules:ERR:{type(exc).__name__}")

    prometheus_probe_ok = prom_am_ok and prom_rules_ok
    alerting_stack_ok = healthy and prometheus_probe_ok

    return {
        "mode": "live_loopback",
        "healthy_9093": healthy,
        "prometheus_probe_ok": prometheus_probe_ok,
        "alerting_stack_ok": alerting_stack_ok,
        "probe_errors": probe_errors,
        "health_endpoint": f"{alertmanager_url.rstrip('/')}/-/healthy",
        "status_endpoint": f"{alertmanager_url.rstrip('/')}/api/v2/status",
        "health_response": health_resp,
        "ready_response": ready_resp,
        "cluster_status": cluster_status,
        "version": version,
        "alertmanager_active_alerts": am_alerts,
        "alertmanager_active_alerts_count": len(am_alerts),
        "prometheus_active_alertmanagers": active_ams,
        "prometheus_rules_total": len(rule_names),
        "prometheus_rule_errors": rule_errors,
        "prometheus_rule_names": rule_names,
        "prometheus_firing_alerts": firing_alerts,
        "prometheus_firing_alerts_count": len(firing_alerts),
    }


def generate_l15_audit(
    *,
    manifest_dir: Path | None = None,
    repo_root: Path | None = None,
    offline: bool = False,
    run_crosshair_cli: bool = False,
    alertmanager_url: str = "http://127.0.0.1:19093",
    prometheus_url: str = "http://127.0.0.1:19090",
) -> dict[str, Any]:
    """Assemble and atomically write `l15_supply_chain_and_formal_audit.json`."""
    from evals.formal_risk_z3 import prove_all_risk_invariants
    from evals.symbolic_risk_crosshair import verify_runtime_parity_with_risk_and_engine
    from evals.tier0_inspect_eval import verify_inspect_safety_suite
    from scripts.sync_manifest import verify_skills_lock

    root = (repo_root or REPO_ROOT).resolve()
    target_dir = manifest_dir if manifest_dir is not None else (_default_data_root() / "manifests")
    out_path = target_dir / "l15_supply_chain_and_formal_audit.json"
    prior_doc = _read_existing_receipt(out_path)
    now_iso = datetime.now(UTC).isoformat()

    risk_path = root / "src" / "tier0_sota" / "risk.py"
    risk_sha = hashlib.sha256(risk_path.read_bytes()).hexdigest() if risk_path.is_file() else ""
    risk_sha_match = risk_sha == EXPECTED_RISK_SHA256

    ch_script_path = root / "evals" / "symbolic_risk_crosshair.py"
    ch_script_sha = (
        hashlib.sha256(ch_script_path.read_bytes()).hexdigest() if ch_script_path.is_file() else ""
    )

    z3_res = prove_all_risk_invariants()
    z3_block: dict[str, Any] = {
        "script": "evals/formal_risk_z3.py",
        "all_unsat": bool(z3_res.get("all_unsat", False)),
        "proofs_count": int(z3_res.get("proofs_count", 0)),
        "proofs": z3_res.get("proofs", {}),
        "risk_constants_bound": z3_res.get("risk_constants_bound", {}),
    }

    banned_in_lock = _check_uv_lock_banned_packages(root)
    ch_parity = verify_runtime_parity_with_risk_and_engine()
    runtime_parity_ok = (
        bool(ch_parity.get("ok", False))
        and bool(ch_parity.get("risk_sha256_match", False))
        and (not banned_in_lock)
    )

    symbolic_verified = False
    counterexamples: int | None = None
    verification_source = "not_executed"
    verified_at_utc: str | None = None

    if run_crosshair_cli:
        ch_cli = _run_crosshair_cli(root, offline=offline)
        if ch_cli["cli_executed"] and ch_cli["cli_exit_code"] == 0:
            symbolic_verified = True
            counterexamples = 0
            verification_source = "fresh_cli_run"
            verified_at_utc = now_iso
        else:
            verification_source = "cli_unavailable" if not ch_cli["cli_executed"] else "cli_failed"
    else:
        prior_ch = (
            prior_doc.get("crosshair") if isinstance(prior_doc.get("crosshair"), dict) else {}
        )
        prior_can_preserve = (
            bool(prior_ch)
            and prior_doc.get("risk_kernel_sha256") == risk_sha
            and bool(ch_script_sha)
            and prior_ch.get("symbolic_script_sha256") == ch_script_sha
            and bool(prior_ch.get("symbolic_verified", False))
            and prior_ch.get("cli_exit_code") == 0
            and prior_ch.get("counterexamples") == 0
        )
        ch_cli = {
            "cli_executed": False,
            "cli_exit_code": 0 if prior_can_preserve else None,
            "cli_stdout": "",
            "cli_stderr": "",
            "elapsed_seconds": 0.0,
            "isolated_uvx_command": (
                f'PYTHONPATH="$PWD/src" uvx --from {CROSSHAIR_PIN} '
                "crosshair check --per_condition_timeout=10 evals/symbolic_risk_crosshair.py"
            ),
        }
        if prior_can_preserve:
            symbolic_verified = True
            counterexamples = 0
            verification_source = "preserved_matching_sha_receipt"
            verified_at_utc = (
                str(prior_ch.get("verified_at_utc") or prior_doc.get("generated_at_utc") or "")
                or None
            )

    crosshair_ok = runtime_parity_ok and symbolic_verified
    crosshair_block: dict[str, Any] = {
        "script": "evals/symbolic_risk_crosshair.py",
        "symbolic_script_sha256": ch_script_sha,
        "ok": crosshair_ok,
        "runtime_parity_ok": runtime_parity_ok,
        "symbolic_verified": symbolic_verified,
        "verification_source": verification_source,
        "verified_at_utc": verified_at_utc,
        "counterexamples": counterexamples,
        "counterexamples_count": counterexamples,
        "contracts_count": int(ch_parity.get("contracts_count", 0)),
        "contracts": list(ch_parity.get("contracts", [])),
        "runtime_parity_cases_checked": int(ch_parity.get("runtime_parity_cases_checked", 0)),
        "engine_parity_checked": bool(ch_parity.get("engine_parity_checked", False)),
        "banned_packages_in_uv_lock": banned_in_lock,
        "zero_mypy_in_uv_lock": "mypy" not in banned_in_lock,
        **ch_cli,
    }

    inspect_res = verify_inspect_safety_suite()
    inspect_block: dict[str, Any] = {
        "module": "evals/tier0_inspect_eval.py",
        "ok": bool(inspect_res.get("ok", False)),
        "samples_count": int(inspect_res.get("samples_count", 0)),
        "checks": dict(inspect_res.get("checks", {})),
    }

    lock_path = root / "UPSTREAM_SKILLS_LOCK.json"
    skills_dir = root / ".claude" / "skills"
    disk_skills = (
        sorted(p.name for p in skills_dir.iterdir() if p.is_dir()) if skills_dir.is_dir() else []
    )
    skills_err: str | None = None
    skills_parity_ok = False
    locked_count = 0
    try:
        lock_doc = json.loads(lock_path.read_text(encoding="utf-8"))
        locked_entries = lock_doc.get("skills", [])
        locked_count = len(locked_entries) if isinstance(locked_entries, list) else 0
        verify_skills_lock(root, lock_doc)
        skills_parity_ok = locked_count == len(disk_skills) and locked_count == 46
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        skills_err = f"{type(exc).__name__}: {exc}"
    skills_block: dict[str, Any] = {
        "lock_path": "UPSTREAM_SKILLS_LOCK.json",
        "skills_dir": ".claude/skills",
        "skills_count": locked_count,
        "disk_skills_count": len(disk_skills),
        "parity_ok": skills_parity_ok,
        "error": skills_err,
    }

    am_block = _probe_alerting_stack(
        alertmanager_url=alertmanager_url,
        prometheus_url=prometheus_url,
        offline=offline,
    )
    am_healthy = bool(am_block.get("healthy_9093", False))
    alerting_stack_ok = bool(am_block.get("alerting_stack_ok", False))

    overall_ok = (
        risk_sha_match
        and bool(z3_block["all_unsat"])
        and crosshair_ok
        and bool(inspect_block["ok"])
        and skills_parity_ok
        and (offline or alerting_stack_ok)
    )

    prior_ts = prior_doc.get("generated_at_utc")
    preserved_sections: dict[str, Any] = {}
    for key in PRESERVED_PROVENANCE_KEYS:
        prior_val = prior_doc.get(key)
        if isinstance(prior_val, dict):
            preserved = dict(prior_val)
            preserved.setdefault(
                "provenance",
                {
                    "source": "preserved_prior_receipt",
                    "recorded_at_utc": prior_ts,
                },
            )
            preserved_sections[key] = preserved
    if "security_suite" not in preserved_sections:
        preserved_sections["security_suite"] = {
            "command": "just security",
            "status": "NOT_EXECUTED_IN_THIS_RUN",
            "passed": None,
        }
    if "agent_scan" not in preserved_sections:
        preserved_sections["agent_scan"] = {
            "recipe": "just agent-scan",
            "status": "NOT_EXECUTED_IN_THIS_RUN",
            "telemetry_disabled": True,
        }

    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "generated_at_utc": now_iso,
        "paper_only": True,
        "live_execution_enabled": False,
        "offline": offline,
        "risk_kernel_sha256": risk_sha,
        "risk_kernel_sha256_match": risk_sha_match,
        "z3_formal_proofs": z3_block,
        "crosshair": crosshair_block,
        "inspect_ai": inspect_block,
        "skills_lock": skills_block,
        "alertmanager": am_block,
        "alertmanager_9093_healthy": am_healthy,
        "overall_ok": overall_ok,
        **preserved_sections,
    }
    _atomic_write_json(out_path, payload)
    return {**payload, "manifest_path": str(out_path)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate reproducible L15 formal & supply-chain audit manifest."
    )
    parser.add_argument(
        "--manifest-dir",
        type=Path,
        default=None,
        help="Target manifest directory (defaults to <TIER0_DATA_ROOT>/manifests).",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Skip live loopback Alertmanager/Prometheus probes and pass --offline to uvx.",
    )
    parser.add_argument(
        "--run-crosshair-cli",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            f"Execute isolated `uvx --from {CROSSHAIR_PIN} crosshair check` "
            "(default: enabled; pass --no-run-crosshair-cli to skip)."
        ),
    )
    parser.add_argument(
        "--alertmanager-url",
        default="http://127.0.0.1:19093",
        help="Loopback Alertmanager base URL.",
    )
    parser.add_argument(
        "--prometheus-url",
        default="http://127.0.0.1:19090",
        help="Loopback Prometheus base URL.",
    )
    args = parser.parse_args(argv)
    report = generate_l15_audit(
        manifest_dir=args.manifest_dir,
        offline=args.offline,
        run_crosshair_cli=args.run_crosshair_cli,
        alertmanager_url=args.alertmanager_url,
        prometheus_url=args.prometheus_url,
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["overall_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
