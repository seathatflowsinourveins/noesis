"""Mechanical Anti-Self-Invention & Upstream Strategy Parity Gates."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import tomllib
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
PINE_DIR = REPO_ROOT / "pine"


def _load_upstream_map() -> dict[str, object]:
    data = tomllib.loads((REPO_ROOT / "upstream-map.toml").read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    return data


def _strip_pine_comments(src: str) -> str:
    """Remove single-line Pine comments cleanly for structural checks."""
    return "\n".join(line.split("//", 1)[0] for line in src.splitlines())


def test_own_logic_allowlist_strictly_risk_kernel_only() -> None:
    """Only src/tier0_sota/risk.py may use how='own-logic' in upstream-map.toml."""
    upstream = _load_upstream_map()
    rules = upstream["rules"]
    assert isinstance(rules, dict)
    assert rules["own_logic_allowlist"] == ["src/tier0_sota/risk.py"]

    files_sec = upstream.get("files", {})
    assert isinstance(files_sec, dict)
    own_logic_files = [
        rel
        for rel, meta in files_sec.items()
        if isinstance(meta, dict) and meta.get("how") == "own-logic"
    ]
    assert set(own_logic_files).issubset({"src/tier0_sota/risk.py"})


def test_zero_custom_html_js_css_dashboards_outside_allowed_docs() -> None:
    """Guard against custom HTML/JS/CSS regressions (e.g. ad-hoc web dashboards)."""
    git = shutil.which("git")
    assert git is not None
    proc = subprocess.run(
        [git, "ls-files", "*.html", "*.htm", "*.js", "*.jsx", "*.ts", "*.tsx", "*.css"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    tracked_web = [
        rel.strip()
        for rel in proc.stdout.splitlines()
        if rel.strip() and not rel.strip().startswith(("docs/", "templates/", ".github/"))
    ]
    assert tracked_web == [], f"Unexpected custom web/UI files tracked: {tracked_web}"

    raw_html_re = re.compile(r"(?:<!DOCTYPE\s+html|<html\b|<script\b)", re.IGNORECASE)
    offenders: list[str] = []
    for base_dir in (REPO_ROOT / "src", REPO_ROOT / "scripts"):
        if not base_dir.is_dir():
            continue
        for py_file in sorted(base_dir.rglob("*.py")):
            text = py_file.read_text(encoding="utf-8")
            if raw_html_re.search(text):
                offenders.append(py_file.relative_to(REPO_ROOT).as_posix())
    assert offenders == [], f"Raw custom HTML/script literals found in {offenders}"


def test_pine_strategies_import_and_enforce_upstream_gates_inside_strategy_entry() -> None:
    """Only the canonical pure-upstream Pine v6 companion exists and imports admitted upstreams."""
    if not PINE_DIR.is_dir():
        return
    upstream = _load_upstream_map()
    org_audit = upstream.get("official_upstream_org_audit", {})
    assert isinstance(org_audit, dict)
    admitted = {
        entry.split(" ", 1)[0].strip()
        for entry in org_audit.get("tradingview_active_admitted", [])
        if isinstance(entry, str)
    }

    pine_files = sorted(PINE_DIR.rglob("*.pine"))
    canonical = PINE_DIR / "pure_upstream" / "tier0_pure_upstream_sota_24x5.pine"
    assert pine_files == [canonical], (
        f"Expected strictly canonical pure-upstream companion, found: "
        f"{[p.relative_to(PINE_DIR).as_posix() for p in pine_files]}"
    )

    for pine_path in pine_files:
        raw_src = pine_path.read_text(encoding="utf-8")
        src = _strip_pine_comments(raw_src)
        imports = re.findall(r"^\s*import\s+([^\s]+)\s+as\s+([A-Za-z_][A-Za-z0-9_]*)", src, re.M)
        assert imports, f"{pine_path.name} missing official upstream imports"
        for lib_id, alias in imports:
            assert lib_id in admitted, f"{pine_path.name} imports unadmitted library {lib_id}"
            rest = re.sub(r"^\s*import\s+[^\n]+$", "", src, flags=re.M)
            assert re.search(rf"\b{re.escape(alias)}\.", rest), (
                f"{pine_path.name} has dead upstream import alias {alias} ({lib_id})"
            )
        # Sim==Paper==Live strategy FSM & Rule-612 stops are delegated to NautilusTrader/risk.py.
        assert "strategy(" not in src, f"{pine_path.name} must remain display-only indicator()"
        assert "LOSSLESS_TIGHT_SCALP" not in src
        assert "hard_stop(" not in src and "session_initial_stop(" not in src
        assert "tvtr.calcRatingAll()" in src and "tvta.relativeVolume(" in src
        assert "tvta.requestVolumeDelta(" in src and "ta.vwap(" in src
        assert "barstate.isconfirmed" in src and "barmerge.lookahead_off" in src
        assert "barmerge.lookahead_on" not in src


def test_h123_parity_script_and_manifest_lessons_compliant() -> None:
    """Verify H123 script and PHILOSOPHY_COMPOUNDING_MANIFEST record anti-self-invention."""
    h123_path = REPO_ROOT / "scripts" / "run_h123_upstream_tv_parity_study.py"
    assert h123_path.is_file()
    h123_src = h123_path.read_text(encoding="utf-8")
    for required_sym in (
        "ml4t.engineer",
        "BacktestNode",
        "falsify_trade_returns",
        "tv_rating_all",
        "supertrend_dir",
        "rvol_at_time",
        "vwap_stdev",
        "RTH_EOD_CUTOFF_MINUTE = 954",
    ):
        assert required_sym in h123_src, f"Missing {required_sym} in H123 study"

    phil = json.loads((REPO_ROOT / "PHILOSOPHY_COMPOUNDING_MANIFEST.json").read_text("utf-8"))
    lessons = phil.get("self_invention_lessons_prevented", [])
    anti_patterns = {item["anti_pattern"] for item in lessons if isinstance(item, dict)}
    assert "cosmetic_upstream_pine_imports_and_ad_hoc_scalp_triggers" in anti_patterns
    assert "custom_html_js_css_dashboards_outside_upstream_portals" in anti_patterns


def test_spdx_license_firewall_excludes_pineforge_codegen() -> None:
    """pineforge-codegen stays firewalled for low adoption and Pine v6 overlap, not its license.

    ADR-0064 and .test_durations bind this test name, so it predates the quality firewall.
    """
    upstream = _load_upstream_map()
    rules = upstream["rules"]
    assert isinstance(rules, dict)
    pineforge = "pineforge-4pass/pineforge-codegen-oss"
    assert rules["spdx_license_firewall"] == []
    tv_fw = {
        e["repo"]: e
        for e in rules.get("tv_ecosystem_firewall", [])
        if isinstance(e, dict) and "repo" in e
    }
    assert tv_fw[pineforge]["license"] == "PineForge-Source-License-1.2"
    quality_fw = {e["repo"]: e for e in rules["quality_maintenance_firewall"]}
    assert quality_fw[pineforge]["category"] == "low_adoption"
    assert quality_fw[pineforge]["decision"] == "excluded"
    assert {
        "atilaahmettaner/tradingview-mcp",
        "atilaahmettaner/tradingmcp",
        "AnalyzerREST/python-tradingview-ta",
        "paulieb89/pinescript-mcp (runtime-server==0.7.7)",
        "PyneSys/pynecore",
        "proprietary-tv-webhook-relays",
        "pricealerts.tradingview.com",
    } <= tv_fw.keys()
    audit = upstream["official_upstream_org_audit"]
    assert isinstance(audit, dict)
    for entry in audit["tradingview_active_admitted"]:
        assert "pinescript-mcp" not in entry and "mcp.tradingview.com" not in entry
    files = upstream["files"]
    assert isinstance(files, dict)
    for path in ("scripts/tv_console.sh", "src/tier0_sota/tv/tickets.py"):
        entry = files[path]
        for source in (entry["upstream"], *entry["secondary_upstreams"]):
            assert "pinescript-mcp" not in source

    sota_manifest = json.loads(
        (REPO_ROOT / "SOTA_STARRED_AND_BEYOND_MANIFEST.json").read_text(encoding="utf-8")
    )
    mf_rej = {
        e["slug"]: e
        for e in sota_manifest.get("rejected_frontier_candidates", [])
        if isinstance(e, dict) and "slug" in e
    }
    assert mf_rej[pineforge]["decision"] == "excluded_quality_firewall"
    for entry in (tv_fw[pineforge], quality_fw[pineforge], mf_rej[pineforge]):
        assert re.match(r"Low adoption\b.*10 stars.* overlap with native Pine v6", entry["reason"])

    for dep_file in ("pyproject.toml", "uv.lock"):
        text = (REPO_ROOT / dep_file).read_text(encoding="utf-8").lower()
        assert "pineforge-codegen" not in text, f"Firewalled pineforge leaked into {dep_file}"
        assert "pinescript-mcp" not in text, f"Retired Pine runtime leaked into {dep_file}"


def test_observer_sdk_transport_rule_is_path_scoped(tmp_path: Path) -> None:
    """Exercise the configured rules on inert source text at real project-relative paths."""
    rules = tmp_path / "rules"
    rules.mkdir()
    shutil.copy(REPO_ROOT / "rules/zero_self_invention.yml", rules)
    (tmp_path / "sgconfig.yml").write_text("ruleDirs: [rules]\n")
    directory = tmp_path / "src/tier0_sota/live"
    directory.mkdir(parents=True)
    scanner = directory / "scanner.py"
    imports = [
        "from requests import Response",
        "from requests.adapters import HTTPAdapter",
        "from requests.exceptions import RequestException, Timeout",
    ]
    rejected = [
        "import requests",
        "from requests import Response, Session",
        "from requests.adapters import HTTPAdapter as Adapter",
        "from httpx import Client",
        "importlib.import_module('requests.adapters')",
        "client._session.get('/fixture')",
        "session.request('GET', '/fixture')",
        "requests.get('/fixture')",
        "HTTPAdapter().send(prepared)",
        "send = adapter.send",
        "super().send(prepared)",
    ]
    approved = [
        *imports,
        "class ObserverDeadlineHTTPAdapter(HTTPAdapter):",
        "    def send(self, request):",
        "        return super().send(request)",
        "client._session.mount('https://', adapter)",
    ]
    scanner.write_text("\n".join([*approved, *rejected]) + "\n")
    (directory / "other.py").write_text("\n".join(imports) + "\n")
    binary = shutil.which("ast-grep")
    assert binary is not None
    proc = subprocess.run(
        [
            binary,
            "scan",
            "--threads",
            "1",
            "--json=compact",
            "--filter",
            "^(observer-sdk-transport-only|no-raw-http-broker-polling)$",
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 1, proc.stderr
    hits = {
        (Path(hit["file"]).name, hit["range"]["start"]["line"]) for hit in json.loads(proc.stdout)
    }
    assert hits == {
        *(("other.py", i) for i in range(len(imports))),
        *(("scanner.py", len(approved) + i) for i in range(len(rejected))),
    }
    obs_root = tmp_path / "tv_observational_airgap"
    obs_root.mkdir()
    _assert_tv_observational_imports_blocked_only_on_execution_paths(obs_root)


def test_no_llm_on_execution_hot_path_covers_live_and_dbos(tmp_path: Path) -> None:
    """Item 678: no-llm-on-execution-hot-path blocks LLM/workflow/DBOS imports in live/**."""
    rules = tmp_path / "rules"
    rules.mkdir()
    shutil.copy(REPO_ROOT / "rules/zero_self_invention.yml", rules)
    (tmp_path / "sgconfig.yml").write_text("ruleDirs: [rules]\n")
    live_dir = tmp_path / "src/tier0_sota/live"
    live_dir.mkdir(parents=True)
    rejected_lines = [
        "import anthropic",
        "import openai",
        "import dbos",
        "from pydantic_ai import Agent",
        "from inspect_ai import Task",
        "import dspy",
        "import litellm",
        "from langchain import chains",
        "import langgraph",
        "importlib.import_module('dbos.client')",
        "__import__('anthropic')",
    ]
    approved_lines = [
        "import json",
        "from decimal import Decimal",
        "from tier0_sota.live.genai_model_labels import canonicalize_genai_model_label",
    ]
    (live_dir / "execution.py").write_text("\n".join([*approved_lines, *rejected_lines]) + "\n")
    (live_dir / "ibkr_submitter.py").write_text("from dbos import DBOS\n")
    (live_dir / "genai_model_labels.py").write_text("\n".join(approved_lines) + "\n")

    binary = shutil.which("ast-grep") or str(REPO_ROOT / ".venv/bin/ast-grep")
    assert Path(binary).exists()
    proc = subprocess.run(
        [
            binary,
            "scan",
            "--threads",
            "1",
            "--json=compact",
            "--filter",
            "^no-llm-on-execution-hot-path$",
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 1, proc.stderr
    hits = {
        (Path(hit["file"]).name, hit["range"]["start"]["line"]) for hit in json.loads(proc.stdout)
    }
    assert hits == {
        *(("execution.py", len(approved_lines) + i) for i in range(len(rejected_lines))),
        ("ibkr_submitter.py", 0),
    }


def _assert_tv_observational_imports_blocked_only_on_execution_paths(obs_root: Path) -> None:
    """Match the imported name or loader call, including aliases, without banning bridge guards."""
    rules = obs_root / "rules"
    rules.mkdir()
    shutil.copy(REPO_ROOT / "rules/zero_self_invention.yml", rules)
    (obs_root / "sgconfig.yml").write_text("ruleDirs: [rules]\n")
    package = obs_root / "src/tier0_sota"
    (package / "live").mkdir(parents=True)
    guarded = (
        "engine.py",
        "risk.py",
        "live/execution.py",
        "live/merit.py",
        "live/paper_farm.py",
        "live/runner.py",
    )
    allowed = [
        "from tier0_sota.tv.bridge import refuse_live_endpoints, _check_staged_row",
        "from tier0_sota.tv import bridge",
        "from tier0_sota.tv.tickets import build_tv_order_presets",
        "from tier0_sota.live.after_alert_manifest import (",
        "    UNIFIED_GATE_COLLECTION_KEYS, _normalize_disarm_reasons, _parse_strict_utc_iso,",
        "    _validate_doc_temporal_bounds, evaluate_shared_ranking_gate_unified,",
        "    parse_shared_ranking_gate_result,",
        ")",
        "from . import scanner",
        "from elsewhere import publisher",
        "import importlib",
        "import importlib as il",
        "import json, importlib as lib",
        "from importlib import import_module",
        "from importlib import import_module as load",
        "from importlib import util as support, import_module as resolve",
        "fn = import_module",
        "other_fn = importlib.import_module",
        "fn('tier0_sota.tv.bridge')",
        "import_module('tier0_sota.tv.tickets')",
        "print('tier0_sota.tv.publisher')",
        "print(name='tier0_sota.live.sip_outcome_grader')",
        "unrelated('tier0_sota.tv.publisher')",
        "support('tier0_sota.tv.publisher')",
        "log('import_module', 'tier0_sota.tv.publisher')",
        "import_module('other', package='tier0_sota.tv.publisher')",
    ]
    blocked = [
        "import tier0_sota.tv",
        "import tier0_sota.tv as tv_pkg",
        "from tier0_sota import tv",
        "from tier0_sota import engine, tv as display",
        "from . import tv",
        "from .. import tv as display",
        "from tier0_sota import *",
        "from tier0_sota.tv import *",
        "from ..tv import *",
        "import os, tier0_sota.tv.publisher as pub",
        "import tier0_sota . tv . publisher",
        "from tier0_sota . tv import TvAlertV1",
        "from tier0_sota . live . sip_outcome_grader import grade_sip_forward_outcomes",
        "from tier0_sota.tv import bridge, publisher",
        "from ..tv import publisher as pub",
        "from tier0_sota.tv.publisher import publisher_ledger",
        "from tier0_sota.tv.bridge import TvAlertV1 as Alert",
        "import tier0_sota.live.sip_outcome_grader",
        "from tier0_sota.live import scanner, sip_outcome_grader as grader",
        "from . import scanner, sip_outcome_grader",
        "from .sip_outcome_grader import grade_sip_forward_outcomes",
        "from tier0_sota.live.sip_outcome_grader import compute_et_rth_close_utc",
        *(
            f"from tier0_sota.tv import {prefix}{name}{alias}"
            for name in (
                "TvAlertV1",
                "SubMinuteAlertReceipt",
                "build_subminute_alert_receipt",
                "write_subminute_alert_receipt",
            )
            for prefix, alias in (("", ""), ("", " as receipt"), ("bridge, ", " as receipt"))
        ),
        "importlib.import_module('tier0_sota.tv')",
        "import_module(name='tier0_sota.tv.publisher')",
        "importlib.import_module(name='tier0_sota.live.sip_outcome_grader')",
        "il.import_module('tier0_sota.tv.publisher')",
        "lib.import_module('tier0_sota.tv.publisher')",
        "resolve(name='tier0_sota.live.sip_outcome_grader')",
        "__import__('tier0_sota.tv.publisher')",
        "load('tier0_sota.tv.publisher')",
        "fn('tier0_sota.tv.publisher')",
        "other_fn('tier0_sota.live.sip_outcome_grader')",
        "other_fn(name='tier0_sota.tv.publisher')",
        "local = import_module; local('tier0_sota.tv.publisher')",
        "read = importlib.import_module; read('tier0_sota.tv.publisher')",
    ]
    for path in (*guarded, "live/ibkr_submitter.py", "live/engine.py", "live/scanner.py"):
        (package / path).write_text("\n".join([*allowed, *blocked]) + "\n")

    binary = shutil.which("ast-grep")
    assert binary is not None
    proc = subprocess.run(
        [
            binary,
            "scan",
            "--json=compact",
            "--filter",
            "^no-tv-display-grader-import-in-execution$",
        ],
        cwd=obs_root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 1, proc.stderr
    hits = {
        (Path(hit["file"]).relative_to("src/tier0_sota").as_posix(), hit["range"]["start"]["line"])
        for hit in json.loads(proc.stdout)
    }
    assert hits == {(path, len(allowed) + i) for path in guarded for i in range(len(blocked))}
