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
    """Every pine/ strategy uses admitted upstream imports inside actual strategy.entry gates."""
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

    pine_files = sorted(PINE_DIR.glob("*.pine"))
    assert pine_files, "Expected Pine v6 scripts in pine/"

    for pine_path in pine_files:
        raw_src = pine_path.read_text(encoding="utf-8")
        src = _strip_pine_comments(raw_src)
        imports = re.findall(r"^\s*import\s+([^\s]+)\s+as\s+([A-Za-z_][A-Za-z0-9_]*)", src, re.M)
        if "strategy(" not in src:
            continue

        assert imports, f"{pine_path.name} defines strategy() without official upstream imports"
        for lib_id, alias in imports:
            assert lib_id in admitted, f"{pine_path.name} imports unadmitted library {lib_id}"
            rest = re.sub(r"^\s*import\s+[^\n]+$", "", src, flags=re.M)
            assert re.search(rf"\b{re.escape(alias)}\.", rest), (
                f"{pine_path.name} has dead upstream import alias {alias} ({lib_id})"
            )

        # Require dec_gate_ok and upstream TV rating consensus to gate strategy.entry itself
        assert re.search(r"\bbool\s+dec_gate_ok\s*=", src), f"{pine_path.name} lacks dec_gate_ok"
        assert "tv_rating_all" in src, f"{pine_path.name} lacks tv_rating_all from TechnicalRating"
        assert not re.search(r'resolved_mode\s*=[^\n]*:\s*"LOSSLESS_TIGHT_SCALP"', src), (
            f"{pine_path.name} still falls back to LOSSLESS_TIGHT_SCALP"
        )

        lines = src.splitlines()
        entry_lines = [i for i, line in enumerate(lines) if "strategy.entry(" in line]
        assert entry_lines, f"{pine_path.name} has no strategy.entry() calls"

        # Verify dec_gate_ok and tv_rating consensus gate entry condition definitions
        # directly above strategy.entry() or inside upstream-gated condition chains.
        for idx in entry_lines:
            ctx = "\n".join(lines[max(0, idx - 35) : idx + 1])
            has_direct_gate = "dec_gate_ok" in ctx or any(
                re.search(rf"\b{tok}\b", ctx)
                and re.search(rf"\b{tok}\b[^\n]*=[^\n]*\bdec_gate_ok\b", src)
                for tok in re.findall(r"\b([A-Za-z_][A-Za-z0-9_]*)\b", lines[max(0, idx - 1)])
            )
            assert has_direct_gate, (
                f"{pine_path.name}:{idx + 1} strategy.entry() is not gated by dec_gate_ok"
            )

        assert re.search(
            r"(?:tv_rating|tvtr\.)[^\n]*",
            src,
        ), f"{pine_path.name} must bind TechnicalRating into strategy gates"
        # Ensure tv_rating_all is referenced in entry/gating logic, not HUD table.cell alone
        non_hud = "\n".join(
            line for line in lines if "table.cell(" not in line and "str.tostring" not in line
        )
        assert re.search(
            r"\btv_rating(?:_all|_osc|_ma)?\b", non_hud.split("tv_rating_lbl", 1)[-1]
        ), f"{pine_path.name} uses tv_rating_all only cosmetically without gating strategy logic"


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
    """pineforge-codegen (PineForge Source License 1.2) stays firewalled & uninstalled."""
    upstream = _load_upstream_map()
    rules = upstream["rules"]
    assert isinstance(rules, dict)
    tv_fw = {
        e["repo"]: e.get("license")
        for e in rules.get("tv_ecosystem_firewall", [])
        if isinstance(e, dict) and "repo" in e
    }
    assert tv_fw.get("pineforge-4pass/pineforge-codegen-oss") == "PineForge-Source-License-1.2"

    sota_manifest = json.loads(
        (REPO_ROOT / "SOTA_STARRED_AND_BEYOND_MANIFEST.json").read_text(encoding="utf-8")
    )
    mf_rej = {
        e["slug"]: e.get("decision")
        for e in sota_manifest.get("rejected_frontier_candidates", [])
        if isinstance(e, dict) and "slug" in e
    }
    assert mf_rej.get("pineforge-4pass/pineforge-codegen-oss") == "excluded_spdx_firewall"

    for dep_file in ("pyproject.toml", "uv.lock"):
        text = (REPO_ROOT / dep_file).read_text(encoding="utf-8").lower()
        assert "pineforge-codegen" not in text, f"Non-OSI pineforge-codegen leaked into {dep_file}"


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
