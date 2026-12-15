"""ast-grep rule `no-handbuilt-plotly-chart`: every hand-built figure/page pattern is flagged.

The rule (rules/zero_self_invention.yml, owner rule 2026-11-27) is copied into a throw-away
ast-grep project next to one fixture file per prohibited pattern; each fixture must be flagged,
a clean upstream-call fixture must not be, and the repository's src/ and scripts/ (including the
report generator and the engine tearsheet suite) must have zero matches.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
RULES_PATH = REPO_ROOT / "rules" / "zero_self_invention.yml"
RULE_ID = "no-handbuilt-plotly-chart"

FLAGGED_FIXTURES: dict[str, str] = {
    "import_plotly.py": "import plotly\n",
    "import_graph_objects.py": "import plotly.graph_objects as go\n",
    "import_express.py": "import plotly.express as px\n",
    "import_subplots.py": "from plotly.subplots import make_subplots\n",
    "from_plotly_import.py": "from plotly import graph_objects\n",
    "import_pyplot.py": "import matplotlib.pyplot as plt\n",
    "from_pyplot_import.py": "from matplotlib.pyplot import subplots\n",
    "from_matplotlib_import.py": "from matplotlib import pyplot\n",
    "ml4t_core_go.py": "from ml4t.diagnostic.visualization.core import go\n",
    "ml4t_combine_import.py": (
        "from ml4t.diagnostic.visualization.report_generation import combine_figures_to_html\n"
    ),
    "dynamic_import.py": 'import importlib\n\nplt = importlib.import_module("matplotlib.pyplot")\n',
    "dynamic_plotly_import.py": (
        'import importlib\n\ngo = importlib.import_module("plotly.graph_objects")\n'
    ),
    "go_figure.py": "fig = go.Figure(data=[])\n",
    "make_subplots_call.py": "fig = make_subplots(rows=2, cols=1)\n",
    "module_make_subplots.py": "fig = sp.make_subplots(rows=2, cols=1)\n",
    "combine_figures.py": 'combine_figures_to_html(figures=[], title="t", output_file="x.html")\n',
    "module_combine_figures.py": 'rg.combine_figures_to_html(figures=[], title="t")\n',
    "add_trace.py": "fig.add_trace(trace)\n",
    "dataframe_to_html.py": "html = frame.to_html()\n",
    "styler_to_html.py": "html = frame.style.to_html()\n",
    "import_altair.py": "import altair as a\n",
    "from_altair.py": "from altair import Chart as custom\n",
    "dynamic_altair.py": 'importlib.import_module("altair.vegalite")\n',
    "marimo_chart.py": "alt.Chart(rows).mark_bar()\n",
    "marimo_prose.py": 'mo.md(f"# Performance {score}")\n',
    "plotly_fallback.py": 'return_value = {"layout": {}, "data": [{"type": "bar"}]}\n',
    "plotly_constructor.py": 'chart = dict(layout={"title": "Custom"}, data=[trace])\n',
    "reactflow_payload.py": "payload = {'nodes': [{'position': pos}], 'edges': edges}\n",
    "mermaid_source.py": 'diagram = f"flowchart LR\\n A --> {node}"\n',
    "prose_widget.py": "widget = {'type': 'markdown', 'endpoint': '/narrative'}\n",
}

CLEAN_FIXTURE = (
    "from ml4t.diagnostic.visualization import FeatureImportanceDashboard\n"
    "from ml4t.diagnostic.visualization.backtest import generate_backtest_tearsheet\n\n"
    'generate_backtest_tearsheet(returns=returns, output_path="tearsheet.html")\n'
    'FeatureImportanceDashboard(title="t").save("importance.html", results)\n'
    'cpcv.plot_train_test_folds().write_html("folds.html")\n'
    "figure = json.loads(report_path.read_text())\n"
    'widget = {"type": "plotly", "endpoint": "/native-tearsheet"}\n'
    'lineage = {"nodes": assets, "edges": lineage_edges}\n'
    'inputs = dict(data=source, panel=load_panel(layout="wide"))\n'
    'mo.sql("SELECT * FROM positions", engine=connection)\n'
)


def _ast_grep() -> str:
    exe = shutil.which("ast-grep")
    assert exe, "ast-grep CLI (ast-grep-cli in the dev dependency group) must be on PATH"
    return exe


def _rule_document() -> str:
    documents = RULES_PATH.read_text(encoding="utf-8").split("\n---\n")
    matching = [doc for doc in documents if re.search(rf"(?m)^id:\s*{RULE_ID}\s*$", doc)]
    assert len(matching) == 1
    return matching[0]


def _scan(project: Path, *paths: str, rule_filter: str = f"^{RULE_ID}$") -> list[dict[str, Any]]:
    proc = subprocess.run(  # noqa: S603 - fixed argv, no shell
        [
            _ast_grep(),
            "scan",
            "--config",
            str(project / "sgconfig.yml"),
            "--filter",
            rule_filter,
            "--json=compact",
            *paths,
        ],
        cwd=project,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode in (0, 1), proc.stderr
    return list(json.loads(proc.stdout or "[]"))


@pytest.fixture
def rule_project(tmp_path: Path) -> Path:
    (tmp_path / "sgconfig.yml").write_text("ruleDirs:\n  - rules\n", encoding="utf-8")
    (tmp_path / "rules").mkdir()
    (tmp_path / "rules" / f"{RULE_ID}.yml").write_text(_rule_document(), encoding="utf-8")
    scripts_dir = tmp_path / "scripts"
    scripts_dir.mkdir()
    for name, source in FLAGGED_FIXTURES.items():
        (scripts_dir / name).write_text(source, encoding="utf-8")
    (scripts_dir / "clean_upstream_calls.py").write_text(CLEAN_FIXTURE, encoding="utf-8")
    return tmp_path


def test_python_figure_rule_has_error_severity() -> None:
    doc = _rule_document()
    assert re.search(r"(?m)^severity:\s*error\s*$", doc)
    rule_ids = re.findall(r"(?m)^id:\s*(\S+)", RULES_PATH.read_text(encoding="utf-8"))
    assert "no-handbuilt-figure" not in rule_ids  # one rule, extended in place


def test_every_handbuilt_figure_pattern_is_flagged(rule_project: Path) -> None:
    matches = _scan(rule_project, "scripts")
    flagged = {Path(m["file"]).name for m in matches if m.get("ruleId") == RULE_ID}
    assert flagged == set(FLAGGED_FIXTURES)
    assert all(m.get("severity") == "error" for m in matches)


def test_external_dashboard_assets_use_repository_rules(tmp_path: Path) -> None:
    # Scan absolute paths outside the ast-grep project, as on the deployment host.
    sources = {
        "backend.py": "import altair as a\n",
        "imports.ts": 'import Flow from "@xyflow/react";',
        "embed.tsx": "export const Diagram = () => <ReactFlow nodes={nodes} />;",
        "diagram.jsx": 'const draw = () => mermaid.render("id", source);',
        "bars.js": "Plotly.newPlot(node, data);",
        "widget.json": '{"name": "Story", "type":"markdown", "endpoint": "/prose"}',
        "farm_dashboard.md": "# Farm summary\n\nThe market posture is...",
    }
    clean = {
        "readme.md": "# How to use the data backend",
        "native.json": '{"chart":{"type":"plotly","endpoint":"/raw"},"field":{"type":"markdown"}}',
        "adapter.py": "return_value = json.loads(path.read_bytes())\n",
        "link.ts": 'export const lineage = "http://127.0.0.1:3000";',
    }
    for filename, content in (sources | clean).items():
        (tmp_path / filename).write_text(content, encoding="utf-8")
    matches = _scan(
        REPO_ROOT, str(tmp_path), rule_filter="^no-(handbuilt-plotly-chart|custom-dashboard-)"
    )
    assert {Path(match["file"]).name for match in matches} == set(sources)
    assert all(match["severity"] == "error" for match in matches)


def test_repository_sources_generator_and_suite_are_clean() -> None:
    for script in ("generate_ml4t_and_shap_tearsheets.py", "run_sim_backtest_tearsheet_suite.py"):
        path = REPO_ROOT / "scripts" / script
        assert path.is_file()
        assert _scan(REPO_ROOT, f"scripts/{script}") == []
    assert _scan(REPO_ROOT, "src", "scripts") == []


def test_no_banned_library_import_blocks_crypto_frameworks(tmp_path: Path) -> None:
    """US-equities-only firewall: ccxt, hummingbot, and jesse imports must be flagged as error."""
    banned_rule_id = "no-banned-library-import"
    documents = RULES_PATH.read_text(encoding="utf-8").split("\n---\n")
    matching = [doc for doc in documents if re.search(rf"(?m)^id:\s*{banned_rule_id}\s*$", doc)]
    assert len(matching) == 1

    (tmp_path / "sgconfig.yml").write_text("ruleDirs:\n  - rules\n", encoding="utf-8")
    (tmp_path / "rules").mkdir()
    (tmp_path / "rules" / f"{banned_rule_id}.yml").write_text(matching[0], encoding="utf-8")
    src_dir = tmp_path / "src"
    src_dir.mkdir()

    crypto_fixtures: dict[str, str] = {
        "import_ccxt.py": "import ccxt\n",
        "from_ccxt.py": "from ccxt.pro import binance\n",
        "dynamic_ccxt.py": (
            'import importlib\n\nmod = importlib.import_module("ccxt.async_support")\n'
        ),
        "import_hummingbot.py": "import hummingbot\n",
        "from_hummingbot.py": "from hummingbot.strategy import StrategyBase\n",
        "dynamic_hummingbot.py": (
            'import importlib\n\nmod = importlib.import_module("hummingbot.core")\n'
        ),
        "import_jesse.py": "import jesse\n",
        "from_jesse.py": "from jesse.strategies import Strategy\n",
        "dynamic_jesse.py": 'import importlib\n\nmod = importlib.import_module("jesse.research")\n',
        "import_pynecore.py": "import pynecore\n",
        "from_pynecore.py": "from pynecore.lib import ta\n",
        "dynamic_pynecore.py": (
            'import importlib\n\nmod = importlib.import_module("pynecore.core")\n'
        ),
        "import_pandas_ta.py": "import pandas_ta as ta\n",
        "from_pandas_ta.py": "from pandas_ta.overlap import vwap\n",
        "dynamic_pandas_ta.py": 'import importlib\n\nmod = importlib.import_module("pandas_ta")\n',
    }
    for name, source in crypto_fixtures.items():
        (src_dir / name).write_text(source, encoding="utf-8")
    (src_dir / "clean_us_equities.py").write_text(
        "import polars as pl\nimport duckdb\n", encoding="utf-8"
    )

    proc = subprocess.run(  # noqa: S603 - fixed argv, no shell
        [
            _ast_grep(),
            "scan",
            "--config",
            str(tmp_path / "sgconfig.yml"),
            "--filter",
            f"^{banned_rule_id}$",
            "--json=compact",
            "src",
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode in (0, 1), proc.stderr
    matches = list(json.loads(proc.stdout or "[]"))
    flagged = {Path(m["file"]).name for m in matches if m.get("ruleId") == banned_rule_id}
    assert flagged == set(crypto_fixtures)
    assert all(m.get("severity") == "error" for m in matches)


def test_no_handrolled_vwap_or_true_range_loop_rule(tmp_path: Path) -> None:
    """G-R2: flags hand-rolled VWAP and True Range loops under src/tier0_sota/live/**."""
    rule_id = "no-handrolled-vwap-or-true-range-loop"
    documents = RULES_PATH.read_text(encoding="utf-8").split("\n---\n")
    matching = [doc for doc in documents if re.search(rf"(?m)^id:\s*{rule_id}\s*$", doc)]
    assert len(matching) == 1

    (tmp_path / "sgconfig.yml").write_text("ruleDirs:\n  - rules\n", encoding="utf-8")
    (tmp_path / "rules").mkdir()
    (tmp_path / "rules" / f"{rule_id}.yml").write_text(matching[0], encoding="utf-8")
    live_dir = tmp_path / "src" / "tier0_sota" / "live"
    live_dir.mkdir(parents=True)

    (live_dir / "bad_vwap.py").write_text(
        "def calc(bars):\n"
        "    pv = 0.0\n"
        "    v_sum = 0.0\n"
        "    for bar in bars:\n"
        "        tp = (bar.high + bar.low + bar.close) / 3.0\n"
        "        pv += tp * bar.volume\n"
        "        v_sum += bar.volume\n"
        "    return pv / v_sum\n",
        encoding="utf-8",
    )
    (live_dir / "bad_tr.py").write_text(
        "def calc_tr(bars):\n"
        "    prev_c = None\n"
        "    trs = []\n"
        "    for bar in bars:\n"
        "        tr = (\n"
        "            bar.high - bar.low\n"
        "            if prev_c is None\n"
        "            else max(bar.high - bar.low, abs(bar.high - prev_c), abs(bar.low - prev_c))\n"
        "        )\n"
        "        trs.append(tr)\n"
        "        prev_c = bar.close\n"
        "    return trs\n",
        encoding="utf-8",
    )
    (live_dir / "clean_nautilus.py").write_text(
        "def calc_upstream(bars, atr):\n"
        "    for bar in bars:\n"
        "        atr.update_raw(float(bar.high), float(bar.low), float(bar.close))\n"
        "    return atr.value\n",
        encoding="utf-8",
    )

    proc = subprocess.run(  # noqa: S603 - fixed argv, no shell
        [
            _ast_grep(),
            "scan",
            "--config",
            str(tmp_path / "sgconfig.yml"),
            "--filter",
            f"^{rule_id}$",
            "--json=compact",
            "src",
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 1, proc.stderr
    matches = list(json.loads(proc.stdout or "[]"))
    flagged = {Path(m["file"]).name for m in matches if m.get("ruleId") == rule_id}
    assert flagged == {"bad_vwap.py", "bad_tr.py"}
    assert all(m.get("severity") == "error" for m in matches)

    # Real repository src/tier0_sota/live/** has zero hand-rolled VWAP/TR loops (D2A-01).
    repo_matches = _scan(REPO_ROOT, "src/tier0_sota/live", rule_filter=f"^{rule_id}$")
    assert repo_matches == []


def test_no_vendored_skill_script_execution_rule(tmp_path: Path) -> None:
    """D2A-03: blocks referencing or executing scripts under .claude/skills/** (Issue #778)."""
    rule_id = "no-vendored-skill-script-execution"
    documents = RULES_PATH.read_text(encoding="utf-8").split("\n---\n")
    matching = [doc for doc in documents if re.search(rf"(?m)^id:\s*{rule_id}\s*$", doc)]
    assert len(matching) == 1

    (tmp_path / "sgconfig.yml").write_text("ruleDirs:\n  - rules\n", encoding="utf-8")
    (tmp_path / "rules").mkdir()
    (tmp_path / "rules" / f"{rule_id}.yml").write_text(matching[0], encoding="utf-8")
    scripts_dir = tmp_path / "scripts"
    scripts_dir.mkdir()

    (scripts_dir / "bad_py_exec.py").write_text(
        'cmd = ["python", ".claude/skills/us-stock-analysis/scripts/fetch.py"]\n',
        encoding="utf-8",
    )
    (scripts_dir / "bad_sh_exec.py").write_text(
        'path = ".claude/skills/demo/run.sh"\n',
        encoding="utf-8",
    )
    (scripts_dir / "clean_doc_only.py").write_text(
        'skills_root = ".claude/skills"\ndoc_path = ".claude/skills/us-stock-analysis/SKILL.md"\n',
        encoding="utf-8",
    )

    proc = subprocess.run(  # noqa: S603 - fixed argv, no shell
        [
            _ast_grep(),
            "scan",
            "--config",
            str(tmp_path / "sgconfig.yml"),
            "--filter",
            f"^{rule_id}$",
            "--json=compact",
            "scripts",
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 1, proc.stderr
    matches = list(json.loads(proc.stdout or "[]"))
    flagged = {Path(m["file"]).name for m in matches if m.get("ruleId") == rule_id}
    assert flagged == {"bad_py_exec.py", "bad_sh_exec.py"}
    assert all(m.get("severity") == "error" for m in matches)

    # Real repository src/, scripts/, and evals/ have zero matches.
    repo_matches = _scan(REPO_ROOT, "src", "scripts", "evals", rule_filter=f"^{rule_id}$")
    assert repo_matches == []
