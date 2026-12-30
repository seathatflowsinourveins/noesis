from __future__ import annotations

import contextlib
import hashlib
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tomllib

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
EXPECTED_RISK_SHA256 = "ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847"
EXPECTED_MCP_SERVERS = ["codebase-memory", "edgartools", "nautilus-engine", "xerj"]
EXPECTED_XERJ_ARGS = ["mcp", "--no-autostart", "--disable-feedback"]
LEGACY_PATTERN = re.compile(
    r"tier0-quant(?!-falsification)|CLEAN LIVE|sota-live-tv-harness|"
    r"sota_compounding_1000rpm_harness|RTX 4090"
)
# Archived, stale or low-adoption repos. The license is recorded for provenance only.
QUALITY_FIREWALL_REPOS = {
    "peernagy/LOBS5": "MIT",
    "pineforge-4pass/pineforge-codegen-oss": "PineForge-Source-License-1.2",
    "minio/minio": "AGPL-3.0",
    "tensorzero/tensorzero": "Apache-2.0",
    "microsoft/autogen": "MIT",
    "daytonaio/daytona": "AGPL-3.0",
    "slsa-framework/slsa-github-generator": "Apache-2.0",
    "slsa-framework/slsa-verifier": "Apache-2.0",
    "AnalyzerREST/python-tradingview-ta": "MIT",
}
# What GitHub detects on the repo, where that differs from the license of the code or release.
DETECTED_REPO_LICENSES = {"microsoft/autogen": "CC-BY-4.0", "daytonaio/daytona": "NONE"}
# Package names blocked with each repo. minio/minio blocks none: PyPI `minio` is minio/minio-py.
QUALITY_FIREWALL_DISTRIBUTIONS = {
    "peernagy/LOBS5": [],
    "pineforge-4pass/pineforge-codegen-oss": ["pineforge-codegen"],
    "minio/minio": [],
    "tensorzero/tensorzero": ["tensorzero"],
    "microsoft/autogen": [
        "agbench",
        "autogen-agentchat",
        "autogen-core",
        "autogen-ext",
        "autogenstudio",
        "autogen-test-utils",
        "magentic-one-cli",
        "pyautogen",
    ],
    "daytonaio/daytona": [
        "daytona",
        "daytona-api-client",
        "daytona-api-client-async",
        "daytona-toolbox-api-client",
        "daytona-toolbox-api-client-async",
    ],
    "slsa-framework/slsa-github-generator": [],
    "slsa-framework/slsa-verifier": [],
    "AnalyzerREST/python-tradingview-ta": ["tradingview-ta"],
}
# Formerly excluded for license alone, now frontier watches judged on technical merit.
UNBLOCKED_WATCH_REPOS = {
    "treeverse/lakeFS": ("L11", "BUSL-1.1"),
    "PriorLabs/TabPFN": ("L12", "Apache-2.0"),
    "NX-AI/tirex": ("L12", "NOASSERTION"),
    "restatedev/restate": ("L14", "BUSL-1.1"),
    "Arize-ai/phoenix": ("L14", "Elastic-2.0"),
    "semgrep/semgrep": ("L15", "LGPL-2.1-or-later"),
}
STALE_PIN_WATCH_REPOS = [
    "nkaz001/hftbacktest",
    "mortada/fredapi",
    "jerry-git/pytest-split",
    "WecoAI/aideml",
    "skillevaluator",
]


def _load_manifest() -> dict[str, object]:
    raw = (REPO_ROOT / "ARCHITECTURE_MANIFEST.json").read_text(encoding="utf-8")
    data = json.loads(raw)
    assert isinstance(data, dict)
    return data


def test_architecture_manifest_schema_and_files_exist() -> None:
    manifest = _load_manifest()
    assert manifest["schema_version"] == "tier0.architecture-layer-manifest.v1"
    assert manifest["repo_name"] == "noesis"
    git = shutil.which("git")
    assert git is not None
    default_branch = subprocess.run(
        [
            git,
            "-c",
            f"safe.directory={REPO_ROOT.as_posix()}",
            "symbolic-ref",
            "--quiet",
            "refs/remotes/origin/HEAD",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    expected_branch = default_branch.stdout.strip().removeprefix("refs/remotes/origin/")
    assert manifest["branch"] == (expected_branch or "main")
    assert manifest["standalone_repo"] is True
    git_meta = manifest["git_metadata"]
    assert isinstance(git_meta, dict)
    assert "repository_files_count" not in git_meta

    safety = manifest["safety_invariants"]
    assert isinstance(safety, dict)
    assert safety["live_execution_enabled"] is False
    assert safety["paper_only"] is True
    assert safety["zero_self_invented_hooks"] is True
    assert safety["zero_yfinance_in_uv_lock"] is True
    assert safety["zero_arbitrary_loc_caps"] is True
    assert "loc_enforcement" not in safety
    assert "advisory_loc_telemetry" not in manifest
    assert safety["forbidden_live_ports"] == [4001, 7496, 8798, 8796]
    hosted_portals = manifest["hosted_portals"]
    assert isinstance(hosted_portals, list)
    assert len(hosted_portals) == 15

    repo_files = manifest["repository_files"]
    assert isinstance(repo_files, list)
    assert len(repo_files) == len(set(repo_files))
    missing = [rel for rel in repo_files if not (REPO_ROOT / rel).is_file()]
    assert missing == [], f"Missing declared repository files: {missing}"


def test_risk_kernel_sha256_exact() -> None:
    manifest = _load_manifest()
    risk_meta = manifest["risk_kernel"]
    assert isinstance(risk_meta, dict)
    risk_path = REPO_ROOT / str(risk_meta["path"])
    assert risk_path.is_file()
    digest = hashlib.sha256(risk_path.read_bytes()).hexdigest()
    assert digest == EXPECTED_RISK_SHA256
    assert risk_meta["sha256"] == EXPECTED_RISK_SHA256
    assert "loc" not in risk_meta


def test_layers_l0_to_l10_and_spdx_firewall() -> None:
    manifest = _load_manifest()
    upstream = tomllib.loads((REPO_ROOT / "upstream-map.toml").read_text(encoding="utf-8"))
    upstream_layers = upstream["layers"]
    manifest_layers = manifest["layers"]
    assert isinstance(manifest_layers, dict)

    expected_keys = [f"L{idx}" for idx in range(11)]
    assert list(manifest_layers.keys()) == expected_keys
    for key in expected_keys:
        assert key in upstream_layers
        assert manifest_layers[key]["name"] == upstream_layers[key]["name"]
        assert manifest_layers[key]["winners"] == upstream_layers[key]["winners"]
        assert (
            manifest_layers[key]["rejected_overlaps"] == upstream_layers[key]["rejected_overlaps"]
        )
        assert len(manifest_layers[key]["repo_artifacts"]) >= 1

    starred = json.loads(
        (REPO_ROOT / "SOTA_STARRED_AND_BEYOND_MANIFEST.json").read_text(encoding="utf-8")
    )
    for doc, license_key in (
        (upstream["rules"], "license"),
        (manifest, "license"),
        (starred, "spdx"),
    ):
        assert doc["spdx_license_firewall"] == []
        firewall = doc["quality_maintenance_firewall"]
        assert isinstance(firewall, list)
        assert len(firewall) == len(QUALITY_FIREWALL_REPOS) == 9
        assert {e["repo"]: e[license_key] for e in firewall} == QUALITY_FIREWALL_REPOS
        assert {e["repo"]: e["distributions"] for e in firewall} == QUALITY_FIREWALL_DISTRIBUTIONS
        assert {
            e["repo"]: e["repo_license_detected"] for e in firewall if "repo_license_detected" in e
        } == DETECTED_REPO_LICENSES
    sources = {
        e["repo"]: " ".join(e.get("verification_sources", []))
        for e in starred["quality_maintenance_firewall"]
    }
    assert "/README.md#L228-L231" in sources["microsoft/autogen"]
    assert "/LICENSE-CODE" in sources["microsoft/autogen"]
    assert "/blob/v0.190.0/LICENSE" in sources["daytonaio/daytona"]

    winners_and_watches = {
        str(name).split(" ", 1)[0].lower()
        for layers in (upstream_layers, starred["active_winners_by_layer"])
        for layer in layers.values()
        for name in (*layer["winners"], *layer.get("watches", []))
    } | {
        str(name).lower()
        for layer in starred["earned_trigger_frontier_l11_to_l15"].values()
        for name in (
            *(cand["slug"] for cand in layer["candidates"]),
            *layer["unadmitted_watch_candidates"],
            *layer["graduated_or_admitted_entries"],
        )
    }
    assert winners_and_watches.isdisjoint(
        name.lower()
        for repo, packages in QUALITY_FIREWALL_DISTRIBUTIONS.items()
        for name in (repo, *packages)
    )

    for banned_loc_key in (
        "loc_enforcement",
        "advisory_production_loc",
        "advisory_risk_loc",
        "default_advisory_module_loc",
        "advisory_module_loc",
    ):
        assert banned_loc_key not in upstream["rules"]

    ast_rules_text = (REPO_ROOT / "rules" / "zero_self_invention.yml").read_text(encoding="utf-8")
    rule_ids = re.findall(r"(?m)^id:\s*(\S+)", ast_rules_text)
    assert _matches_rule_inventory(rule_ids)


EXPECTED_RULE_IDS = {
    "no-banned-library-import",
    "no-live-broker-endpoint",
    "no-custom-dashboard-server",
    "no-raw-http-broker-polling",
    "observer-sdk-transport-only",
    "no-float-cast-in-risk",
    "no-yahoo-chart-api",
    "no-nonliteral-dynamic-import",
    "no-nonliteral-dynamic-import-kwarg",
    "no-nonliteral-dynamic-import-alias",
    "no-nonliteral-getattr-dynamic-import",
    "no-nonliteral-getattr-alias-dynamic-import",
    "no-banned-exec-eval-literal",
    "no-aliased-exec-eval",
    "no-nonliteral-exec-eval",
    "no-risk-engine-bypass",
    "no-self-built-trading-engine-class",
    "no-hardcoded-live-execution-true",
    "no-custom-shadow-engine-wrapper-class",
    "no-llm-on-execution-hot-path",
    "no-raw-http-socket-in-src",
    "no-polling-sleep-loop-in-src",
    "no-handbuilt-plotly-chart",
    "no-custom-dashboard-client",
    "no-custom-dashboard-widget",
    "no-custom-dashboard-markdown",
    "no-broker-mutation-outside-lane-choke-point",
    "single-live-broker-client-site",
    "no-handrolled-vwap-or-true-range-loop",
    "no-vendored-skill-script-execution",
    "no-tv-display-grader-import-in-execution",
}


def _matches_rule_inventory(ids: list[str]) -> bool:
    return len(ids) == 31 and set(ids) == EXPECTED_RULE_IDS


def test_rule_inventory_rejects_missing_duplicate_and_substitute() -> None:
    ids = sorted(EXPECTED_RULE_IDS)
    assert _matches_rule_inventory(ids)
    assert not _matches_rule_inventory(ids[1:])
    assert not _matches_rule_inventory([*ids, ids[0]])
    assert not _matches_rule_inventory([*ids[1:], ids[1]])
    assert not _matches_rule_inventory([*ids[1:], "unexpected-rule"])


def test_zero_hooks_and_native_uv_mcp_parity_across_5_configs() -> None:
    manifest = _load_manifest()
    parity = manifest["mcp_parity"]
    assert isinstance(parity, dict)
    assert sorted(parity["servers"]) == EXPECTED_MCP_SERVERS

    assert not (REPO_ROOT / ".codex/hooks.json").exists()
    assert not (REPO_ROOT / ".omp/mcp.json").exists()

    root_cfg = json.loads((REPO_ROOT / ".mcp.json").read_text(encoding="utf-8"))
    claude_cfg = json.loads((REPO_ROOT / ".claude/settings.json").read_text(encoding="utf-8"))
    gemini_cfg = json.loads((REPO_ROOT / ".gemini/settings.json").read_text(encoding="utf-8"))
    opencode_cfg = json.loads((REPO_ROOT / "opencode.json").read_text(encoding="utf-8"))
    pi_cfg = json.loads((REPO_ROOT / ".pi/mcp.json").read_text(encoding="utf-8"))
    codex_cfg = tomllib.loads((REPO_ROOT / ".codex/config.toml").read_text(encoding="utf-8"))

    assert "hooks" not in claude_cfg
    assert "hooks" not in gemini_cfg
    assert "hooks" not in codex_cfg
    assert "hooks" not in codex_cfg.get("features", {})
    assert not list((REPO_ROOT / ".omp").glob("hooks*"))
    assert len(parity["config_files"]) == 6
    assert ".pi/mcp.json" in parity["config_files"]

    for name, section in (
        (".mcp.json", root_cfg["mcpServers"]),
        (".claude/settings.json", claude_cfg["mcpServers"]),
        (".gemini/settings.json", gemini_cfg["mcpServers"]),
        ("opencode.json", opencode_cfg["mcp"]["servers"]),
        (".codex/config.toml", codex_cfg["mcp_servers"]),
        (".pi/mcp.json", pi_cfg["mcpServers"]),
    ):
        assert sorted(section.keys()) == EXPECTED_MCP_SERVERS, f"MCP mismatch in {name}"
        if name == "opencode.json":
            assert section["nautilus-engine"]["command"] == [
                "uv",
                "run",
                "--no-sync",
                "python",
                "scripts/nautilus_mcp_server.py",
                "--read-only",
            ]
            assert section["edgartools"]["command"] == ["uv", "run", "--no-sync", "edgartools-mcp"]
            assert section["xerj"]["command"] == ["xerj", *EXPECTED_XERJ_ARGS]
        else:
            assert section["nautilus-engine"]["command"] == "uv"
            assert section["nautilus-engine"]["args"] == [
                "run",
                "--no-sync",
                "python",
                "scripts/nautilus_mcp_server.py",
                "--read-only",
            ]
            assert section["edgartools"]["command"] == "uv"
            assert section["edgartools"]["args"] == ["run", "--no-sync", "edgartools-mcp"]
            assert section["xerj"]["command"] == "xerj"
            assert section["xerj"]["args"] == EXPECTED_XERJ_ARGS


def test_harness_ssot_and_scoped_mcp_lanes() -> None:
    assert (REPO_ROOT / "AGENTS.md").is_file()
    assert len((REPO_ROOT / "AGENTS.md").read_bytes()) <= 20_000
    assert (REPO_ROOT / "CLAUDE.md").read_text(encoding="utf-8").strip() == "@AGENTS.md"

    agent_files = sorted((REPO_ROOT / ".claude/agents").glob("*.md"))
    command_files = sorted((REPO_ROOT / ".claude/commands").glob("*.md"))
    assert len(agent_files) == 9
    assert len(command_files) == 5

    gc_text = (REPO_ROOT / ".claude/agents/tier0-grand-central.md").read_text(encoding="utf-8")
    for role_name in (
        "pit-data-engineer",
        "quant-falsifier",
        "paper-farm-operator",
        "observability-operator",
        "memory-rag-evolution",
        "tv-pine-specialist",
        "code-intel-redteam",
        "paper-gatekeeper",
    ):
        assert role_name in gc_text, f"tier0-grand-central.md missing role {role_name}"

    for agent_file in agent_files:
        text = agent_file.read_text(encoding="utf-8")
        assert text.strip(), agent_file.name
        assert len(text.splitlines()) <= 20, f"{agent_file.name} exceeds 20 lines"
    for cmd_file in command_files:
        text = cmd_file.read_text(encoding="utf-8")
        assert text.strip(), cmd_file.name
        assert len(text.splitlines()) <= 10, f"{cmd_file.name} exceeds 10 lines"

    gatekeeper = (REPO_ROOT / ".claude/agents/paper-gatekeeper.md").read_text(encoding="utf-8")
    assert "permissionMode: plan" in gatekeeper
    expected_disallowed = (
        "disallowedTools: Write, Edit, MultiEdit, NotebookEdit, Bash, Agent, "
        "mcp__nautilus-engine__stage_semi_auto_order_preset, mcp__xerj__xerj_memory_store"
    )
    assert expected_disallowed in gatekeeper

    skills_lock = json.loads((REPO_ROOT / "UPSTREAM_SKILLS_LOCK.json").read_text(encoding="utf-8"))
    locked_skills = {entry["skill"] for entry in skills_lock["skills"]}
    agent_skill_union: set[str] = set()
    for agent_file in agent_files:
        match = re.search(r"(?m)^skills:\s*\[([^\]]*)\]", agent_file.read_text(encoding="utf-8"))
        assert match is not None, f"Missing skills frontmatter in {agent_file.name}"
        role_skills = {s.strip() for s in match.group(1).split(",") if s.strip()}
        assert role_skills.issubset(locked_skills), (
            f"Unknown skill(s) in {agent_file.name}: {sorted(role_skills - locked_skills)}"
        )
        agent_skill_union.update(role_skills)
    assert agent_skill_union == locked_skills, (
        f"Unmapped agent skills: {sorted(locked_skills - agent_skill_union)}"
    )

    expected_lanes = {
        "sim.mcp.json": [
            "codebase-memory",
            "edgartools",
            "mlflow",
            "nautilus-engine",
            "optuna",
            "xerj",
        ],
        "paper.mcp.json": ["codebase-memory", "nautilus-engine", "xerj"],
        "tv.mcp.json": ["codebase-memory", "nautilus-engine", "xerj"],
        "gate.mcp.json": ["codebase-memory", "nautilus-engine", "xerj"],
    }
    for fname, expected_servers in expected_lanes.items():
        data = json.loads((REPO_ROOT / ".claude/mcp-lanes" / fname).read_text(encoding="utf-8"))
        assert sorted(data["mcpServers"].keys()) == expected_servers
        assert data["mcpServers"]["xerj"]["args"] == EXPECTED_XERJ_ARGS


def test_architecture_layer_doc_has_mermaid_and_layers() -> None:
    doc = (REPO_ROOT / "docs/ARCHITECTURE_LAYER_MANIFEST.md").read_text(encoding="utf-8")
    assert "```mermaid\nflowchart TD" in doc
    for idx in range(11):
        assert f"**L{idx}**" in doc


def test_standalone_skills_zero_yfinance_and_zero_legacy_refs() -> None:
    manifest = _load_manifest()
    raw_files = manifest["repository_files"]
    assert isinstance(raw_files, list)
    repo_files = set(raw_files)

    uv_lock_text = (REPO_ROOT / "uv.lock").read_text(encoding="utf-8")
    assert "yfinance" not in uv_lock_text.lower()
    assert "quantstats" not in uv_lock_text.lower()

    skills_lock = json.loads((REPO_ROOT / "UPSTREAM_SKILLS_LOCK.json").read_text(encoding="utf-8"))
    assert skills_lock["schema"] == "tier0.upstream-skills-lock.v1"
    assert skills_lock["skills_count"] == 46
    assert len(skills_lock["skills"]) == 46
    from scripts.sync_manifest import verify_skills_lock

    verify_skills_lock(REPO_ROOT, skills_lock)

    starred = json.loads(
        (REPO_ROOT / "SOTA_STARRED_AND_BEYOND_MANIFEST.json").read_text(encoding="utf-8")
    )
    assert starred["schema_version"] == "tier0.sota-starred-beyond-manifest.v1"
    assert starred["zero_self_invented_hooks"] is True
    assert list(starred["active_winners_by_layer"].keys()) == [f"L{idx}" for idx in range(11)]
    assert starred["spdx_license_firewall"] == []
    assert {
        e["repo"] for e in starred["quality_maintenance_firewall"]
    } == QUALITY_FIREWALL_REPOS.keys()
    assert list(starred["earned_trigger_frontier_l11_to_l15"].keys()) == [
        f"L{idx}" for idx in range(11, 16)
    ]
    frontier_slugs = {
        str(cand["slug"])
        for layer_doc in starred["earned_trigger_frontier_l11_to_l15"].values()
        for cand in layer_doc.get("candidates", [])
    }
    assert "tradingview-mcp" not in frontier_slugs
    rejected_frontier = {
        str(entry["slug"]): entry for entry in starred.get("rejected_frontier_candidates", [])
    }
    assert "tradingview-mcp" in rejected_frontier
    assert rejected_frontier["tradingview-mcp"]["decision"] == "pruned"
    assert "9223" in rejected_frontier["tradingview-mcp"]["reason"]
    l14_by_slug = {
        str(c["slug"]): c
        for c in starred["earned_trigger_frontier_l11_to_l15"]["L14"]["candidates"]
    }
    assert l14_by_slug["prometheus/alertmanager"]["status"] == "admitted_profile_gated"
    assert l14_by_slug["prometheus/alertmanager"]["compose_profile"] == "alerting"
    l15_by_slug = {
        str(c["slug"]): c
        for c in starred["earned_trigger_frontier_l11_to_l15"]["L15"]["candidates"]
    }
    assert l15_by_slug["snyk/agent-scan"]["status"] == "admitted_offline_cli"
    assert l15_by_slug["snyk/agent-scan"]["telemetry_disabled"] is True

    required_files = {
        ".github/workflows/ci.yml",
        "scripts/check.ps1",
        "scripts/check.sh",
        "zensical.toml",
        "docs/index.md",
        "docs/adr/CATALOG.md",
        "docs/GRAND_RESET_DISK_Z_WSL_RUNBOOK.md",
        "docker/compose.sota.yml",
        "evals/formal_risk_z3.py",
        "evals/tier0_inspect_eval.py",
        "scripts/grand_reset/00_clean_disk_z_and_agy_reset.ps1",
        "scripts/grand_reset/01_disk_z_and_wsl_setup.ps1",
        "scripts/grand_reset/01_wsl_bootstrap.sh",
        "scripts/grand_reset/02_runtimes_agy_orca_setup.ps1",
        "scripts/grand_reset/03_hosted_stack_tv_paper.ps1",
        "scripts/grand_reset/verify_grand_reset.ps1",
        ".opencode/commands/verify-tier0.md",
        "UPSTREAM_SKILLS_LOCK.json",
        "SOTA_STARRED_AND_BEYOND_MANIFEST.json",
    }
    assert required_files.issubset(repo_files)
    adr_files = sorted(
        rel for rel in repo_files if rel.startswith("docs/adr/ADR-") and rel.endswith(".md")
    )
    assert "docs/adr/ADR-0001.md" in adr_files
    assert "docs/adr/ADR-0024.md" in adr_files
    assert "docs/adr/ADR-0025.md" in adr_files
    assert len(adr_files) >= 25

    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert "src/tier0_sota/risk.py" in pyproject["tool"]["ruff"]["format"]["exclude"]
    assert "tier0_sota" in pyproject["tool"]["deptry"]["known_first_party"]

    scan_targets = [
        REPO_ROOT / "AGENTS.md",
        REPO_ROOT / "orca.yaml",
        REPO_ROOT / "scripts/bootstrap_env.sh",
        REPO_ROOT / "pyproject.toml",
        REPO_ROOT / "ARCHITECTURE_MANIFEST.json",
        REPO_ROOT / "LLM_HARNESS_MANIFEST.json",
        REPO_ROOT / "PHILOSOPHY_COMPOUNDING_MANIFEST.json",
        REPO_ROOT / "SOTA_STARRED_AND_BEYOND_MANIFEST.json",
        *sorted((REPO_ROOT / ".claude/agents").glob("*.md")),
        *sorted((REPO_ROOT / ".claude/commands").glob("*.md")),
        *sorted((REPO_ROOT / "src").rglob("*.py")),
        *sorted((REPO_ROOT / "docs").rglob("*.md")),
    ]
    hits = [
        str(p.relative_to(REPO_ROOT))
        for p in scan_targets
        if LEGACY_PATTERN.search(p.read_text(encoding="utf-8"))
    ]
    assert hits == [], f"Stale legacy references found in: {hits}"


def test_philosophy_and_llm_harness_manifests() -> None:
    agents_md = (REPO_ROOT / "AGENTS.md").read_text(encoding="utf-8")
    assert "PHILOSOPHY_COMPOUNDING_MANIFEST.json" in agents_md
    assert "LLM_HARNESS_MANIFEST.json" in agents_md

    phil = json.loads(
        (REPO_ROOT / "PHILOSOPHY_COMPOUNDING_MANIFEST.json").read_text(encoding="utf-8")
    )
    assert phil["schema_version"] == "tier0.philosophy-compounding-manifest.v1"
    assert set(phil["compounding_harness_lanes"].keys()) == {
        "sim-backtest",
        "paper",
        "half-auto-tv",
        "live",
    }
    assert phil["compounding_harness_lanes"]["live"]["live_execution_enabled"] is False
    assert phil["compounding_harness_lanes"]["live"]["paper_only"] is True
    assert (
        phil["core_trading_philosophy"]["immutable_risk_kernel"]["sha256"] == EXPECTED_RISK_SHA256
    )
    assert (
        phil["upstream_strategy_realization_map"]["immutable_risk_kernel"]["sha256"]
        == EXPECTED_RISK_SHA256
    )
    sot = phil["source_of_truth_hierarchy"]
    assert sot["sole_source_of_truth"] == "sota-upstream-convergence-per-core-trading-philosophy"
    assert sot["adrs_living_and_evolvable"] is True
    assert sot["adrs_supersession_allowed"] is True
    assert sot["adrs_artificial_count_cap"] is False
    assert len(phil["self_invention_lessons_prevented"]) >= 5
    assert all(entry["purged"] is True for entry in phil["self_invention_lessons_prevented"])

    llm = json.loads((REPO_ROOT / "LLM_HARNESS_MANIFEST.json").read_text(encoding="utf-8"))
    assert llm["source_of_truth_hierarchy"] == sot
    assert llm["schema_version"] == "tier0.llm-harness-manifest.v1"
    assert llm["zero_self_invented_hooks"] is True
    assert llm["ssot_entrypoints"]["canonical_agents_md"] == "AGENTS.md"
    assert llm["ssot_entrypoints"]["claude_md_pointer"] == "@AGENTS.md"
    assert llm["ssot_entrypoints"]["gemini_context_file_names"] == ["AGENTS.md", "GEMINI.md"]
    assert "opencode_instructions" not in llm["ssot_entrypoints"]
    assert llm["ssot_entrypoints"]["opencode_agents_md_discovery"] == "native"
    assert llm["ssot_entrypoints"]["agy_skills_config"] == ".agents/skills.json"

    agy_gk = llm["runtime_worker_parity"]["paper_gatekeeper_enforcement"]["antigravity"]
    assert "just review-agy" in agy_gk
    assert "--mode plan --sandbox" in agy_gk
    assert "gemini-pro-orchestrator-neon" in agy_gk
    assert "--effort" not in agy_gk
    assert "--disable-slash-commands" not in agy_gk

    agy_hooks = llm["upstream_native_hooks"]["antigravity"]
    assert agy_hooks["default_model"] == "gemini-pro-orchestrator-neon"
    assert agy_hooks["cli_settings_path"] == "~/.gemini/antigravity-cli/settings.json"
    assert agy_hooks["orchestrator_planner"] == "gemini-4-neon (xhigh)"
    assert agy_hooks["orchestrator_executor"] == "gemini-4-hydrogen (high)"
    assert agy_hooks["mcp_config_path"] == "~/.gemini/config/mcp_config.json"
    assert agy_hooks["skills_config_path"] == "~/.gemini/config/skills.json"
    assert agy_hooks["zero_copy_skills_config"] == ".agents/skills.json"

    agy_msg = llm["cross_session_messaging"]["tier2_intra_family"]["antigravity"]
    assert agy_msg["default_model"] == "gemini-pro-orchestrator-neon"
    assert agy_msg["acp_command"] == "agy acp --stdio --sandbox --process-per-session"
    assert agy_msg["workflow_tool"] == "run_workflow"

    ver_cmds = llm["upstream_verification_commands"]
    assert ver_cmds["agy_plugin_validate"] == "just agy-plugin-validate"
    assert ver_cmds["pr_review_full"] == "just pr-review-full"
    assert set(llm["compounding_lanes"].keys()) == {
        "sim-backtest",
        "paper",
        "half-auto-tv",
        "live",
    }
    assert llm["mcp_servers"]["parity_count"] == "6/6"
    assert llm["mcp_servers"]["transport"] == "stdio"
    assert llm["live_hosted_portals_count"] == 15
    assert len(llm["live_hosted_portals"]) == 15

    orca_yaml_text = (REPO_ROOT / "orca.yaml").read_text(encoding="utf-8")
    orca_top_keys = set(re.findall(r"(?m)^([A-Za-z][A-Za-z0-9_]*):", orca_yaml_text))
    allowed_orca_keys = {
        "setupAgentStartupPolicy",
        "scripts",
        "defaultTabs",
        "issueCommand",
        "environmentRecipes",
    }
    assert orca_top_keys.issubset(allowed_orca_keys), (
        f"Unsupported orca.yaml keys: {sorted(orca_top_keys - allowed_orca_keys)}"
    )
    assert "setupAgentStartupPolicy: wait-for-setup" in orca_yaml_text
    assert "setup: bash scripts/bootstrap_env.sh" in orca_yaml_text
    assert "archive: bash scripts/archive_worktree_env.sh" in orca_yaml_text
    assert (REPO_ROOT / "scripts" / "bootstrap_env.sh").is_file()
    assert (REPO_ROOT / "scripts" / "archive_worktree_env.sh").is_file()

    orca_practice = llm["orca_practice"]
    assert orca_practice["config_file"] == "orca.yaml"
    assert "workspaces_dir_env" not in orca_practice
    assert "--worktree-base-path" in orca_practice["worktree_base_path_command"]
    assert orca_practice["workspaces_dir"] == "Z:\\workspaces"
    assert orca_practice["setup_agent_startup_policy"] == "wait-for-setup"
    assert orca_practice["setup_script"] == "bash scripts/bootstrap_env.sh"
    assert orca_practice["archive_script"] == "bash scripts/archive_worktree_env.sh"
    assert orca_practice["official_upstream_orca_hooks_only"] is True
    assert orca_practice["zero_self_invented_hooks"] is True
    assert orca_practice["governance_spine_agent"] == "tier0-grand-central"
    assert len(orca_practice["governance_spine_skills"]) == 7

    skills_lock = json.loads((REPO_ROOT / "UPSTREAM_SKILLS_LOCK.json").read_text(encoding="utf-8"))
    locked_skills = {entry["skill"] for entry in skills_lock["skills"]}
    skills_summary = llm["skills_summary"]
    assert skills_summary["skills_count"] == 46
    assert skills_summary["lane_coverage"] == "46/46"
    assert skills_summary["agent_coverage"] == "46/46"
    assert skills_summary["unmapped_skills"] == []
    expected_sources = {
        "dagster-io/dagster": 1,
        "ml4t/skills": 12,
        "openbq-org/finos-workspace": 2,
        "stablyai/orca": 3,
        "tier0-upstream-directives": 4,
        "tradermonty/claude-trading-skills": 20,
        "tradingview/lightweight-charts": 1,
        "upstream-quality-evals": 3,
    }
    assert skills_summary["by_upstream_source"] == expected_sources
    assert sum(skills_summary["by_upstream_source"].values()) == 46

    lane_union: set[str] = set(orca_practice["governance_spine_skills"])
    for lane_name, lane in llm["compounding_lanes"].items():
        cmd_path = REPO_ROOT / lane["command"]
        mcp_path = REPO_ROOT / lane["mcp_lane"]
        assert cmd_path.is_file(), lane_name
        assert mcp_path.is_file(), lane_name
        lane_mcp_doc = json.loads(mcp_path.read_text(encoding="utf-8"))
        assert lane["mcp_servers"] == sorted(lane_mcp_doc["mcpServers"].keys())
        assert len(lane["upstream_gates"]) >= 3
        assert len(lane["curated_skills"]) >= 10
        cmd_text = cmd_path.read_text(encoding="utf-8")
        for skill_name in lane["curated_skills"]:
            assert skill_name in locked_skills, f"Unknown skill {skill_name} in {lane_name}"
            assert skill_name in cmd_text, f"{skill_name} missing from {lane['command']}"
        lane_union.update(lane["curated_skills"])
    assert lane_union == locked_skills, (
        f"Unmapped lane skills: {sorted(locked_skills - lane_union)}"
    )

    agent_skills_map = llm["agent_skills"]
    assert sorted(agent_skills_map.keys()) == llm["agent_roles"]
    assert {s for skills in agent_skills_map.values() for s in skills} == locked_skills

    # Enforce zero lane-vs-role skill mismatch across all 4 compounding lanes.
    for lane_name, lane in llm["compounding_lanes"].items():
        role_skill_union = {
            skill for role in lane["agent_roles"] for skill in agent_skills_map[role]
        }
        assert set(lane["curated_skills"]) == role_skill_union, (
            f"Lane {lane_name} curated_skills drifted from roles {lane['agent_roles']}"
        )

    assert (
        llm["lead_lanes_topology"]["control_plane"]["governance_spine_role"]
        == "tier0-grand-central"
    )
    assert llm["compounding_lanes"]["half-auto-tv"]["live_confirm_entrypoint"] == (
        "just tv-confirm-live"
    )
    assert (
        llm["compounding_lanes"]["live"]["adr_0029_tiers"]["venue_profile"]
        == "ALPACA_LIVE_PRO_LINE_1000"
    )

    auth_policy = llm["auth_and_routing_policy"]
    assert auth_policy["api_key_providers_allowed"] == ["anthropic", "openai", "google"]
    assert auth_policy["local_automation_router"]["name"] == "omniroute"
    assert auth_policy["local_automation_router"]["banked_api_keys_admitted"] is True
    assert auth_policy["local_automation_router"]["interactive_oauth_admitted"] is False
    assert auth_policy["local_automation_router"]["native_login_preserved"] is True
    assert auth_policy["claude_code_interactive_auth"]["available_models_restricted"] is False
    assert auth_policy["claude_code_interactive_auth"]["zero_global_api_key_override"] is True
    assert auth_policy["anthropic_banked_keys_policy"]["never_override_interactive_cli"] is True
    assert (
        auth_policy["orca_multi_account_failover"]["helper_script"]
        == "scripts/orca_account_failover.py"
    )
    assert auth_policy["anthropic_banked_keys_policy"]["ci_dispatch_provider"] == (
        "anthropic-banked-sota"
    )


def test_sync_manifest_check_zero_drift() -> None:
    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "sync_manifest.py"), "--check"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"sync_manifest.py --check failed:\n{proc.stderr}\n{proc.stdout}"
    assert "SYNC_MANIFEST_CHECK_OK=1" in proc.stdout


def test_sync_manifest_branch_is_default_branch_on_any_checkout(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from scripts.sync_manifest import _detect_branch

    git = shutil.which("git")
    assert git is not None
    for var in [name for name in os.environ if name.startswith("GIT_")]:
        monkeypatch.delenv(var)
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    for role in ("AUTHOR", "COMMITTER"):
        monkeypatch.setenv(f"GIT_{role}_NAME", "manifest-test")
        monkeypatch.setenv(f"GIT_{role}_EMAIL", "manifest-test@example.invalid")

    def run_git(cwd: pathlib.Path, *args: str) -> None:
        subprocess.run([git, *args], cwd=cwd, capture_output=True, text=True, check=True)

    # A default branch other than "main" proves the value comes from origin/HEAD, not a fallback.
    run_git(tmp_path, "init", "--quiet", "--initial-branch=trunk", "origin")
    run_git(tmp_path / "origin", "commit", "--quiet", "--allow-empty", "-m", "seed")
    run_git(tmp_path, "clone", "--quiet", str(tmp_path / "origin"), "clone")
    clone = tmp_path / "clone"

    run_git(clone, "switch", "--quiet", "-c", "land/feature-branch")
    assert _detect_branch(clone) == "trunk"

    # A local branch named like the remote ref makes `symbolic-ref --short` ambiguous.
    run_git(clone, "branch", "origin/trunk")
    assert _detect_branch(clone) == "trunk"

    run_git(clone, "switch", "--quiet", "--detach", "HEAD")
    assert _detect_branch(clone) == "trunk"

    run_git(clone, "remote", "set-head", "origin", "--delete")
    assert _detect_branch(clone) == "main"


def test_meta_convergence_and_zero_banned_caps_in_skills_and_readme() -> None:
    llm = json.loads((REPO_ROOT / "LLM_HARNESS_MANIFEST.json").read_text(encoding="utf-8"))
    meta = llm.get("meta_convergence_practice", {})
    assert isinstance(meta, dict)
    assert "MADR 4.0 (living evolvable ADRs)" in meta.get("standards", [])
    assert "ISO/IEC/IEEE 42010:2022 (architecture rationale & viewpoints)" in meta.get(
        "standards", []
    )
    assert "Evolutionary Architecture Fitness Functions" in meta.get("standards", [])
    assert "AFML/ML4T Causal Statistical Falsification" in meta.get("standards", [])
    assert "Quality & Active-Maintenance Repo Firewall (SPDX Transparency Only)" in meta.get(
        "standards", []
    )
    assert "SPDX OSI License Firewall" not in meta.get("standards", [])
    assert {
        "nautilus_trader",
        "hftbacktest",
        "optuna",
        "mlflow",
        "inspect-ai",
        "dspy",
        "dagster",
        "xerj",
        "orca",
    }.issubset(set(meta.get("reflection_stack", [])))

    banned_rx = re.compile(
        r"(?:advisory\s*<=\s*\d+\s*LOC|<=\s*450\s*LOC|18-pin|bounded\s*1\.\.12|"
        r"VectorBT|QuantStats|osv-scanner)",
        re.IGNORECASE,
    )
    targets = [
        REPO_ROOT / "README.md",
        *(REPO_ROOT / ".claude" / "skills").glob("tier0-*/SKILL.md"),
    ]
    assert len(targets) == 5
    for target in targets:
        text = target.read_text(encoding="utf-8")
        match = banned_rx.search(text)
        assert match is None, f"Banned arbitrary cap or tool in {target}: {match.group(0)}"


def test_nautilus_mcp_watchlist_v2_movers_fallback(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from scripts import nautilus_mcp_server as mcp_srv

    wl_path = tmp_path / "live_watchlist_manifest.json"
    movers_path = tmp_path / "live_whole_market_movers_manifest.json"
    movers_path.write_text(
        json.dumps(
            {
                "schema_version": "tier0.whole-market-movers.v2",
                "ranked_count": 2,
                "entries": [{"symbol": "NVDA"}, {"symbol": "SOXL"}],
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.delenv("TIER0_WATCHLIST_MANIFEST", raising=False)
    monkeypatch.delenv("TIER0_LIVE_WATCHLIST_MANIFEST", raising=False)
    monkeypatch.setattr(mcp_srv, "DEFAULT_WATCHLIST_PATH", wl_path)
    monkeypatch.setattr(mcp_srv, "_FALLBACK_MOVERS_PATH", movers_path)

    fallback_res = mcp_srv.get_live_watchlist_manifest()
    assert fallback_res["ok"] is True
    assert fallback_res["manifest_path"] == str(movers_path)
    assert fallback_res["schema_version"] == "tier0.whole-market-movers.v2"
    assert fallback_res["ranked_count"] == 2

    wl_path.write_text(
        json.dumps({"schema_version": "tier0.watchlist-manifest.v1", "entries": []}),
        encoding="utf-8",
    )
    primary_res = mcp_srv.get_live_watchlist_manifest()
    assert primary_res["ok"] is True
    assert primary_res["manifest_path"] == str(wl_path)
    assert primary_res["schema_version"] == "tier0.watchlist-manifest.v1"

    bad_path = tmp_path / "bad_watchlist.json"
    bad_path.write_text(json.dumps({"schema_version": "tier0.unknown.v99"}), encoding="utf-8")
    bad_res = mcp_srv.get_live_watchlist_manifest(str(bad_path))
    assert bad_res["ok"] is False


def test_retired_pine_digest_cannot_supply_the_new_script(tmp_path: pathlib.Path) -> None:
    from scripts.run_compounding_reflection import _collect_tv_compounding_summary

    summary = _collect_tv_compounding_summary(
        tmp_path, {"tv_half_auto": {"pine_omni_sha256": "ab" * 32}}
    )
    assert "tier0_pure_upstream_sota_24x5.pine" not in summary["pine_shas"]
    from tests.tv_pack_fixtures import complete_pack

    from tier0_sota.definitions import _summarize_tv_half_auto

    pack = tmp_path / "tv_sota_pack"
    pack.mkdir(exist_ok=True)
    (pack / "tv_compounding_manifest.json").write_text(
        json.dumps(
            {
                "pine_omni_sha256": "ab" * 32,
                "pine_shas": {},
                "tickets_count": 0,
            }
        )
    )
    complete_pack(pack)
    tv = _summarize_tv_half_auto(tmp_path, {"tv_half_auto": {"tickets_count": 7}})
    assert tv["pine_scripts_hashed"] == 0
    assert tv["tickets_count"] == 0


def test_compounding_reflection_paper_farm_nested_schema(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from scripts import run_compounding_reflection as rcr

    monkeypatch.setenv("TIER0_DATA_ROOT", str(tmp_path))
    manifests = tmp_path / "manifests"
    manifests.mkdir()
    ledger = manifests / rcr.DEFAULT_TRIAL_LEDGER_FILENAME
    ledger.write_text('{"K_counted_at_freeze":1764}\n', encoding="utf-8")
    perf_path = manifests / "paper_farm_live_performance_manifest.json"
    perf_path.write_text(
        json.dumps(
            {
                "schema_version": "tier0.paper-farm-live-performance.v1",
                "paper_only": True,
                "live_execution_enabled": False,
                "summary": {"combined_equity_usd": 400000.0},
                "per_lane": {
                    "ALPACA_PA1": {},
                    "ALPACA_PA2": {},
                    "ALPACA_PA3": {},
                    "IBKR_DU_4002": {},
                },
            }
        ),
        encoding="utf-8",
    )
    for name in (
        "starred_frontier_landscape_manifest.json",
        "l15_supply_chain_and_formal_audit.json",
        "tca_parity_reconciliation_manifest.json",
    ):
        (manifests / name).write_text('{"schema_version":"fixture"}', encoding="utf-8")
    (manifests / "starred_frontier_landscape_manifest.json").write_text(
        '{"summary":{"engines_verified_pass":0},"engines":{"one":{"status":"FAILED"}}}',
        encoding="utf-8",
    )
    before = {p.name: p.read_bytes() for p in manifests.iterdir()}
    with pytest.raises(ValueError, match="shared manifests"):
        rcr.run_compounding_reflection(offline=True, write_ledger=True)
    with pytest.raises(ValueError, match="shared manifests"):
        rcr.run_compounding_reflection(offline=True, manifest_dir=manifests, write_ledger=True)
    rep = rcr.run_compounding_reflection(offline=True)
    assert rep["starred_frontier_landscape"]["present"] is True
    assert rep["starred_frontier_landscape"]["engines_verified_pass"] == 0
    for key in ("paper_counterfactual", "live_counterfactual"):
        cohort = rep["compounding_improvement_scoreboard"][key]
        assert cohort["baseline_roundtrips"] == 0
        assert cohort["baseline_expectancy_usd"] is None
        assert cohort["avoided_bleed_usd"] is None
    assert rep["l15_formal_supply_chain_audit"]["present"] is True
    assert rep["compounding_improvement_scoreboard"]["tca_parity_summary"]["present"] is True
    assert rep["trial_ledger"]["prior_cumulative_k"] == 1764
    assert rep["trial_ledger"]["ledger_appended"] is False
    assert rep["cross_leg_falsification"]["COMBINED"]["n_trials_total"] == 1767
    assert {p.name: p.read_bytes() for p in manifests.iterdir()} == before
    isolated = tmp_path / "reflection" / "offline"
    assert pathlib.Path(rep["manifest_path"]).parent == isolated
    assert pathlib.Path(rep["optuna"]["storage_path"]) == isolated / "state" / "optuna.db"
    assert pathlib.Path(rep["inspect"]["log_dir"]) == isolated / "state" / "inspect-logs"
    assert rep["paper_farm"]["present"] is True
    assert rep["paper_farm"]["combined_equity_usd"] == 400000.0
    assert rep["paper_farm"]["accounts_count"] == 4

    calls: list[tuple[str, str]] = []

    def _fake_http(
        method: str,
        url: str,
        *,
        body: bytes | None = None,
        headers: dict[str, str] | None = None,
        timeout: float = 2.5,
    ) -> tuple[int, bytes]:
        del body, headers, timeout
        calls.append((method, url))
        return 200, json.dumps({"_id": "reflection-2026-11-26-core_24x5_compound"}).encode("utf-8")

    monkeypatch.setattr(rcr, "_http_request", _fake_http)
    pushed = rcr._push_xerj_lesson(
        "http://127.0.0.1:9200",
        {"timestamp_utc": "2026-11-26T12:00:00+00:00", "best_profile": "core_24x5_compound"},
    )
    assert pushed["pushed"] is True
    assert pushed["id"] == "reflection-2026-11-26-core_24x5_compound"
    expected_url = (
        "http://127.0.0.1:9200/tier0-compounding-lessons/_doc/"
        "reflection-2026-11-26-core_24x5_compound"
    )
    assert calls == [("PUT", expected_url)]


def test_compounding_reflection_logs_tv_metrics_to_mlflow(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, mlflow_uri: str
) -> None:
    """A reflection run that reaches MLflow logs the TV counts it read into that run."""
    import mlflow
    from scripts import run_compounding_reflection as rcr

    health_url = f"{mlflow_uri}/health"
    calls: list[tuple[str, str]] = []

    def _fake_http(
        method: str,
        url: str,
        *,
        body: bytes | None = None,
        headers: dict[str, str] | None = None,
        timeout: float = 2.5,
    ) -> tuple[int, bytes]:
        # Only the MLflow health probe answers; XERJ, OmniRoute and Alertmanager stay down.
        del body, headers, timeout
        calls.append((method, url))
        assert method == "GET", f"unexpected {method} {url}"
        if url == health_url:
            return 200, b"OK"
        raise ConnectionRefusedError(url)

    monkeypatch.setattr(rcr, "_http_request", _fake_http)
    # mode="lake" is the path that logs to MLflow; feed it the module's own pre-wall fixture.
    monkeypatch.setattr(
        rcr, "_load_lake_prewall_dataset", lambda _, **_kw: rcr._build_offline_prewall_dataset()
    )

    monkeypatch.setenv("TIER0_DATA_ROOT", str(tmp_path))
    storage_url = f"sqlite:///{tmp_path / 'lake-study.db'}"
    monkeypatch.setenv("TIER0_OPTUNA_STORAGE_URL", storage_url)
    manifest_dir = tmp_path / "manifests"
    pack_dir = manifest_dir / "tv_sota_pack"
    pack_dir.mkdir(parents=True)
    pine_omni_sha256 = "ab" * 32
    (pack_dir / "tv_compounding_manifest.json").write_text(
        json.dumps(
            {
                "active_session": "OVERNIGHT",
                "tickets_count": 9,
                "ready_tickets_count": 4,
                "staged_presets_total": 7,
                "standby_presets_count": 2,
                "duckdb_audit_rows": 13,
                "unusual_vol_count": 5,
                "standby_unusual_vol_count": 1,
                "darkpool_hits_count": 2,
                "standby_darkpool_hits_count": 1,
                "darkpool_trf_covered_count": 8,
                "pine_omni_sha256": pine_omni_sha256,
            }
        ),
        encoding="utf-8",
    )
    (manifest_dir / "paper_farm_live_performance_manifest.json").write_text(
        json.dumps(
            {
                "paper_only": True,
                "live_execution_enabled": False,
                "tv_half_auto": {"staged_presets_total": 7},
            }
        ),
        encoding="utf-8",
    )
    (manifest_dir / "live_whole_market_movers_manifest.json").write_text(
        json.dumps({"entries": [{"symbol": s} for s in ("SMCI", "ASTS", "ROKU", "MU", "PLTR")]}),
        encoding="utf-8",
    )
    from tests.tv_pack_fixtures import complete_pack

    complete_pack(pack_dir)
    expected_metrics = {
        "tv_half_auto_tickets_count": 9.0,
        "tv_half_auto_ready_tickets_count": 4.0,
        "tv_half_auto_standby_presets_count": 2.0,
        "tv_half_auto_staged_presets_total": 7.0,
        "tv_half_auto_duckdb_audit_rows": 13.0,
        "tv_half_auto_unusual_vol_count": 6.0,
        "tv_half_auto_darkpool_hits_count": 3.0,
        "tv_half_auto_darkpool_trf_covered_count": 8.0,
        "scanner_ranked_count": 5.0,
    }

    rep = rcr.run_compounding_reflection(
        mode="lake",
        lake_root=tmp_path / "lake",
        mlflow_uri=mlflow_uri,
        xerj_url="http://127.0.0.1:9",
    )

    assert rep["paper_farm"]["present"] is True
    assert rep["optuna"]["storage_url"] == storage_url
    policy = manifest_dir / "compounding_feedback_policy_manifest.json"
    assert not policy.exists()
    assert rep["mode"] == "lake" and rep["offline"] is False
    assert rep["data_source"] == "offline_deterministic_fixture"
    assert "error" not in rep["mlflow"], rep["mlflow"]
    assert rep["mlflow"]["logged"] is True
    assert rep["mlflow"]["experiment"] == "tier0-sota-compounding-reflection"
    tv = rep["tv_half_auto"]
    summary_metrics = {
        f"tv_half_auto_{key}": float(tv[key])
        for key in (
            "tickets_count",
            "ready_tickets_count",
            "standby_presets_count",
            "staged_presets_total",
            "duckdb_audit_rows",
            "unusual_vol_count",
            "darkpool_hits_count",
            "darkpool_trf_covered_count",
        )
    }
    summary_metrics["scanner_ranked_count"] = float(tv["scanner_ranked_count"])
    assert summary_metrics == expected_metrics

    run = mlflow.MlflowClient(tracking_uri=mlflow_uri).get_run(rep["mlflow"]["run_id"])
    logged = {name: run.data.metrics.get(name) for name in expected_metrics}
    assert logged == expected_metrics
    assert run.data.params["tv_active_session"] == "OVERNIGHT"
    assert "tv_pine_omni_sha256" not in run.data.params
    assert run.data.params["data_source"] == "offline_deterministic_fixture"
    for leg in ("long", "short", "combined"):
        assert {f"leg_{leg}_dsr", f"leg_{leg}_hac_t", f"leg_{leg}_spa_p"} <= set(run.data.metrics)

    # Nothing left the process: XERJ got no write and the DSPy step found the endpoint down.
    assert rep["xerj"]["pushed"] is False
    assert rep["dspy"]["live_reflection"]["status"] == "skipped_offline"
    assert ("GET", health_url) in calls
    assert {method for method, _url in calls} == {"GET"}

    # The nonstop loop explicitly supplies --manifest-dir. Reuse the same Optuna study.
    named = rcr.run_compounding_reflection(
        manifest_dir=manifest_dir,
        lake_root=tmp_path / "lake",
        mlflow_uri=mlflow_uri,
        xerj_url="http://127.0.0.1:9",
    )
    assert named["optuna"]["trials_total"] == 2 * len(rcr.STRATEGY_PROFILES)
    assert named["paper_farm"]["present"] is True
    assert policy.is_file()


def test_adr_madr4_frontmatter_schema_and_sections() -> None:
    from scripts.sync_manifest import validate_adr_frontmatter_and_sections

    adrs = validate_adr_frontmatter_and_sections(REPO_ROOT)
    assert len(adrs) >= 25
    assert "ADR-0001" in adrs
    assert "ADR-0024" in adrs
    assert "ADR-0025" in adrs
    assert adrs["ADR-0019"][0].status == "accepted"
    proposed = [aid for aid, (fm, _) in sorted(adrs.items()) if fm.status == "proposed"]
    assert proposed == [], f"Expected 0 proposed ADRs after saturation, found: {proposed}"


def test_adr_bidirectional_supersession_dag_and_related_links() -> None:
    from scripts.sync_manifest import (
        validate_adr_frontmatter_and_sections,
        validate_adr_supersession_dag_and_related,
    )

    adrs = validate_adr_frontmatter_and_sections(REPO_ROOT)
    edges = validate_adr_supersession_dag_and_related(adrs)
    expected_edges = {
        ("ADR-0014", "ADR-0008"),
        ("ADR-0015", "ADR-0008"),
        ("ADR-0016", "ADR-0004"),
        ("ADR-0016", "ADR-0006"),
        ("ADR-0017", "ADR-0011"),
        ("ADR-0021", "ADR-0011"),
    }
    assert expected_edges.issubset({(new_id, old_id) for new_id, old_id in edges})


def test_adr_code_anchors_and_fitness_bindings_resolve() -> None:
    from scripts.sync_manifest import (
        validate_adr_anchors_and_fitness_bindings,
        validate_adr_frontmatter_and_sections,
    )

    adrs = validate_adr_frontmatter_and_sections(REPO_ROOT)
    summary = validate_adr_anchors_and_fitness_bindings(REPO_ROOT, adrs)
    assert summary["accepted_count"] >= 21
    assert summary["fitness_bound_accepted"] == summary["accepted_count"]


def test_adr_catalog_zensical_nav_and_manifest_graph_parity() -> None:
    from scripts.sync_manifest import (
        parse_and_validate_adrs,
        validate_adr_catalog_and_zensical_sync,
        validate_adr_frontmatter_and_sections,
    )

    adrs = validate_adr_frontmatter_and_sections(REPO_ROOT)
    sync_rep = validate_adr_catalog_and_zensical_sync(REPO_ROOT, adrs)
    assert sync_rep["catalog_and_zensical_in_sync"] is True
    assert sync_rep["catalog_count"] == len(adrs)
    assert sync_rep["zensical_nav_count"] == len(adrs)

    live_graph = parse_and_validate_adrs(REPO_ROOT)
    manifest = _load_manifest()
    assert manifest.get("adr_graph") == live_graph


def test_adr_catalog_titles_match_frontmatter() -> None:
    """Every CATALOG.md row title is its record's frontmatter title."""
    from scripts.sync_manifest import validate_adr_frontmatter_and_sections

    adrs = validate_adr_frontmatter_and_sections(REPO_ROOT)
    catalog_text = (REPO_ROOT / "docs" / "adr" / "CATALOG.md").read_text(encoding="utf-8")
    block = catalog_text.split("<!-- BEGIN:ADR_CATALOG -->", 1)[1]
    block = block.split("<!-- END:ADR_CATALOG -->", 1)[0]
    rows = re.findall(r"(?m)^\|\s*\[(ADR-\d{4})\]\(\1\.md\)\s*\|\s*([^|]+?)\s*\|", block)
    catalog_titles = dict(rows)
    assert len(catalog_titles) == len(rows)
    assert sorted(catalog_titles) == sorted(adrs)
    drift = {
        aid: (catalog_titles[aid], fm.title)
        for aid, (fm, _body) in sorted(adrs.items())
        if catalog_titles[aid] != fm.title
    }
    assert drift == {}


def test_clean_sota_harness_zero_overlap_and_spdx_firewall(tmp_path: pathlib.Path) -> None:
    from scripts.sync_manifest import (
        _build_firewall_tokens,
        _build_forbidden_upstream_tokens,
        _normalize_pkg_token,
        _normalize_repo_slug,
        _upstream_ref,
        _validate_stale_pin_scope,
        validate_clean_sota_harness,
    )

    rep = validate_clean_sota_harness(REPO_ROOT)
    assert rep["ok"] is True
    assert rep["zero_banned_in_uv_lock"] is True
    assert rep["zero_winner_overlap_with_rejected"] is True
    assert rep["intra_layer_duplicate_winners"] == []
    assert rep["cross_layer_duplicate_winners"] == []
    assert rep["zero_pre_commit_overlap"] is True
    assert rep["spdx_firewall_count"] == 0
    assert rep["quality_firewall_count"] == len(QUALITY_FIREWALL_REPOS)
    mapped_num, mapped_den = (int(x) for x in str(rep["src_files_mapped_ratio"]).split("/"))
    assert mapped_den >= 13 and mapped_num == mapped_den
    pw_audit = rep["zero_paper_winners_audit"]
    assert isinstance(pw_audit, dict)
    assert pw_audit["ok"] is True
    assert pw_audit["unwired_packages"] == []
    assert int(pw_audit["checked_default_packages"]) >= 35

    manifest = _load_manifest()
    assert manifest.get("clean_sota_harness") == rep

    upstream_text = (REPO_ROOT / "upstream-map.toml").read_text(encoding="utf-8")
    starred_text = (REPO_ROOT / "SOTA_STARRED_AND_BEYOND_MANIFEST.json").read_text(encoding="utf-8")

    def lock(*names: str, **source: str) -> str:
        table = ", ".join(f'{kind} = "{ref}"' for kind, ref in source.items())
        return "".join(f'[[package]]\nname = "{name}"\nsource = {{ {table} }}\n' for name in names)

    # PyPI `minio` is the active minio/minio-py client, so archived minio/minio must not block it.
    # An unrelated repo that only shares the name of a blocked package is allowed too.
    upstream_doc = tomllib.loads(upstream_text)
    upstream_doc["layers"]["L1"]["winners"].append("minio")
    upstream_doc["layers"]["L11"]["watches"] += [
        "minio/minio-py",
        "unrelated/daytona",
        "unrelated/daytona.git",
    ]
    allowed_lock = lock("minio", registry="https://pypi.org/simple") + lock(
        "minio", git="https://github.com/minio/minio-py"
    )
    assert (
        validate_clean_sota_harness(REPO_ROOT, upstream=upstream_doc, uv_lock_text=allowed_lock)
        == rep
    )

    # Expected (slug, package name, forbidden, firewalled) for each way to write an upstream.
    # Only GitHub repos have a slug. A banned package name is blocked on any host.
    # `name @ url` is blocked when either its name or its target is. A PyPI link names its package.
    upstream_doc = tomllib.loads(upstream_text)
    firewalled = _build_firewall_tokens(upstream_doc)
    forbidden = _build_forbidden_upstream_tokens(upstream_doc)
    yfinance = ("ranaroussi/yfinance", "yfinance", True, False)
    lobs5 = ("peernagy/lobs5", "lobs5", True, True)
    minio = ("minio/minio", "minio", True, True)
    autogen_wheel = "https://files.pythonhosted.org/packages/autogen_core-0.7.5-py3-none-any.whl"
    encoded_host = "https://%67ithub.com/peernagy/LOBS5/archive/refs/heads/main.zip"
    spaced_extra = "other [extra] @ https://github.com/minio/minio.git"
    two_extras = "other[a,b] @ https://github.com/minio/minio.git"
    for ref, expected in (
        ("ssh://git@github.com/ranaroussi/yfinance", yfinance),
        ("ssh://git@github.com/ranaroussi/yfinance.git", yfinance),
        ("git@github.com:ranaroussi/yfinance.git", yfinance),
        ("git+https://user@github.com/ranaroussi/yfinance.git@main", yfinance),
        ("https://github.com/ranaroussi/yfinance/tree/main", yfinance),
        ("ssh://git@gitlab.com/org/yfinance.git", ("", "yfinance", True, False)),
        ("https://evil.github.com/minio/minio.git", ("", "minio", False, False)),
        ("github.com/minio/minio", ("minio/minio", "minio", True, True)),
        ("www.github.com/minio/minio.git", ("minio/minio", "minio", True, True)),
        ("pre-commit\t>=4", ("", "pre-commit", True, False)),
        ("minio", ("", "minio", False, False)),
        ("minio/minio-py", ("minio/minio-py", "minio-py", False, False)),
        ("minio/minio", ("minio/minio", "minio", True, True)),
        ("ssh://git@ssh.github.com:443/peernagy/LOBS5.git", lobs5),
        ("https://api.github.com/repos/peernagy/LOBS5/zipball/main", lobs5),
        ("https://codeload.github.com/peernagy/LOBS5/zip/refs/heads/main", lobs5),
        ("https://github.com/peernagy/%4cOBS5/archive/refs/heads/main.zip", lobs5),
        ("https://github.com/minio/%6dinio.git", minio),
        ("https://github.com./minio/minio", minio),
        ("minio/minio?next=https://example.org", minio),
        ("minio/minio:latest", minio),
        ("gitlab.com/org/yfinance", ("", "yfinance", True, False)),
        ("gitlab.com/yfinance/ok", ("", "ok", False, False)),
        ("files.pythonhosted.org/packages/x/yfinance", ("", "yfinance", True, False)),
        (f"autogen-core@{autogen_wheel}", ("", "autogen-core", True, True)),
        ("other @ git+https://github.com/minio/minio.git", ("minio/minio", "other", True, True)),
        (spaced_extra, ("minio/minio", "other", True, True)),
        (two_extras, ("minio/minio", "other", True, True)),
        (encoded_host, lobs5),
        ("**https://github.com/minio/minio**", minio),
        ("github.com:443/minio/minio", minio),
        ("github.com.:443/minio/minio", minio),
        ("autogen-core(>=0.7.5)", ("", "autogen-core", True, True)),
        ("autogen-core(>=0.7.5) ; (python_version >= '3.13')", ("", "autogen-core", True, True)),
        ("pre-commit(>=4)", ("", "pre-commit", True, False)),
        ("pre-commit(>=4) ; (python_version >= '3.13')", ("", "pre-commit", True, False)),
        ("fredapi(>=0.5.2)", ("", "fredapi", False, False)),
        ("fredapi(>=0.5.2) ; (python_version >= '3.13')", ("", "fredapi", False, False)),
        ("autogen-core@file:/opt/pkg", ("", "autogen-core", True, True)),
        (
            "https://raw.githubusercontent.com/microsoft/autogen/main/README.md",
            ("microsoft/autogen", "autogen", True, True),
        ),
        (
            "https://raw.githubusercontent.com/owner/ok/main/README.md",
            ("owner/ok", "ok", False, False),
        ),
        ("https://pypi.org/project/autogen-core/", ("", "autogen-core", True, True)),
        ("https://pypi.org/project/daytona/", ("", "daytona", True, True)),
        ("https://pypi.org/project/minio-py/", ("", "minio-py", False, False)),
    ):
        assert (
            _normalize_repo_slug(ref),
            _normalize_pkg_token(ref),
            forbidden.blocks(ref),
            firewalled.blocks(ref),
        ) == expected, ref
    assert _upstream_ref("pre-commit\t>=4") == "pre-commit"

    # Negative controls: every edit below must be rejected on its own.
    shutil.copy(REPO_ROOT / "pyproject.toml", tmp_path)

    def assert_rejected(match: str, upstream: dict, starred: dict, lock_text: str = "") -> None:
        (tmp_path / "SOTA_STARRED_AND_BEYOND_MANIFEST.json").write_text(json.dumps(starred))
        with pytest.raises(ValueError, match=match):
            validate_clean_sota_harness(
                tmp_path,
                upstream=upstream,
                uv_lock_text=lock_text,
                risk_sha=EXPECTED_RISK_SHA256,
            )

    # Edits to the first quality entry (peernagy/LOBS5), in both files or in upstream-map only.
    lobs5_drift = r"Quality firewall drift .*\['peernagy/LOBS5'\]"
    for match, edit_both, edit_upstream in (
        (r"Quality firewall drift .*\['a/b', 'peernagy/LOBS5'\]", {}, {"repo": "a/b"}),
        (lobs5_drift, {}, {"stars": 37}),
        (lobs5_drift, {}, {"distributions": ["lobs5"]}),
        (lobs5_drift, {}, {"repo_license_detected": "NONE"}),
        (r"'peernagy/LOBS5' must list its `distributions`", {"distributions": None}, {}),
        (r"'peernagy/LOBS5' must list its `distributions`", {"distributions": "lobs5"}, {}),
        (r"must name their repo as `owner/repo`", {"repo": "lobs5"}, {}),
        (r"Layer L0 winner 'just' is banned or firewalled", {"distributions": ["just"]}, {}),
        (r"Layer L1 winner 'duckdb/ducklake' is banned", {"repo": "duckdb/ducklake"}, {}),
        (r"active L3 includes firewalled 'nkaz001/hftb", {"repo": "nkaz001/hftbacktest"}, {}),
        (r"active L10 includes firewalled 'finos/persp", {"repo": "finos/perspective"}, {}),
    ):
        upstream_doc, starred_doc = tomllib.loads(upstream_text), json.loads(starred_text)
        for doc in (upstream_doc["rules"], starred_doc):
            doc["quality_maintenance_firewall"][0] |= edit_both
        upstream_doc["rules"]["quality_maintenance_firewall"][0] |= edit_upstream
        assert_rejected(match, upstream_doc, starred_doc)

    # A blocked repo or package added to any watch or admission list, however the entry spells it.
    frontier = "earned_trigger_frontier_l11_to_l15"
    for where, entries in (
        ("Layer L11 watch", lambda up, _: up["layers"]["L11"]["watches"]),
        (
            "L14 includes firewalled",
            lambda _, st: st[frontier]["L14"]["unadmitted_watch_candidates"],
        ),
        (
            "L15 includes firewalled",
            lambda _, st: st[frontier]["L15"]["graduated_or_admitted_entries"],
        ),
    ):
        for name in (
            "minio/minio",
            "MinIO/minio (archived)",
            "https://github.com/minio/minio",
            "git+https://github.com/minio/minio.git@main#egg=minio",
            "ssh://git@github.com/minio/minio.git",
            "git@github.com:minio/minio.git",
            "git+ssh://git@github.com/microsoft/autogen.git@main",
            "slsa-framework/slsa-verifier==2.7.1",
            "autogen_core==0.7.5",
            "autogen.core==0.7.5",
            "autogen--core",
        ):
            upstream_doc, starred_doc = tomllib.loads(upstream_text), json.loads(starred_text)
            entries(upstream_doc, starred_doc).append(name)
            assert_rejected(rf"{where} {re.escape(repr(name))}", upstream_doc, starred_doc)
    upstream_doc, starred_doc = tomllib.loads(upstream_text), json.loads(starred_text)
    starred_doc[frontier]["L13"]["candidates"].append({"slug": "minio/minio"})
    assert_rejected(r"L13 includes firewalled 'minio/minio'", upstream_doc, starred_doc)

    # A blocked package listed in a candidate's `distributions` or `pypi` pin, or a malformed entry.
    # `distributions` takes bare package names only, and `pypi` takes one PEP 508 requirement.
    for match, edit in (
        (r"L11 includes firewalled 'autogen-core'", {"distributions": ["lakefs", "autogen-core"]}),
        (r"'treeverse/lakeFS' has invalid `distributions`", {"distributions": ["minio/minio"]}),
        (r"L11 includes firewalled 'pineforge-codeg", {"pypi": "pineforge-codegen==1.14.0"}),
        (r"'treeverse/lakeFS' has invalid `distributions`", {"distributions": [spaced_extra]}),
        (r"L11 includes firewalled 'other \[extra\] @", {"pypi": spaced_extra}),
        (r"'treeverse/lakeFS' has invalid `distributions`", {"distributions": "autogen-core"}),
        (r"'treeverse/lakeFS' has invalid `distributions`", {"distributions": ["lakefs", " "]}),
        (
            r"'treeverse/lakeFS' has invalid `distributions`",
            {"distributions": ["pydantic>=2.10.0"]},
        ),
        (r"'treeverse/lakeFS' has invalid `distributions`", {"distributions": [" pydantic "]}),
        (r"'treeverse/lakeFS' has invalid `pypi`", {"pypi": ["autogen-core"]}),
        (r"'treeverse/lakeFS' has invalid `pypi`", {"pypi": {"name": "autogen-core"}}),
        (r"'treeverse/lakeFS' has invalid `pypi`", {"pypi": " "}),
        (r"'treeverse/lakeFS' has invalid `pypi`", {"pypi": "=="}),
        (r"'treeverse/lakeFS' has invalid `pypi`", {"pypi": "a=="}),
        (r"'treeverse/lakeFS' has invalid `pypi`", {"pypi": "a]b[c"}),
        (r"'treeverse/lakeFS' has invalid `pypi`", {"pypi": None}),
    ):
        starred_doc = json.loads(starred_text)
        [lakefs] = [
            c for c in starred_doc[frontier]["L11"]["candidates"] if c["slug"] == "treeverse/lakeFS"
        ]
        lakefs.update(edit)
        assert_rejected(match, tomllib.loads(upstream_text), starred_doc)

    # A blocked repo or package in a candidate's `alias`, alone, comma-separated or in a list.
    for match, alias in (
        (r"L11 includes firewalled 'autogen-core'", "autogen-core"),
        (r"L11 includes firewalled 'microsoft/autogen'", "microsoft/autogen"),
        (r"L11 includes firewalled 'microsoft/autogen'", "TradingView/ta/14, microsoft/autogen"),
        (r"L11 includes firewalled 'autogen-core'", ["pyiceberg", "autogen-core"]),
        (r"L11 includes firewalled 'autogen-core@https:", f"autogen-core@{autogen_wheel}"),
        (r"L11 includes firewalled 'other @", "other @ git+https://github.com/minio/minio.git"),
        (r"L11 includes firewalled 'other \[extra\] @", spaced_extra),
        (r"L11 includes firewalled 'other\[a,b\] @", two_extras),
        (r"L11 includes firewalled 'autogen-core'", "foo @ https://example.org/y,autogen-core"),
        (r"'apache/iceberg-python' has invalid `alias`", None),
        (r"'apache/iceberg-python' has invalid `alias`", "a[b,c"),
        (r"'apache/iceberg-python' has invalid `alias`", "a]b[c"),
        (r"'apache/iceberg-python' has invalid `alias`", ""),
        (r"'apache/iceberg-python' has invalid `alias`", " , "),
        (r"'apache/iceberg-python' has invalid `alias`", "a, , b"),
        (r"'apache/iceberg-python' has invalid `alias`", ["x", ","]),
        (r"'apache/iceberg-python' has invalid `alias`", []),
        (r"'apache/iceberg-python' has invalid `alias`", 14),
    ):
        starred_doc = json.loads(starred_text)
        starred_doc[frontier]["L11"]["candidates"].append(
            {"slug": "apache/iceberg-python", "alias": alias}
        )
        assert_rejected(match, tomllib.loads(upstream_text), starred_doc)

    # `probepkg>=1,<2` is one requirement, so its comma does not make the alias malformed.
    accepted = tmp_path / "accepted"
    accepted.mkdir()
    (accepted / "pyproject.toml").write_text("[project]\ndependencies = []\n")
    starred_doc = json.loads(starred_text)
    starred_doc[frontier]["L11"]["candidates"].append(
        {"slug": "probe/probepkg", "status": "earned_trigger_watch", "alias": "probepkg>=1,<2"}
    )
    starred_doc[frontier]["L11"]["unadmitted_watch_candidates"].append("probe/probepkg")
    (accepted / "SOTA_STARRED_AND_BEYOND_MANIFEST.json").write_text(json.dumps(starred_doc))
    accepted_rep = validate_clean_sota_harness(
        accepted,
        upstream=tomllib.loads(upstream_text),
        uv_lock_text="",
        risk_sha=EXPECTED_RISK_SHA256,
    )
    assert accepted_rep["ok"] is True

    def layer_and_candidate(doc: dict, slug: str) -> tuple[dict, dict]:
        """Return the one frontier candidate named `slug`, after the layer that lists it."""
        [found] = [
            (layer, cand)
            for layer in doc[frontier].values()
            for cand in layer.get("candidates", [])
            if cand["slug"] == slug
        ]
        return found

    # A PEP 508 marker or a raw GitHub file link does not hide a blocked entry from the firewall,
    # and a watch candidate may not cover a banned package either.
    marked_autogen = "autogen-core(>=0.7.5) ; (python_version >= '3.13')"
    raw_autogen = "https://raw.githubusercontent.com/microsoft/autogen/main/README.md"
    for match, edit in (
        (r"includes firewalled .*autogen-core", {"alias": marked_autogen}),
        (
            r"includes firewalled .*autogen-core",
            {"alias": f"foo @ https://example.org/y,{marked_autogen}"},
        ),
        (r"includes firewalled .*microsoft/autogen", {"alias": raw_autogen}),
        (r"yfinance", {"alias": "yfinance==0.2.0"}),
        (r"yfinance", {"pypi": "yfinance==0.2.0"}),
    ):
        starred_doc = json.loads(starred_text)
        _, dvc = layer_and_candidate(starred_doc, "treeverse/dvc")
        dvc.update(edit)
        assert_rejected(match, tomllib.loads(upstream_text), starred_doc)

    # Each frontier candidate is listed once, and its status decides which one index names it.
    vortex = "vortex-data/vortex"
    for match, edit_layer in (
        (
            r"unadmitted_watch_candidates mismatch",
            lambda layer, _: layer["unadmitted_watch_candidates"].remove(vortex),
        ),
        (r"unknown status", lambda _, cand: cand.update(status="mystery_status")),
        (r"duplicate candidate slug", lambda layer, cand: layer["candidates"].append(cand)),
        (
            r"in both indexes",
            lambda layer, _: layer.setdefault("graduated_or_admitted_entries", []).append(vortex),
        ),
    ):
        starred_doc = json.loads(starred_text)
        layer, cand = layer_and_candidate(starred_doc, vortex)
        assert cand["status"] == "earned_trigger_watch"
        edit_layer(layer, cand)
        assert_rejected(match, tomllib.loads(upstream_text), starred_doc)
    # A retired candidate cannot return to the watch index.
    starred_doc = json.loads(starred_text)
    layer, harbor = layer_and_candidate(starred_doc, "harbor-framework/harbor")
    layer["unadmitted_watch_candidates"].append(harbor["slug"])
    assert_rejected(
        r"unadmitted_watch_candidates|harbor-framework/harbor",
        tomllib.loads(upstream_text),
        starred_doc,
    )

    # A blocked repo locked as a Git source or GitHub archive URL. Its name alone is not blocked.
    for kind, ref in (
        ("git", "https://github.com/peernagy/LOBS5"),
        ("git", "https://github.com/peernagy/LOBS5.git?rev=main#0123abcd"),
        ("git", "ssh://git@github.com/peernagy/LOBS5.git?tag=v1"),
        ("git", "ssh://git@github.com:22/peernagy/LOBS5.git@main"),
        ("git", "ssh://git@ssh.github.com:443/peernagy/LOBS5.git"),
        ("url", "https://api.github.com/repos/peernagy/LOBS5/zipball/main"),
        ("url", "https://codeload.github.com/peernagy/LOBS5/zip/refs/heads/main"),
        ("url", encoded_host),
    ):
        assert_rejected(
            rf"packages present in uv\.lock: \['lobs5 \({kind}:peernagy/lobs5\)'\]$",
            tomllib.loads(upstream_text),
            json.loads(starred_text),
            lock("lobs5", **{kind: ref}),
        )
    # Banned packages remain blocked when written as qualified repo slugs (e.g., owner/yfinance),
    # and firewalled ones when written as Markdown or PyPI links.
    for repo_ref in (
        "ranaroussi/yfinance",
        "polakowo/vectorbt",
        "ccxt/ccxt",
        "**https://github.com/minio/minio**",
        "https://pypi.org/project/autogen-core/",
        "https://pypi.org/project/daytona/",
    ):
        upstream_doc = tomllib.loads(upstream_text)
        upstream_doc["layers"]["L1"]["winners"].append(repo_ref)
        assert_rejected(
            rf"Layer L1 winner {re.escape(repr(repo_ref))} is banned or firewalled",
            upstream_doc,
            json.loads(starred_text),
        )

    # A grandfathered stale pin stays a winner of its own layer and is admitted nowhere else.
    for where, entries in (
        ("upstream-map.toml L11 watches", lambda up, _: up["layers"]["L11"]["watches"]),
        ("upstream-map.toml L1 watches", lambda up, _: up["layers"]["L1"]["watches"]),
        (
            "SOTA_STARRED active L4 winners",
            lambda _, st: st["active_winners_by_layer"]["L4"]["winners"],
        ),
        (
            "SOTA_STARRED frontier L11",
            lambda _, st: st[frontier]["L11"]["unadmitted_watch_candidates"],
        ),
    ):
        for pin in ("mortada/fredapi", "nkaz001/hftbacktest"):
            upstream_doc, starred_doc = tomllib.loads(upstream_text), json.loads(starred_text)
            entries(upstream_doc, starred_doc).append(pin)
            assert_rejected(
                rf"Grandfathered stale pin '{pin}' cannot be newly admitted in {where}$",
                upstream_doc,
                starred_doc,
            )
    # In its own layer, a pin keeps only its exact approved entry, listed once.
    for entry, problem in (
        ("fork/SkillEvaluator", "cannot be newly admitted"),
        ("NVIDIA/SkillEvaluator", "appears more than once"),
    ):
        starred_doc = json.loads(starred_text)
        starred_doc["active_winners_by_layer"]["L8"]["winners"].append(entry)
        assert_rejected(
            rf"stale pin '{entry}' {problem} in SOTA_STARRED active L8 winners$",
            tomllib.loads(upstream_text),
            starred_doc,
        )
    upstream_doc = tomllib.loads(upstream_text)
    winners = upstream_doc["layers"]["L1"]["winners"]
    winners[winners.index("fredapi")] = "fredapi==0.4.0"
    assert_rejected(
        r"'fredapi==0\.4\.0' cannot be newly admitted in upstream-map\.toml L1 winners$",
        upstream_doc,
        json.loads(starred_text),
    )
    # The full validator reports a repeated upstream-map winner before it checks the stale pins.
    upstream_doc = tomllib.loads(upstream_text)
    upstream_doc["layers"]["L1"]["winners"].append("fredapi")
    repeated = r"'fredapi' appears more than once in upstream-map\.toml L1 winners$"
    with pytest.raises(ValueError, match=repeated):
        _validate_stale_pin_scope(upstream_doc, json.loads(starred_text))

    # A PEP 508 marker, a `{"repo": ...}` table or a bare string in place of a list does not hide
    # an active entry from the checks, and a banned package is no active winner here either.
    marked_fredapi = "fredapi(>=0.5.2) ; (python_version >= '3.13')"
    for match, layer_id, entry in (
        (r"fredapi.* in SOTA_STARRED active L1 winners$", "L1", marked_fredapi),
        (r"yfinance", "L4", "yfinance"),
        (r"L8|fork/SkillEvaluator", "L8", {"repo": "fork/SkillEvaluator"}),
        (r"L8|minio/minio", "L8", {"repo": "minio/minio"}),
    ):
        starred_doc = json.loads(starred_text)
        starred_doc["active_winners_by_layer"][layer_id]["winners"].append(entry)
        assert_rejected(match, tomllib.loads(upstream_text), starred_doc)
    starred_doc = json.loads(starred_text)
    starred_doc["active_winners_by_layer"]["L4"]["watches"] = "minio/minio"
    assert_rejected(r"L4|minio/minio", tomllib.loads(upstream_text), starred_doc)

    upstream_doc, starred_doc = tomllib.loads(upstream_text), json.loads(starred_text)
    for doc in (upstream_doc["rules"], starred_doc):
        pins = doc["stale_pin_retirement_watch"]
        pins.append(pins[0] | {"repo": "a/b"})
    assert_rejected(r"entry 'a/b' is not grandfathered", upstream_doc, starred_doc)
    assert_rejected(r"stale_pin_retirement_watch drift", upstream_doc, json.loads(starred_text))
    # A watch entry that is repeated, or missing, in both files is rejected too.
    for edit_watch in (lambda pins: pins.append(pins[0]), lambda pins: pins.pop()):
        upstream_doc, starred_doc = tomllib.loads(upstream_text), json.loads(starred_text)
        for doc in (upstream_doc["rules"], starred_doc):
            edit_watch(doc["stale_pin_retirement_watch"])
        assert_rejected(r"each grandfathered pin exactly once", upstream_doc, starred_doc)

    # The quality firewall lists each repo once, and a malformed package name stays invalid even
    # when both files agree on it.
    starred_doc = json.loads(starred_text)
    quality_entries = starred_doc["quality_maintenance_firewall"]
    quality_entries.append(quality_entries[0] | {"stars": 99})
    assert_rejected(r"firewall", tomllib.loads(upstream_text), starred_doc)
    upstream_doc, starred_doc = tomllib.loads(upstream_text), json.loads(starred_text)
    for doc in (upstream_doc["rules"], starred_doc):
        [autogen_entry] = [
            e for e in doc["quality_maintenance_firewall"] if e["repo"] == "microsoft/autogen"
        ]
        autogen_entry["distributions"] = ["nonsense>=2"]
    assert_rejected(r"nonsense|distributions|firewall", upstream_doc, starred_doc)

    # A lockfile that holds every blocked package, and `minio`, reports all but `minio`.
    blocked = sorted(name for names in QUALITY_FIREWALL_DISTRIBUTIONS.values() for name in names)
    assert_rejected(
        rf"packages present in uv\.lock: {re.escape(str(blocked))}$",
        tomllib.loads(upstream_text),
        json.loads(starred_text),
        lock("minio", *blocked),
    )

    # pyproject.toml alone rejects a blocked package, whichever table declares it.
    for table in (
        '[build-system]\nrequires = ["autogen-core"]\n',
        '[dependency-groups]\nextra-grp = ["autogen-core"]\n',
    ):
        (tmp_path / "pyproject.toml").write_text(f"[project]\ndependencies = []\n{table}")
        assert_rejected(
            r"autogen-core",
            tomllib.loads(upstream_text),
            json.loads(starred_text),
            "",
        )

    # PEP 503 treats `pre.commit` as `pre-commit`, and PEP 508 allows parentheses around a version,
    # so the prek overlap check covers both.
    for spec in ("pre.commit>=4", "pre-commit(>=4)"):
        (tmp_path / "pyproject.toml").write_text(f'[project]\ndependencies = ["{spec}"]\n')
        assert_rejected(
            r"`pre-commit` declared in pyproject\.toml",
            tomllib.loads(upstream_text),
            json.loads(starred_text),
        )

    # The reflection scorer agrees: unblocked watches and the active `minio-py` pass like any other
    # tool. Firewalled repos and packages, LOBS5 and banned tools do not.
    import dspy
    from evals.dspy_self_reflect import (
        _load_firewall_policy,
        philosophy_convergence_metric,
        philosophy_gepa_feedback_metric,
    )

    aligned_trial = dspy.Example(
        optuna_trial_summary="mean_bps=18.5 dsr=0.97 pbo=0.14", philosophy_aligned=True
    )

    def recommend(tool: str) -> dspy.Prediction:
        return dspy.Prediction(
            lesson_summary="Offline CPCV held mean_bps=18.5 with dsr=0.97 and pbo=0.14.",
            recommended_action=f"Benchmark {tool} offline against LightGBM on the same folds.",
            philosophy_aligned=True,
        )

    def reflect(tool: str) -> tuple[float, str]:
        return philosophy_convergence_metric(aligned_trial, recommend(tool))

    def gepa_score(tool: str) -> float:
        return philosophy_gepa_feedback_metric(aligned_trial, recommend(tool))["score"]

    passing = reflect("TabICL")
    assert passing[0] == 1.0 and passing[1].startswith("PASS")
    for tool in (
        "TabPFN",
        "minio",
        "minio-py",
        "minio/minio-py",
        "minio/minio.client",
        "https://gitlab.com/minio/minio",
        "https://gitlab.com/yfinance/ok",
        "https://raw.githubusercontent.com/owner/ok/main/README.md",
        "unrelated/daytona",
        "daytonalytics",
        "daytona.client==1.0",
        "pip install daytona.client==1.0",
        "daytona-client==1.0",
        "daytona..client==1.0",
        "https://pypi.org/project/minio-py/",
        "http://[::1]:15000",
        "Use black-box testing",
        "Check backtesting window",
        *UNBLOCKED_WATCH_REPOS,
    ):
        assert reflect(tool) == passing, tool
    for tool in (
        "autogen-core",
        "tensorzero",
        "pineforge-codegen",
        "daytona",
        "minio/minio",
        "lobs5",
        "yfinance",
    ):
        score, feedback = reflect(tool)
        assert score == 0.0 and feedback.startswith("REJECTED") and tool in feedback
    # However a package is spelled or a repo is linked, the feedback gives its normalized name.
    for tool, reported in (
        ("AutoGen_Core", "autogen-core"),
        ("autogen.core", "autogen-core"),
        ("autogen--core", "autogen-core"),
        ("pineforge_codegen", "pineforge-codegen"),
        ("pre.commit", "pre-commit"),
        ("daytona.", "daytona"),
        ("daytona.Daytona()", "daytona"),
        ("daytona.client()", "daytona"),
        ("Don't use daytona.client()", "daytona"),
        ("Runs in CI. daytona.client() starts it", "daytona"),
        ("autogen_core.models.ChatCompletionClient()", "autogen-core"),
        ("import autogen_core.models", "autogen-core"),
        ("from autogen_core.models import ChatCompletionClient", "autogen-core"),
        ("import os, autogen_core.models as ac", "autogen-core"),
        ("yfinance.download('NVDA')", "yfinance"),
        ("**https://github.com/minio/minio**", "minio/minio"),
        ("peernagy/LOBS5", "peernagy/lobs5"),
        ("github.com/minio/minio", "minio/minio"),
        ("github.com:443/minio/minio", "minio/minio"),
        ("github.com.:443/minio/minio", "minio/minio"),
        ("https://github.com/minio/minio.git", "minio/minio"),
        ("https://github.com/minio/%6dinio.git", "minio/minio"),
        ("ssh://git@ssh.github.com:443/minio/minio.git", "minio/minio"),
        ("https://api.github.com/repos/minio/minio/zipball/main", "minio/minio"),
        (raw_autogen, "microsoft/autogen"),
        ("https://gitlab.com/org/yfinance", "yfinance"),
        ("https://pypi.org/project/autogen-core/", "autogen-core"),
        ("https://pypi.org/project/daytona/", "daytona"),
        ("https://pypi.org/project/yfinance/0.2.66/", "yfinance"),
        (f"autogen-core@{autogen_wheel}", "autogen-core"),
    ):
        rejection = f"REJECTED: references banned or firewalled tool(s): {reported}."
        assert reflect(tool) == (0.0, rejection), tool
    # `black`, `dash` and `backtesting` are also ordinary words, so they count only in an install,
    # an import or a link. `ib_async` is not, so it counts anywhere.
    for tool, named in (
        ("pip install ib_async", "ib-async"),
        ("pip install backtesting==0.3", "backtesting"),
        ("import black", "black"),
        ("from dash import Dash", "dash"),
        ("ib_async", "ib-async"),
        ("https://pypi.org/project/ib_async/", "ib-async"),
        ("https://pypi.org/project/black/", "black"),
    ):
        score, feedback = reflect(tool)
        assert score == 0.0 and feedback.startswith("REJECTED"), tool
        assert named in feedback.replace("_", "-"), tool
    # Both metrics see a package through call syntax, a line continuation or a full stop. A dotted
    # name with a version, such as `daytona.client(>=1.0)`, is another package.
    for tool, reported in (
        ("(daytona.client)()", "daytona"),
        ("daytona.client .connect()", "daytona"),
        ("from autogen_core.models \\\n    import ChatCompletionClient", "autogen-core"),
        ("import os, \\\n    autogen_core.models as ac", "autogen-core"),
        ("Use daytona.", "daytona"),
    ):
        rejection = f"REJECTED: references banned or firewalled tool(s): {reported}."
        assert reflect(tool) == (0.0, rejection), tool
        assert gepa_score(tool) == 0.0, tool
    for tool in (
        "daytona._client==1.0",
        "daytona.-client==1.0",
        "daytona..client==1.0",
        "daytona.client(>=1.0)",
    ):
        assert reflect(tool) == passing, tool
        assert gepa_score(tool) == 1.0, tool

    # The scorer refuses to load a policy with a missing, malformed or partial quality firewall.
    key = "quality_maintenance_firewall"
    quality = tomllib.loads(upstream_text)["rules"][key]
    [autogen] = [e for e in quality if e["repo"] == "microsoft/autogen"]
    unlisted = r"'microsoft/autogen' must list its `distributions`"
    for rules, match in (
        ({}, r"needs a non-empty rules\.quality_maintenance_firewall"),
        ({key: [autogen | {"distributions": "autogen-core"}]}, unlisted),
        ({key: [autogen | {"distributions": ["a, b"]}]}, unlisted),
        ({key: [autogen | {"distributions": ["=="]}]}, unlisted),
        ({key: [*quality, autogen]}, r"'microsoft/autogen' is listed twice"),
        ({key: [e for e in quality if e is not autogen]}, r"drift .*\['microsoft/autogen'\]"),
    ):
        with pytest.raises(ValueError, match=match):
            _load_firewall_policy({"rules": rules})

    # `pydantic(>=2.10.0)` is valid PEP 508, so audit_zero_paper_winners still wires it.
    from scripts.sync_manifest import audit_zero_paper_winners

    pyproject_text = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert '"pydantic>=2.10.0"' in pyproject_text
    pyproject_with_paren_pydantic = tomllib.loads(
        pyproject_text.replace('"pydantic>=2.10.0"', '"pydantic(>=2.10.0)"')
    )
    paren_res = audit_zero_paper_winners(REPO_ROOT, pyproject_with_paren_pydantic)
    assert paren_res["ok"] is True and paren_res["unwired_packages"] == []


def test_clean_sota_harness_rejects_cross_layer_duplicate_winners() -> None:
    import copy

    from scripts.sync_manifest import validate_clean_sota_harness

    upstream_doc = tomllib.loads((REPO_ROOT / "upstream-map.toml").read_text(encoding="utf-8"))
    dup_upstream = copy.deepcopy(upstream_doc)
    dup_upstream["layers"]["L9"]["winners"] = [
        *dup_upstream["layers"]["L9"]["winners"],
        "edgartools",
    ]
    with pytest.raises(ValueError, match=r"Cross-layer duplicate winners.*edgartools:L1,L9"):
        validate_clean_sota_harness(REPO_ROOT, upstream=dup_upstream)

    intra_dup_upstream = copy.deepcopy(upstream_doc)
    intra_dup_upstream["layers"]["L1"]["winners"] = [
        *intra_dup_upstream["layers"]["L1"]["winners"],
        "polars",
    ]
    with pytest.raises(ValueError, match=r"Intra-layer duplicate winners.*polars:L1"):
        validate_clean_sota_harness(REPO_ROOT, upstream=intra_dup_upstream)

    missing_layer_upstream = copy.deepcopy(upstream_doc)
    del missing_layer_upstream["layers"]["L10"]
    with pytest.raises(ValueError, match=r"missing required layer table \[layers\.L10\]"):
        validate_clean_sota_harness(REPO_ROOT, upstream=missing_layer_upstream)

    empty_winners_upstream = copy.deepcopy(upstream_doc)
    empty_winners_upstream["layers"]["L1"]["winners"] = []
    with pytest.raises(ValueError, match=r"\[layers\.L1\] must declare a non-empty winners list"):
        validate_clean_sota_harness(REPO_ROOT, upstream=empty_winners_upstream)


def test_workstation_lazy_imports_and_thread_bounds_fitness(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify ADR-0026 thread-bounded DuckDB, GBDT bounds, lazy imports, and Dagster workspace."""
    import os
    import subprocess
    import sys

    from tier0_sota.discovery import _env_positive_int
    from tier0_sota.live.paper_farm import duckdb_connect_config, open_bounded_duckdb

    tmp_duck_dir = tmp_path / "duckdb-tmp"
    monkeypatch.setenv("TIER0_DUCKDB_THREADS", "6")
    monkeypatch.setenv("TIER0_DUCKDB_MEMORY_LIMIT", "1GB")
    monkeypatch.setenv("DUCKDB_TEMP_DIRECTORY", str(tmp_duck_dir))

    cfg = duckdb_connect_config(max_threads=4)
    assert cfg["threads"] == "4"
    assert cfg["memory_limit"] == "1GB"
    assert cfg["temp_directory"] == str(tmp_duck_dir)

    with open_bounded_duckdb(tmp_path / "bounded.duckdb", max_threads=2) as conn:
        row = conn.execute("SELECT current_setting('threads')").fetchone()
        assert row is not None and int(row[0]) <= 2

    monkeypatch.setenv("TIER0_LGBM_THREADS", "5")
    assert _env_positive_int("TIER0_LGBM_THREADS", 4) == 5
    monkeypatch.setenv("TIER0_LGBM_THREADS", "invalid")
    assert _env_positive_int("TIER0_LGBM_THREADS", 4) == 4

    probe = (
        "import json, sys; "
        "import tier0_sota.discovery, tier0_sota.engine, "
        "tier0_sota.research, tier0_sota.definitions; "
        "heavy = ['lightgbm', 'catboost', 'shap', 'stumpy', 'mlflow', "
        "'skfolio', 'dspy', 'inspect_ai', 'optuna']; "
        "loaded = [m for m in heavy if m in sys.modules]; "
        "print(json.dumps(loaded))"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=str(REPO_ROOT),
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(proc.stdout.strip()) == []

    ws_path = REPO_ROOT / "docker" / "workspace.yaml"
    assert ws_path.is_file(), "Missing official Dagster gRPC docker/workspace.yaml"
    assert "dagster-code-server" in ws_path.read_text(encoding="utf-8")


def test_sota_manifest_frontier_spdx_zero_crypto_and_options_sidecar() -> None:
    """Check package licenses separately from the hosted TradingView OAuth connector."""
    sota = json.loads(
        (REPO_ROOT / "SOTA_STARRED_AND_BEYOND_MANIFEST.json").read_text(encoding="utf-8")
    )

    frontier_cands = [
        cand
        for layer_doc in sota["earned_trigger_frontier_l11_to_l15"].values()
        for cand in layer_doc.get("candidates", [])
    ]
    assert sota["spdx_license_firewall"] == []
    firewalled = sota["quality_maintenance_firewall"]
    assert len(firewalled) == len(QUALITY_FIREWALL_REPOS)
    assert {e["repo"]: e["spdx"] for e in firewalled} == QUALITY_FIREWALL_REPOS
    assert all(e["decision"] == "excluded" for e in firewalled)
    assert {e["category"] for e in firewalled} == {"archived", "stale", "low_adoption"}
    assert all(e["archived"] is (e["category"] == "archived") for e in firewalled)
    coverage = sota["full_ecosystem_sota_saturation_audit"]["coverage_metrics"]
    assert coverage["spdx_license_firewall_retired_empty"] is True
    assert coverage["quality_maintenance_firewall_exact_9"] is True
    assert len(frontier_cands) == len({cand["slug"] for cand in frontier_cands}) == 90
    for slug, (layer, spdx) in UNBLOCKED_WATCH_REPOS.items():
        layer_doc = sota["earned_trigger_frontier_l11_to_l15"][layer]
        assert slug in layer_doc["unadmitted_watch_candidates"]
        [watch] = [c for c in layer_doc["candidates"] if c["slug"] == slug]
        assert (watch["status"], watch["spdx"]) == ("earned_trigger_watch", spdx)
    upstream_rules = tomllib.loads((REPO_ROOT / "upstream-map.toml").read_text(encoding="utf-8"))[
        "rules"
    ]
    assert upstream_rules["stale_pin_retirement_watch"] == sota["stale_pin_retirement_watch"]
    assert [e["repo"] for e in sota["stale_pin_retirement_watch"]] == STALE_PIN_WATCH_REPOS
    endpoint = "https://mcp.tradingview.com/mcp"
    [hosted] = [c for c in frontier_cands if c["status"] == "admitted_user_oauth_connector"]
    assert hosted["slug"] == hosted["endpoint"] == endpoint
    assert hosted["license_category"] == "hosted_saas_oauth_service"
    assert hosted["auth"] == "oauth-2.1"
    assert hosted["license_evidence"] == "https://www.tradingview.com/mcp/docs/#terms"
    assert "spdx" not in hosted
    tv = sota["official_upstream_org_audit"]["tradingview_and_pinecoders"]
    display_entries = tv["active_admitted"]
    [service] = [e for e in display_entries if "endpoint" in e]
    assert service["endpoint"] == endpoint
    assert "repo" not in service and "alias" not in service
    assert service["license_category"] == hosted["license_category"]
    assert service["license_evidence"] == hosted["license_evidence"]
    assert "spdx" not in service
    [imports] = [e for e in display_entries if "alias" in e]
    assert imports["layer"] == "L3_Pine_v6" and imports["verification_sources"]
    assert "spdx" not in imports and "repo" not in imports
    assert all("license_category" not in e for e in display_entries if e is not service)
    repositories = [e for e in display_entries if "repo" in e]
    assert len(display_entries) == len(repositories) + 2 == 4
    assert {e["repo"]: e["spdx"] for e in repositories} == {
        "tradingview/lightweight-charts": "Apache-2.0",
        "tradingview/fancy-canvas": "MIT",
    }
    l15 = sota["earned_trigger_frontier_l11_to_l15"]["L15"]
    [catalog] = [c for c in l15["candidates"] if c["slug"] == "paulieb89/pinescript-mcp"]
    assert catalog["slug"] not in l15["graduated_or_admitted_entries"]
    assert catalog["slug"] in l15["unadmitted_watch_candidates"]
    assert catalog["status"] == "reference_only_watch" and catalog["spdx"] == "MIT"
    assert "pypi" not in catalog and "pinned" not in catalog
    assert all(cand.get("slug") != "stablyai/orca-workflow-skills" for cand in frontier_cands), (
        "stablyai/orca-workflow-skills is deferred pending quality and license review and must "
        "not be listed as a frontier candidate"
    )
    rejected_by_slug = {
        str(entry["slug"]): entry for entry in sota.get("rejected_frontier_candidates", [])
    }
    assert "stablyai/orca-workflow-skills" in rejected_by_slug
    orca_skills_entry = rejected_by_slug["stablyai/orca-workflow-skills"]
    assert orca_skills_entry["spdx"] == "NOASSERTION"
    assert orca_skills_entry["decision"] == "deferred_pending_quality_and_license_review"
    assert "change-handoff" in str(orca_skills_entry["reason"])
    assert "repository-review" in str(orca_skills_entry["reason"])
    assert "89 SPDX" in str(coverage["frontier_candidates_spdx_backfilled"])

    def recorded(value: object) -> bool:
        return isinstance(value, str) and bool(value.strip())

    def lacks_license_record(cand: dict) -> bool:
        """License terms never disqualify a candidate, but they must be written down."""
        spdx = cand.get("spdx")
        if not recorded(spdx):
            return True
        tokens = re.findall(r"[\w.+-]+", str(spdx).upper())
        return "NOASSERTION" in tokens and not recorded(cand.get("spdx_note"))

    # Promoted candidates pass whatever their license, as long as it is recorded.
    promoted = [
        {"slug": "control/admitted-busl", "status": "admitted_cli", "spdx": "BUSL-1.1"},
        {"slug": "control/graduated-elastic", "status": "graduated", "spdx": "Elastic-2.0"},
    ]
    unrecorded = [
        {"slug": "control/empty-spdx", "status": "earned_trigger_watch", "spdx": ""},
        {"slug": "control/blank-spdx", "status": "reference_only_watch", "spdx": " "},
        {"slug": "control/null-spdx", "status": "graduated", "spdx": None},
        {"slug": "control/no-note", "status": "admitted_cli", "spdx": "NOASSERTION"},
        {
            "slug": "control/null-note",
            "status": "earned_trigger_watch",
            "spdx": "(MIT OR NOASSERTION)",
            "spdx_note": None,
        },
    ]
    gaps = [
        (cand["slug"], cand["status"], cand.get("spdx"))
        for cand in (*frontier_cands, *promoted, *unrecorded)
        if cand is not hosted and lacks_license_record(cand)
    ]
    assert [slug for slug, _, _ in gaps] == [c["slug"] for c in unrecorded], (
        f"Frontier candidates without a license record: {gaps}"
    )

    excluded_wrappers = sota["backtest_platform_and_dashboard_form_audit"][
        "excluded_backtest_dashboard_wrappers"
    ]
    missing_wrapper_spdx = [
        w.get("repo")
        for w in (*excluded_wrappers, {"repo": "control/null-spdx", "spdx": None})
        if not recorded(w.get("spdx"))
    ]
    assert missing_wrapper_spdx == ["control/null-spdx"], (
        f"Excluded dashboard wrappers missing spdx: {missing_wrapper_spdx}"
    )

    peers = {
        p["repo"]: p
        for p in sota["backtest_platform_and_dashboard_form_audit"][
            "evaluated_backtest_engine_peers"
        ]
    }
    qc_trigger = str(peers["QuantConnect/Lean"].get("earned_reconsideration_trigger", "")).strip()
    assert qc_trigger, "QuantConnect/Lean must define earned_reconsideration_trigger"
    assert "crypto" not in qc_trigger.lower(), (
        f"QuantConnect/Lean trigger must stay US Equities & Options only: {qc_trigger}"
    )

    sidecar = sota["us_equities_options_sota_convergence_audit"]["paid_additive_us_options_sidecar"]
    assert isinstance(sidecar, dict)
    assert sidecar["local_refalsification_required_before_execution"] is True
    assert not any("QuantLib" in item for item in sidecar["local_sovereign_core"]), (
        "QuantLib is earned-trigger (not in uv.lock) and must not be listed as active core"
    )
    complements = sidecar["earned_trigger_local_options_pricing_complements"]
    assert any(
        c["repo"] == "lballabio/QuantLib" and c["installed_in_uv_lock"] is False
        for c in complements
    )
    stratum1_rails = sidecar["paid_additive_stratum1_data_rails"]
    rails_by_name = {r["provider"]: r for r in stratum1_rails}
    assert len(stratum1_rails) == len(rails_by_name) == 2
    orats_rail = rails_by_name["ORATS"]
    db_rail = next((r for k, r in rails_by_name.items() if "Databento" in k), None)
    assert orats_rail is not None and str(orats_rail.get("phase", "")).startswith("Phase 1")
    assert db_rail is not None and str(db_rail.get("phase", "")).startswith("Phase 3")
    assert all(r["installed_in_uv_lock"] is False for r in stratum1_rails)
    stratum2_sidecars = sidecar["paid_additive_stratum2_off_repo_sidecars"]
    stratum2_providers = [r["provider"] for r in stratum2_sidecars]
    assert any("QuantConnect" in p for p in stratum2_providers)
    qc_sidecar = next(r for r in stratum2_sidecars if "QuantConnect" in r["provider"])
    assert qc_sidecar["parked"] is True
    assert qc_sidecar["enabled"] is False
    assert qc_sidecar["current_annual_spend_usd"] == 0
    assert qc_sidecar["annual_pricing_floor_usd"] == 306
    assert "$0/yr" in qc_sidecar["pricing_floor"] and "$306/yr" in qc_sidecar["pricing_floor"]
    assert not any("ORATS" in p for p in stratum2_providers), (
        "ORATS belongs in paid_additive_stratum1_data_rails (L4 Phase-1 data rail), not Stratum 2"
    )
    for entry in (*complements, db_rail, *stratum2_sidecars):
        assert recorded(entry.get("spdx")), f"Sidecar entry without an SPDX record: {entry}"

    pyproject_lower = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8").lower()
    for unadmitted_pkg in ("quantlib", "databento", "cvxportfolio"):
        assert unadmitted_pkg not in pyproject_lower, (
            f"Unadmitted package {unadmitted_pkg!r} must not appear in pyproject.toml"
        )

    xerj_pin = sota["active_winners_by_layer"]["L9"]["xerj_pin"]
    xerj_df = (REPO_ROOT / "docker" / "Dockerfile.xerj").read_text(encoding="utf-8")
    assert xerj_pin["spdx"] == "Apache-2.0"
    assert f"ARG XERJ_VERSION={xerj_pin['pinned']}" in xerj_df
    assert f"FROM {xerj_pin['alpine_base']}" in xerj_df
    assert xerj_pin["amd64_sha256"] in xerj_df and xerj_pin["arm64_sha256"] in xerj_df

    guardrails = sidecar["execution_guardrails"]
    assert guardrails["paper_only"] is True
    assert guardrails["live_execution_enabled"] is False
    assert guardrails["replaces_nautilus_v2_l3_ssot"] is False
    assert guardrails["requires_local_6gate_falsification"] is True

    runners_up = sidecar["evaluated_runners_up"]
    runner_names = {r["provider"] for r in runners_up}
    assert runner_names == {"ThetaData", "Cboe LiveVol"}
    assert len(runner_names) == len(runners_up)
    assert all(r["installed_in_uv_lock"] is False for r in runners_up)
    data_services = [orats_rail, *runners_up]
    assert all("spdx" not in entry for entry in data_services)
    assert {entry["provider"]: entry["license_evidence"] for entry in data_services} == {
        "ORATS": "https://orats.com/data-api",
        "ThetaData": "https://www.thetadata.net/subscriber-agreement",
        "Cboe LiveVol": "https://datashop.cboe.com/livevol-pro",
    }

    final_dec = sota["us_equities_options_sota_convergence_audit"][
        "final_llm_native_engine_dashboard_manifest_decision"
    ]
    assert final_dec["paper_only"] is True
    assert final_dec["live_execution_enabled"] is False
    assert final_dec["replaces_nautilus_v2_l3_ssot"] is False
    assert final_dec["zero_crypto_enforced"] is True
    assert final_dec["canonical_decision_manifest_path"].endswith(
        "tier0_final_llm_native_engine_dashboard_manifest.json"
    )

    accepted_adr_count = sum(
        1
        for p in sorted((REPO_ROOT / "docs" / "adr").glob("ADR-*.md"))
        if re.search(r"^status:\s*accepted\s*$", p.read_text(encoding="utf-8"), re.MULTILINE)
    )
    assert (
        sota["full_ecosystem_sota_saturation_audit"]["coverage_metrics"][
            "accepted_adrs_verified_2026_11_28"
        ]
        == "27 Accepted"
    )
    assert f"**{accepted_adr_count} Accepted**" in (
        REPO_ROOT / "docs" / "adr" / "CATALOG.md"
    ).read_text(encoding="utf-8")


def test_dual_ecosystem_zero_rebuild_resolution_and_grafana_agpl_carveout() -> None:
    """Enforce zero-rebuild dual-ecosystem guardrails, QC primary facts & Grafana AGPL boundary."""
    sota = json.loads(
        (REPO_ROOT / "SOTA_STARRED_AND_BEYOND_MANIFEST.json").read_text(encoding="utf-8")
    )
    res = sota["dual_ecosystem_zero_rebuild_hosting_resolution"]
    assert res["verdict"] == "USE_UPSTREAM_NATIVE_SPECIALISTS_REBUILD_NOTHING"

    guardrails = res["guardrails"]
    assert guardrails["paper_only"] is True
    assert guardrails["live_execution_enabled"] is False
    assert guardrails["zero_crypto_enforced"] is True
    assert guardrails["replaces_nautilus_v2_l3_ssot"] is False
    assert guardrails["zero_llm_on_execution_hot_path"] is True

    qc = res["quantconnect_cloud_primary_source_facts"]
    assert qc["remote_mcp_tools_count"] == 52
    assert qc["remote_mcp_tool_groups_count"] == 12
    assert qc["parked"] is True
    assert qc["enabled"] is False
    assert qc["current_annual_spend_usd"] == 0
    assert qc["native_asset_plots_and_2d_heatmaps"] is True
    assert qc["native_bar_replay_docs_hits"] == 0
    assert qc["native_24x5_boats_overnight_supported"] is False

    marimo = res["honest_marimo_boundary"]
    assert marimo["isolated_tool_environment"] is True
    assert (REPO_ROOT / marimo["source"]).is_file()
    assert marimo["replaces_upstream_dashboards"] is False

    import yaml

    carveout = res["active_loopback_docker_agpl_carveout"]
    assert carveout["repo"] == "grafana/grafana"
    assert carveout["pinned_image_tag"] == "13.4.1"
    assert carveout["spdx"] == "AGPL-3.0-only"
    compose_doc = yaml.safe_load(
        (REPO_ROOT / "docker" / "compose.sota.yml").read_text(encoding="utf-8")
    )
    services = compose_doc["services"]
    expected_grafana = (
        "grafana/grafana:13.4.1"
        "@sha256:5733544633c2af3000acf7cb689848aaa9a87f8562d15e3f27b3f0f1341263a7"
    )
    expected_otel = (
        "otel/opentelemetry-collector-contrib:0.167.0"
        "@sha256:f563e1c93442c64c14b6922c9ec92ef611b74af509987e17014e685d64f2b8d0"
    )
    assert services["grafana"]["image"] == expected_grafana
    assert services["telemetry-exporter"]["image"] == expected_otel
    assert services["grafana"]["ports"] == ["127.0.0.1:13001:3000"]
    compose_host_port = services["grafana"]["ports"][0].rsplit(":", 1)[0]
    assert compose_host_port == "127.0.0.1:13001"
    assert f"({compose_host_port})" in carveout["isolation"]
    grafana_form_d = next(
        repo
        for repo in sota["backtest_platform_and_dashboard_form_audit"][
            "five_upstream_dashboard_forms"
        ]["form_d_observability_and_sql"]["repos"]
        if repo["repo"] == "grafana/grafana"
    )
    assert grafana_form_d["endpoint"] == f"http://{compose_host_port}"
    assert compose_host_port in grafana_form_d["deployment_policy"]


def _assert_no_direct_lock_watched_extras(
    project: dict, watched_extras: dict[tuple[str, str], str]
) -> None:
    """Fail if a direct dependency of the locked project enables a watched `name[extra]`."""
    from packaging.utils import canonicalize_name

    deps = list(project.get("dependencies", []))
    for section in ("optional-dependencies", "dev-dependencies"):
        for section_deps in project.get(section, {}).values():
            deps += section_deps
    direct_extras = {
        (canonicalize_name(dep["name"]), canonicalize_name(extra))
        for dep in deps
        for extra in dep.get("extra", [])
    }
    enabled = sorted(direct_extras & set(watched_extras))
    assert not enabled, f"Direct dependencies enable watched extras: {enabled}"


def _assert_no_unadmitted_pyproject_deps(
    pyproject: dict, watched: dict[str, str], watched_extras: dict[tuple[str, str], str]
) -> None:
    """No runtime, optional, group or build requirement names a watched package or extra."""
    from packaging.requirements import Requirement
    from packaging.utils import canonicalize_name

    project = pyproject["project"]
    specs = [*project["dependencies"], *pyproject.get("build-system", {}).get("requires", [])]
    for extra_specs in project.get("optional-dependencies", {}).values():
        specs += extra_specs
    for group_specs in pyproject.get("dependency-groups", {}).values():
        specs += [spec for spec in group_specs if isinstance(spec, str)]
    for spec in specs:
        req = Requirement(spec)
        name = canonicalize_name(req.name)
        assert name not in watched, (watched.get(name), spec)
        for extra in req.extras:
            key = (name, canonicalize_name(extra))
            assert key not in watched_extras, (watched_extras.get(key), spec)


def test_unadmitted_frontier_candidates_absent_from_pyproject_and_lock() -> None:
    """ADR-0018 §4 (CW-0018-02): an L11..L15 unadmitted watch candidate is not declared in
    pyproject.toml, and is in uv.lock only as another locked package's dependency."""
    from packaging.requirements import InvalidRequirement, Requirement
    from scripts.sync_manifest import _TRAILING_NOTE_RE

    def pep503(name: str) -> str:
        return re.sub(r"[-_.]+", "-", name).lower()

    def parse(text: str) -> Requirement | None:
        try:
            return Requirement(text.strip())
        except InvalidRequirement:
            return None

    def packages(cand: dict) -> tuple[set[str], set[tuple[str, str]]]:
        """Return the package names and (name, extra) pairs that a candidate's entry covers.

        `distributions` lists bare names. `alias` is a string or a list: an item that is one
        requirement stays whole, and top-level commas separate the names in any other item, minus
        a trailing note such as `(v3.0.0)`. An alias such as `name[extra]` covers only the extra.
        A `pypi` pin always covers the package.
        """
        dists = cand.get("distributions", [])
        for dist in dists:
            if not re.fullmatch(r"^[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?$", dist):
                raise ValueError(f"Not a distribution name: {dist!r}")
        alias = cand.get("alias", [])
        aliases: list[Requirement] = []
        for item in [alias] if isinstance(alias, str) else alias:
            parts, depth = [""], 0
            for char in item:
                depth += (char == "[") - (char == "]")
                if depth < 0:
                    break
                if char == "," and depth == 0:
                    parts.append("")
                else:
                    parts[-1] += char
            if depth != 0:
                raise ValueError(f"Unbalanced brackets in alias {item!r}")
            if (whole := parse(item)) and (whole.url is None or "," not in whole.url):
                aliases.append(whole)
                continue
            for part in parts:
                if req := parse(part) or parse(_TRAILING_NOTE_RE.sub("", part.strip())):
                    aliases.append(req)
                else:  # Only a plain label or a Pine path may be unreadable.
                    assert not re.search(r"[@\[\]<>=!~;]", part), f"Unreadable alias {part!r}"
        pins = [Requirement(cand["pypi"])] if "pypi" in cand else []
        names = {pep503(dist) for dist in dists}
        names |= {pep503(req.name) for req in aliases if not req.extras}
        names |= {pep503(req.name) for req in pins}
        extras = {
            (pep503(req.name), pep503(extra)) for req in (*aliases, *pins) for extra in req.extras
        }
        return names, extras

    control = {"alias": ["Py_Iceberg, mlflow[a,b]", "Chronos-3 (v3.0.0)"], "pypi": "x.y[z]==1"}
    assert packages(control) == (
        {"py-iceberg", "chronos-3", "x-y"},
        {("mlflow", "a"), ("mlflow", "b"), ("x-y", "z")},
    )
    assert packages({"alias": "pydantic (v2.10.0)"}) == ({"pydantic"}, set())
    for alias in ("probepkg==1.0", "probepkg @ https://example.org/probepkg.whl"):
        assert packages({"alias": alias}) == ({"probepkg"}, set())
    for extra in ("dev-test", "DEV_test"):  # PEP 685 normalizes an extra like a name.
        assert packages({"alias": f"probepkg[{extra}]"}) == (set(), {("probepkg", "dev-test")})
    # The comma in `>=1,<2` separates version bounds, not names.
    assert packages({"alias": "probepkg>=1,<2"}) == ({"probepkg"}, set())
    assert packages({"alias": "foo @ https://example.org/y,probepkg"}) == (
        {"foo", "probepkg"},
        set(),
    )
    for malformed, problem in (
        ({"distributions": ["pydantic>=2.10.0"]}, "Not a distribution name"),
        ({"distributions": [" pydantic "]}, "Not a distribution name"),
        ({"alias": "a]b[c"}, "Unbalanced brackets"),
    ):
        with pytest.raises(ValueError, match=problem):
            packages(malformed)
    probe = {"dependencies": [{"name": "probepkg", "extra": ["dev-test"]}]}
    with pytest.raises(AssertionError, match="probepkg"):
        _assert_no_direct_lock_watched_extras(probe, {("probepkg", "dev-test"): "probe/probepkg"})

    starred = json.loads(
        (REPO_ROOT / "SOTA_STARRED_AND_BEYOND_MANIFEST.json").read_text(encoding="utf-8")
    )
    watched: dict[str, str] = {}
    watched_extras: dict[tuple[str, str], str] = {}
    for layer in starred["earned_trigger_frontier_l11_to_l15"].values():
        by_slug = {cand["slug"]: cand for cand in layer.get("candidates", [])}
        for slug in layer["unadmitted_watch_candidates"]:
            names, extras = packages(by_slug.get(slug, {}))
            watched |= dict.fromkeys({pep503(slug.rsplit("/", 1)[-1]), *names}, slug)
            watched_extras |= dict.fromkeys(extras, slug)
    assert "treeverse/dvc" in watched.values()
    # Published names that the repo slug alone would miss, such as tirex-ts for NX-AI/tirex.
    assert {
        "pyiceberg",
        "google-antigravity",
        "tirex-ts",
        "lakefs",
        "lakefs-sdk",
        "arize-phoenix",
        "arize-phoenix-evals",
        "restate-sdk",
        "tabpfn",
        "semgrep",
    } <= set(watched.keys())

    build_only = {"project": {"dependencies": []}, "build-system": {"requires": ["lakefs-sdk"]}}
    with pytest.raises(AssertionError, match="lakefs-sdk"):
        _assert_no_unadmitted_pyproject_deps(build_only, watched, watched_extras)
    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    _assert_no_unadmitted_pyproject_deps(pyproject, watched, watched_extras)

    lock = tomllib.loads((REPO_ROOT / "uv.lock").read_text(encoding="utf-8"))
    (project,) = [pkg for pkg in lock["package"] if pkg.get("source", {}).get("editable") == "."]
    _assert_no_direct_lock_watched_extras(project, watched_extras)
    direct = {pep503(dep["name"]) for dep in project.get("dependencies", [])}
    for section in ("optional-dependencies", "dev-dependencies"):
        for deps in project.get(section, {}).values():
            direct |= {pep503(dep["name"]) for dep in deps}
    required_by: dict[str, set[str]] = {}
    for pkg in lock["package"]:
        if pkg is project:
            continue
        deps = list(pkg.get("dependencies", []))
        for extra_deps in pkg.get("optional-dependencies", {}).values():
            deps += extra_deps
        for dep in deps:
            required_by.setdefault(pep503(dep["name"]), set()).add(pkg["name"])
    for pkg in lock["package"]:
        name = pep503(pkg["name"])
        if name in watched:
            assert name not in direct, (watched[name], "a direct dependency of the project")
            assert required_by.get(name), (watched[name], "locked without a requiring package")


_ADR_CANONICAL_EVIDENCE_HEADER = (
    "| Upstream | Pinned version | Pinned where | Native entry point "
    "| Code anchor | Fitness check | Verified |"
)
_ADR_PIN_VERSION_RE = re.compile(r"^[0-9][0-9A-Za-z.\-]+$")
_ADR_NO_UV_LOCK_RE = re.compile(
    r"\b(?:(?:not|none|never)\s+in|outside)\s+`?uv\.lock`?",
    re.IGNORECASE,
)
_ADR_NO_PYPROJECT_RE = re.compile(
    r"\b(?:(?:not|none|never)\s+(?:in|declared\s+in)|outside)\s+`?pyproject\.toml`?",
    re.IGNORECASE,
)
_ADR_PYPROJECT_SPEC_BLOCK_RE = re.compile(
    r"pyproject\.toml`(?: `[^`]+` group)? ((?:\(`[^`]+`\)(?:,\s*)?)+)"
)
# Non-PyPI upstream items that legitimately share a pin-table row with a uv.lock package
# (for example the npx Allure Report 3 CLI paired with `allure-pytest`).
_ADR_MIXED_SOURCE_NON_LOCK_ITEMS: frozenset[str] = frozenset({"allure report 3"})


def _load_pyproject_and_lock_pins() -> tuple[set[str], dict[str, set[str]]]:
    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    lock = tomllib.loads((REPO_ROOT / "uv.lock").read_text(encoding="utf-8"))
    # A package locked in two conflict forks (`[tool.uv] conflicts`) has one entry per version.
    lock_vers: dict[str, set[str]] = {}
    for pkg in lock.get("package", []):
        lock_vers.setdefault(pkg["name"].lower().replace("_", "-"), set()).add(str(pkg["version"]))

    declared_specs: set[str] = set(pyproject["project"]["dependencies"])
    for extra_specs in pyproject["project"].get("optional-dependencies", {}).values():
        declared_specs.update(spec for spec in extra_specs if isinstance(spec, str))
    for group_specs in pyproject.get("dependency-groups", {}).values():
        declared_specs.update(spec for spec in group_specs if isinstance(spec, str))

    return declared_specs, lock_vers


def _iter_adr_canonical_table_rows(
    lines: list[str],
) -> tuple[int, list[tuple[int, list[str]]]] | None:
    """Locate the canonical 7-column evidence table and return rows, normalizing indentation."""
    header_idx: int | None = None
    for idx, line in enumerate(lines):
        if line.lstrip(" \t").rstrip() == _ADR_CANONICAL_EVIDENCE_HEADER:
            header_idx = idx
            break
    if header_idx is None:
        return None
    rows: list[tuple[int, list[str]]] = []
    for lineno, line in enumerate(lines[header_idx + 2 :], start=header_idx + 3):
        stripped = line.lstrip(" \t")
        if not stripped.startswith("|"):
            break
        cells = [c.strip() for c in stripped.strip().strip("|").split("|")]
        rows.append((lineno, cells))
    return header_idx, rows


def _split_top_level(text: str, sep: str) -> list[str]:
    parts: list[str] = []
    buf: list[str] = []
    depth = 0
    for ch in text:
        if ch == "(":
            depth += 1
            buf.append(ch)
        elif ch == ")":
            depth = max(0, depth - 1)
            buf.append(ch)
        elif ch == sep and depth == 0:
            parts.append("".join(buf).strip())
            buf = []
        else:
            buf.append(ch)
    parts.append("".join(buf).strip())
    return parts


def _normalize_lock_pkg_name(raw: str) -> str:
    return raw.strip().strip("`").lower().replace("_", "-")


def _resolve_lock_suffix(
    base: str,
    suffix: str,
    lock_vers: dict[str, set[str]],
) -> str | None:
    parts = base.split("-")
    for idx in range(len(parts), 0, -1):
        candidate = "-".join(parts[:idx]) + suffix
        if candidate in lock_vers:
            return candidate
    return None


def _extract_adr_row_lock_packages(
    upstream_cell: str,
    lock_vers: dict[str, set[str]],
) -> tuple[list[tuple[list[str], bool]], list[str]]:
    """Extract normalized uv.lock packages per `+` item, failing closed on unknown names."""
    item_entries: list[tuple[list[str], bool]] = []
    unresolved: list[str] = []
    for raw_item in _split_top_level(upstream_cell, "+"):
        before_paren = raw_item.split("(", 1)[0].strip()
        backticked = re.findall(r"`([^`]+)`", before_paren)
        candidates = (
            [_normalize_lock_pkg_name(tok) for tok in backticked]
            if backticked
            else [_normalize_lock_pkg_name(before_paren)]
        )
        pkgs = [cand for cand in candidates if cand in lock_vers]
        paren_match = re.search(r"\((.*)\)", raw_item)
        if paren_match:
            inner = paren_match.group(1).strip()
            if inner.startswith("+") and pkgs:
                base = pkgs[0]
                for tok in re.findall(r"`([^`]+)`", inner):
                    norm_tok = _normalize_lock_pkg_name(tok)
                    if norm_tok.startswith("-"):
                        resolved = _resolve_lock_suffix(base, norm_tok, lock_vers)
                        if resolved is None:
                            unresolved.append(f"unresolved suffix {tok!r} for {base!r}")
                        elif resolved not in pkgs:
                            pkgs.append(resolved)
                    elif norm_tok in lock_vers and norm_tok not in pkgs:
                        pkgs.append(norm_tok)
                    elif norm_tok not in lock_vers:
                        unresolved.append(f"unknown grouped package {tok!r} for {base!r}")
            elif not pkgs:
                for tok in re.findall(r"`([^`]+)`", inner):
                    cand = _normalize_lock_pkg_name(tok)
                    if cand in lock_vers and cand not in pkgs:
                        pkgs.append(cand)
        if not pkgs:
            item_label = before_paren.strip("`").strip().lower()
            if item_label in _ADR_MIXED_SOURCE_NON_LOCK_ITEMS:
                item_entries.append(([], True))
            else:
                unresolved.append(f"unknown or misspelled lock package {raw_item!r}")
                item_entries.append(([], False))
        else:
            item_entries.append((pkgs, False))
    return item_entries, unresolved


def _extract_adr_row_pkg_versions(
    upstream_cell: str,
    version_cell: str,
    lock_vers: dict[str, set[str]],
) -> tuple[list[tuple[str, str]], list[str]]:
    """Pair each uv.lock package in an Upstream cell with its version in Pinned version."""
    item_entries, errors = _extract_adr_row_lock_packages(upstream_cell, lock_vers)
    all_pkgs = [pkg for pkgs, _is_non_lock in item_entries for pkg in pkgs]
    if not all_pkgs:
        if not errors:
            errors.append(f"no uv.lock packages resolved for {upstream_cell!r}")
        return [], errors

    segments = _split_top_level(version_cell, "/")
    if len(segments) == 1:
        head = segments[0].split("(", 1)[0].strip().strip("`")
        if _ADR_PIN_VERSION_RE.fullmatch(head):
            return [(pkg, head) for pkg in all_pkgs], errors
        errors.append(f"unparsed version cell {version_cell!r} for {all_pkgs}")
        return [], errors

    # Multi-version cell: prefer explicit `<pkg> <ver>` labels when present.
    labeled_pairs: list[tuple[str, str]] = []
    for seg in segments:
        seg_clean = seg.split("(", 1)[0].strip()
        tokens = [tok.strip("`") for tok in seg_clean.split() if tok.strip("`")]
        if len(tokens) >= 2:
            label = _normalize_lock_pkg_name(tokens[0])
            ver = tokens[-1]
            if label in all_pkgs and _ADR_PIN_VERSION_RE.fullmatch(ver):
                labeled_pairs.append((label, ver))
    if labeled_pairs:
        matched_pkgs = {pkg for pkg, _ in labeled_pairs}
        for pkg in all_pkgs:
            if pkg not in matched_pkgs:
                errors.append(f"missing labeled version for {pkg!r} in {version_cell!r}")
        return labeled_pairs, errors

    # Positional pairing when `/`-separated versions align 1-to-1 with `+`-separated items.
    if len(segments) == len(item_entries):
        ordered_pairs: list[tuple[str, str]] = []
        for (group, is_non_lock), seg in zip(item_entries, segments, strict=True):
            ver = seg.split("(", 1)[0].strip().strip("`")
            if not group:
                if not is_non_lock and not errors:
                    errors.append(f"unresolved positional item for segment {seg!r}")
                continue
            if _ADR_PIN_VERSION_RE.fullmatch(ver):
                for pkg in group:
                    ordered_pairs.append((pkg, ver))
            else:
                errors.append(f"unparsed positional version {seg!r} for {group}")
        return ordered_pairs, errors

    errors.append(f"unmatched multi-version cell {version_cell!r} for {all_pkgs}")
    return [], errors


def _audit_adr_pin_table_lines(
    adr_name: str,
    lines: list[str],
    declared_specs: set[str],
    lock_vers: dict[str, set[str]],
) -> tuple[int, int, list[tuple[str, str]], list[str]]:
    """Validate canonical 7-column ADR pin-table rows against pyproject.toml and uv.lock."""
    from packaging.requirements import InvalidRequirement, Requirement

    table = _iter_adr_canonical_table_rows(lines)
    if table is None:
        return 0, 0, [], []
    _header_idx, rows = table

    checked_specs = 0
    checked_versions = 0
    verified_pairs: list[tuple[str, str]] = []
    mismatches: list[str] = []

    for lineno, cells in rows:
        if len(cells) < 3:
            continue
        upstream_cell, version_cell, where_cell = cells[0], cells[1], cells[2]

        # Declaration checks remain independent of locked-version checks so old `>=` bounds pass.
        row_declared_pkgs: set[str] = set()
        if "pyproject.toml" in where_cell:
            for block_match in _ADR_PYPROJECT_SPEC_BLOCK_RE.finditer(where_cell):
                for spec in re.findall(r"\(`([^`]+)`\)", block_match.group(1)):
                    checked_specs += 1
                    if spec not in declared_specs:
                        mismatches.append(f"{adr_name}:{lineno} spec {spec!r} not in pyproject")
                    with contextlib.suppress(InvalidRequirement):
                        row_declared_pkgs.add(_normalize_lock_pkg_name(Requirement(spec).name))

        # Retain version checks for both `uv.lock`-cited rows and `pyproject.toml`-cited rows
        # unless the source cell carries an explicit exclusion (e.g. `outside uv.lock`).
        has_uv_lock = "uv.lock" in where_cell and not _ADR_NO_UV_LOCK_RE.search(where_cell)
        has_pyproject_pin = (
            "pyproject.toml" in where_cell
            and not _ADR_NO_UV_LOCK_RE.search(where_cell)
            and not _ADR_NO_PYPROJECT_RE.search(where_cell)
        )
        if has_uv_lock or has_pyproject_pin:
            pairs, parse_errors = _extract_adr_row_pkg_versions(
                upstream_cell, version_cell, lock_vers
            )
            for err in parse_errors:
                mismatches.append(f"{adr_name}:{lineno} {err}")
            checked_row_pkgs: set[str] = set()
            for pkg, ver in pairs:
                checked_versions += 1
                checked_row_pkgs.add(pkg)
                verified_pairs.append((pkg, ver))
                if ver not in lock_vers[pkg]:
                    mismatches.append(
                        f"{adr_name}:{lineno} {pkg} "
                        f"adr={ver} not in uv.lock={sorted(lock_vers[pkg])}"
                    )
            for decl_pkg in sorted(row_declared_pkgs):
                if decl_pkg in lock_vers and decl_pkg not in checked_row_pkgs:
                    mismatches.append(
                        f"{adr_name}:{lineno} declared pyproject package {decl_pkg!r} "
                        f"missing from version checks (checked={sorted(checked_row_pkgs)})"
                    )

    return checked_specs, checked_versions, verified_pairs, mismatches


_ADR0005_OSI_MATRIX_HEADER = (
    "| OSI Upstream Candidate | Repo & License | Verified Version & Pin Status "
    "| Role in `noesis` | Primary-Source Falsification vs. `src/tier0_sota/risk.py` |"
)
_ADR0005_PKG_EQ_RE = re.compile(r"`?([A-Za-z0-9][A-Za-z0-9._-]*)==([0-9][0-9A-Za-z.\-]+)`?")
_ADR0005_UNVERIFIED_LATEST_RE = re.compile(r"(?i)\bPyPI\s+latest\b|\blatest\s+[0-9]+\.[0-9]+")


def _split_markdown_table_row(row_line: str) -> list[str]:
    """Split a Markdown table row on unescaped `|` outside backtick spans."""
    inner = row_line.strip().strip("|")
    cells: list[str] = []
    buf: list[str] = []
    in_code = False
    for ch in inner:
        if ch == "`":
            in_code = not in_code
            buf.append(ch)
        elif ch == "|" and not in_code:
            cells.append("".join(buf).strip())
            buf = []
        else:
            buf.append(ch)
    cells.append("".join(buf).strip())
    return cells


_ADR0005_EXPECTED_MATRIX_DISTS: tuple[tuple[str, str | None], ...] = (
    ("nautilus_trader", "nautilus-trader"),
    ("skfolio", "skfolio"),
    ("QuantLib", None),
    ("PyrateLimiter", "pyrate-limiter"),
    ("aiolimiter", None),
    ("MAPIE", "mapie"),
)
_ADR0005_COMPANION_STACK_DISTS: tuple[tuple[str, str, str], ...] = (
    ("Z3Prover/z3", "z3-solver", "uv.lock"),
    ("pschanely/CrossHair", "crosshair-tool", "justfile"),
    ("HypothesisWorks/hypothesis", "hypothesis", "uv.lock"),
    ("boxed/mutmut", "mutmut", "justfile"),
    ("ast-grep/ast-grep", "ast-grep-cli", "uv.lock+mise.lock"),
)


def _load_justfile_and_mise_companion_pins() -> tuple[dict[str, set[str]], dict[str, set[str]]]:
    """Load crosshair-tool/mutmut pins from justfile and ast-grep pin from mise.lock."""
    just_text = (REPO_ROOT / "justfile").read_text(encoding="utf-8")
    just_vers: dict[str, set[str]] = {}
    for pkg, ver in _ADR0005_PKG_EQ_RE.findall(just_text):
        just_vers.setdefault(_normalize_lock_pkg_name(pkg), set()).add(ver)

    mise_lock = tomllib.loads((REPO_ROOT / "mise.lock").read_text(encoding="utf-8"))
    mise_vers: dict[str, set[str]] = {}
    for tool_name, entries in (mise_lock.get("tools") or {}).items():
        if isinstance(entries, list):
            for entry in entries:
                if isinstance(entry, dict) and entry.get("version"):
                    mise_vers.setdefault(_normalize_lock_pkg_name(tool_name), set()).add(
                        str(entry["version"])
                    )
    return just_vers, mise_vers


def _audit_adr0005_osi_risk_matrix(
    lines: list[str],
    lock_vers: dict[str, set[str]],
    upstream_map_files_count: int,
    quantlib_manifest_ver: str,
    just_vers: dict[str, set[str]] | None = None,
    mise_vers: dict[str, set[str]] | None = None,
) -> list[str]:
    """Validate ADR-0005 OSI risk matrix & companion stack pins bound by candidate distribution."""
    if just_vers is None or mise_vers is None:
        just_vers, mise_vers = _load_justfile_and_mise_companion_pins()

    errors: list[str] = []
    full_text = "\n".join(lines)
    if f"`1/{upstream_map_files_count}` total `upstream-map.toml` entries" not in full_text:
        errors.append(
            f"ADR-0005.md: expected `1/{upstream_map_files_count}` total "
            "`upstream-map.toml` entries"
        )

    header_idx: int | None = None
    for idx, line in enumerate(lines):
        if line.strip() == _ADR0005_OSI_MATRIX_HEADER:
            header_idx = idx
            break
    if header_idx is None:
        return [*errors, "ADR-0005.md: missing OSI Risk Convergence Matrix header"]

    rows: list[tuple[int, list[str]]] = []
    for lineno, line in enumerate(lines[header_idx + 2 :], start=header_idx + 3):
        stripped = line.strip()
        if not stripped.startswith("|"):
            break
        rows.append((lineno, _split_markdown_table_row(stripped)))
    if len(rows) < len(_ADR0005_EXPECTED_MATRIX_DISTS):
        errors.append(
            f"ADR-0005.md: expected >= {len(_ADR0005_EXPECTED_MATRIX_DISTS)} OSI matrix rows, "
            f"found {len(rows)}"
        )

    seen_candidates: set[str] = set()
    for lineno, cells in rows:
        if len(cells) != 5:
            errors.append(f"ADR-0005.md:{lineno} malformed OSI matrix row")
            continue
        candidate_cell, _repo_cell, pin_cell = cells[0], cells[1], cells[2]
        if _ADR0005_UNVERIFIED_LATEST_RE.search(pin_cell) is not None:
            errors.append(f"ADR-0005.md:{lineno} unverified latest claim in {pin_cell!r}")

        matched_spec = next(
            (
                (cand_key, expected_dist)
                for cand_key, expected_dist in _ADR0005_EXPECTED_MATRIX_DISTS
                if cand_key in candidate_cell
            ),
            None,
        )
        if matched_spec is None:
            errors.append(f"ADR-0005.md:{lineno} unrecognized OSI candidate {candidate_cell!r}")
            continue
        cand_key, expected_dist = matched_spec
        seen_candidates.add(cand_key)

        is_absent = "absent from `uv.lock`" in pin_cell.lower()
        pkg_pins = _ADR0005_PKG_EQ_RE.findall(pin_cell)
        if expected_dist is None:
            if not is_absent:
                errors.append(f"ADR-0005.md:{lineno} {cand_key} must state absent from uv.lock")
            if pkg_pins:
                errors.append(
                    f"ADR-0005.md:{lineno} uninstalled candidate asserts exact pin {pkg_pins}"
                )
            if cand_key == "QuantLib" and f"`{quantlib_manifest_ver}`" not in pin_cell:
                errors.append(
                    f"ADR-0005.md:{lineno} QuantLib pin mismatch vs "
                    f"manifest={quantlib_manifest_ver}"
                )
        else:
            if is_absent:
                errors.append(
                    f"ADR-0005.md:{lineno} locked candidate {cand_key} marked absent from uv.lock"
                )
            if not pkg_pins:
                errors.append(f"ADR-0005.md:{lineno} missing `pkg==ver` pin in {pin_cell!r}")
            found_expected = False
            for raw_pkg, ver in pkg_pins:
                norm_pkg = _normalize_lock_pkg_name(raw_pkg)
                if norm_pkg != expected_dist:
                    errors.append(
                        f"ADR-0005.md:{lineno} {cand_key} wrong distribution {norm_pkg!r} "
                        f"(expected {expected_dist!r})"
                    )
                    continue
                found_expected = True
                if norm_pkg not in lock_vers or ver not in lock_vers[norm_pkg]:
                    errors.append(
                        f"ADR-0005.md:{lineno} {norm_pkg} adr={ver} "
                        f"not in uv.lock={sorted(lock_vers.get(norm_pkg, set()))}"
                    )
            if pkg_pins and not found_expected:
                errors.append(
                    f"ADR-0005.md:{lineno} {cand_key} missing expected distribution "
                    f"{expected_dist!r}"
                )

    for cand_key, _expected_dist in _ADR0005_EXPECTED_MATRIX_DISTS:
        if cand_key not in seen_candidates:
            errors.append(f"ADR-0005.md: missing expected OSI matrix row for {cand_key!r}")

    # Validate companion formal verification & AST firewall bullets right below the OSI matrix.
    for bullet_key, expected_dist, source_kind in _ADR0005_COMPANION_STACK_DISTS:
        matched_line = next(
            (
                (idx + 1, line)
                for idx, line in enumerate(lines[header_idx + 2 :], start=header_idx + 2)
                if f"`{bullet_key}`" in line and line.lstrip().startswith("- ")
            ),
            None,
        )
        if matched_line is None:
            errors.append(f"ADR-0005.md: missing companion stack bullet for {bullet_key!r}")
            continue
        b_lineno, b_line = matched_line
        b_pins = _ADR0005_PKG_EQ_RE.findall(b_line)
        if not b_pins:
            errors.append(f"ADR-0005.md:{b_lineno} {bullet_key} missing `pkg==ver` pin")
            continue
        for raw_pkg, ver in b_pins:
            norm_pkg = _normalize_lock_pkg_name(raw_pkg)
            if norm_pkg != expected_dist:
                errors.append(
                    f"ADR-0005.md:{b_lineno} {bullet_key} wrong distribution {norm_pkg!r} "
                    f"(expected {expected_dist!r})"
                )
                continue
            if source_kind == "uv.lock":
                if ver not in lock_vers.get(norm_pkg, set()):
                    errors.append(
                        f"ADR-0005.md:{b_lineno} {norm_pkg} adr={ver} "
                        f"not in uv.lock={sorted(lock_vers.get(norm_pkg, set()))}"
                    )
            elif source_kind == "justfile":
                if ver not in just_vers.get(norm_pkg, set()):
                    errors.append(
                        f"ADR-0005.md:{b_lineno} {norm_pkg} adr={ver} "
                        f"not in justfile={sorted(just_vers.get(norm_pkg, set()))}"
                    )
            elif source_kind == "uv.lock+mise.lock":
                if ver not in lock_vers.get(norm_pkg, set()):
                    errors.append(
                        f"ADR-0005.md:{b_lineno} {norm_pkg} adr={ver} "
                        f"not in uv.lock={sorted(lock_vers.get(norm_pkg, set()))}"
                    )
                if ver not in mise_vers.get("ast-grep", set()):
                    errors.append(
                        f"ADR-0005.md:{b_lineno} ast-grep adr={ver} "
                        f"not in mise.lock={sorted(mise_vers.get('ast-grep', set()))}"
                    )
    return errors


def _load_quantlib_manifest_version() -> str:
    sota_doc = json.loads(
        (REPO_ROOT / "SOTA_STARRED_AND_BEYOND_MANIFEST.json").read_text(encoding="utf-8")
    )
    complements = sota_doc["us_equities_options_sota_convergence_audit"][
        "paid_additive_us_options_sidecar"
    ]["earned_trigger_local_options_pricing_complements"]
    entry = next(item for item in complements if item.get("repo") == "lballabio/QuantLib")
    return str(entry["version_reference"])


def test_adr_pinned_upstream_tables_match_pyproject_and_lock() -> None:
    """ADR pin-table pyproject.toml specs & locked versions must match pyproject/uv.lock."""
    declared_specs, lock_vers = _load_pyproject_and_lock_pins()

    checked_specs = 0
    checked_versions = 0
    mismatches: list[str] = []

    for adr_path in sorted((REPO_ROOT / "docs" / "adr").glob("ADR-*.md")):
        lines = adr_path.read_text(encoding="utf-8").splitlines()
        specs_n, vers_n, _pairs, row_mismatches = _audit_adr_pin_table_lines(
            adr_path.name, lines, declared_specs, lock_vers
        )
        checked_specs += specs_n
        checked_versions += vers_n
        mismatches.extend(row_mismatches)

    upstream_map = tomllib.loads((REPO_ROOT / "upstream-map.toml").read_text(encoding="utf-8"))
    adr0005_lines = (
        (REPO_ROOT / "docs" / "adr" / "ADR-0005.md").read_text(encoding="utf-8").splitlines()
    )
    mismatches.extend(
        _audit_adr0005_osi_risk_matrix(
            adr0005_lines,
            lock_vers,
            len(upstream_map["files"]),
            _load_quantlib_manifest_version(),
        )
    )

    assert checked_specs >= 15, f"Expected >= 15 ADR pyproject specs, checked {checked_specs}"
    assert checked_versions >= 15, f"Expected >= 15 ADR locked versions, checked {checked_versions}"
    assert not mismatches, "ADR pin-table drift detected:\n" + "\n".join(mismatches)


def test_adr_pinned_upstream_tables_negative_controls_and_preservations() -> None:
    """Prove aliased/grouped/multi-version pin rows fail when stale and preserve valid scopes."""
    declared_specs, lock_vers = _load_pyproject_and_lock_pins()

    # Self-contained fixture lock/specs for historical #383 parser examples (decoupled from live
    # lock upgrades so routine dependency bumps do not break historical parser unit assertions).
    fixture_declared_specs = {
        "shap>=0.54.0",
        "shapiq>=1.8.0",
        "sqlglot>=30.35.0",
        "allure-pytest==2.16.2",
        "mcp>=1.28.1,<3",
    }
    fixture_lock_vers: dict[str, set[str]] = {
        "shap": {"0.54.1"},
        "shapiq": {"1.9.0"},
        "sqlglot": {"30.38.0"},
        "opentelemetry-exporter-otlp": {"1.46.1"},
        "opentelemetry-exporter-otlp-proto-http": {"1.46.1"},
        "opentelemetry-sdk": {"1.46.1"},
        "allure-pytest": {"2.16.2"},
        "mcp": {"1.30.0", "2.3.0"},
    }

    def _run_synthetic_rows(
        name: str,
        rows: list[str],
    ) -> tuple[int, int, list[tuple[str, str]], list[str]]:
        lines = [_ADR_CANONICAL_EVIDENCE_HEADER, "|---|---|---|---|---|---|---|", *rows]
        return _audit_adr_pin_table_lines(name, lines, fixture_declared_specs, fixture_lock_vers)

    # 1. Negative controls: the 5 stale B4/PR#383 rows must fail closed, and corrected rows pass.
    stale_vs_fixed_cases = [
        (
            "ADR-0021.md",
            "| `shap` + `shapiq` | shap `0.54.1` / shapiq `1.8.0` "
            "| `uv.lock`; `pyproject.toml` `research` group | e | a | f | v |",
            "| `shap` + `shapiq` | shap `0.54.1` / shapiq `1.9.0` "
            "| `uv.lock`; `pyproject.toml` `research` group | e | a | f | v |",
            ["shapiq adr=1.8.0"],
            [("shap", "0.54.1"), ("shapiq", "1.9.0")],
        ),
        (
            "ADR-0021.md",
            "| `opentelemetry-exporter-otlp` (+ `-proto-http`, `-sdk`) | `1.45.2` "
            "| `uv.lock`; `pyproject.toml` `observability` group "
            "(`opentelemetry-exporter-otlp`, `opentelemetry-sdk`; "
            "`-proto-http` is transitive, `uv.lock` only) | e | a | f | v |",
            "| `opentelemetry-exporter-otlp` (+ `-proto-http`, `-sdk`) | `1.46.1` "
            "| `uv.lock`; `pyproject.toml` `observability` group "
            "(`opentelemetry-exporter-otlp`, `opentelemetry-sdk`; "
            "`-proto-http` is transitive, `uv.lock` only) | e | a | f | v |",
            [
                "opentelemetry-exporter-otlp adr=1.45.2",
                "opentelemetry-exporter-otlp-proto-http adr=1.45.2",
                "opentelemetry-sdk adr=1.45.2",
            ],
            [
                ("opentelemetry-exporter-otlp", "1.46.1"),
                ("opentelemetry-exporter-otlp-proto-http", "1.46.1"),
                ("opentelemetry-sdk", "1.46.1"),
            ],
        ),
        (
            "ADR-0028.md",
            "| `sqlglot` (`tobymao/sqlglot`) | `30.35.0` "
            "| `uv.lock`; `pyproject.toml` `research` group (`sqlglot>=30.35.0`) "
            "| e | a | f | v |",
            "| `sqlglot` (`tobymao/sqlglot`) | `30.38.0` "
            "| `uv.lock`; `pyproject.toml` `research` group (`sqlglot>=30.35.0`) "
            "| e | a | f | v |",
            ["sqlglot adr=30.35.0"],
            [("sqlglot", "30.38.0")],
        ),
        (
            "ADR-0028.md",
            "| `shapiq` (`mmschlk/shapiq`) | `1.8.0` "
            "| `uv.lock`; `pyproject.toml` `research` group (`shapiq>=1.8.0`) | e | a | f | v |",
            "| `shapiq` (`mmschlk/shapiq`) | `1.9.0` "
            "| `uv.lock`; `pyproject.toml` `research` group (`shapiq>=1.8.0`) | e | a | f | v |",
            ["shapiq adr=1.8.0"],
            [("shapiq", "1.9.0")],
        ),
        (
            "ADR-0018.md",
            "| `shap` + `shapiq` | `0.54.1` / `1.8.0` "
            "| `uv.lock`; `pyproject.toml` `research` group "
            "(`shap>=0.54.0`), (`shapiq>=1.8.0`) | e | a | f | v |",
            "| `shap` + `shapiq` | `0.54.1` / `1.9.0` "
            "| `uv.lock`; `pyproject.toml` `research` group "
            "(`shap>=0.54.0`), (`shapiq>=1.8.0`) | e | a | f | v |",
            ["shapiq adr=1.8.0"],
            [("shap", "0.54.1"), ("shapiq", "1.9.0")],
        ),
    ]

    for adr_name, stale_row, fixed_row, expected_err_tokens, expected_pairs in stale_vs_fixed_cases:
        _specs, _vers, _pairs, stale_mismatches = _run_synthetic_rows(adr_name, [stale_row])
        assert stale_mismatches, f"Negative control failed to reject stale row in {adr_name}"
        joined = "\n".join(stale_mismatches)
        for token in expected_err_tokens:
            assert token in joined, f"Expected {token!r} in mismatches:\n{joined}"

        _specs, _vers, fixed_pairs, fixed_mismatches = _run_synthetic_rows(adr_name, [fixed_row])
        assert not fixed_mismatches, f"Corrected row in {adr_name} failed:\n{fixed_mismatches}"
        assert fixed_pairs == expected_pairs

    # 2. Dated comparisons and measured history outside canonical 7-column tables stay untouched.
    adr_0003_text = (REPO_ROOT / "docs" / "adr" / "ADR-0003.md").read_text(encoding="utf-8")
    adr_0013_text = (REPO_ROOT / "docs" / "adr" / "ADR-0013.md").read_text(encoding="utf-8")
    adr_0016_text = (REPO_ROOT / "docs" / "adr" / "ADR-0016.md").read_text(encoding="utf-8")
    assert "verified `2026-11-27`" in adr_0003_text
    assert "verified 2026-11-28" in adr_0013_text
    assert "`shapiq 1.8.0` k-SII" in adr_0016_text
    for adr_name in ("ADR-0003.md", "ADR-0013.md", "ADR-0016.md", "ADR-0024.md"):
        lines = (REPO_ROOT / "docs" / "adr" / adr_name).read_text(encoding="utf-8").splitlines()
        _specs, _vers, _pairs, mismatches = _audit_adr_pin_table_lines(
            adr_name, lines, declared_specs, lock_vers
        )
        assert not mismatches, f"Unexpected mismatch on dated/measured ADR {adr_name}: {mismatches}"

    # 3. Unrelated packages sharing a version number (allure-pytest 2.16.2) stay unchanged and pass.
    allure_hits = 0
    for adr_name in ("ADR-0017.md", "ADR-0018.md", "ADR-0021.md", "ADR-0024.md", "ADR-0025.md"):
        lines = (REPO_ROOT / "docs" / "adr" / adr_name).read_text(encoding="utf-8").splitlines()
        _specs, _vers, pairs, mismatches = _audit_adr_pin_table_lines(
            adr_name, lines, declared_specs, lock_vers
        )
        assert not mismatches, f"Unexpected mismatch in {adr_name}: {mismatches}"
        if any(pkg == "allure-pytest" and ver in lock_vers["allure-pytest"] for pkg, ver in pairs):
            allure_hits += 1
    assert allure_hits == 5, f"Expected allure-pytest in 5 ADR tables, found {allure_hits}"
    _s, _v, _p, bad_allure = _run_synthetic_rows(
        "ADR-0021.md",
        [
            "| Allure Report 3 + `allure-pytest` | allure `3.33.0` (npx) / allure-pytest `2.18.0` "
            "| `justfile` (`test-report`); `pyproject.toml` `test-reports` group; `uv.lock` "
            "| e | a | f | v |"
        ],
    )
    assert any("allure-pytest adr=2.18.0" in m for m in bad_allure), bad_allure

    # 4. All 12 conditional MCP rows stay preserved under conflict-fork uv.lock ({1.30.0, 2.3.0}).
    assert {"1.30.0", "2.3.0"}.issubset(lock_vers["mcp"]), lock_vers["mcp"]
    expected_mcp_adrs = [
        "ADR-0012.md",
        "ADR-0018.md",
        "ADR-0022.md",
        "ADR-0025.md",
        "ADR-0026.md",
        "ADR-0027.md",
        "ADR-0033.md",
        "ADR-0038.md",
        "ADR-0039.md",
        "ADR-0042.md",
        "ADR-0044.md",
        "ADR-0048.md",
    ]
    mcp_rows_verified = 0
    for adr_name in expected_mcp_adrs:
        lines = (REPO_ROOT / "docs" / "adr" / adr_name).read_text(encoding="utf-8").splitlines()
        _specs, _vers, pairs, mismatches = _audit_adr_pin_table_lines(
            adr_name, lines, declared_specs, lock_vers
        )
        assert not mismatches, f"Unexpected mismatch in MCP ADR {adr_name}: {mismatches}"
        assert ("mcp", "1.30.0") in pairs, f"Missing conditional mcp 1.30.0 check in {adr_name}"
        mcp_rows_verified += 1
    assert mcp_rows_verified == 12
    _s, _v, _p, bad_mcp = _run_synthetic_rows(
        "ADR-0025.md",
        [
            "| `mcp` (`modelcontextprotocol/python-sdk`) | `9.9.9` "
            "| `uv.lock`; `pyproject.toml` (`mcp>=1.28.1,<3`) | e | a | f | v |"
        ],
    )
    assert any("mcp adr=9.9.9" in m for m in bad_mcp), bad_mcp

    # 5. ADR-0005 OSI risk matrix negative controls (A582 P2-E): bogus/unverified pins MUST fail.
    upstream_map = tomllib.loads((REPO_ROOT / "upstream-map.toml").read_text(encoding="utf-8"))
    ql_ver = _load_quantlib_manifest_version()
    adr0005_text = (REPO_ROOT / "docs" / "adr" / "ADR-0005.md").read_text(encoding="utf-8")
    assert (
        _audit_adr0005_osi_risk_matrix(
            adr0005_text.splitlines(), lock_vers, len(upstream_map["files"]), ql_ver
        )
        == []
    )
    for bad_text, expected_substr in (
        (
            adr0005_text.replace(
                "Absent from `uv.lock` and `pyproject.toml` "
                "(external rejected reference only; unverified offline)",
                "`aiolimiter==99.99.99` (absent from `uv.lock`)",
            ),
            "uninstalled candidate asserts exact pin",
        ),
        (
            adr0005_text.replace("`pyrate-limiter==4.5.1`", "`pyrate-limiter==99.99.99`"),
            "pyrate-limiter adr=99.99.99",
        ),
        (
            adr0005_text.replace(
                f"`{ql_ver}` watch-gated in `SOTA_STARRED_AND_BEYOND_MANIFEST.json:2080-2085`",
                "PyPI latest 99.99.99",
            ),
            "unverified latest claim",
        ),
        (
            adr0005_text.replace("`nautilus-trader==2.0.0rc11`", "`nautilus-trader==9.9.9`"),
            "nautilus-trader adr=9.9.9",
        ),
        # A582 P2-E distribution binding: substituting an unrelated locked package (mapie==1.6.0)
        # into the PyrateLimiter, skfolio, or companion stack rows MUST fail closed!
        (
            adr0005_text.replace("`pyrate-limiter==4.5.1`", "`mapie==1.6.0`"),
            "PyrateLimiter wrong distribution 'mapie' (expected 'pyrate-limiter')",
        ),
        (
            adr0005_text.replace("`skfolio==1.18.0`", "`mapie==1.6.0`"),
            "skfolio wrong distribution 'mapie' (expected 'skfolio')",
        ),
        (
            adr0005_text.replace("`z3-solver==5.5.0.0`", "`mapie==1.6.0`"),
            "Z3Prover/z3 wrong distribution 'mapie' (expected 'z3-solver')",
        ),
        (
            adr0005_text.replace("`crosshair-tool==0.0.114`", "`crosshair-tool==99.99.99`"),
            "crosshair-tool adr=99.99.99",
        ),
    ):
        matrix_errs = _audit_adr0005_osi_risk_matrix(
            bad_text.splitlines(), lock_vers, len(upstream_map["files"]), ql_ver
        )
        assert any(expected_substr in err for err in matrix_errs), (expected_substr, matrix_errs)


def test_adr_pin_tables_do_not_truncate_on_leading_indentation(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P2-1: leading spaces on a table row must never hide that row or later rows."""
    declared_specs = {"skchange>=0.18.0", "shapiq>=1.8.0", "doubleml>=0.11.4"}
    lock_vers = {"skchange": {"0.18.0"}, "shapiq": {"1.9.0"}, "doubleml": {"0.11.4"}}

    # 1. Leading space on row 1 must not hide stale doubleml on unindented row 2.
    indented_before_stale = [
        _ADR_CANONICAL_EVIDENCE_HEADER,
        "|---|---|---|---|---|---|---|",
        " | `skchange` (`NorskRegnesentral/skchange`) | `0.18.0` "
        "| `uv.lock`; `pyproject.toml` `research` group (`skchange>=0.18.0`) | e | a | f | v |",
        "| `doubleml` | `0.11.5` "
        "| `uv.lock`; `pyproject.toml` `research` group (`doubleml>=0.11.4`) | e | a | f | v |",
    ]
    _s, _v, _p, mismatches = _audit_adr_pin_table_lines(
        "ADR-0028.md", indented_before_stale, declared_specs, lock_vers
    )
    assert any("doubleml adr=0.11.5" in m for m in mismatches), mismatches

    # 2. Leading space on a stale row itself must still be caught.
    indented_stale = [
        _ADR_CANONICAL_EVIDENCE_HEADER,
        "|---|---|---|---|---|---|---|",
        " | `shapiq` (`mmschlk/shapiq`) | `1.8.0` "
        "| `uv.lock`; `pyproject.toml` `research` group (`shapiq>=1.8.0`) | e | a | f | v |",
    ]
    _s, _v, _p, stale_indented = _audit_adr_pin_table_lines(
        "ADR-0028.md", indented_stale, declared_specs, lock_vers
    )
    assert any("shapiq adr=1.8.0" in m for m in stale_indented), stale_indented

    # 3. 7-column structure check must also keep scanning past an indented row.
    adr_dir = tmp_path / "docs" / "adr"
    shutil.copytree(REPO_ROOT / "docs" / "adr", adr_dir)
    adr_28 = adr_dir / "ADR-0028.md"
    lines = adr_28.read_text(encoding="utf-8").splitlines()
    hdr = lines.index(_ADR_CANONICAL_EVIDENCE_HEADER)
    # Indent skchange row (offset +4 from header) and break cell count on a later row.
    lines[hdr + 4] = " " + lines[hdr + 4]
    lines[hdr + 6] = "| `doubleml` | `0.11.4` | `uv.lock` | e | a | f |"
    adr_28.write_text("\n".join(lines) + "\n", encoding="utf-8")
    monkeypatch.setattr(sys.modules[__name__], "REPO_ROOT", tmp_path)
    with pytest.raises(AssertionError, match=r"expected 7 non-empty cells"):
        test_all_adrs_carry_7col_pinned_upstream_evidence_tables()


def test_adr_pin_tables_keep_pyproject_version_check_without_uv_lock_citation() -> None:
    """P2-2: omitting uv.lock from a pyproject-cited row must not suppress locked pin checks."""
    declared_specs = {"sqlglot>=30.35.0"}
    lock_vers = {"sqlglot": {"30.38.0"}}

    # Reviewer mutation on ADR-0003.md:127: remove `uv.lock` citation and set stale 30.35.0.
    omitted_lock_row = [
        _ADR_CANONICAL_EVIDENCE_HEADER,
        "|---|---|---|---|---|---|---|",
        "| `sqlglot` | `30.35.0` "
        "| `pyproject.toml` `research` group (`sqlglot>=30.35.0`) | e | a | f | v |",
    ]
    _s, _v, _p, mismatches = _audit_adr_pin_table_lines(
        "ADR-0003.md", omitted_lock_row, declared_specs, lock_vers
    )
    assert any("sqlglot adr=30.35.0" in m for m in mismatches), mismatches

    # Explicit exclusion (`outside uv.lock`) must remain excluded.
    excluded_row = [
        _ADR_CANONICAL_EVIDENCE_HEADER,
        "|---|---|---|---|---|---|---|",
        "| `aideml` | `0.2.2` (isolated Docker sandbox) "
        "| `docker/Dockerfile.sandbox` (`aideml==0.2.2`, outside `uv.lock`) | e | a | f | v |",
    ]
    _s, _v, _p, excl_mismatches = _audit_adr_pin_table_lines(
        "ADR-0018.md", excluded_row, declared_specs, lock_vers
    )
    assert not excl_mismatches, excl_mismatches


def test_adr_pin_tables_reject_unknown_or_misspelled_packages_and_allow_mixed_sources() -> None:
    """P2-3: unknown/misspelled names must fail closed while mixed-source rows stay explicit."""
    declared_specs = {
        "sqlglot>=30.35.0",
        "shap>=0.54.0",
        "shapiq>=1.8.0",
        "allure-pytest==2.16.2",
    }
    lock_vers = {
        "sqlglot": {"30.38.0"},
        "shap": {"0.54.1"},
        "shapiq": {"1.9.0"},
        "allure-pytest": {"2.16.2"},
    }

    # 1. Misspelled single package (`sqlglott`) with stale version and valid pyproject spec.
    bad_single = [
        _ADR_CANONICAL_EVIDENCE_HEADER,
        "|---|---|---|---|---|---|---|",
        "| `sqlglott` (`tobymao/sqlglot`) | `30.35.0` "
        "| `uv.lock`; `pyproject.toml` `research` group (`sqlglot>=30.35.0`) | e | a | f | v |",
    ]
    _s, _v, _p, single_mismatches = _audit_adr_pin_table_lines(
        "ADR-0028.md", bad_single, declared_specs, lock_vers
    )
    assert single_mismatches, "Misspelled sqlglott row must fail closed"
    assert any("sqlglott" in m or "sqlglot" in m for m in single_mismatches), single_mismatches

    # 2. Misspelled positional second package (`shapiqq`) with stale version.
    bad_positional = [
        _ADR_CANONICAL_EVIDENCE_HEADER,
        "|---|---|---|---|---|---|---|",
        "| `shap` + `shapiqq` | `0.54.1` / `1.8.0` "
        "| `uv.lock`; `pyproject.toml` `research` group (`shap>=0.54.0`), (`shapiq>=1.8.0`) "
        "| e | a | f | v |",
    ]
    _s, _v, _p, pos_mismatches = _audit_adr_pin_table_lines(
        "ADR-0018.md", bad_positional, declared_specs, lock_vers
    )
    assert pos_mismatches, "Misspelled positional shapiqq row must fail closed"
    assert any("shapiqq" in m or "shapiq" in m for m in pos_mismatches), pos_mismatches

    # 3. Misspelled labeled second package without inline pyproject spec must still fail closed.
    bad_labeled = [
        _ADR_CANONICAL_EVIDENCE_HEADER,
        "|---|---|---|---|---|---|---|",
        "| `shap` + `shapiqq` | shap `0.54.1` / shapiqq `1.8.0` "
        "| `uv.lock`; `pyproject.toml` `research` group | e | a | f | v |",
    ]
    _s, _v, _p, labeled_mismatches = _audit_adr_pin_table_lines(
        "ADR-0021.md", bad_labeled, declared_specs, lock_vers
    )
    assert labeled_mismatches, "Misspelled labeled shapiqq row must fail closed"

    # 4. Mixed-source npx Allure CLI + allure-pytest passes when valid and fails when misspelled.
    good_mixed = [
        _ADR_CANONICAL_EVIDENCE_HEADER,
        "|---|---|---|---|---|---|---|",
        "| Allure Report 3 (`allure-framework/allure3`) + `allure-pytest` "
        "| `allure@3.33.0` (`npx`) / `allure-pytest` `2.16.2` "
        "| `justfile`; `uv.lock`; `pyproject.toml` `test-reports` group (`allure-pytest==2.16.2`) "
        "| e | a | f | v |",
    ]
    _s, _v, good_pairs, good_mismatches = _audit_adr_pin_table_lines(
        "ADR-0018.md", good_mixed, declared_specs, lock_vers
    )
    assert not good_mismatches, good_mismatches
    assert good_pairs == [("allure-pytest", "2.16.2")]

    bad_mixed = [
        _ADR_CANONICAL_EVIDENCE_HEADER,
        "|---|---|---|---|---|---|---|",
        "| Allure Report 3 + `allure-pytestt` "
        "| allure `3.33.0` (npx) / allure-pytestt `2.16.2` "
        "| `justfile` (`test-report`); `pyproject.toml` `test-reports` group; `uv.lock` "
        "| e | a | f | v |",
    ]
    _s, _v, _p, bad_mixed_mismatches = _audit_adr_pin_table_lines(
        "ADR-0021.md", bad_mixed, declared_specs, lock_vers
    )
    assert bad_mixed_mismatches, "Misspelled allure-pytestt in mixed-source row must fail closed"


def test_all_adrs_carry_7col_pinned_upstream_evidence_tables() -> None:
    """Every ADR (accepted and superseded) must carry a well-formed 7-column evidence table."""
    adr_paths = sorted((REPO_ROOT / "docs" / "adr").glob("ADR-*.md"))
    assert len(adr_paths) >= 31, f"Expected >= 31 ADRs, found {len(adr_paths)}"

    issues: list[str] = []
    total_rows = 0
    for adr_path in adr_paths:
        lines = adr_path.read_text(encoding="utf-8").splitlines()
        table = _iter_adr_canonical_table_rows(lines)
        if table is None:
            issues.append(f"{adr_path.name}: missing canonical 7-column evidence table header")
            continue
        idx, parsed_rows = table
        if idx + 1 >= len(lines) or not lines[idx + 1].lstrip(" \t").startswith("|---"):
            issues.append(f"{adr_path.name}: missing markdown separator row after 7-column header")
            continue
        rows = 0
        for offset, cells in parsed_rows:
            if len(cells) != 7 or any(not c for c in cells):
                issues.append(
                    f"{adr_path.name}:{offset}: expected 7 non-empty cells, got {len(cells)}"
                )
            rows += 1
        if rows < 1:
            issues.append(f"{adr_path.name}: canonical 7-column evidence table has 0 data rows")
        total_rows += rows

    assert total_rows >= 300, f"Expected >= 300 pinned-upstream evidence rows, got {total_rows}"
    assert not issues, "ADR 7-column evidence table saturation failure:\n" + "\n".join(issues)


def test_sync_manifest_collect_files_excludes_ephemeral_omx_and_omc_state(
    tmp_path: pathlib.Path,
) -> None:
    """Ephemeral .omx/ and .omc/ session trees must never enter ARCHITECTURE_MANIFEST.json."""
    from scripts.sync_manifest import _collect_repository_files

    (tmp_path / "AGENTS.md").write_text("# test\n", encoding="utf-8")
    (tmp_path / ".omx" / "state").mkdir(parents=True)
    (tmp_path / ".omx" / "state" / "session.json").write_text("{}", encoding="utf-8")
    (tmp_path / ".omc" / "logs").mkdir(parents=True)
    (tmp_path / ".omc" / "logs" / "run.log").write_text("ok\n", encoding="utf-8")

    collected = _collect_repository_files(tmp_path)
    assert "AGENTS.md" in collected
    assert not any(p.startswith((".omx/", ".omc/")) for p in collected)


def test_wave11_adr0038_and_sota_tv_ecosystem_convergence_metadata() -> None:
    """Verify ADR-0038 and SOTA_STARRED_AND_BEYOND_MANIFEST Wave 11 TV convergence fields."""
    from scripts.sync_manifest import validate_adr_frontmatter_and_sections

    adrs = validate_adr_frontmatter_and_sections(REPO_ROOT)
    notes = (REPO_ROOT / "upstream-map.toml").read_text().splitlines()
    for retired in (
        "post_alert_sota_cockpit.py",
        "tv_indicator_layout_manifest.py",
        "cv_e2e_verifier.py",
    ):
        assert any(
            line.startswith("#") and "2026-12-20" in line and retired in line for line in notes
        )
    assert "ADR-0038" in adrs
    fm, _body = adrs["ADR-0038"]
    assert fm.status == "accepted"

    sota = json.loads(
        (REPO_ROOT / "SOTA_STARRED_AND_BEYOND_MANIFEST.json").read_text(encoding="utf-8")
    )
    w11 = sota["tv_ecosystem_convergence_wave11"]
    assert w11["authoritative_adr"] == "ADR-0038"
    assert w11["nautilus_engine_mcp_tools_count"] == 11
    assert w11["openbb_backend_widgets_count"] == 24
    assert w11["pinescript_mcp_pypi_pin"] == "pinescript-mcp==0.7.7"
    assert w11["zero_cdp_9223"] is True
    assert w11["zero_tou_scrapers"] is True
    assert w11["live_execution_enabled"] is False


def test_wave12_adr0039_and_sota_decisive_engine_metadata() -> None:
    """Verify ADR-0039 and SOTA_STARRED_AND_BEYOND_MANIFEST Wave 12 decisive metadata."""
    from scripts.sync_manifest import validate_adr_frontmatter_and_sections

    adrs = validate_adr_frontmatter_and_sections(REPO_ROOT)
    assert "ADR-0039" in adrs
    fm, _body = adrs["ADR-0039"]
    assert fm.status == "accepted"

    sota = json.loads(
        (REPO_ROOT / "SOTA_STARRED_AND_BEYOND_MANIFEST.json").read_text(encoding="utf-8")
    )
    w12 = sota["decisive_mtf_quality_engine_wave12"]
    assert w12["authoritative_adr"] == "ADR-0039"
    assert w12["nautilus_engine_mcp_tools_count"] == 11
    assert w12["openbb_backend_widgets_count"] == 24
    assert w12["pinescript_mcp_pypi_pin"] == "pinescript-mcp==0.7.7"
    assert w12["live_fail_closed_defaults"]["live_execution_enabled_default"] is False
    assert w12["live_fail_closed_defaults"]["live_dynamic_confidence_sizing_code_default"] is False
    assert w12["live_fail_closed_defaults"]["tier3_live_hard_qty_cap"] == 1
    assert w12["zero_cdp_9223"] is True
    assert w12["zero_tou_scrapers"] is True
    assert w12["semi_auto_confirmed"] is False


def test_wave13_adr0044_and_sota_grand_ranking_metadata() -> None:
    """Verify ADR-0044 and SOTA_STARRED_AND_BEYOND_MANIFEST Wave 13 Grand Ranking metadata."""
    from scripts.sync_manifest import validate_adr_frontmatter_and_sections

    adrs = validate_adr_frontmatter_and_sections(REPO_ROOT)
    assert "ADR-0044" in adrs
    fm, _body = adrs["ADR-0044"]
    assert fm.status == "accepted"

    sota = json.loads(
        (REPO_ROOT / "SOTA_STARRED_AND_BEYOND_MANIFEST.json").read_text(encoding="utf-8")
    )
    w13 = sota["grand_market_ranking_reversal_tv_sync_wave13"]
    assert w13["authoritative_adr"] == "ADR-0044"
    assert w13["grand_market_ranking_schema"] == "tier0.grand-market-ranking.v1"
    assert w13["tv_grand_rank_alerts_schema"] == "tier0.tv-grand-rank-alerts.v1"
    assert w13["prewall_playback_study"]["cutoff_iso"] == "2026-10-15"
    assert (
        w13["prewall_playback_study"]["six_gate_cpcv_verdict_standalone_climax_entries"]
        == "DISCARD"
    )
    assert w13["prewall_playback_study"]["nvda_postwall_diagnostic"]["observational_only"] is True
    assert (
        w13["prewall_playback_study"]["nvda_postwall_diagnostic"]["excluded_from_calibration"]
        is True
    )
    assert w13["nautilus_engine_mcp_tools_count"] == 11
    assert w13["pinescript_mcp_pypi_pin"] == "pinescript-mcp==0.7.7"
    assert w13["wave3_mega_trend_and_dual_lists"]["reto_early_rocket_thin_adv20_tier3_cap"] is True
    assert w13["wave3_mega_trend_and_dual_lists"]["exit_reserve_rpm_min"] == 100
    assert w13["paper_only"] is True
    assert w13["live_execution_enabled"] is False
    assert w13["semi_auto_confirmed"] is False
    assert w13["qty"] == 1
    assert w13["unprotected_shares_count"] == 0
    assert w13["zero_cdp_9223"] is True
    assert w13["zero_tou_scrapers"] is True


def test_finos_skill_local_adaptation_and_retention_boundaries() -> None:
    """Verify FINOS local-adaptation metadata, <=1024 descriptions, and retained skills."""
    from scripts.sync_manifest import (
        SKILL_DESCRIPTION_MAX_CHARS,
        _parse_skill_frontmatter_and_body,
        verify_skills_lock,
    )

    skills_lock = json.loads((REPO_ROOT / "UPSTREAM_SKILLS_LOCK.json").read_text(encoding="utf-8"))
    verify_skills_lock(REPO_ROOT, skills_lock)

    by_skill = {entry["skill"]: entry for entry in skills_lock["skills"]}
    finos = by_skill["finos-administer-via-cli"]
    assert finos["origin"] == "UPSTREAM_LOCAL_ADAPTATION"
    assert finos["upstream_repo"] == "https://github.com/openbq-org/finos-workspace"
    assert finos["commit_sha"] == "a0047d50d97c8db901eb802a224da890866dafba"
    assert finos["source_rel_path"] == ".agents/skills/administer-via-cli/SKILL.md"

    adaptation = finos["local_adaptation"]
    assert adaptation["kind"] == "frontmatter_only"
    assert adaptation["adapted_fields"] == ["description", "name"]
    assert adaptation["body_preserved"] is True
    assert (
        adaptation["upstream_skill_sha256"]
        == "f22513faacc532fb53efd0c9789d1c83ff8b963a86002ccf3c48839690749fef"
    )
    assert (
        adaptation["upstream_body_sha256"]
        == "e39ae0b791e39bdc69f7419abb91d0a5defaa1364ecace9031484b0ea3f5b485"
    )
    assert adaptation["upstream_description_chars"] == 1170

    fm, body = _parse_skill_frontmatter_and_body(
        REPO_ROOT / ".claude/skills/finos-administer-via-cli/SKILL.md",
        "finos-administer-via-cli",
    )
    desc = str(fm["description"])
    assert len(desc) <= SKILL_DESCRIPTION_MAX_CHARS
    assert adaptation["local_description_chars"] == len(desc)
    assert hashlib.sha256(body.encode("utf-8")).hexdigest() == adaptation["upstream_body_sha256"]

    # Cloudflare security-audit remains pinned and retained at c1c8a8c1.
    sec = by_skill["security-audit"]
    assert sec["origin"] == "UPSTREAM_VERBATIM"
    assert sec["upstream_repo"] == "https://github.com/cloudflare/security-audit-skill"
    assert sec["commit_sha"] == "c1c8a8c1471069fb0e188eeaff69b8e8db6564a8"

    # Cross-client boundary skills remain locked in .claude/skills (zero unsafe consolidation).
    for retained in ("orca-cli", "orchestration", "verification-before-completion"):
        assert retained in by_skill
        assert (REPO_ROOT / ".claude/skills" / retained / "SKILL.md").is_file()


def test_verify_skills_lock_local_adaptation_fail_closed(tmp_path: pathlib.Path) -> None:
    """Ensure verify_skills_lock enforces <=1024 descriptions and truthful adaptation metadata."""
    from scripts.sync_manifest import (
        SKILL_DESCRIPTION_MAX_CHARS,
        _compute_skill_digests,
        compute_skills_lock_sha256,
        verify_skills_lock,
    )

    body = "\n# Upstream Skill Body\n\nPreserved verbatim.\n"
    body_sha = hashlib.sha256(body.encode("utf-8")).hexdigest()
    upstream_raw = f"---\nname: raw-demo\ndescription: {'x' * 1150}\n---\n{body}"
    upstream_sha = hashlib.sha256(upstream_raw.encode("utf-8")).hexdigest()

    def _build_case(
        *,
        description: str = "Shortened compliant description.",
        body_text: str = body,
        origin: str = "UPSTREAM_LOCAL_ADAPTATION",
        commit_sha: str = "a0047d50d97c8db901eb802a224da890866dafba",
        adaptation_override: dict[str, object] | None = None,
        omit_adaptation: bool = False,
    ) -> dict[str, object]:
        skill_dir = tmp_path / ".claude" / "skills" / "demo-skill"
        skill_dir.mkdir(parents=True, exist_ok=True)
        skill_md = skill_dir / "SKILL.md"
        skill_md.write_text(
            f"---\nname: demo-skill\ndescription: '{description}'\n---\n{body_text}",
            encoding="utf-8",
        )
        dir_sha, skill_sha = _compute_skill_digests(skill_dir)
        assert skill_sha is not None
        entry: dict[str, object] = {
            "skill": "demo-skill",
            "origin": origin,
            "upstream_repo": "https://github.com/example/upstream-skills",
            "commit_sha": commit_sha,
            "license": "Apache-2.0",
            "source_rel_path": "skills/raw-demo/SKILL.md",
            "keywords": ["demo"],
            "skill_sha256": skill_sha,
            "dir_sha256": dir_sha,
        }
        if not omit_adaptation:
            adaptation: dict[str, object] = {
                "kind": "frontmatter_only",
                "adapted_fields": ["description", "name"],
                "body_preserved": True,
                "reason": "Shorten description to <=1024 chars.",
                "upstream_skill_sha256": upstream_sha,
                "upstream_body_sha256": body_sha,
                "upstream_description_chars": 1150,
                "local_description_chars": len(description),
            }
            if adaptation_override is not None:
                adaptation.update(adaptation_override)
            entry["local_adaptation"] = adaptation
        skills = [entry]
        return {
            "schema": "tier0.upstream-skills-lock.v1",
            "skills_count": 1,
            "skills": skills,
            "lock_sha256": compute_skills_lock_sha256(skills),
        }

    # Valid local adaptation passes.
    verify_skills_lock(tmp_path, _build_case())

    # Description exceeding 1024 chars fails closed.
    overlong = "a" * (SKILL_DESCRIPTION_MAX_CHARS + 1)
    with pytest.raises(ValueError, match="exceeds 1024 chars"):
        verify_skills_lock(tmp_path, _build_case(description=overlong))

    # UPSTREAM_LOCAL_ADAPTATION without local_adaptation metadata fails closed.
    with pytest.raises(ValueError, match="requires local_adaptation object"):
        verify_skills_lock(tmp_path, _build_case(omit_adaptation=True))

    # UPSTREAM_VERBATIM carrying local_adaptation metadata fails closed.
    with pytest.raises(ValueError, match="only permitted for UPSTREAM_LOCAL_ADAPTATION"):
        verify_skills_lock(tmp_path, _build_case(origin="UPSTREAM_VERBATIM"))

    # Drifted markdown body fails closed even when skill/dir/lock digests are recomputed.
    with pytest.raises(ValueError, match="local_adaptation body drift"):
        verify_skills_lock(tmp_path, _build_case(body_text=body + "\nExtra line.\n"))

    # Falsified local_description_chars fails closed.
    with pytest.raises(ValueError, match="local_description_chars mismatch"):
        verify_skills_lock(
            tmp_path,
            _build_case(adaptation_override={"local_description_chars": 1}),
        )

    # Disallowed adapted_fields fails closed.
    with pytest.raises(ValueError, match="Invalid local_adaptation.adapted_fields"):
        verify_skills_lock(tmp_path, _build_case(adaptation_override={"adapted_fields": ["body"]}))

    # body_preserved=False fails closed.
    with pytest.raises(ValueError, match="body_preserved must be true"):
        verify_skills_lock(tmp_path, _build_case(adaptation_override={"body_preserved": False}))

    # Identical upstream_skill_sha256 and adapted skill_sha256 fails closed.
    case_same = _build_case()
    skills_list = case_same["skills"]
    assert isinstance(skills_list, list)
    first_skill = skills_list[0]
    assert isinstance(first_skill, dict)
    same_skill_sha = first_skill["skill_sha256"]
    with pytest.raises(ValueError, match="must differ from adapted skill_sha256"):
        verify_skills_lock(
            tmp_path,
            _build_case(adaptation_override={"upstream_skill_sha256": same_skill_sha}),
        )

    # Non-pinned local commit_sha under UPSTREAM_LOCAL_ADAPTATION fails closed.
    with pytest.raises(ValueError, match="requires pinned upstream provenance"):
        verify_skills_lock(tmp_path, _build_case(commit_sha="local"))

    # Unsupported origin fails closed.
    with pytest.raises(ValueError, match="Unsupported origin"):
        verify_skills_lock(tmp_path, _build_case(origin="FORGED_ORIGIN", omit_adaptation=True))


def test_tradermonty_skills_markdown_only_quarantine_issue_778(tmp_path: pathlib.Path) -> None:
    """D2A-03: tradermonty skills stay verbatim markdown-only, non-executable, and unreferenced."""
    import re
    import stat

    from scripts.sync_manifest import (
        QUARANTINED_NON_EXEC_SKILL_REPOS,
        _compute_skill_digests,
        compute_skills_lock_sha256,
        verify_skills_lock,
    )

    skills_lock = json.loads((REPO_ROOT / "UPSTREAM_SKILLS_LOCK.json").read_text(encoding="utf-8"))
    skills_dir = REPO_ROOT / ".claude" / "skills"
    assert not (skills_dir / "__init__.py").exists()

    tm_entries = [
        entry
        for entry in skills_lock["skills"]
        if entry.get("upstream_repo") in QUARANTINED_NON_EXEC_SKILL_REPOS
    ]
    assert len(tm_entries) == 20
    py_count = 0
    for entry in tm_entries:
        assert entry["origin"] == "UPSTREAM_VERBATIM"
        skill_dir = skills_dir / entry["skill"]
        assert skill_dir.is_dir()
        for script_path in skill_dir.rglob("*.py"):
            py_count += 1
            assert stat.S_IMODE(script_path.stat().st_mode) & 0o111 == 0, (
                f"Executable bit set on quarantined skill script: {script_path}"
            )
    assert py_count == 274

    # Zero runtime/script/workflow/config execution references to vendored skill scripts.
    bad_ref_re = re.compile(
        r"\.claude/skills/[^\s\"'`]+\.(?:py|sh|bash|zsh|js|mjs|cjs|rb|pl|ps1)\b"
    )
    scan_targets = [
        *(REPO_ROOT / "src").rglob("*.py"),
        *(REPO_ROOT / "scripts").rglob("*"),
        *(REPO_ROOT / "evals").rglob("*.py"),
        *(REPO_ROOT / ".github" / "workflows").rglob("*.yml"),
        REPO_ROOT / "justfile",
        REPO_ROOT / "pyproject.toml",
    ]
    for path in scan_targets:
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        assert bad_ref_re.search(text) is None, f"Quarantined skill script reference in {path}"

    pyproject_text = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert ".claude/skills" in pyproject_text

    # Fail-closed synthetic check 1: executable script under quarantined repo raises ValueError.
    q_dir = tmp_path / ".claude" / "skills" / "demo-tm-skill"
    (q_dir / "scripts").mkdir(parents=True)
    (q_dir / "SKILL.md").write_text(
        "---\nname: demo-tm-skill\ndescription: 'Quarantined doc-only skill.'\n---\n\n# Demo\n",
        encoding="utf-8",
    )
    bad_script = q_dir / "scripts" / "leak.py"
    bad_script.write_text("print('never run')\n", encoding="utf-8")
    bad_script.chmod(0o644)
    dir_sha, skill_sha = _compute_skill_digests(q_dir)
    assert skill_sha is not None
    skills = [
        {
            "skill": "demo-tm-skill",
            "origin": "UPSTREAM_VERBATIM",
            "upstream_repo": "https://github.com/tradermonty/claude-trading-skills",
            "commit_sha": "a" * 40,
            "license": "MIT",
            "source_rel_path": "skills/demo-tm-skill/SKILL.md",
            "keywords": ["demo"],
            "skill_sha256": skill_sha,
            "dir_sha256": dir_sha,
        }
    ]
    lock_doc = {
        "schema": "tier0.upstream-skills-lock.v1",
        "skills_count": 1,
        "skills": skills,
        "lock_sha256": compute_skills_lock_sha256(skills),
    }
    verify_skills_lock(tmp_path, lock_doc)

    bad_script.chmod(0o755)
    with pytest.raises(ValueError, match="Quarantine violation.*Issue #778.*execute bits"):
        verify_skills_lock(tmp_path, lock_doc)
    bad_script.chmod(0o644)

    # Fail-closed synthetic check 2: .claude/skills/__init__.py is refused.
    init_py = tmp_path / ".claude" / "skills" / "__init__.py"
    init_py.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="Quarantine violation.*__init__.py"):
        verify_skills_lock(tmp_path, lock_doc)
