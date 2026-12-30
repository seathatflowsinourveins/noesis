"""Wave 16 contract tests: REVIEW.md, cross-CLI parity and AGY Mac parity."""

from __future__ import annotations

import copy
import hashlib
import json
import pathlib
import re
import tomllib
from datetime import UTC, date, datetime
from decimal import Decimal

import pytest
from scripts import run_multi_runtime_convergence as conv_mod
from scripts import sync_manifest as sync_mod

from tier0_sota.live.ibkr_submitter import resolve_ibkr_session_order_contract
from tier0_sota.live.paper_farm import evaluate_pretrade_ssr_short_entry, is_row_ssr_active
from tier0_sota.live.scanner import next_xnys_trading_day

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent

_STALE_CI_GEMINI_GUIDE_RE = re.compile(
    r"\bci\s+gemini\s+jobs?\s+"
    r"(?:(?:now|explicitly|automatically|always|still|also|already)\s+)*"
    r"(?:include|load|read)s?\b[^.!?\n]*?(?:review\.md|context\.filename|the\s+guide)",
    re.IGNORECASE,
)
_BLANKET_CLAUDE_FABLE_CAP_RE = re.compile(
    r"\b(?:total|all)\s+claude\s+(?:usage|models?)\b[^.!?;,\n]*?"
    r"(?:<=|≤|50%|weekly\s+fable\s+budget)",
    re.IGNORECASE,
)
_CLAUSE_SPLIT_RE = re.compile(r"[,;]|\b(?:and|but|while)\b", re.IGNORECASE)
_EXCEED_CAP_RE = re.compile(r"\b(?:exceed|surpass|breach|cross|go\s+over)\w*\b", re.IGNORECASE)
_DIRECT_CAP_DENIAL_RE = re.compile(
    r"\b(?:do\s+not|does\s+not|don't|doesn't|never|not|no\s+longer)\s+"
    r"(?:keep|cap|limit|restrict|impose|enforce|apply|hold|bound)\w*\b",
    re.IGNORECASE,
)


def _parse_operative_markdown_sections(markdown_text: str) -> dict[str, str]:
    """Strip HTML comments and fenced code blocks, then map heading titles to operative prose."""
    without_comments = re.sub(r"<!--.*?-->", "", markdown_text, flags=re.DOTALL)
    sections: dict[str, list[str]] = {"": []}
    current_heading = ""
    active_fence_char: str | None = None
    active_fence_len = 0

    for raw_line in without_comments.splitlines():
        stripped = raw_line.lstrip()
        fence_match = re.match(r"^(`{3,}|~{3,})", stripped)
        if fence_match:
            marker = fence_match.group(1)
            if active_fence_char is None:
                active_fence_char = marker[0]
                active_fence_len = len(marker)
            elif marker[0] == active_fence_char and len(marker) >= active_fence_len:
                active_fence_char = None
                active_fence_len = 0
            continue
        if active_fence_char is not None:
            continue
        heading_match = re.match(r"^(#{1,6})\s+(.*)$", raw_line.strip())
        if heading_match:
            current_heading = heading_match.group(2).strip()
            sections.setdefault(current_heading, []).append(current_heading)
            continue
        sections.setdefault(current_heading, []).append(raw_line)
    return {heading: "\n".join(lines) for heading, lines in sections.items()}


def _assert_review_md_sections(markdown_text: str, risk_sha: str) -> None:
    """Validate REVIEW.md clauses strictly inside operative prose of their expected sections."""
    sections = _parse_operative_markdown_sections(markdown_text)

    def _find_section(substr: str) -> str:
        matches = [body for heading, body in sections.items() if substr in heading]
        assert matches, f"Missing operative Markdown section matching {substr!r}"
        return "\n".join(matches)

    full_operative = "\n".join(sections.values())
    assert "Fable/Max" not in full_operative, "Overbroad Fable/Max cap must stay absent"
    assert "guardian_approval = true" not in full_operative, (
        "Misleading guardian_approval no-op claim must stay absent"
    )
    unwrapped_operative = re.sub(r"(?<!\n)\n(?!\n|\s*(?:[-*+]|\d+\.)\s)", " ", full_operative)
    normalized_operative = re.sub(r"[*_`]", "", unwrapped_operative)
    assert not _STALE_CI_GEMINI_GUIDE_RE.search(normalized_operative), (
        "Retired CI Gemini REVIEW.md inclusion claim must stay absent"
    )
    for sentence in re.split(r"[\n.!?]+", normalized_operative):
        for match in _BLANKET_CLAUDE_FABLE_CAP_RE.finditer(sentence):
            local_prefix = _CLAUSE_SPLIT_RE.split(sentence[: match.start()])[-1]
            if _EXCEED_CAP_RE.search(match.group(0)) or not _DIRECT_CAP_DENIAL_RE.search(
                local_prefix
            ):
                raise AssertionError(
                    f"Overbroad active blanket Claude cap in operative prose: {sentence.strip()!r}"
                )

    section_requirements: tuple[tuple[str, tuple[str, ...]], ...] = (
        (
            "Review State Separation & Hosted Base-Branch Semantics",
            (
                "(a) Guide Presence",
                "(b) Proven Per-Runtime Application",
                "(c) Independent Final-Commit Verdict",
                "(d) GitHub Submission",
                "base/default branch",
                "exact final head SHA",
                "Orca",
                ".gemini/settings.json",
                '["AGENTS.md", "GEMINI.md"]',
            ),
        ),
        (
            "Severity & Merge Policy",
            (
                "--squash --delete-branch",
                ".github/rulesets/protect-main.json",
                "required_approving_review_count: 0",
            ),
        ),
        (
            "1. Immutable Risk Kernel",
            (
                risk_sha,
                'LIVE_EXECUTION_ENABLED="false"',
                "4001",
                "7496",
                "8798",
                "8796",
                "MAC_BROKER_PORTS=0",
            ),
        ),
        (
            "2. SEC Reg SHO Rule 201 SSR",
            ("Reg SHO Rule 201", "T -> T+1", "Rule 612"),
        ),
        (
            "3. IBKR Post-Dec-6",
            ("SMART", "outsideRth=True"),
        ),
        (
            "4. Causality, Pre-Wall PIT",
            (
                "Sim == Paper == Live",
                "<= 2026-10-01",
                'STRICT_FIT_CUTOFF_ISO = "2026-10-01"',
                "2026-10-02..2026-10-15",
                "WALL_TRADE_DATE",
                "ADR-0041",
                "1,000 RPM",
                "LIVE_ORDER_LIMIT_OF_RECORD = 200",
                "CONSERVATIVE_200",
            ),
        ),
        (
            "5. Zero Self-Invention",
            (
                "31/31",
                "ast-grep",
                "0` custom repository runtime hooks",
                "TradingView Display-Only Boundary",
                "order-ineligible",
                "stage_semi_auto_order_preset",
                "semi_auto_confirmed=False",
                "--read-only",
                ".claude/mcp-lanes/tv.mcp.json",
                ".claude/skills/__init__.py",
                "excludeTools",
            ),
        ),
        (
            "6. Supply-Chain, GitHub Actions CI",
            (
                "Orca",
                "REVIEW.md",
                "zizmor --strict-collection --offline --persona=pedantic",
                "gitleaks",
            ),
        ),
        (
            "7. Owner Rule #4 Dual-Workhorse Routing",
            (
                "Gemini 4 Neon",
                "GPT-6.3-Astra",
                "Fable alone",
                "no Fable is permitted in Sentinel",
                "<= 50%",
                "claude --bare",
            ),
        ),
        (
            "Historical Catch Checklist",
            ("#403", "#408"),
        ),
    )
    for heading_key, required_clauses in section_requirements:
        body = _find_section(heading_key)
        for clause in required_clauses:
            assert clause in body, (
                f"REVIEW.md section {heading_key!r} missing operative clause: {clause!r}"
            )


def test_wave16_canonical_review_md_contract() -> None:
    """Repo-root REVIEW.md encodes operative fail-closed invariants and rejects inert text."""
    review_path = REPO_ROOT / "REVIEW.md"
    assert review_path.is_file(), "Missing canonical repo-root REVIEW.md"
    text = review_path.read_text(encoding="utf-8")

    risk_sha = hashlib.sha256(
        (REPO_ROOT / "src" / "tier0_sota" / "risk.py").read_bytes()
    ).hexdigest()
    _assert_review_md_sections(text, risk_sha)
    assert "`stage_semi_auto_order_preset` is absent in every mode" in text

    # Negative controls: HTML-commented, fenced-only, and wrong-section text MUST be rejected.
    with pytest.raises(AssertionError):
        _assert_review_md_sections(
            f"# Code Review Contract\n\nNOTHING BELOW IS A RULE.\n<!--\n{text}\n-->\n",
            risk_sha,
        )
    with pytest.raises(AssertionError):
        _assert_review_md_sections(
            f"# Code Review Contract\n\n```markdown\n{text}\n```\n",
            risk_sha,
        )
    with pytest.raises(AssertionError):
        _assert_review_md_sections(
            "## Unrelated Notes\nFable alone <= 50% no Fable is permitted in Sentinel\n",
            risk_sha,
        )

    # Negative & positive controls for retired CI Gemini claim and blanket Claude/Fable cap.
    retired_ci_gemini_claim = (
        'CI Gemini jobs explicitly include `"REVIEW.md"` in `context.fileName`.'
    )
    for bad_ci_claim in (
        retired_ci_gemini_claim,
        "CI Gemini jobs now explicitly include `REVIEW.md` in `context.fileName` "
        "and load it by default.",
    ):
        with pytest.raises(AssertionError, match="Retired CI Gemini"):
            _assert_review_md_sections(f"{text}\n{bad_ci_claim}\n", risk_sha)
    _assert_review_md_sections(f"{text}\nCI Gemini jobs no longer load the guide.\n", risk_sha)
    _assert_review_md_sections(f"{text}\n<!-- {retired_ci_gemini_claim} -->\n", risk_sha)
    _assert_review_md_sections(
        f"{text}\n```markdown\n{retired_ci_gemini_claim}\n```\n",
        risk_sha,
    )

    old_active_fable_sentence = (
        "Check usage first and keep total Claude usage **<= 50% of the weekly Fable budget**."
    )
    for bad_addition in (
        f"- {old_active_fable_sentence}",
        "Check usage first and keep total Claude usage\n**<= 50% of the weekly Fable budget**.",
        "Do not forget to check usage, and keep total Claude usage "
        "**<= 50% of the weekly Fable budget**.",
        "Do not let total Claude usage exceed 50% of the weekly Fable budget.",
    ):
        with pytest.raises(AssertionError, match="blanket Claude cap"):
            _assert_review_md_sections(f"{text}\n{bad_addition}\n", risk_sha)
    # Direct denial and inert HTML comment/fenced examples must remain allowed.
    for allowed_denial in (
        "- Policy note: this repo does **not** keep total Claude usage "
        "**<= 50% of the weekly Fable budget**; the 50% cap applies to Fable alone.",
        "- Do not limit total Claude usage to 50% of the weekly Fable budget.",
    ):
        _assert_review_md_sections(f"{text}\n{allowed_denial}\n", risk_sha)
    _assert_review_md_sections(f"{text}\n<!-- {old_active_fable_sentence} -->\n", risk_sha)
    _assert_review_md_sections(
        f"{text}\n```markdown\n{old_active_fable_sentence}\n```\n",
        risk_sha,
    )

    arch = json.loads((REPO_ROOT / "ARCHITECTURE_MANIFEST.json").read_text(encoding="utf-8"))
    l9_artifacts = arch["layers"]["L9"]["repo_artifacts"]
    assert "REVIEW.md" in l9_artifacts

    llm_doc = json.loads((REPO_ROOT / "LLM_HARNESS_MANIFEST.json").read_text(encoding="utf-8"))
    selective = llm_doc["sota_model_and_framework_policy"]["multi_model_workhorse_routing"][
        "targeted_selective_usage"
    ]
    assert selective["fable_weekly_utilization_cap_pct"] == 50
    assert selective["fable_in_sentinel_allowed"] is False
    assert "claude_fable_max_utilization_pct" not in selective
    assert "Fable/Max" not in selective["headroom_policy"]
    assert "Fable only" in selective["headroom_policy"]
    assert "no Fable in Sentinel" in selective["headroom_policy"]


def test_wave16_cross_cli_declarative_parity_zero_hooks_and_fail_closed() -> None:
    """All project MCP surfaces keep denying the stager from older releases."""
    root_mcp = json.loads((REPO_ROOT / ".mcp.json").read_text(encoding="utf-8"))
    codex_cfg = tomllib.loads((REPO_ROOT / ".codex" / "config.toml").read_text(encoding="utf-8"))
    gemini_cfg = json.loads((REPO_ROOT / ".gemini" / "settings.json").read_text(encoding="utf-8"))
    claude_cfg = json.loads((REPO_ROOT / ".claude" / "settings.json").read_text(encoding="utf-8"))
    opencode_cfg = json.loads((REPO_ROOT / "opencode.json").read_text(encoding="utf-8"))
    pi_cfg = json.loads((REPO_ROOT / ".pi" / "mcp.json").read_text(encoding="utf-8"))

    # Strict 0-custom-hooks invariant across runtime configs.
    assert "hooks" not in claude_cfg
    assert "hooks" not in gemini_cfg
    assert "hooks" not in codex_cfg
    assert "hooks" not in codex_cfg.get("features", {})

    # Codex normal-speed & sandbox defaults preserved with approvals_reviewer pinned to "user",
    # without misleading guardian_approval no-op enforcement.
    assert codex_cfg["service_tier"] == "default"
    assert codex_cfg["features"]["fast_mode"] is False
    assert codex_cfg["features"]["ultrafast_mode"] is False
    assert codex_cfg["sandbox_mode"] == "workspace-write"
    assert "guardian_approval" not in codex_cfg["features"]
    assert codex_cfg["approvals_reviewer"] == "user"

    # Registry-derived nautilus-engine read-only vs non-read-only tools (zero tool invocations).
    read_only_tools, non_readonly_tools = sync_mod._discover_nautilus_registry_tools(REPO_ROOT)
    assert len(read_only_tools) == 11
    assert not non_readonly_tools

    # All 6 root configs plus all 4 bound lane profiles launch nautilus-engine with --read-only.
    lane_entries = [
        (
            f".claude/mcp-lanes/{lane}.mcp.json",
            json.loads(
                (REPO_ROOT / ".claude" / "mcp-lanes" / f"{lane}.mcp.json").read_text(
                    encoding="utf-8"
                )
            )["mcpServers"]["nautilus-engine"],
            False,
        )
        for lane in ("sim", "paper", "tv", "gate")
    ]
    for label, entry, is_oc in (
        (".mcp.json", root_mcp["mcpServers"]["nautilus-engine"], False),
        (".claude/settings.json", claude_cfg["mcpServers"]["nautilus-engine"], False),
        (".codex/config.toml", codex_cfg["mcp_servers"]["nautilus-engine"], False),
        (".gemini/settings.json", gemini_cfg["mcpServers"]["nautilus-engine"], False),
        ("opencode.json", opencode_cfg["mcp"]["servers"]["nautilus-engine"], True),
        (".pi/mcp.json", pi_cfg["mcpServers"]["nautilus-engine"], False),
        *lane_entries,
    ):
        _cmd, args, _env = sync_mod._normalize_mcp_server_entry(entry, is_opencode=is_oc)
        assert "--read-only" in args, f"{label} missing --read-only on nautilus-engine"

    # Exact 16/16 blocked write/off-node MCP tool parity between Codex and Gemini CLI 0.72.0.
    codex_servers = codex_cfg["mcp_servers"]
    gemini_servers = gemini_cfg["mcpServers"]
    assert (
        set(codex_servers)
        == set(gemini_servers)
        == {
            "codebase-memory",
            "xerj",
            "nautilus-engine",
            "edgartools",
        }
    )
    total_mirrored = 0
    for srv_name in ("codebase-memory", "xerj", "nautilus-engine"):
        codex_blocked = set(codex_servers[srv_name]["disabled_tools"])
        gemini_blocked = set(gemini_servers[srv_name]["excludeTools"])
        assert codex_blocked == gemini_blocked, f"Tool exclusion drift on {srv_name}"
        total_mirrored += len(gemini_blocked)
    assert total_mirrored == 16
    assert set(non_readonly_tools) <= set(gemini_servers["nautilus-engine"]["excludeTools"])
    assert not (set(read_only_tools) & set(gemini_servers["nautilus-engine"]["excludeTools"]))

    # Narrowly scoped native denies on Claude & OpenCode retain all 11 read tools.
    sync_mod._verify_nautilus_stager_surface_parity(
        REPO_ROOT, root_mcp, claude_cfg, codex_cfg, gemini_cfg, opencode_cfg, pi_cfg
    )
    claude_deny = set(claude_cfg["permissions"]["deny"])
    assert "mcp__nautilus-engine__stage_semi_auto_order_preset" in claude_deny
    assert not any(f"mcp__nautilus-engine__{t}" in claude_deny for t in read_only_tools)

    # Negative controls: sync_manifest validators fail closed on hooks or dropped stager blocks.
    sync_mod._verify_codex_project_config(codex_cfg, required_nautilus_disabled=non_readonly_tools)
    sync_mod._verify_gemini_project_config(
        gemini_cfg, required_nautilus_disabled=non_readonly_tools
    )
    with pytest.raises(ValueError, match="hooks"):
        sync_mod._verify_gemini_project_config(gemini_cfg | {"hooks": {"PreToolUse": []}})
    broken_gemini = copy.deepcopy(gemini_cfg)
    broken_gemini["mcpServers"]["nautilus-engine"]["excludeTools"] = []
    with pytest.raises(ValueError, match="stage_semi_auto_order_preset"):
        sync_mod._verify_gemini_project_config(
            broken_gemini, required_nautilus_disabled=non_readonly_tools
        )

    bad_type_gemini = copy.deepcopy(gemini_cfg)
    bad_type_gemini["mcpServers"]["nautilus-engine"]["excludeTools"] = {
        "stage_semi_auto_order_preset": True
    }
    with pytest.raises(ValueError, match=r"list\[str\]"):
        sync_mod._verify_gemini_project_config(bad_type_gemini)

    broken_codex = copy.deepcopy(codex_cfg)
    broken_codex["mcp_servers"]["nautilus-engine"]["disabled_tools"] = []
    with pytest.raises(ValueError, match="stage_semi_auto_order_preset"):
        sync_mod._verify_codex_project_config(
            broken_codex, required_nautilus_disabled=non_readonly_tools
        )

    codex_missing_reviewer = copy.deepcopy(codex_cfg)
    codex_missing_reviewer.pop("approvals_reviewer")
    with pytest.raises(ValueError, match="approvals_reviewer"):
        sync_mod._verify_codex_project_config(
            codex_missing_reviewer, required_nautilus_disabled=non_readonly_tools
        )

    for bad_reviewer in ("auto_review", "guardian_subagent"):
        codex_bad_reviewer = copy.deepcopy(codex_cfg)
        codex_bad_reviewer["approvals_reviewer"] = bad_reviewer
        with pytest.raises(ValueError, match="approvals_reviewer"):
            sync_mod._verify_codex_project_config(
                codex_bad_reviewer, required_nautilus_disabled=non_readonly_tools
            )

    broken_root = copy.deepcopy(root_mcp)
    broken_root["mcpServers"]["nautilus-engine"]["args"] = [
        "run",
        "--no-sync",
        "python",
        "scripts/nautilus_mcp_server.py",
    ]
    with pytest.raises(ValueError, match="--read-only"):
        sync_mod._verify_nautilus_stager_surface_parity(
            REPO_ROOT, broken_root, claude_cfg, codex_cfg, gemini_cfg, opencode_cfg, pi_cfg
        )

    broken_claude = copy.deepcopy(claude_cfg)
    broken_claude["permissions"]["deny"] = [
        r
        for r in broken_claude["permissions"]["deny"]
        if r != "mcp__nautilus-engine__stage_semi_auto_order_preset"
    ]
    with pytest.raises(ValueError, match="stage_semi_auto_order_preset"):
        sync_mod._verify_nautilus_stager_surface_parity(
            REPO_ROOT, root_mcp, broken_claude, codex_cfg, gemini_cfg, opencode_cfg, pi_cfg
        )

    broken_oc = copy.deepcopy(opencode_cfg)
    broken_oc["permissions"] = [
        p
        for p in broken_oc["permissions"]
        if p.get("action") != "nautilus-engine_stage_semi_auto_order_preset"
    ]
    with pytest.raises(ValueError, match="stage_semi_auto_order_preset"):
        sync_mod._verify_nautilus_stager_surface_parity(
            REPO_ROOT, root_mcp, claude_cfg, codex_cfg, gemini_cfg, broken_oc, pi_cfg
        )


def test_wave16_review_md_historical_catch_checklist_live_guards() -> None:
    """Deterministic regression proof backing the #403 and #408 catches documented in REVIEW.md."""
    # #403 catch: zero execute bits in .claude/skills/ + risk.py & alpaca-live denied in settings.
    claude_cfg = json.loads((REPO_ROOT / ".claude" / "settings.json").read_text(encoding="utf-8"))
    deny_rules = set(claude_cfg.get("permissions", {}).get("deny", []))
    assert "Edit(src/tier0_sota/risk.py)" in deny_rules
    assert "mcp__alpaca-live__place_*" in deny_rules
    skills_dir = REPO_ROOT / ".claude" / "skills"
    assert not (skills_dir / "__init__.py").exists()
    for py_file in skills_dir.rglob("*.py"):
        assert (py_file.stat().st_mode & 0o111) == 0, f"Executable skill script: {py_file}"

    # #408 catches: non-session XNYS single-step, Rule 612 $0.9999->$1.00 & off-grid reject,
    # malformed SSR expiry fail-closed, and IBKR post-Dec-6 SMART OVERNIGHT routing.
    assert next_xnys_trading_day(date(2026, 12, 6)) == date(2026, 12, 7)
    assert (
        evaluate_pretrade_ssr_short_entry(
            symbol="SUB1",
            side="SHORT",
            ssr_active=True,
            order_price=Decimal("1.00"),
            best_bid=Decimal("0.9999"),
        ).allowed
        is True
    )
    assert (
        evaluate_pretrade_ssr_short_entry(
            symbol="SUB1",
            side="SHORT",
            ssr_active=True,
            order_price=Decimal("1.011"),
            best_bid=Decimal("1.00"),
        ).allowed
        is False
    )
    assert is_row_ssr_active(
        {"ssr_active_until_date": "2026-12-01bad"},
        symbol="NVDA",
        now_utc=datetime(2026, 12, 7, 15, 0, tzinfo=UTC),
    )
    ovn = resolve_ibkr_session_order_contract(
        "OVERNIGHT", now_utc=datetime(2026, 12, 7, 2, 5, tzinfo=UTC)
    )
    assert ovn.admitted is True and ovn.venue == "SMART" and ovn.outside_rth is True


def test_wave16_probe_agy_cli_parity_direct_neon_and_negative_controls(
    tmp_path: pathlib.Path,
) -> None:
    """Direct Mac 'Gemini 4 Neon (XHigh)' clears AGY parity while unsafe settings still fail."""
    repo_dir = tmp_path / "repo"
    (repo_dir / ".agents").mkdir(parents=True)
    (repo_dir / ".agents" / "skills.json").write_text(
        json.dumps({"entries": [{"path": ".claude/skills"}]}), encoding="utf-8"
    )
    fake_agy = {
        "installed": True,
        "path": "/usr/local/bin/agy",
        "version": "1.5.30",
        "returncode": 0,
    }

    home_good = tmp_path / "mac_good"
    (home_good / ".gemini" / "antigravity-cli").mkdir(parents=True)
    (home_good / ".gemini" / "antigravity-cli" / "settings.json").write_text(
        json.dumps({"model": "Gemini 4 Neon (XHigh)", "enableTerminalSandbox": True}),
        encoding="utf-8",
    )
    good = conv_mod.probe_agy_cli_parity(home_dir=home_good, repo_root=repo_dir, agy_probe=fake_agy)
    assert good["parity_ok"] is True
    assert good["direct_neon_mode"] is True
    assert good["dual_model_distinct"] is None
    assert good["drift"] is None

    # Explicit null on orchestrator or allowNonWorkspaceAccess must fail closed.
    home_nulls = tmp_path / "mac_nulls"
    (home_nulls / ".gemini" / "antigravity-cli").mkdir(parents=True)
    (home_nulls / ".gemini" / "antigravity-cli" / "settings.json").write_text(
        json.dumps(
            {
                "model": "Gemini 4 Neon (XHigh)",
                "enableTerminalSandbox": True,
                "allowNonWorkspaceAccess": None,
                "orchestrator": None,
            }
        ),
        encoding="utf-8",
    )
    bad_nulls = conv_mod.probe_agy_cli_parity(
        home_dir=home_nulls, repo_root=repo_dir, agy_probe=fake_agy
    )
    assert bad_nulls["parity_ok"] is False
    assert bad_nulls["direct_neon_mode"] is False
    assert bad_nulls["allow_non_workspace_ok"] is False
    assert "agy_cli_allow_non_workspace_access_enabled" in str(bad_nulls["drift"])

    home_unsandboxed = tmp_path / "mac_unsandboxed"
    (home_unsandboxed / ".gemini" / "antigravity-cli").mkdir(parents=True)
    (home_unsandboxed / ".gemini" / "antigravity-cli" / "settings.json").write_text(
        json.dumps({"model": "Gemini 4 Neon (XHigh)", "enableTerminalSandbox": False}),
        encoding="utf-8",
    )
    bad_sbx = conv_mod.probe_agy_cli_parity(
        home_dir=home_unsandboxed, repo_root=repo_dir, agy_probe=fake_agy
    )
    assert bad_sbx["parity_ok"] is False
    assert "agy_cli_sandbox_disabled" in str(bad_sbx["drift"])
