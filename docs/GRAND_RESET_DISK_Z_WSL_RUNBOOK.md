# Grand-Reset Runbook: Standalone Zero-Hook Clean Disk-Z, WSL2, Fresh AGY, TradingView, Multi-Runtime & Orca Setup

This runbook executes a **standalone, non-destructive, zero-hook, fail-closed Grand Reset** of the Windows and Disk-Z side of the workstation (for the canonical checkout and the cold archive, see Repository Paths below): archiving superseded Disk-Z clutter, preparing a fresh Antigravity (AGY 2.0) reinstall (preserving official Orca status hooks), initializing clean Disk-Z + WSL2 `Noesis-SOTA`, syncing `6/6` stdio MCP parity (`codebase-memory` and `xerj` direct binaries; `nautilus-engine` and `edgartools` via `uv run --no-sync`) + `.claude/mcp-lanes/*.mcp.json` (`--strict-mcp-config`) + Orca + `46` standalone locked skills (`.agents/skills.json` + zero-copy `~/.gemini/config/skills.json`), bringing up the `15` hosted SOTA portals, syncing TradingView Pine v6 + Paper Farm manifests, and passing all `12/12` gates of the master verifier.

## Repository Paths (Canonical ext4 vs Disk-Z Cold Archive)

- **Canonical active and production repository:** native WSL2 `ext4` `~/noesis` inside `Noesis-SOTA` (the `$TIER0_REPO_ROOT` default; the distro's VHDX is `Z:\WSL\Noesis-SOTA\ext4.vhdx`). The systemd units, `just prod-sync` and the recovery in the [Post-Restart Seamless Resume Playbook](POST_RESTART_RESUME_PLAYBOOK.md) use this checkout.
- **Disk-Z cold archive:** `Z:\noesis` (`/mnt/z/noesis` from WSL2) is the Windows-side checkout this kit was written for (archive stamp `pre_grand_reset_2026-11-25`). It is kept only as a cold archive and is never the active or production tree. The steps below invoke the kit by repository-relative path from the root of the Windows-side checkout that holds it. Each script takes `$RepoRoot` from its own location (`01` and `03` prefer `$env:TIER0_REPO_ROOT` when it names a checkout).

## Safety Boundaries (Fail-Closed)

- **Preserved Shared Data & Secrets (NEVER wiped or overwritten):** `$env:TIER0_DATA_ROOT\prewall-lake`, `$env:TIER0_DATA_ROOT\manifests`, `Z:\sota-cache`, `Z:\WSL`, `Z:\archive`, `~/Documents/upstream/` (`18` pins), and `.env*` secret files (`chmod 600`).
- **Zero Self-Invented Runtime Hooks:** Static & security gates (`ruff`, `ty`, `ast-grep`, `gitleaks`, `z3`, `inspect_ai`) live strictly in upstream `.pre-commit-config.yaml`, `evals/`, and `pytest`/verifier. `.codex/hooks.json` does NOT exist, and `.claude/settings.json`, `.gemini/settings.json`, and `.codex/config.toml` contain zero `"hooks"` blocks.
- **Forbidden Live Broker Endpoints (ALWAYS refused):** `:4001`, `:7496`, `:8798`, `:8796`, and `api.alpaca.markets`. `live_execution_enabled = False`, `paper_only = True`.
- **Forbidden Destructive Host Ops:** Never format/wipe disks or run `wsl --shutdown`.

---

## Step-by-Step Execution Order (`00 -> 01 -> 02 -> 03 -> verify`)

### Step 00: Clean Disk-Z Reset & Fresh Antigravity (AGY) Reinstall

Safe-by-default (`-DryRun` unless `-Execute` is explicitly passed; pass `-ArchiveLegacyDirs <string[]>` only for explicit legacy directories to archive):

```powershell
pwsh -NoProfile -ExecutionPolicy Bypass -File scripts\grand_reset\00_clean_disk_z_and_agy_reset.ps1 -DryRun -CleanAgyReinstall
pwsh -NoProfile -ExecutionPolicy Bypass -File scripts\grand_reset\00_clean_disk_z_and_agy_reset.ps1 -Execute -CleanAgyReinstall
```

What this establishes:
- Archives stray `Z:\tmp_*.diff` files and any operator-specified `-ArchiveLegacyDirs` into `Z:\archive\pre_grand_reset_2026-11-25\` (preserving locked paths safely without force-kills).
- Backs up existing `~/.gemini` configs to `Z:\archive\pre_grand_reset_2026-11-25\gemini_backup\`, writes `~/.gemini/settings.json` directly from `$RepoRoot\.gemini\settings.json` while preserving official upstream Orca status hooks (`~/.orca/agent-hooks/*.cmd`) and filtering out any custom hooks (never altering `~/.gemini/config/hooks.json`), writes zero-copy `~/.gemini/config/skills.json` pointing to `$RepoRoot/.claude/skills` (`.agents/skills.json` at repo root, per [ADR-0022](adr/ADR-0022.md)), and prints fresh Antigravity reinstall + clean workspace open steps (`$RepoRoot`).

### Step 01: Clean Disk-Z Folder Tree & WSL2 `Noesis-SOTA` Bootstrap

```powershell
pwsh -NoProfile -ExecutionPolicy Bypass -File scripts\grand_reset\01_disk_z_and_wsl_setup.ps1 -DryRun
pwsh -NoProfile -ExecutionPolicy Bypass -File scripts\grand_reset\01_disk_z_and_wsl_setup.ps1
```

What this establishes:
- Clean Disk-Z folder tree: `$RepoRoot` (historically the Disk-Z checkout `Z:\noesis`, now a cold archive), `Z:\workspaces`, `Z:\sota-data\{prewall-lake,manifests,mlflow,duckdb,logs}`, `Z:\sota-cache`, `Z:\archive` (with WSL2 `Noesis-SOTA` `ext4` VHDX physically stored on Disk Z at `Z:\WSL\Noesis-SOTA\ext4.vhdx` so Orca SQLite DBs, Unix sockets, and `.venv`/UV caches stay on fast `ext4` while shared repos/worktrees live on `/mnt/z/workspaces`).
- WSL2 `Noesis-SOTA` runtime via `scripts/grand_reset/01_wsl_bootstrap.sh` (`uv`, Python `3.13`, `~/noesis/.venv`, `/mnt/z/workspaces` + `git safe.directory` for `/mnt/z/noesis` and `/mnt/z/workspaces/*`, ext4 `~/.config/environment.d/99-tier0-sota-runtime.conf`, global V1 -> V2 `~/.config/opencode/opencode.json` migration, canonical login `PATH` order `mise/shims` -> `.local/bin` -> `.local/npm-global/bin`, encrypted `fnox` + `age` key `~/.config/fnox/age.txt` with `chmod 600` per [ADR-0023](adr/ADR-0023.md), and removal of legacy `with_lane_env.sh` shims).
- Portable cross-OS (macOS + Linux/WSL2) surgical legacy hook & V1 OpenCode audit/cleaner: `bash scripts/grand_reset/clean_legacy_hooks.sh --dry-run` (default-safe; pass `--apply` to scrub legacy `harness_directive_hook`, `rtk`, and OMC/OMX entries while strictly preserving official `~/.orca/agent-hooks/` status hooks).

### Step 02: Zero-Hook Multi-Runtime Parity (`6/6` Stdio MCP), Standalone Locked Skills & Orca Setup

```powershell
pwsh -NoProfile -ExecutionPolicy Bypass -File scripts\grand_reset\02_runtimes_agy_orca_setup.ps1 -DryRun
pwsh -NoProfile -ExecutionPolicy Bypass -File scripts\grand_reset\02_runtimes_agy_orca_setup.ps1
```

What this establishes:
- Confirms `hooks_zero = True` (no `.codex/hooks.json`, no `"hooks"` keys in `.claude/settings.json`, `.gemini/settings.json`, or `.codex/config.toml`), purges legacy OMC/OMX caches, and surgically scrubs legacy hook commands from user `~/.claude/settings.json` while preserving official `~/.orca/agent-hooks/`.
- Syncs AGY (`~/.gemini/settings.json` preserving official Orca hooks, `~/.gemini/config/mcp_config.json`, zero-copy `~/.gemini/config/skills.json` -> `$RepoRoot/.claude/skills`) + Claude Code (`.claude/agents`, `.claude/commands`, `.claude/mcp-lanes/*.mcp.json`) + Codex + OpenCode wiring strictly the 4 vetted native MCPs (`codebase-memory`, `xerj`, `nautilus-engine`, `edgartools`).
- Syncs the `46` standalone locked skills strictly from `$RepoRoot\.claude\skills\` to Claude and Codex (while AGY discovers them zero-copy via `.agents/skills.json` and `~/.gemini/config/skills.json`), and verifies `orca.yaml` (paired with WSL2 `orca-serve.service` `:6768` verified via `just orca-doctor`).

### Step 03: Hosted Stack (`15/15` Portals), TradingView Pine v6 & Paper Farm Sync

```powershell
pwsh -NoProfile -ExecutionPolicy Bypass -File scripts\grand_reset\03_hosted_stack_tv_paper.ps1 -DryRun
pwsh -NoProfile -ExecutionPolicy Bypass -File scripts\grand_reset\03_hosted_stack_tv_paper.ps1
```

What this establishes:
- Starts/verifies `docker/compose.sota.yml` (`15/15` hosted portals HTTP `200` on `127.0.0.1`).
- Refreshes TradingView Pine v6 Half-Auto tickets & watchlists via `scripts/tv_console.ps1` (`qty = 1`, `semi_auto_confirmed = false`, zero CDP `:9223`).
- Runs Paper Farm preflight (`ALPACA_PA1..PA3` + `IBKR_DU_4002`) and refreshes `Z:\sota-data\manifests\paper_farm_live_performance_manifest.json`.

### Step 04: Master 12-Gate Grand-Reset Verification

```powershell
pwsh -NoProfile -ExecutionPolicy Bypass -File scripts\grand_reset\verify_grand_reset.ps1
```

Requires `[VERDICT: PASS]` across all `12/12` gates:
1. `0` live broker ports (`4001/7496/8798/8796`)
2. `risk.py` SHA-256 (`ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847`)
3. `ARCHITECTURE_MANIFEST.json` (`L0..L10`, `11/11` layers)
4. Living MADR 4.0 ADRs ([`CATALOG.md`](adr/CATALOG.md), `ADR-0001+`) + `zensical build --clean --strict`
5. `6/6` stdio MCP parity + `scripts/nautilus_mcp_server.py --smoke` (`12/12`)
6. `15/15` hosted portals HTTP `200`
7. TradingView Pine v6 balance + `schema_v1.json`
8. Paper Farm preflight + `paper_farm_live_performance_manifest.json`
9. `hooks_zero = True` + `.claude/mcp-lanes/*.mcp.json` + `SOTA_STARRED_AND_BEYOND_MANIFEST.json` (`spdx_license_firewall`) + `UPSTREAM_SKILLS_LOCK.json` + `paper-gatekeeper.md` (explicit read-only `tools` allowlist + `disallowedTools` + `permissionMode: plan`)
10. `gitleaks` (`0` leaks)
11. `uv.lock` `0` `yfinance` + `46/46` standalone `.claude/skills/` + `0` legacy references
12. `evals/formal_risk_z3.py` (`Z3_FORMAL_RISK_PROOFS_UNSAT_OK=1`) + `evals/tier0_inspect_eval.py`
