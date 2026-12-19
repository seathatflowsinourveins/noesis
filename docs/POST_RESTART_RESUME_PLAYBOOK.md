# Post-Restart Seamless Resume Playbook

Single-command recovery and fresh-session grounding guide for the standalone `noesis` workstation (canonical native WSL2 `ext4` checkout `~/noesis`) after **any Windows, WSL2, or Antigravity (AGY) restart**.

- **Canonical Repository:** native WSL2 `ext4` `~/noesis` (`$TIER0_REPO_ROOT`, origin `seathatflowsinourveins/noesis`, branch `main`; the Disk-Z `Z:\noesis` checkout is a cold archive)
- **Shared Data & Manifests:** `Z:\sota-data\manifests` (`$env:TIER0_DATA_ROOT`)
- **Orca Disk-Z Split:** Runtime, SQLite profile DBs & Unix sockets stay on WSL2 `ext4` (`Z:\WSL\Noesis-SOTA\ext4.vhdx` -> `~/.config/orca`, `~/.orca`); shared repos & worktrees live on `Z:\workspaces` (`/mnt/z/workspaces`, configured via `orca project setup-update --setup <setup-id> --worktree-base-path /mnt/z/workspaces`)
- **Orca Endpoints (WSL2 `:16768` vs Tailscale TCP `:6768` vs Windows `:6770`):** WSL2 user-systemd `orca-serve.service` binds headless `127.0.0.1:16768` (`+10000` isolated from Windows Tailscale Serve TCP `:6768 -> 127.0.0.1:16768`; `browser.headless.v1` via `/opt/Orca/orca-ide` + `xvfb` + `DISPLAY=:0`; never launch WSLg Orca Desktop GUI concurrently against `~/.config/orca`); Windows Orca Desktop uses `:6770` (`ensure-noesis-orca-6770.pyw`) and pairs with WSL2 `127.0.0.1:16768` per [ADR-0034](adr/ADR-0034.md) (Item 701)
- **Default WSL2 Distro:** `Noesis-SOTA` (WSL2, systemd enabled)
- **Immutable Safety Invariants:** `src/tier0_sota/risk.py` SHA-256 `ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847`, `live_execution_enabled = False`, `paper_only = True`, zero live broker ports (`:4001`, `:7496`, `:8798`, `:8796`)

---

## 1. Automatic Logon Recovery + One-Command Verification (`Steps 1 to 4`)

On Windows startup / logon:
- **OmniRoute native autostart** (`OmniRoute.vbs` in Startup, registered via `omniroute autostart enable --no-tray`) launches the local `:20128` router silently (`--no-open --no-tray`) backed by your connected OAuth accounts.
- **Scheduled Task `\Noesis Orca Mesh Keep-Up`** (logon & every 5m, zero-window `pythonw.exe` running `ensure-noesis-orca-6770.pyw`) warms `Noesis-SOTA`, brings up all 7 preflight WSL2 systemd units + 7 timers + Docker Compose (`11/11` + FINOS `5/5`, plus optional `--profile alerting` `Alertmanager :9093`), ensures OmniRoute (`:20128`), Orca Desktop, `:6770`, and `:8792`, refreshes `Z:\sota-data\manifests\workstation_preflight_resume_manifest.json` on fresh boot via `preflight_resume.ps1 -Reconcile`, and runs rate-limit-only WSL2-safe Orca account failover (`scripts/orca_account_failover.py --apply`, resolving `ORCA_CLI_COMMAND` / `orca-ide` on POSIX / `orca` on Windows and refusing GNOME `/usr/bin/orca`).

### Step 1: Open `~/noesis` in Antigravity (AGY) or Orca

1. Launch **Antigravity (AGY)** or **Orca** and open the canonical native WSL2 `ext4` checkout `~/noesis` as the active workspace (never open superseded paths or the Disk-Z `Z:\noesis` cold archive).
2. Confirm a fresh terminal inherits the layout-matched environment (native `ext4`: `TIER0_REPO_ROOT=$HOME/noesis` with sibling `TIER0_DATA_ROOT=$HOME/sota-data`; on Windows the `scripts/preflight_resume.ps1` `disk_z_env` gate still reads the persisted Disk-Z values, `TIER0_REPO_ROOT` on the `Z:\noesis` cold archive and `TIER0_DATA_ROOT=Z:\sota-data`, with `Z:\workspaces` present; Orca `worktreeBasePath` is configured via `orca project setup-update --worktree-base-path`) and AGY loads native stdio MCPs from `~/.gemini/config/mcp_config.json` (`$env:USERPROFILE\.gemini\config\mcp_config.json`: `codebase-memory`, `xerj`, `nautilus-engine`, `edgartools`), zero-copy skills from `.agents/skills.json` + `~/.gemini/config/skills.json` (pointing at the active checkout's `.claude/skills`), and preserved official Orca hooks in `~/.gemini/settings.json` (`ADR-0022`).

### Step 2: Run `just resume` (Reconcile & Full 15/15 Portal + OmniRoute + Orca Preflight)

Run the recipe from the deployed checkout on Windows or WSL2.

```powershell
just resume
```

What `just resume` executes (`scripts/preflight_resume.ps1 -Reconcile` on Windows, `scripts/preflight_resume.sh --reconcile` in WSL2):

1. Verifies `0` forbidden live broker ports (`:4001`, `:7496`, `:8798`, `:8796`) and default WSL2 distro == `Noesis-SOTA`.
2. On WSL2, checks the five required active system services plus retired `tier0-openbb-docker-bridge.service` and `tier0-openbb-odp-docker-bridge.service` (expected inactive under `90-item57-loopback.conf`, never started or re-enabled on `--reconcile`), the alerting Compose profile and the six required timers (`tier0-wsl-cache-reclaim.timer` is retired to optional: observed and reported, never counted, required or started on `--reconcile`). An absent `/etc/noesis/item111-d5-research-authorized` requires both research timers and their services to be inactive, with the timers disabled or masked. The guard and convergence timers can also be parked. Reconciliation can start an enabled telemetry or paper-observe timer. The operating owners handle Compose bindings, Serve listeners and producer starts. Windows uses the separate PowerShell reconciliation procedure.
3. Probes all `15/15` local portals on `127.0.0.1`, including real `otelcol_*` metrics on `:9464/metrics` and `Server: Caddy` on `:8793`.
4. Verifies layout-matched `TIER0_REPO_ROOT`/`TIER0_DATA_ROOT` environment variables (Disk Z or native ext4), AGY native MCP config, `8/8` Windows + WSL2 byte-identical Global Charter SHA-256 (`06106453f5f67890c4fa342869add2897f20b7bade06283ee411823261b0a2c2`), `risk.py` SHA-256, git status & origin (`seathatflowsinourveins/noesis`), Paper Farm preflight readiness, OmniRoute OAuth readiness, unrestricted native Claude Code / Orca multi-account readiness (`0` global API-key overrides), and WSL2 Gate #14 `orca_wsl_runtime_readiness` (`orca-serve.service` `127.0.0.1:16768`, `browser.headless.v1`, `degradations` clean, active checkout's Orca `worktreeBasePath` & workspace storage posture).
5. Publishes `manifests/workstation_preflight_resume_manifest.json` under the selected data root. The WSL guard validates the checkout and its sibling `sota-data` on Disk Z or native ext4 before publishing. The unit defaults to `$HOME/noesis`. Legacy Disk-Z deployments must install the unit site drop-in selecting `TIER0_REPO_ROOT=/mnt/z/noesis` before installing or starting the unit. Any explicit `TIER0_DATA_ROOT` must agree with that layout.

For read-only checks or cross-OS hook hygiene anytime without restarting services:

```powershell
just preflight
just orca-doctor      # Read-only 11/11 WSL2 remote & Orca readiness doctor
just account-status   # Read-only Orca native Claude/Codex OAuth headroom check
just account-switch   # Optional: fail over active Orca account only when rate-limited/exhausted
bash scripts/grand_reset/clean_legacy_hooks.sh --dry-run  # Cross-OS macOS/WSL2 legacy hook audit (preserves ~/.orca/agent-hooks/)
```

---

## 2. Three-Tier Auth, OmniRoute & Multi-Model Policy (`sota-automation` + Protected `sota-evals`)

| Tier / Surface | Auth & Router Mechanism | Models Allowed | Policy |
|---|---|---|---|
| **Interactive Claude Code CLI (Win & WSL2)** | **Native Orca OAuth logins only** (`0` global `ANTHROPIC_API_KEY` / `ANTHROPIC_BASE_URL` overrides) | **Unrestricted** (`claude-fable-5-2`, `opus`, `sonnet`, `haiku`, `opusplan`, etc.) | Remove `availableModels` cap so tasks switch models dynamically; Orca switches accounts cleanly via `orca account select` on rate-limit. |
| **Local Automations & Multi-Provider Routing** | **OmniRoute (`http://127.0.0.1:20128`)** with connected OAuth accounts (`agy`, `codex`) & autostart | OmniRoute OAuth pools & auto-fallback combos | Primary engine for local headless automations and routine GitHub Actions (`provider=omniroute` via `OMNIROUTE_API_KEY` + `OMNIROUTE_BASE_URL`). |
| **High-Quality SOTA & Banked Tasks Only** | **Banked `ANTHROPIC_API_KEY` + `OPENAI_API_KEY` (`sota-automation`) and `GEMINI_API_KEY` (protected `sota-evals` only)** | `opus` / `gpt-6.3-astra` / `gemini-4-neon` SOTA deep audits | Reserved strictly for explicit SOTA CI dispatches (`provider=anthropic-banked-sota`, `openai-codex`, or protected `sota-evals` `google-gemini`) and SDK/Batch SOTA runs — never overrides interactive CLI OAuth and zero `GEMINI_API_KEY` in `sota-automation`. |

### Step 3 (Optional, One-Time Post-Restart): Clean Unlocked Legacy Disk-Z Directories & GitHub Repos

Once Windows releases file locks on superseded Disk-Z directories after a reboot, run the allowlisted post-restart cleanup script (either directly or via `just resume`):

```powershell
just resume -CleanLegacyLocked
# Equivalent direct call:
pwsh -NoProfile -ExecutionPolicy Bypass -File Z:\workspaces\finish_post_restart_cleanup.ps1
```

If you also intend to prune superseded previous-era GitHub repositories (preserving all protected personal repos):

```powershell
gh auth refresh -h github.com -s delete_repo
pwsh -NoProfile -ExecutionPolicy Bypass -File Z:\workspaces\purge_legacy_github_repos.ps1 -IncludeForks -WhatIf
```

### Step 4: Resume the 4 Compounding Harness Lanes

Once `workstation_preflight_resume_manifest.json` reports `verdict: "PASS"` and `ready_lanes: ["sim-backtest", "paper", "half-auto-tv", "live"]`, resume any lane using its scoped command and MCP config:

| Lane | Slash Command & MCP Lane | Entrypoint / Verification | Primary Compounding Outputs |
|---|---|---|---|
| `sim-backtest` | `.claude/commands/lane-sim.md` / `.claude/mcp-lanes/sim.mcp.json` | `pwsh -NoProfile -File scripts/launch_clean_lanes.ps1 -Lane sim` | MLflow (`:5000`), Optuna (`:8080`), Caddy Tearsheets (`:8793`), XERJ (`:9200`) |
| `paper` | `.claude/commands/lane-paper.md` / `.claude/mcp-lanes/paper.mcp.json` | `pwsh -NoProfile -File scripts/run_live_paper_farm.ps1 -Mode preflight` | `Z:\sota-data\manifests\paper_lane_{pa1,pa2,pa3}.duckdb`, `paper_farm_live_performance_manifest.json`, FINOS (`:1420`) |
| `half-auto-tv` | `.claude/commands/lane-tv.md` / `.claude/mcp-lanes/tv.mcp.json` | `pwsh -NoProfile -File scripts/launch_clean_lanes.ps1 -Lane tv` | `Z:\sota-data\manifests\tv_sota_pack\live_half_auto_tickets.json` (`qty = 1`, `semi_auto_confirmed = false`) |
| `live` | `.claude/commands/lane-live.md` / `.claude/mcp-lanes/gate.mcp.json` | `just check && just docs-build` (`paper-gatekeeper` read-only) | Z3 UNSAT proofs (`evals/formal_risk_z3.py`), Inspect AI safety evals (`:7575`), 6-gate dossiers |

---

## 3. Fresh LLM Session Grounding Protocol

Every newly opened session across all **8 supported runtimes** (`Orca`, `Codex` [`multi_agent_v2 = true`], `Claude Code`, `Antigravity`, `OpenCode`, `Gemini CLI`, `oh-my-pi`, `pi`) grounds immediately in four deterministic steps before editing any file:

1. **Read Canonical SSOT Charter:** `AGENTS.md` (`CLAUDE.md` -> `@AGENTS.md`, `0` custom runtime hooks).
2. **Load Machine-Readable Manifests:**
   - `LLM_HARNESS_MANIFEST.json` — runtime parity (`6/6` MCP, `9/9` workers), scoped MCP lanes, `46` SHA-locked skills, `15/15` portals.
   - `PHILOSOPHY_COMPOUNDING_MANIFEST.json` — extreme-mover philosophy, causal regime alignment, 24/5 trailing/auto-reverse/re-entry, and 4-lane compounding contract.
   - `Z:\sota-data\manifests\workstation_preflight_resume_manifest.json` — live workstation `verdict` (`PASS`), gate statuses, and `ready_lanes`.
3. **Query Native Upstream Memory & Code Graph (Search-SOTA-First):**
   - `codebase-memory` MCP — inspect symbol definitions, callers, and module boundaries before modifying code.
   - `XERJ` (`http://127.0.0.1:9200/` via `xerj` MCP) — retrieve deduplicated verified engineering & quantitative lessons from prior sessions.
4. **Verify Mechanically Before Claiming Done:** Run `just check` and `just docs-build` (`zensical build --clean --strict`).

---

## 4. All 15/15 Verified Local Portals

| # | Portal | Loopback URL | Verification Check |
|---|---|---|---|
| 1 | XERJ Memory/RAG | `http://127.0.0.1:9200/` | HTTP 200 |
| 2 | Zensical Docs | `http://127.0.0.1:8010/` | HTTP 200 + canonical `noesis` |
| 3 | MLflow 3 | `http://127.0.0.1:5000/` | HTTP 200 |
| 4 | Dagster Webserver | `http://127.0.0.1:3000/` | HTTP 200 |
| 5 | Optuna Dashboard | `http://127.0.0.1:8080/dashboard` | HTTP 200 (`/` redirects `302` -> `/dashboard`) |
| 6 | Inspect AI View | `http://127.0.0.1:7575/` | HTTP 200 |
| 7 | Prometheus | `http://127.0.0.1:9090/-/ready` | HTTP 200 (`/` redirects `302` -> `/query`) |
| 8 | Grafana | `http://127.0.0.1:3001/` | HTTP 200 |
| 9 | OTel Collector Metrics | `http://127.0.0.1:9464/metrics` | HTTP 200 + real `otelcol_*` series |
| 10 | Caddy Tearsheets | `http://127.0.0.1:8793/` | HTTP 200 + `Server: Caddy` header (also serves static **Allure Report 3** at `/test-reports/allure/` via `just test-report`) |
| 11 | FINOS Workspace | `http://127.0.0.1:1420/` | HTTP 200 |
| 12 | FINOS API Health | `http://127.0.0.1:8000/health` | HTTP 200 + `{"success":true}` |
| 13 | OpenBB Backend (Tailnet / Mac tunnel -> WSL `127.0.0.1:16900`) | `http://127.0.0.1:6900/` | HTTP 200 |
| 14 | DuckDB SQL UI | `http://127.0.0.1:4213/` | HTTP 200 (`caddy:2.11.9-alpine` Origin-normalising loopback proxy -> `127.0.0.1:4214`, preserving HTTP `401` CSRF guard) |
| 15 | OTel Health Check | `http://127.0.0.1:13133/` | HTTP 200 |

### Extended Companion & Profile-Gated Endpoints (`3` extended = `18` total in `LLM_HARNESS_MANIFEST.json`)

| # | Portal | Loopback URL | Activation / Verification Check |
|---|---|---|---|
| 16 | Alertmanager (`v0.35.1`) | `http://127.0.0.1:9093/-/healthy` | HTTP 200 (`just alerting-up` / Docker Compose `--profile alerting`; 18 Prometheus rules -> `tier0-ntfy-local` `:8090`) |
| 17 | Allure Report 3 (`v3.33.0`) | `http://127.0.0.1:8793/test-reports/allure/` | HTTP 200 static single-file HTML + `/test-reports/junit.xml` served by Caddy (`just test-report`) |
| 18 | OmniRoute Local Router | `http://127.0.0.1:20128/api/health` | HTTP 200 (also gated separately by preflight #12 `omniroute_local_router`) |

## 5. Item 701 Atomic Quiet-Window Cutover (`+10000` 14-Port Separation & `SOTA-WSL-Boot-Guard` Retirement)

Under WSL2 mirrored networking, Windows `tailscaled` holds every Tailscale-served port (`TCP 2222, 6768`; `HTTPS 1420, 3000, 3001, 5000, 6900, 7575, 8010, 8080, 8090, 8793, 9090` — `13` target endpoints (`2` TCP + `11` HTTPS) once `2718 -> 12718` is retired, temporarily `14` (`2` TCP + `12` HTTPS) in `setup_noesis_windows_tailscale_serve.ps1` until the post-`#515`/`#523` cleanup PR drops `2718`) and retakes any freed served port within `~15s`. Item 701 completes `PR #278` so **active Tailscale-served endpoints** map `+10000` to strictly disjoint WSL2 `127.0.0.1` bind ports (`0` port overlap) and drops stale Tailscale Serve ports `20128` (OmniRoute retired from Tailscale Serve; optional Bifrost `:20129` stays deferred), `9093` (Alertmanager stays internal loopback `:19093`), and `9200` (XERJ stays internal loopback `:19200`). Legacy Marimo workbench probes (`:12718`, `tier0-marimo-workbench.service`) are retired from `preflight_resume.{sh,ps1}` (while `2718 -> 12718` in `setup_noesis_windows_tailscale_serve.ps1` and `:12718/:12736` in `scripts/tv_console.sh` remain interim until the post-`#515`/`#523` follow-up PR merges, bringing Tailscale Serve down from `14` to `13` active endpoints / `11` HTTPS portals), and OpenBB backend (`tier0-openbb-backend.service`, Tailnet `:6900` -> WSL `127.0.0.1:16900`) converges exclusively on `~/noesis/src/tier0_sota/openbb_backend` (retiring transient `:16902` and stale off-repo copies per [Grand-Reset WSL Hygiene Rollout Runbook](GRAND_RESET_WSL_HYGIENE_ROLLOUT_RUNBOOK.md)).

Execute the cutover in **one coordinated quiet window** with `windows native ORCA MASTER`:

1. **Freeze Guard & Confirm Quiet Window:** Verify zero active paper/live worker runs, then pause the guard timer on WSL2:
   ```bash
   sudo systemctl stop tier0-workstation-sota-guard.timer
   ```
2. **Stop / Re-Point Windows Tailscale Serve (Admin PowerShell 7 `pwsh.exe` default, `windows native ORCA MASTER`):**
   ```powershell
   pwsh.exe -NoProfile -File \\wsl.localhost\Noesis-SOTA\home\sota\noesis\scripts\remote\setup_noesis_windows_tailscale_serve.ps1
   pwsh.exe -NoProfile -File \\wsl.localhost\Noesis-SOTA\home\sota\noesis\scripts\remote\setup_noesis_windows_tailscale_serve.ps1 -VerifyOnly
   ```
   Run directly from the canonical live ext4 UNC path using PowerShell 7 (`pwsh.exe` default, keeping the Disk-Z `Z:\noesis` cold archive untouched). Confirms stale `20128`, `9093`, `9200` are turned off and the active Serve endpoints (`TCP 2222 -> 127.0.0.1:12222`, `TCP 6768 -> 127.0.0.1:16768`, plus the `11` post-retirement HTTPS targets `11420, 13000, 13001, 15000, 16900, 17575, 18010, 18080, 18090, 18793, 19090`, plus interim `12718` while `2718 -> 12718` awaits the post-`#515`/`#523` PR = `14` total before retirement, `13` total / `11` HTTPS after) are active with `Funnel=OFF` and `0` port overlap.
3. **Apply WSL2 Compose + Systemd Drop-Ins (`ssh.socket` `:12222` & `orca-serve` `:16768`):**
   - Install `docker/systemd/ssh.socket.d/10-noesis-loopback-12222.conf` -> `/etc/systemd/system/ssh.socket.d/10-noesis-loopback-12222.conf` and `/etc/ssh/sshd_config.d/99-noesis-tailnet.conf` (`ListenAddress 127.0.0.1`, `Port 12222`), then run `sudo /usr/sbin/sshd -t && sudo systemctl daemon-reload && sudo systemctl restart ssh.socket`.
   - Apply `docker/systemd/orca-serve.service.d/15-noesis-loopback-16768.conf` (after ensuring `TIER0_TAILSCALE_HOST` is populated in `~/.config/environment.d/50-tier0-wsl-endpoints.conf`, or run `bash scripts/remote/setup_noesis_wsl_remote_host.sh --tailscale-host "$TIER0_TAILSCALE_HOST"`) so `orca-serve.service` binds `127.0.0.1:16768` (`--pairing-address <TAILSCALE_HOST>:6768 --refuse-public`), and update native Windows Orca Desktop pairing to `127.0.0.1:16768`.
   - Re-apply `just docker-up` and `just finos-up` so all HTTP portals bind strictly to `127.0.0.1:+10000`.
4. **Verify `17/17` Guard (`15/15` Portals), `11/11` Doctor & Mac Reachability:**
   - Re-enable the guard timer (`sudo systemctl enable --now tier0-workstation-sota-guard.timer`) and run `bash scripts/preflight_resume.sh` — require `17/17` gates `PASS` (the historical `16/16` Item 701 baseline plus `17th` gate `restic_backup_fresh`, with `local_portals_15` covering `15/15` portals including `openbb-backend` on `127.0.0.1:16900` and `orca_wsl_runtime_readiness` on `127.0.0.1:16768`).
   - Run `just orca-doctor` — require `11/11` `PASS` (`wsl_sshd_loopback_12222`, `orca_serve_loopback_16768`, `15/15` portals, `0` wildcards, `0` live broker ports).
   - Verify Mac Tailnet reachability across `ssh -p 2222`, Orca `<TAILSCALE_HOST>:6768`, and all Tailscale-served HTTPS portals (`11` post-retirement HTTPS portals `https://<TAILSCALE_HOST>:<port>`).
5. **Retire Windows Logon Task `SOTA-WSL-Boot-Guard`:** After verifying a clean reboot / cold start with zero `Address already in use` across all active endpoints (`13` post-retirement, `14` interim), retire the temporary boot-race workaround on Windows (Admin `pwsh`):
   ```powershell
   Disable-ScheduledTask -TaskName 'SOTA-WSL-Boot-Guard'
   # Once confirmed stable across reboots:
   Unregister-ScheduledTask -TaskName 'SOTA-WSL-Boot-Guard' -Confirm:$false
   ```

## Related Documentation

- [Overview](index.md)
- [Agent Harness Runbook](AGENT_HARNESS_RUNBOOK.md)
- [Architecture Layer Manifest (`L0..L10`)](ARCHITECTURE_LAYER_MANIFEST.md)
- [Clean Ecosystem Manifest](CLEAN_ECOSYSTEM_MANIFEST.md)
- [Compounding Self-Reflection Loop](COMPOUNDING_SELF_REFLECTION_LOOP.md)
- [Extreme-Mover Early-Entry Architecture](EXTREME_MOVER_EARLY_ENTRY_ARCHITECTURE.md)
- [Grand-Reset Disk-Z & WSL2 Runbook](GRAND_RESET_DISK_Z_WSL_RUNBOOK.md)
- [TradingView Automation Playbook](TV_AUTOMATION_PLAYBOOK.md)
- [Living MADR 4.0 ADR Catalog (`ADR-0001+`)](adr/CATALOG.md)
