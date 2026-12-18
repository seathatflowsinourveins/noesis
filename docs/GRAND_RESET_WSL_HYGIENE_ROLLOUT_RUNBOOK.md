# Grand-Reset WSL Hygiene, OpenBB Consolidation & Guard 17/17 Owner-Approval Rollout Runbook

Reversible live-host rollout runbook to complete L06/L12/L14 WSL & Mac hygiene after the Grand-Reset PRs (`#515`, `#517`, `#520`, `#523`, L13 OTel/Prom, L09-L11 Upstream Convergence, and `fix/grand-reset-l12-wsl-hygiene`) merge to signed `origin/main`.

> **Safety Gate:** Execute ONLY after explicit owner approval. Never stop, restart, or modify `tier0-live-supervisor.service` (`LIVE_EXECUTION_ENABLED=false`, `unprotected_shares_count == 0`, `open_positions_count == 0`) or touch `.env*`, `age.txt`, secret `config.json`, or `live_account_tier1_telemetry_manifest.json`.

---

## 0. Observed Pre-Rollout Baseline (`2026-12-18`)

- **Custody Invariants Verified:** `src/tier0_sota/risk.py` SHA-256 `ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847` (`Z3 5/5 UNSAT`), `LIVE_EXECUTION_ENABLED=false`, `paper_only=true`, `unprotected_shares_count == 0`, `open_positions_count == 0` (`live_lane_performance_manifest.json`), `MAC_BROKER_PORTS=0`, `B-461` (`0` Mac crons).
- **Mac Marimo (`:12736`):** Active `marimo run .../docker/marimo/post_alert_sota_cockpit.py --port 12736` (`pid=67699`, `uv` parent `pid=67694`).
- **WSL Marimo (`:12718`):** User unit `tier0-marimo-workbench.service` active on `127.0.0.1:12718` (`pid=1037`/`1327`), plus `90-ext4-cutover-marimo.conf`.
- **WSL OpenBB Split-Brain (`:16900` vs `:16902` vs `:6900`):**
  - `tier0-openbb-backend.service` (`pid=243388`) binds `127.0.0.1:16900` via drop-in `/etc/systemd/system/tier0-openbb-backend.service.d/10-port-16900.conf`, running stale off-repo `$HOME/sota-data/openbb-tier0-backend` (`29` widgets, last commit `b1b7e4e`).
  - Transient user units `tier0-openbb-finos-16902.service` (`pid=804572`, running `$HOME/.cache/noesis/finos-openbb-16902-wt/src/tier0_sota/openbb_backend/main.py`, `34` widgets) + `tier0-finos-bridge-16902.service` (`pid=2925416`, `socat 172.17.0.1:16902 -> 127.0.0.1:16902`) were launched as a temporary Dec 15 workaround.
  - Item 701 `+10000` separation stays intact (`WSL 127.0.0.1:16900` <-> Mac SSH tunnel `127.0.0.1:6900` & Windows Tailscale Serve `6900 -> 16900`).
- **WSL Repo Lag (`127` commits behind):** `~/noesis` `main` sits at `e9ae2fb1` (`dirty=0`, `origin/main` fetched `2026-12-18 09:04`), and `tier0-paper-farm-{execution,observe}.service` import from `~/tier0-live-releases/current` (`20261215T003404Z-e17dadbd3b60`).
- **WSL `tier0-workstation-sota-guard.service` (`15/17`):**
  1. `local_portals_15` (`13/15`): `otel-telemetry` (`:9464/metrics`) and `otel-health` (`:13133/`) return HTTP `000` because `docker-telemetry-exporter-1` (`otelcol-contrib 0.166.0`, `512 MiB` limit) is thrashing (`cur_mem_mib` `520..947`, `filelog` & `prometheus` `"data refused due to high memory usage"`).
  2. `paper_farm_preflight`: `ALPACA_PA1` (`reconcile_status=FAILING`, `reconcile_faults=1`, `last_reconcile_error="Observer response body timed out"`, `inventory_parity_reason="share_mismatch"` on `BB` / `CCL`).

---

## 1. Stop Mac Marimo (`:12736`)

```bash
# Inspect first (confirm pids are marimo / uv on :12736)
lsof -nP -iTCP:12736 -sTCP:LISTEN
ps -fp 67694 67699

# Stop cleanly (TERM first; only KILL if still alive after 5s)
pkill -TERM -f 'marimo run .*post_alert_sota_cockpit\.py.*--port 12736' || true
sleep 2
lsof -nP -iTCP:12736 -sTCP:LISTEN || echo "MAC_12736_CLEAR=1"
```

*Rollback:*
```bash
uv run --project "$HOME/Documents/noesis" --no-sync --with marimo==0.26.1 -- \
  marimo run "$HOME/Documents/noesis/docker/marimo/post_alert_sota_cockpit.py" \
  --no-sandbox --host 127.0.0.1 --port 12736 --headless --no-token --no-skew-protection &
```

---

## 2. Disable WSL Marimo (`:12718`) & Stop Transient `:16902` Split-Brain

Run on WSL (`ssh noesis`):

```bash
# 2a. Stop & disable WSL Marimo workbench (:12718)
systemctl --user disable --now tier0-marimo-workbench.service
systemctl --user reset-failed tier0-marimo-workbench.service || true

# 2b. Stop transient OpenBB :16902 workaround + its Docker bridge
systemctl --user stop tier0-openbb-finos-16902.service tier0-finos-bridge-16902.service
systemctl --user reset-failed tier0-openbb-finos-16902.service tier0-finos-bridge-16902.service || true

# Verify :12718 and :16902 are closed
! ss -ltn | grep -Eq ':(12718|16902)\b' && echo "WSL_MARIMO_AND_16902_CLEAR=1"
```

*Rollback:*
```bash
systemctl --user enable --now tier0-marimo-workbench.service
```

---

## 3. Fast-Forward WSL `~/noesis` & Refresh Paper Sealed Release (Post-PR Merges)

Execute ONLY after `#515`, `#517`, `#520`, `#523`, L13 OTel/Prom, L09-L11 Upstream Convergence, and `fix/grand-reset-l12-wsl-hygiene` are merged on signed `origin/main`:

```bash
# 3a. Verify clean canonical checkout & risk.py SHA-256 before pull
git -C "$HOME/noesis" status --short
git -C "$HOME/noesis" fetch origin main
PREV_SHA="$(git -C "$HOME/noesis" rev-parse HEAD)"
echo "PREV_SHA=$PREV_SHA"

# 3b. Fast-forward to signed origin/main & sync .venv cleanly
git -C "$HOME/noesis" merge --ff-only origin/main
uv --project "$HOME/noesis" sync --frozen
echo "ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847  $HOME/noesis/src/tier0_sota/risk.py" | sha256sum --check

# 3c. Cut & verify fresh Paper Farm release (updates ~/tier0-live-releases/current;
#     tier0-live-supervisor.service stays untouched on its pinned physical release)
bash "$HOME/noesis/scripts/live_release.sh" tests/test_workstation_guard.py
sudo systemctl restart tier0-paper-farm-observe.service tier0-paper-farm-execution.service
```

*Rollback:*
```bash
git -C "$HOME/noesis" reset --hard "$PREV_SHA"
ln -sfn "$HOME/tier0-live-releases/20261215T003404Z-e17dadbd3b60" "$HOME/tier0-live-releases/current"
sudo systemctl restart tier0-paper-farm-observe.service tier0-paper-farm-execution.service
```

---

## 4. Converge Authoritative OpenBB Backend onto `127.0.0.1:16900` (`~/noesis/src`)

Replace the stale `$HOME/sota-data/openbb-tier0-backend` unit with tracked `ops/systemd/tier0-openbb-backend.service`:

```bash
# Back up existing unit + drop-ins first (reversible)
sudo cp -a /etc/systemd/system/tier0-openbb-backend.service /etc/systemd/system/tier0-openbb-backend.service.bak.20261218
sudo mkdir -p /etc/systemd/system/tier0-openbb-backend.service.d.bak.20261218
sudo cp -a /etc/systemd/system/tier0-openbb-backend.service.d/. /etc/systemd/system/tier0-openbb-backend.service.d.bak.20261218/

# Install authoritative repo unit (runs ~/noesis/src/tier0_sota/openbb_backend on 127.0.0.1:16900)
# and remove obsolete drop-in override so the base unit is the sole SSOT
sudo rm -f /etc/systemd/system/tier0-openbb-backend.service.d/10-port-16900.conf
sudo install -Dm644 "$HOME/noesis/ops/systemd/tier0-openbb-backend.service" /etc/systemd/system/tier0-openbb-backend.service
sudo systemctl daemon-reload
sudo systemctl restart tier0-openbb-backend.service

# Verify single authoritative OpenBB backend on :16900 (0 listeners on :16902)
curl -fsS http://127.0.0.1:16900/health
curl -fsS http://127.0.0.1:16900/widgets.json | jq 'keys | length'

# Archive stale off-repo copy once verified (reversible mv)
mv "$HOME/sota-data/openbb-tier0-backend" "$HOME/sota-data/openbb-tier0-backend.retired-20261218"
```

*Rollback:*
```bash
mv "$HOME/sota-data/openbb-tier0-backend.retired-20261218" "$HOME/sota-data/openbb-tier0-backend"
sudo cp -a /etc/systemd/system/tier0-openbb-backend.service.bak.20261218 /etc/systemd/system/tier0-openbb-backend.service
sudo cp -a /etc/systemd/system/tier0-openbb-backend.service.d.bak.20261218/. /etc/systemd/system/tier0-openbb-backend.service.d/
sudo systemctl daemon-reload
sudo systemctl restart tier0-openbb-backend.service
```

---

## 5. Recreate OTel Collector & Grafana Containers + Re-Run Guard to `17/17`

```bash
# 5a. Recreate OTel & Grafana after L13 OTel config & L09-L11 image pins land on origin/main
cd "$HOME/noesis"
docker compose --env-file /dev/null -p docker -f docker/compose.sota.yml --profile alerting \
  up -d --force-recreate --wait --wait-timeout 90 telemetry-exporter grafana

# Verify :9464/metrics and :13133/ respond HTTP 200
curl -fsS http://127.0.0.1:13133/
curl -fsS http://127.0.0.1:9464/metrics | grep -Ec '^otelcol_[A-Za-z0-9_]+'

# 5b. Run guard & inspect 17/17 verdict
sudo systemctl start tier0-workstation-sota-guard.service
systemctl status tier0-workstation-sota-guard.service --no-pager -n 40
jq '{verdict, passed, gates_passed, gates_total, portals_healthy, portals_total}' \
  "$HOME/sota-data/manifests/workstation_preflight_resume_manifest.json"
```

---

## 6. Post-`#515` & Post-`#523` Follow-Up Cleanup (Do Not Merge Early)

After `#515` and `#523` merge to `main`, open a small follow-up PR to:
1. Remove `TIER0_WSL_MARIMO_PORT` (`12718`) & `TIER0_MAC_MARIMO_PORT` (`12736`) from `scripts/tv_console.sh` and `tests/test_w50_p1_residuals_and_live_catalog.py` (owned by `#515`).
2. Move `2718` (`12718`) from `$HttpsServePortMap` into `$RetiredStaleServePorts` in `scripts/remote/setup_noesis_windows_tailscale_serve.ps1` and update `tests/test_tailnet_dashboard_hosts.py` / `tests/test_dual_machine_remote.py` (owned by `#523`), then re-run `setup_noesis_windows_tailscale_serve.ps1` on Windows to execute `tailscale serve --https=2718 off`.
