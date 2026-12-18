# Grand-Reset WSL Hygiene, OpenBB Consolidation & Guard 17/17 Owner-Approval Rollout Runbook

Reversible live-host rollout runbook to complete L06/L12/L14 WSL & Mac hygiene after the Grand-Reset PRs (`#515`, `#517`, `#520`, `#523`, L13 OTel/Prom `#524`, L09-L11 Upstream Convergence `#525`, L01-L05 `#527`, and `fix/grand-reset-l12-wsl-hygiene` `#526`) merge to signed `origin/main`.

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
- **WSL Repo Lag (`127` commits behind):** `~/noesis` `main` sits at `e9ae2fb1` (`dirty=0`, `origin/main` fetched `2026-12-18 09:04`), `tier0-paper-farm-{execution,observe}.service` import from `~/tier0-live-releases/current` (`20261215T003404Z-e17dadbd3b60`), while WSL `tier0-live-supervisor.service` pins physical release `20261201T034403Z-d079b85d3ee8` (`ExecStart` uses `$HOME/noesis/.venv/bin/python`).
- **WSL `tier0-workstation-sota-guard.service` (`15/17`):**
  1. `local_portals_15` (`13/15`): `otel-telemetry` (`:9464/metrics`) and `otel-health` (`:13133/`) return HTTP `000` because `docker-telemetry-exporter-1` (`otelcol-contrib 0.166.0`, `512 MiB` limit) is thrashing (`cur_mem_mib` `520..947`, `filelog` & `prometheus` `"data refused due to high memory usage"`).
  2. `paper_farm_preflight`: `ALPACA_PA1` (`reconcile_status=FAILING`, `reconcile_faults=1`, `last_reconcile_error="Observer response body timed out"`, `inventory_parity_reason="share_mismatch"` on `BB` / `CCL`).

---

## 1. Stop Mac Marimo (`:12736`)

```bash
set -euo pipefail
# Inspect first (confirm pids are marimo / uv on :12736)
lsof -nP -iTCP:12736 -sTCP:LISTEN
ps -fp 67694 67699 || true

# Stop cleanly (TERM first)
pkill -TERM -f 'marimo run .*post_alert_sota_cockpit\.py.*--port 12736' || true
sleep 2

# Fail-closed check: lsof exits 1 with empty output when no listener remains
rc=0
listen_out="$(lsof -nP -iTCP:12736 -sTCP:LISTEN 2>&1)" || rc=$?
test "$rc" -eq 1 && test -z "$listen_out"
echo "MAC_12736_CLEAR=1"
```

*Rollback:*
```bash
nohup uv run --project "$HOME/Documents/noesis" --no-sync --with marimo==0.26.1 -- \
  marimo run "$HOME/Documents/noesis/docker/marimo/post_alert_sota_cockpit.py" \
  --no-sandbox --host 127.0.0.1 --port 12736 --headless --no-token --no-skew-protection \
  >/tmp/marimo_12736.log 2>&1 &
```

---

## 2. Disable WSL Marimo (`:12718`) & Stop Transient `:16902` Split-Brain

Run on WSL (`ssh noesis`). Capture transient `:16902` metadata into a unique timestamped backup directory before stopping:

```bash
set -euo pipefail
ROLLOUT_TS="$(date -u +%Y%m%dT%H%M%SZ)"
BACKUP_DIR="$HOME/.local/state/noesis/rollout-backup-${ROLLOUT_TS}"
mkdir -p "$BACKUP_DIR"
echo "BACKUP_DIR=$BACKUP_DIR"

# 2a. Capture transient :16902 unit definitions before stopping (for rollback)
systemctl --user show -p Description -p ExecStart -p WorkingDirectory \
  tier0-openbb-finos-16902.service tier0-finos-bridge-16902.service \
  > "$BACKUP_DIR/transient_16902_units.txt"

# 2b. Stop & disable WSL Marimo workbench (:12718)
systemctl --user disable --now tier0-marimo-workbench.service
systemctl --user reset-failed tier0-marimo-workbench.service || true

# 2c. Stop transient OpenBB :16902 workaround + its Docker bridge
systemctl --user stop tier0-openbb-finos-16902.service tier0-finos-bridge-16902.service
systemctl --user reset-failed tier0-openbb-finos-16902.service tier0-finos-bridge-16902.service || true

# 2d. Fail-closed verification: ss must succeed and report 0 listeners on :12718/:16902
ss_out="$(ss -H -ltn '( sport = :12718 or sport = :16902 )')"
test -z "$ss_out"
echo "WSL_MARIMO_AND_16902_CLEAR=1"
```

*Rollback:*
```bash
systemctl --user enable --now tier0-marimo-workbench.service
# If transient :16902 units must be temporarily restored, inspect $BACKUP_DIR/transient_16902_units.txt
# and re-launch via systemd-run --user with --unit=tier0-openbb-finos-16902 / tier0-finos-bridge-16902.
```

---

## 3. Fast-Forward WSL `~/noesis` & Refresh Paper Sealed Release (Post-PR Merges)

Execute ONLY after `#515`, `#517`, `#520`, `#523`, L13 OTel/Prom (`#524`), L09-L11 Upstream Convergence (`#525`), L01-L05 (`#527`), and `fix/grand-reset-l12-wsl-hygiene` (`#526`) are merged on signed `origin/main`:

```bash
set -euo pipefail
EXPECTED_RISK_SHA="ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847"

# 3a. Live supervisor isolation pre-check: abort if supervisor tracks `current` symlink
#     instead of its pinned physical release, or if shared .venv dependencies changed outside a quiet window
sup_unit="$(systemctl cat tier0-live-supervisor.service)"
grep -q '20261201T034403Z-d079b85d3ee8' <<<"$sup_unit"
! grep -q 'tier0-live-releases/current' <<<"$sup_unit"

# 3b. Fail-closed repo cleanliness, signature, and risk.py SHA-256 verification BEFORE advancing
test -z "$(git -C "$HOME/noesis" status --porcelain)"
git -C "$HOME/noesis" fetch origin main
PREV_SHA="$(git -C "$HOME/noesis" rev-parse HEAD)"
TARGET_SHA="$(git -C "$HOME/noesis" rev-parse origin/main)"
PREV_RELEASE="$(readlink -f "$HOME/tier0-live-releases/current")"
printf 'PREV_SHA=%s\nTARGET_SHA=%s\nPREV_RELEASE=%s\n' "$PREV_SHA" "$TARGET_SHA" "$PREV_RELEASE" > "$BACKUP_DIR/repo_state.env"

# Require GitHub-verified commit signature and exact risk.py SHA-256 on target BEFORE merge
gh api "repos/seathatflowsinourveins/noesis/commits/${TARGET_SHA}" \
  --jq 'if .commit.verification.verified == true then "VERIFIED_SIG=1" else error("unverified commit") end'
test "$(git -C "$HOME/noesis" show "${TARGET_SHA}:src/tier0_sota/risk.py" | sha256sum | awk '{print $1}')" = "$EXPECTED_RISK_SHA"

# Check if pyproject.toml / uv.lock changed; never mutate shared .venv if tier0-live-supervisor
# is running outside an owner-approved quiet window (use staged --venv or quiet-window sync)
lock_diff="$(git -C "$HOME/noesis" diff --name-only "$PREV_SHA" "$TARGET_SHA" -- pyproject.toml uv.lock)"
echo "LOCK_DIFF=${lock_diff:-none}"

# 3c. Fast-forward checkout & verify on-disk risk.py SHA-256
git -C "$HOME/noesis" merge --ff-only "$TARGET_SHA"
echo "${EXPECTED_RISK_SHA}  $HOME/noesis/src/tier0_sota/risk.py" | sha256sum --check
if [[ -n "$lock_diff" ]]; then
  echo "Quiet-window check: run 'uv --project \"$HOME/noesis\" sync --frozen' ONLY with owner quiet-window sign-off."
  uv --project "$HOME/noesis" sync --frozen
fi

# 3d. Cut & verify fresh Paper Farm release (updates ~/tier0-live-releases/current;
#     tier0-live-supervisor.service stays untouched on its pinned physical release)
bash "$HOME/noesis/scripts/live_release.sh" tests/test_workstation_guard.py
sudo systemctl restart tier0-paper-farm-observe.service tier0-paper-farm-execution.service
```

*Rollback:*
```bash
set -euo pipefail
source "$BACKUP_DIR/repo_state.env"
test -z "$(git -C "$HOME/noesis" status --porcelain)"
if [[ "$(git -C "$HOME/noesis" rev-parse HEAD)" == "$TARGET_SHA" ]]; then
  git -C "$HOME/noesis" merge --ff-only "$PREV_SHA" 2>/dev/null || git -C "$HOME/noesis" checkout --detach "$PREV_SHA"
fi
bash "$HOME/noesis/scripts/live_release.sh" --verify "$PREV_RELEASE"
ln -sfn "$PREV_RELEASE" "$HOME/tier0-live-releases/current"
sudo systemctl restart tier0-paper-farm-observe.service tier0-paper-farm-execution.service
```

---

## 4. Converge Authoritative OpenBB Backend onto `127.0.0.1:16900` (`~/noesis/src`)

Replace the stale `$HOME/sota-data/openbb-tier0-backend` unit with tracked `ops/systemd/tier0-openbb-backend.service` (uses `--app-dir` and `PYTHONPATH` from `~/noesis/src`):

```bash
set -euo pipefail
# Back up existing unit + drop-ins into timestamped $BACKUP_DIR (never overwrites prior backups)
sudo cp -a /etc/systemd/system/tier0-openbb-backend.service "$BACKUP_DIR/tier0-openbb-backend.service.bak"
sudo mkdir -p "$BACKUP_DIR/tier0-openbb-backend.service.d.bak"
sudo cp -a /etc/systemd/system/tier0-openbb-backend.service.d/. "$BACKUP_DIR/tier0-openbb-backend.service.d.bak/"

# Install authoritative repo unit (runs ~/noesis/src/tier0_sota/openbb_backend on 127.0.0.1:16900)
# and remove obsolete drop-in override so the base unit is the sole SSOT
sudo rm -f /etc/systemd/system/tier0-openbb-backend.service.d/10-port-16900.conf
sudo install -Dm644 "$HOME/noesis/ops/systemd/tier0-openbb-backend.service" /etc/systemd/system/tier0-openbb-backend.service
sudo systemd-analyze verify --man=no /etc/systemd/system/tier0-openbb-backend.service
sudo systemctl daemon-reload
sudo systemctl restart tier0-openbb-backend.service

# Fail-closed health + widget parity verification BEFORE retiring stale off-repo copy
curl -fsS http://127.0.0.1:16900/health | jq -e '.ok == true'
widget_count="$(curl -fsS http://127.0.0.1:16900/widgets.json | jq 'keys | length')"
test "$widget_count" -ge 29
test -z "$(ss -H -ltn 'sport = :16902')"

# Archive stale off-repo copy only after verified healthy
mv "$HOME/sota-data/openbb-tier0-backend" "$HOME/sota-data/openbb-tier0-backend.retired-${ROLLOUT_TS}"
```

*Rollback:*
```bash
set -euo pipefail
mv "$HOME/sota-data/openbb-tier0-backend.retired-${ROLLOUT_TS}" "$HOME/sota-data/openbb-tier0-backend"
sudo cp -a "$BACKUP_DIR/tier0-openbb-backend.service.bak" /etc/systemd/system/tier0-openbb-backend.service
sudo cp -a "$BACKUP_DIR/tier0-openbb-backend.service.d.bak/." /etc/systemd/system/tier0-openbb-backend.service.d/
sudo systemctl daemon-reload
sudo systemctl restart tier0-openbb-backend.service
```

---

## 5. Recreate OTel Collector & Grafana Containers + Re-Run Guard to `17/17`

Note: `tier0-workstation-sota-guard.service` runs `scripts/preflight_resume.sh --reconcile` on failure plus `ExecStartPost` cache/image prunes (`docker image prune --filter until=168h`, `docker builder prune --reserved-space=10GB`). Run a read-only preflight probe first, then invoke the guard unit:

```bash
set -euo pipefail
cd "$HOME/noesis" || exit 1

# 5a. Capture prior container image/digest state for rollback before recreating
docker inspect --format '{{.Name}} {{.Config.Image}} {{.Image}}' \
  docker-telemetry-exporter-1 docker-grafana-1 > "$BACKUP_DIR/containers_before.txt"

# 5b. Recreate OTel & Grafana after L13 OTel config & L09-L11 image pins land on origin/main
docker compose --env-file /dev/null -p docker -f docker/compose.sota.yml --profile alerting \
  up -d --force-recreate --wait --wait-timeout 90 telemetry-exporter grafana

# Fail-closed OTel probes (:13133 and :9464/metrics)
curl -fsS http://127.0.0.1:13133/ >/dev/null
otel_lines="$(curl -fsS http://127.0.0.1:9464/metrics | grep -Ec '^otelcol_[A-Za-z0-9_]+')"
test "$otel_lines" -gt 0

# 5c. Read-only check first (zero side effects), then run guard unit & assert 17/17 PASS
bash "$HOME/noesis/scripts/preflight_resume.sh"
sudo systemctl start tier0-workstation-sota-guard.service
systemctl status tier0-workstation-sota-guard.service --no-pager -n 40
jq -e '.verdict == "PASS" and .passed == true and .gates_passed == 17 and .gates_total == 17 and .portals_healthy == 15 and .portals_total == 15' \
  "$HOME/sota-data/manifests/workstation_preflight_resume_manifest.json"
```

*Rollback:* Inspect `$BACKUP_DIR/containers_before.txt` and re-deploy the prior image digests from `$PREV_SHA` checkout (`git -C "$HOME/noesis" show "${PREV_SHA}:docker/compose.sota.yml"` / `docker-compose` pin rollback).

---

## 6. Post-`#515` & Post-`#523` Follow-Up Cleanup (Do Not Merge Early)

After `#515` and `#523` merge to `main`, open a small follow-up PR and verify:
1. Remove `TIER0_WSL_MARIMO_PORT` (`12718`) & `TIER0_MAC_MARIMO_PORT` (`12736`) from `scripts/tv_console.sh` and `tests/test_w50_p1_residuals_and_live_catalog.py` (owned by `#515`).
2. Move `2718` (`12718`) from `$HttpsServePortMap` into `$RetiredStaleServePorts` in `scripts/remote/setup_noesis_windows_tailscale_serve.ps1` and update `tests/test_tailnet_dashboard_hosts.py` / `tests/test_dual_machine_remote.py` (owned by `#523`), then re-run `setup_noesis_windows_tailscale_serve.ps1` on Windows to execute `tailscale serve --https=2718 off`.
3. Verify WSL FINOS `:11420` origin CORS on `http://127.0.0.1:16900` (`src/tier0_sota/openbb_backend/main.py`, owned by `#523`) allows `http://127.0.0.1:11420` and `http://localhost:11420` cleanly once `#523` lands.
