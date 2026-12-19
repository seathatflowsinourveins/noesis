# Grand-Reset WSL & Mac Hygiene Owner-Approval Rollout Runbook

**Status:** Owner-Approval Required (Non-Autonomous)  
**Scope:** Retire legacy Mac (`:12736`) and WSL (`:12718`, `tier0-marimo-workbench.service`) Marimo processes, resolve OpenBB `:16900` vs `:16902` onto repo-tracked `ops/systemd/tier0-openbb-backend.service`, fast-forward WSL `$HOME/noesis` to signed `origin/main`, recreate OTel/Grafana after PRs `#524`/`#525`/`#526` merge, and verify `tier0-workstation-sota-guard.service` passes `17/17` gates (`15/15` HTTP `200` portals).

> [!CAUTION]
> **Hard Custody & Non-Touch Invariants:**
> 1. **NEVER** stop, restart, edit, or unlock `tier0-live-supervisor.service` (`LIVE_EXECUTION_ENABLED=false`, `L06 KEEP_HARD_LOCKED`, pinned to `$HOME/tier0-live-releases/20261201T034403Z-d079b85d3ee8`) or mutate `$HOME/tier0-live-releases/current`.
> 2. **NEVER** modify `src/tier0_sota/risk.py` (SHA-256 `ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847`).
> 3. **NEVER** open Mac broker ports (`MAC_BROKER_PORTS=0`) or inspect/emit `.env*`, `age.txt`, secret `config.json`, or `live_account_tier1_telemetry_manifest.json` (never run under `set -x`).
> 4. **Preconditions for Steps 3–5:** Wait for PRs `#524`, `#525`, and `#526` to merge to `origin/main`. Execute inside a quiet window if `pyproject.toml` or `uv.lock` changed.

## Pre-Flight (WSL Custody & Backup Initialization)

```bash
set -euo pipefail
ROLLOUT_TS="$(date -u +%Y%m%dT%H%M%SZ)"
export BACKUP_DIR="$HOME/sota-data/backups/grand-reset-hygiene-${ROLLOUT_TS}"
mkdir -p "$BACKUP_DIR" && chmod 700 "$BACKUP_DIR"
printf 'export ROLLOUT_TS=%q\n' "$ROLLOUT_TS" > "$BACKUP_DIR/env.sh"

printf '%s  %s\n' \
  "ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847" \
  "$HOME/noesis/src/tier0_sota/risk.py" | sha256sum -c -

systemctl is-active --quiet tier0-live-supervisor.service
systemctl show -p Id,LoadState,ActiveState,SubState,MainPID,FragmentPath,WorkingDirectory \
  tier0-live-supervisor.service > "$BACKUP_DIR/supervisor.meta"
sup_exec="$(systemctl show -p ExecStart --value tier0-live-supervisor.service)"
grep -qF '20261201T034403Z-d079b85d3ee8' <<<"$sup_exec"
grep -qF 'LIVE_EXECUTION_ENABLED=false' <<<"$sup_exec"
```

## Step 1: Retire Legacy Mac Marimo Cockpit (`127.0.0.1:12736`)

### Apply (Mac)

```bash
set -euo pipefail
pids="$(lsof -t -nP -iTCP:12736 -sTCP:LISTEN || true)"
for pid in $pids; do
  ps -p "$pid" -o pid=,ppid=,comm=,args=
  cmd_args="$(ps -p "$pid" -o args=)"
  grep -qF 'marimo' <<<"$cmd_args"
  grep -qF 'docker/marimo/post_alert_sota_cockpit.py' <<<"$cmd_args"
  kill -TERM "$pid"
done
[[ -z "$pids" ]] || sleep 2
test -z "$(lsof -nP -iTCP:12736 -sTCP:LISTEN || true)"
test -z "$(lsof -nP -iTCP:4001,4002,7496,7497,8796,8798 -sTCP:LISTEN || true)"
```

### Rollback (Mac)

```bash
set -euo pipefail
nohup uv --directory "$HOME/Documents/noesis" run --with marimo \
  marimo run "$HOME/Documents/noesis/docker/marimo/post_alert_sota_cockpit.py" \
  --host 127.0.0.1 --port 12736 > "${TMPDIR:-/tmp}/marimo_12736.log" 2>&1 &
```

## Step 2: Retire WSL Marimo (`:12718`) & Transient OpenBB (`:16902`)

### Apply (WSL)

```bash
set -euo pipefail
if systemctl is-active --quiet tier0-marimo-workbench.service \
   || systemctl is-enabled --quiet tier0-marimo-workbench.service; then
  sudo systemctl disable --now tier0-marimo-workbench.service
fi
transient_units="$(systemctl list-units --type=service --state=running --no-legend --plain 'run-*' | awk '{print $1}')"
for unit in $transient_units; do
  unit_exec="$(systemctl show -p ExecStart --value "$unit")"
  if grep -qE '(--port[= ]16902|tier0_sota\.openbb_backend)' <<<"$unit_exec"; then
    sudo systemctl stop "$unit"
  fi
done
test -z "$(ss -H -ltn '( sport = :12718 or sport = :16902 )')"
```

### Rollback (WSL)

```bash
set -euo pipefail
sudo systemctl enable --now tier0-marimo-workbench.service
```

## Step 3: Fast-Forward WSL `$HOME/noesis` to Signed `origin/main`

### Apply (WSL)

```bash
set -euo pipefail
# shellcheck source=/dev/null
source "$BACKUP_DIR/env.sh"
test -z "$(git -C "$HOME/noesis" status --porcelain)"
PRE_SHA="$(git -C "$HOME/noesis" rev-parse HEAD)"
printf '%s\n' "$PRE_SHA" > "$BACKUP_DIR/pre_rollout_sha.txt"

git -C "$HOME/noesis" fetch origin main
TARGET_SHA="$(git -C "$HOME/noesis" rev-parse origin/main)"
if git -C "$HOME/noesis" config --get gpg.format > /dev/null 2>&1; then
  git -C "$HOME/noesis" verify-commit "$TARGET_SHA"
fi

dep_diff="$(git -C "$HOME/noesis" diff --name-only "$PRE_SHA" "$TARGET_SHA" -- pyproject.toml uv.lock)"
git -C "$HOME/noesis" pull --ff-only origin main
if [[ -n "$dep_diff" ]]; then
  UV_PROJECT_ENVIRONMENT="$HOME/noesis/.venv" uv --project "$HOME/noesis" sync --frozen
fi

printf '%s  %s\n' \
  "ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847" \
  "$HOME/noesis/src/tier0_sota/risk.py" | sha256sum -c -
```

### Rollback (WSL)

```bash
set -euo pipefail
git -C "$HOME/noesis" reset --hard "$(cat "$BACKUP_DIR/pre_rollout_sha.txt")"
```

## Step 4: Converge OpenBB Backend (`127.0.0.1:16900`) on Repo-Tracked Unit

### Apply (WSL)

```bash
set -euo pipefail
# shellcheck source=/dev/null
source "$BACKUP_DIR/env.sh"
mkdir -p "$BACKUP_DIR/openbb-systemd"
systemctl show -p FragmentPath,DropInPaths,WorkingDirectory,ActiveState,UnitFileState \
  tier0-openbb-backend.service > "$BACKUP_DIR/openbb-systemd/before.meta"
for p in /etc/systemd/system/tier0-openbb-backend.service /etc/systemd/system/tier0-openbb-backend.service.d; do
  if [[ -e "$p" ]]; then
    sudo cp -a "$p" "$BACKUP_DIR/openbb-systemd/"
  fi
done

sudo rm -rf /etc/systemd/system/tier0-openbb-backend.service.d
sudo install -m 0644 "$HOME/noesis/ops/systemd/tier0-openbb-backend.service" /etc/systemd/system/tier0-openbb-backend.service
sudo install -d -m 0755 /etc/systemd/system/tier0-openbb-backend.service.d
printf '[Service]\nUser=%s\nGroup=%s\n' "$(id -un)" "$(id -gn)" | \
  sudo tee /etc/systemd/system/tier0-openbb-backend.service.d/00-user.conf > /dev/null
sudo chmod 0644 /etc/systemd/system/tier0-openbb-backend.service.d/00-user.conf

sudo systemd-analyze verify --man=no /etc/systemd/system/tier0-openbb-backend.service
sudo systemctl daemon-reload
sudo systemctl enable --now tier0-openbb-backend.service
sudo systemctl restart tier0-openbb-backend.service
sudo systemctl is-active --quiet tier0-openbb-backend.service

curl -fsS --noproxy '*' --max-time 5 "http://127.0.0.1:16900/widgets.json" \
  | jq -e 'type == "object" and (keys | length) >= 32' > /dev/null
if [[ -d "$HOME/sota-data/openbb-tier0-backend" ]]; then
  mv "$HOME/sota-data/openbb-tier0-backend" "$HOME/sota-data/openbb-tier0-backend.retired-${ROLLOUT_TS}"
fi
```

### Rollback (WSL)

```bash
set -euo pipefail
# shellcheck source=/dev/null
source "$BACKUP_DIR/env.sh"
if [[ -d "$HOME/sota-data/openbb-tier0-backend.retired-${ROLLOUT_TS}" && ! -e "$HOME/sota-data/openbb-tier0-backend" ]]; then
  mv "$HOME/sota-data/openbb-tier0-backend.retired-${ROLLOUT_TS}" "$HOME/sota-data/openbb-tier0-backend"
fi
sudo rm -rf /etc/systemd/system/tier0-openbb-backend.service.d
if [[ -d "$BACKUP_DIR/openbb-systemd/tier0-openbb-backend.service.d" ]]; then
  sudo cp -a "$BACKUP_DIR/openbb-systemd/tier0-openbb-backend.service.d" /etc/systemd/system/
fi
if [[ -f "$BACKUP_DIR/openbb-systemd/tier0-openbb-backend.service" ]]; then
  sudo cp -a "$BACKUP_DIR/openbb-systemd/tier0-openbb-backend.service" /etc/systemd/system/tier0-openbb-backend.service
else
  sudo rm -f /etc/systemd/system/tier0-openbb-backend.service
fi
sudo systemctl daemon-reload
sudo systemctl restart tier0-openbb-backend.service
```

## Step 5: Recreate OTel/Grafana, Run Guard `17/17`, & Verify Custody Manifests

### Apply (WSL)

```bash
set -euo pipefail
compose_file="$HOME/noesis/docker/compose.sota.yml"
grep -qE 'otel/opentelemetry-collector-contrib:0\.167\.0@sha256:[0-9a-f]{64}' "$compose_file"
grep -qF 'logs/filelog' "$HOME/noesis/docker/otel-collector-config.yaml"

docker compose -f "$compose_file" up -d --force-recreate otel-collector grafana
docker inspect docker-otel-collector-1 docker-grafana-1 \
  | jq -e 'length == 2 and all(.[]; .State.Status == "running" and .State.Health.Status == "healthy")' > /dev/null
curl -fsS --noproxy '*' --max-time 5 "http://127.0.0.1:13133/" > /dev/null
curl -fsS --noproxy '*' --max-time 5 "http://127.0.0.1:9464/metrics" > /dev/null
curl -fsS --noproxy '*' --max-time 5 "http://127.0.0.1:13001/" > /dev/null

bash "$HOME/noesis/scripts/preflight_resume.sh"

data_root="${TIER0_DATA_ROOT:-$HOME/sota-data}"
jq -e '.verdict == "PASS" and .passed == true and .gates_passed == 17 and .gates_total == 17 and .portals_healthy == 15 and .portals_total == 15 and .paper_only == true and .live_execution_enabled == false' \
  "$data_root/manifests/workstation_preflight_resume_manifest.json" > /dev/null
(cd "$data_root/manifests" && sha256sum -c paper_farm_live_performance_manifest.json.sha256)
jq -e '.paper_only == true and .live_execution_enabled == false and .per_lane.ALPACA_PA1.inventory_parity_ok == true and .per_lane.ALPACA_PA1.reconcile_faults == 0' \
  "$data_root/manifests/paper_farm_live_performance_manifest.json" > /dev/null
jq -e '.paper_only == true and .live_execution_enabled == false and .inventory_parity_ok == true and .reconcile_faults == 0 and .reconcile_parked_fills_count == 0' \
  "$data_root/manifests/alpaca_pa1_live_automation_status.json" > /dev/null
jq -e '.paper_only == false and .live_execution_enabled == false and .all_shares_protected == true and .unprotected_shares_count == 0' \
  "$data_root/live/manifests/live_lane_performance_manifest.json" > /dev/null
jq -e '.paper_only == false and .live_execution_enabled == false and .all_shares_protected == true and .complete == true and .unprotected_shares_count == 0 and .fractional_unprotected_qty == "0"' \
  "$data_root/live/manifests/lossless_coverage_manifest.json" > /dev/null
jq -e '.paper_only == true and .live_execution_enabled == false and .all_shares_protected == true and .complete == true and .unprotected_shares_count == 0 and .fractional_unprotected_qty == "0"' \
  "$data_root/manifests/lossless_coverage_manifest.json" > /dev/null
jq -e '.paper_only == true and .live_execution_enabled == false and .worker_active == true and .native_submitter_wired == true and .unprotected_shares_count == 0' \
  "$data_root/manifests/ibkr_du_4002_live_automation_status.json" > /dev/null

systemctl is-active --quiet tier0-live-supervisor.service
```

### Rollback (WSL)

```bash
set -euo pipefail
# Execute Step 3 Rollback first to restore previous compose/collector SHAs, then recreate:
docker compose -f "$HOME/noesis/docker/compose.sota.yml" up -d --force-recreate otel-collector grafana
bash "$HOME/noesis/scripts/preflight_resume.sh"
```
