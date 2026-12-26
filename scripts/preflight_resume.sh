#!/usr/bin/env bash

# Idempotent Tier-0 SOTA Ecosystem Preflight & Post-Restart Seamless Resume Kit (WSL2/Linux).
# Supports: --reconcile, --json, --manifest <path>

# Filesystem helpers can be sourced for offline checks without probing services.
filesystem_type() {
  local fs
  fs=$(findmnt -n -o FSTYPE -T "$1" 2>/dev/null) || return 1
  [[ -n $fs ]] || return 1
  printf '%s\n' "$fs"
}

sync_hot_mirror() (
  local src=$1 dst=$2 dir=${2%/*} ancestor staged source_hash staged_hash fs src_stat dst_stat
  [[ -f "$src" && ! -L "$src" ]] || { echo source_missing; return; }
  # Refuse redirected paths, including symlinks to another filesystem or the archive.
  [[ "$(realpath -m -- "$dst")" == "$dst" && ( ! -e "$dst" || -f "$dst" ) ]] || { echo unsafe_destination; return; }
  ancestor=$dir
  while [[ ! -e "$ancestor" ]]; do ancestor=$(dirname -- "$ancestor"); done
  fs=$(filesystem_type "$ancestor") || { echo probe_error; return; }
  [[ $fs == ext4 ]] || { echo not_ext4; return; }
  if [[ -f "$dst" ]]; then
    src_stat=$(stat -c '%s:%y' -- "$src") || { echo stat_error; return; }
    dst_stat=$(stat -c '%s:%y' -- "$dst") || { echo stat_error; return; }
    if [[ $src_stat == "$dst_stat" ]] && cmp -s -- "$src" "$dst"; then echo current; return; fi
  fi
  [[ "$RECONCILE" == true ]] || { echo needs_sync; return; }
  # Publish only a complete verified file; readers may still have the old inode open.
  if ! mkdir -p -- "$dir" || ! staged=$(mktemp -- "$dir/.baseline.XXXXXXXX"); then echo sync_failed; return; fi
  trap 'rm -f -- "$staged"' EXIT
  if rsync -a --inplace -- "$src" "$staged" && source_hash=$(sha256sum <"$src") &&
      staged_hash=$(sha256sum <"$staged") && [[ "$source_hash" == "$staged_hash" ]] && mv -T -- "$staged" "$dst"; then
    echo synced
  else
    echo sync_failed
  fi
)

# Prefer the active Orca base to a requested migration. Without a setting, prefer
# the legacy bootstrap directory if present: an unused home directory proves no cutover.
workspace_posture() {
  local active=$1 legacy=$2 fs
  WORKSPACE_BASE=${active:-${TIER0_WORKSPACES_DIR:-${NOESIS_WORKSPACES_ROOT:-}}}
  if [[ -z $WORKSPACE_BASE ]]; then
    if [[ ! -d $legacy ]]; then WORKSPACE_STATUS=unconfigured; return; fi
    WORKSPACE_BASE=$legacy
  fi
  if [[ ! -d $WORKSPACE_BASE ]]; then WORKSPACE_STATUS=missing
  elif ! fs=$(filesystem_type "$WORKSPACE_BASE"); then WORKSPACE_STATUS=probe_error
  else
    case $fs in
      ext4) WORKSPACE_STATUS=native_ext4 ;;
      9p|drvfs) WORKSPACE_STATUS=legacy_9p_migration_pending ;;
      *) WORKSPACE_STATUS=unsupported_filesystem ;;
    esac
  fi
}

count_peer_worktrees() {
  local base=$1 legacy=$2 wt path
  local -A peers=()
  local -a candidates=()
  if [[ -n $base ]]; then candidates+=("$base"/noesis/* "$base"/noesis-*); fi
  if [[ -n $legacy ]]; then candidates+=("$legacy"/noesis/* "$legacy"/noesis-* "${legacy%/*}"/noesis-wt-*); fi
  for wt in "${candidates[@]}"; do
    [[ -d $wt ]] || continue
    path=$(realpath -e -- "$wt") || continue
    peers["$path"]=1
  done
  printf '%s\n' "${#peers[@]}"
}

github_project_id_from_origin() {
  local url="$1" slug=""
  url="${url%/}"
  if [[ "$url" =~ ^https?://[Gg][Ii][Tt][Hh][Uu][Bb]\.[Cc][Oo][Mm]/([^/]+/[^/]+)$ ]]; then
    slug="${BASH_REMATCH[1]}"
  elif [[ "$url" =~ ^(ssh://)?git@[Gg][Ii][Tt][Hh][Uu][Bb]\.[Cc][Oo][Mm][:/]([^/]+/[^/]+)$ ]]; then
    slug="${BASH_REMATCH[2]}"
  else
    return 1
  fi
  slug="${slug%.git}"
  [[ "$slug" =~ ^[^/]+/[^/]+$ ]] || return 1
  printf 'github:%s\n' "${slug,,}"
}

report_tmpfs_usage() {
  local path=$1 fs used user pct
  TMP_USED_PCT=null; TMP_PCT_STATUS=df_probe_error
  if pct=$(df --output=pcent "$path" 2>/dev/null) && [[ ${pct#*$'\n'} =~ ^[[:space:]]*(0|[1-9][0-9]*)%[[:space:]]*$ ]]; then
    TMP_USED_PCT=${BASH_REMATCH[1]}; TMP_PCT_STATUS=ok
  else log_line WARN "$path: percentage df probe_error"; fi
  TMP_BYTES=null
  if ! fs=$(filesystem_type "$path"); then TMP_BYTES_STATUS=findmnt_probe_error; log_line WARN "$path: findmnt probe_error"; return; fi
  if [[ $fs != tmpfs ]]; then TMP_BYTES_STATUS=not_tmpfs; log_line WARN "$path is not tmpfs"; return; fi
  if ! used=$(df -B1 --output=used "$path" 2>/dev/null) || [[ ! ${used#*$'\n'} =~ ^[[:space:]]*(0|[1-9][0-9]*)[[:space:]]*$ ]]; then
    TMP_BYTES_STATUS=df_probe_error; log_line WARN "$path: byte df probe_error"; return
  fi
  TMP_BYTES=${BASH_REMATCH[1]}
  TMP_BYTES_STATUS=ok
  if (( TMP_BYTES > 2 * 1024 ** 3 )); then
    # The probe worked, but usage is over the 2 GiB budget: the manifest says "warn", not "ok".
    TMP_BYTES_STATUS=warn
    # Embedded pytest sessions may have neither a .lock nor pytest in argv, so this guard never
    # prunes their directories, even during reconcile. tier0-wsl-tmp-prune.timer removes stale
    # ones after checking /proc for open references; pytest's own retention covers the rest.
    user=$(id -un) || user=unknown
    log_line WARN "$path tmpfs exceeds 2 GiB ($TMP_BYTES bytes); leaving $path/pytest-of-$user to tier0-wsl-tmp-prune.timer and pytest retention"
  fi
}

runtime_profile_health() {
  local profile=$1
  [[ -r "$profile" ]] || { echo missing; return; }
  # Inspect assignments only; never source host policy or print its contents.
  awk '
    { sub(/#.*/, "") }
    /TIER0_DUCKDB_THREADS=.*_tier0_clamp_int.*[[:space:]]8[[:space:]]+[0-9]+[[:space:]]+([^)]*[[:space:]])?4[ )]/ { inflated=1 }
    /TIER0_DUCKDB_THREADS.*==?[[:space:]]*"?4"?/ { checking_four=1 }
    checking_four && /TIER0_DUCKDB_THREADS="?8([";[:space:]]|$)/ { inflated=1 }
    /(^|[;[:space:]])fi([;[:space:]]|$)/ { checking_four=0 }
    /^[[:space:]]*(export[[:space:]]+)?[[:alnum:]_]+=[^;]*\/mnt\/z\/sota-cache([/}"[:space:]]|$)/ { cold=1 }
    END { if (inflated) print "duckdb_4_to_8"; if (cold) print "9p_cache_default"; if (!inflated && !cold) print "ok" }
  ' "$profile"
}

EXPECTED_RISK_SHA="ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847"
FORBIDDEN_LIVE_PORTS=(4001 7496 8798 8796)

wsl_tcp_sockets_on_ports() {
  local filter="" port
  local -a query=(ss -Htan)
  if [[ ${1:-} == --listeners ]]; then
    shift
    query=(timeout -k 1s 3s ss -Hltn)
  fi
  for port in "$@"; do
    filter+="${filter:+ or }sport = :$port or dport = :$port"
  done
  "${query[@]}" "( $filter )"
}

# Audit the selected checkout and passive WSL TCP state without opening a broker socket.
check_wsl_audit_safety() {
  local repo=$1 hits
  (cd "$repo" && printf '%s  %s\n' "$EXPECTED_RISK_SHA" src/tier0_sota/risk.py | sha256sum --check) || return 1
  jq -es 'length == 1 and .[0].safety_invariants.live_execution_enabled == false' \
    "$repo/ARCHITECTURE_MANIFEST.json" >/dev/null || { echo "FAIL live_execution_enabled" >&2; return 1; }
  hits=$(wsl_tcp_sockets_on_ports "${FORBIDDEN_LIVE_PORTS[@]}" 9223) || { echo "FAIL WSL TCP socket inspection" >&2; return 1; }
  [[ -z $hits ]] || { printf 'FAIL forbidden WSL TCP sockets\n%s\n' "$hits" >&2; return 1; }
  echo "live_execution_enabled=false forbidden_wsl_tcp_sockets=0"
}

probe_omniroute() {
  local -a units=(tier0-sota-pydantic-dbos-edgar.{timer,service} tier0-sota-promptfoo-regression.{timer,service})
  local unit props field load active file needed=false listeners row
  local -a fields
  local url=http://127.0.0.1:20128/api/health
  # Masking does not stop a running job. Check every unit even after finding demand.
  for unit in "${units[@]}"; do
    if ! props=$(timeout -k 1s 3s systemctl --user show --all -p LoadState,ActiveState,UnitFileState "$unit"); then
      echo "cannot read user unit $unit"
      return 1
    fi
    mapfile -t fields <<<"$props"
    if (( ${#fields[@]} != 3 )); then
      echo "cannot read user unit $unit"
      return 1
    fi
    load='' active='' file=unset
    for field in "${fields[@]}"; do
      case "$field" in
        LoadState=*) load=${field#*=} ;;
        ActiveState=*) active=${field#*=} ;;
        UnitFileState=*) file=${field#*=} ;;
      esac
    done
    case "$load:$file" in
      loaded:enabled|loaded:enabled-runtime) needed=true ;;
      loaded:disabled|loaded:static|masked:masked|masked:masked-runtime|not-found:) ;;
      *) echo "cannot read load or enablement state of $unit"; return 1 ;;
    esac
    case "$active" in
      active|activating|reloading|refreshing|deactivating) needed=true ;;
      inactive|failed) ;;
      *) echo "cannot read active state of $unit"; return 1 ;;
    esac
  done
  if ! listeners=$(wsl_tcp_sockets_on_ports --listeners 20128 2>&1); then
    echo "cannot read TCP listeners on :20128"
    return 1
  fi
  # Some ss failures print diagnostics alongside a partial listing and exit zero.
  while IFS= read -r row; do
    if [[ -n $row && $row != *":20128 "* ]]; then
      echo "cannot read TCP listeners on :20128"
      return 1
    fi
  done <<<"$listeners"
  # Mirrored WSL can time out on a closed port and reach a Windows listener absent from ss.
  # Check both addresses together without writing data. Only an open connection is an answer.
  local host i answered=''
  local -a hosts=(127.0.0.1 ::1) probes=()
  for host in "${hosts[@]}"; do
    timeout -k 1s 2s bash -c "exec 3<>/dev/tcp/$host/20128" 2>/dev/null &
    probes+=("$!")
  done
  for i in "${!probes[@]}"; do
    if wait "${probes[i]}"; then answered=${hosts[i]}; fi
  done
  if [[ -n $answered && -z $listeners ]]; then
    echo "$answered answers on :20128 but no WSL listener (possibly Windows)"
    return 1
  elif [[ -n $listeners && $needed == false ]]; then
    echo "unexpected listener on :20128"
    return 1
  elif [[ $needed == false ]]; then
    echo "off, no enabled job needs it (checked ${units[*]})"
  elif [[ -n $answered ]] && curl --noproxy '*' -fsS --max-time 3 "$url" |
      jq -es 'length == 1 and .[0].status == "ok"' >/dev/null; then
    echo "health=ok url=$url"
  else
    echo "$url unreachable or unhealthy"
    return 1
  fi
}

paper_farm_preflight() {
  PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$2/src" "$1" -c '
from datetime import datetime, timedelta, timezone
from pathlib import Path
import sys
from zoneinfo import ZoneInfo
from tier0_sota import engine, risk
from tier0_sota.live import ALPACA_LANE_PROFILES, PAPER_ALPACA_ENDPOINT, IbkrPaperAdapter
ibkr = IbkrPaperAdapter(Path(sys.argv[1]))
if PAPER_ALPACA_ENDPOINT != "https://paper-api.alpaca.markets" or ibkr.connection_spec["port"] != 4002:
    raise SystemExit("unexpected paper endpoint or IBKR port")
now = datetime.fromisoformat(sys.argv[2]) if sys.argv[2] else datetime.now(timezone.utc)
et = now.astimezone(ZoneInfo("America/New_York"))
day = et.date() + timedelta(days=int(et.hour >= 20))
calendar = engine.session_calendar_consistency(day)
if calendar["consistent"] is not True:
    raise SystemExit("calendar_unverified=" + calendar["reason"])
reason = "OPEN"
if not calendar["is_session"]:
    reason = "weekend" if day.weekday() >= 5 else "holiday"
elif et.hour == 20:
    # The NMS pause only explains an explicit CLOSED from the supervisor.
    # An overnight ATS can still be supervising during this hour.
    reason = "nightly_pause"
elif engine.classify_us_equity_session_et(int(now.timestamp()) * 10**9) == "CLOSED":
    reason = "early_close"
print("PREFLIGHT_OK", list(ALPACA_LANE_PROFILES), ibkr.connection_spec["port"],
      risk.MAX_STOP_LOSS_PCT, "session=" + reason)
' "$3" "${4:-}"
}

check_lossless_coverage() {
  python3 -I -S -c '
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

lane, path, max_age = sys.argv[1:]
def unsafe(reason):
    sys.exit(f"invalid or unsafe {lane} lossless coverage: {reason}")

if not max_age.isascii() or not max_age.isdecimal():
    sys.exit("TIER0_RECEIPT_MAX_AGE_SECS must be a nonnegative integer")
try:
    with Path(path).open("rb") as stream:
        raw = stream.read(2**20 + 1)
    if len(raw) > 2**20:
        unsafe("receipt exceeds 1 MiB")
    doc = json.loads(raw)
except (OSError, ValueError) as exc:
    unsafe(f"{path}: {exc}")
if not isinstance(doc, dict) or not (
    doc.get("schema_version") == "tier0.lossless-coverage.v1" and doc.get("environment") == lane
    and doc.get("live_execution_enabled") is False and doc.get("complete") is True
):
    unsafe("wrong schema, lane, execution flag or protection status")
count = doc.get("unprotected_shares_count")
if type(count) not in (int, float):
    unsafe("unprotected_shares_count must be zero")
if count != 0:
    unsafe(f"{lane} unprotected_shares_count={count} (must be zero)")
if doc.get("all_shares_protected") is not True:
    unsafe("wrong protection status")
if doc.get("orders_unreadable_accounts") not in (None, []):
    unsafe("orders_unreadable_accounts must be empty")
stamp = doc.get("generated_at_utc")
if not isinstance(stamp, str) or not stamp:
    unsafe("missing generated_at_utc")
try:
    generated = datetime.fromisoformat(stamp)
    age = (datetime.now(timezone.utc) - generated).total_seconds()
except (TypeError, ValueError):
    unsafe("generated_at_utc must be an ISO timestamp with a timezone")
if not -60 <= age <= int(max_age):
    unsafe(f"receipt age {age:.3f}s outside [-60, {max_age}] seconds")
print(f"{lane} unprotected_shares_count=0 generated_at_utc={stamp}")
' "$1" "$2" "${TIER0_RECEIPT_MAX_AGE_SECS:-120}"
}

# The guard puts mise shims first. The dispatcher cannot start under the 128 MiB cap.
reconcile_binary() {
  local bin target
  if ! bin=$(timeout -k 1s 5s mise which "$1" 2>/dev/null) || [[ -z "$bin" ]]; then
    bin=$(command -v "$1") || return 1
  fi
  # A failed mise lookup can leave command -v pointing back at the shim.
  [[ -f "$bin" && -x "$bin" && "$bin" != */shims/* ]] || return 1
  # Apple's realpath(1) already requires an existing path and has no GNU -e.
  # https://github.com/apple-oss-distributions/shell_cmds/blob/298787009e5432c5e4c378a077f98267077e3495/realpath/realpath.c#L53-L78
  if [[ $(command -p uname -s) == Darwin ]]; then
    target=$(command -p realpath -- "$bin") || return 1
    [[ -f "$target" && -x "$target" && "$target" -ef "$bin" ]] || return 1
  else
    target=$(command -p realpath -e -- "$bin") || return 1
  fi
  [[ ${target##*/} != mise && ! "$target" -ef "$(command -v mise)" ]] || return 1
  printf '%s\n' "$bin"
}

# Project just the producer fields used below, once, even when the history is large.
# Bound individual tokens and reject malformed or concatenated documents.
check_paper_farm_reconcile_health() {
  local path="$1/paper_farm_live_performance_manifest.json" jq_bin python_bin
  [[ -f "$path" ]] || { echo "DEGRADED reconcile=UNVERIFIED manifest_missing"; return 1; }
  jq_bin=$(reconcile_binary jq) || { echo "DEGRADED reconcile=UNVERIFIED jq_unresolved"; return 1; }
  python_bin=$(reconcile_binary python3) || { echo "DEGRADED reconcile=UNVERIFIED python3_unresolved"; return 1; }
  (
    set -o pipefail
    ulimit -v 131072 || return 1
    # shellcheck disable=SC2016  # jq program variables
    timeout 40s "$jq_bin" -nce --stream '
    def paper_check:
      length == 3 and .[0] == "per_lane" and
      (.[1] == "ALPACA_PA1" or .[1] == "ALPACA_PA2" or .[1] == "ALPACA_PA3") and
      (.[2] == "inventory_checked_at_utc" or .[2] == "inventory_parity_ok" or
       .[2] == "inventory_parity_reason" or .[2] == "reconcile_faults" or
       .[2] == "reconcile_parked_fills_count" or .[2] == "publication_generation_id");
    reduce (inputs | select((.[0] | length) <= 1 or .[0][0] == "paper_live_deployed_blockers"
                            or (.[0] | paper_check))) as $event ({};
      ($event[0]) as $p |
      if .done then error("multiple documents")
      elif ($p | length) == 0 or ($p[0] | type) != "string" then error("expected object")
      elif ($event | length) == 1 then
        if ($p | length) == 1 then .done = true else . end
      elif ($p | paper_check) then
        if (getpath($p) != null or ($event[1] | tostring | length) > 512) then error("invalid lane field")
        else setpath($p; $event[1]) end
      elif (["schema_version","paper_only","live_execution_enabled","generated_at_utc",
             "publication_generation_id","paper_live_deployed","paper_live_deployed_blockers",
             "execution_status"] | index($p[0])) == null then .
      elif ($p | length) == 1 or
           (($p | length) == 2 and $p[0] == "paper_live_deployed_blockers" and
            ($p[1] | type) == "number" and $p[1] < 128) then
        if (getpath($p) != null or ($event[1] | tostring | length) > 512) then error("invalid field")
        else setpath($p; $event[1]) end
      else error("unexpected field shape") end)
    | if .done then del(.done) else error("incomplete manifest") end
    ' "$path" | "$python_bin" -I -S -c '
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import re
import sys

directory, max_age, reason = sys.argv[1:]
def unsafe(reason):
    sys.exit(f"DEGRADED reconcile=UNVERIFIED invalid or unsafe paper farm performance manifest: {reason}")

if not max_age.isascii() or not max_age.isdecimal() or int(max_age) <= 0:
    unsafe("PAPER_FARM_MANIFEST_MAX_AGE_SECONDS must be a positive integer")
try:
    doc = json.load(sys.stdin)
except ValueError:
    unsafe("missing or unreadable projection")
if not isinstance(doc, dict):
    unsafe("manifest root must be a JSON object")
schema = doc.get("schema_version")
if schema != "tier0.paper-farm-live-performance.v1":
    unsafe(f"unexpected schema_version={schema!r}")
if doc.get("paper_only") is not True or doc.get("live_execution_enabled") is not False:
    unsafe("paper_only must be true and live_execution_enabled must be false")
stamp = doc.get("generated_at_utc")
if (
    not isinstance(stamp, str)
    or not stamp
    or stamp != stamp.strip()
    or ("T" not in stamp and "t" not in stamp and " " not in stamp)
):
    unsafe("missing or invalid generated_at_utc")
try:
    parsed_stamp = stamp[:-1] + "+00:00" if stamp.endswith(("Z", "z")) else stamp
    generated = datetime.fromisoformat(parsed_stamp)
except ValueError:
    unsafe("generated_at_utc must be a valid UTC ISO-8601 timestamp")
if generated.tzinfo is None or generated.utcoffset() != timedelta(0):
    unsafe("generated_at_utc must be a UTC ISO-8601 timestamp")
age = (datetime.now(timezone.utc) - generated).total_seconds()
print(f"schema={schema} generated_at_utc={generated.isoformat()} age_s={age:.1f}", flush=True)
if not -60 <= age <= int(max_age):
    unsafe(f"manifest age {age:.3f}s outside [-60, {max_age}] seconds")
deployed = doc.get("paper_live_deployed")
blockers = doc.get("paper_live_deployed_blockers")
if type(deployed) is not bool or not isinstance(blockers, list) or not all(
    isinstance(b, str) and b for b in blockers
):
    unsafe("missing or malformed deployment evidence")

closed = (reason in {"weekend", "nightly_pause", "holiday", "early_close"}
          and doc.get("execution_status") == "CLOSED"
          and "SUPERVISOR:CLOSED" in blockers and not deployed)
if closed:
    print(f"session=CLOSED reason={reason}")
faults = [b for b in blockers if not closed or not re.fullmatch(
    r"SUPERVISOR:CLOSED|ALPACA_PA[123]:worker_fills=[0-9]+", b
)]
issues = []
if not closed and reason in {"weekend", "holiday", "early_close"}:
    issues.append(f"session=CLOSED reason={reason} supervisor_inconsistent")
if faults or (not deployed and not closed) or (deployed and doc.get("execution_status") not in ("SUPERVISING", "ORDER_ACKNOWLEDGED")):
    issues.append(f"paper_live_deployed={str(deployed).lower()} blockers=" + ",".join(faults))

def utc(value):
    if not isinstance(value, str) or "T" not in value:
        return None
    try:
        result = datetime.fromisoformat(value[:-1] + "+00:00" if value.endswith("Z") else value)
    except ValueError:
        return None
    return result if result.utcoffset() == timedelta(0) else None

# A failed observer can leave both previous successes on disk. Its log is append-only,
# serialized by the observe lock. Read only the final complete record, never the history.
last_failure = None
try:
    with (Path(directory) / "observer_failed_intervals.jsonl").open("rb") as stream:
        size = stream.seek(0, 2)
        stream.seek(max(0, size - 65536))
        tail = stream.read(65536)
    if not tail.endswith(b"\n") or (size > len(tail) and b"\n" not in tail[:-1]):
        unsafe("incomplete observer failure record")
    failure = json.loads(tail[:-1].rsplit(b"\n", 1)[-1])
    last_failure = utc(failure.get("failed_at_utc")) if isinstance(failure, dict) else None
    if last_failure is None:
        unsafe("invalid observer failure timestamp")
except FileNotFoundError:
    pass  # The first failure creates this log.
except (OSError, ValueError, RecursionError):
    unsafe("unreadable observer failure record")

def failed(row):
    return (row.get("inventory_parity_reason") == "share_mismatch"
            or any(type(row.get(k)) is int and row[k] > 0
                   for k in ("reconcile_faults", "reconcile_parked_fills_count")))

def confirmed(row):
    return (row.get("inventory_parity_ok") is True and row.get("inventory_parity_reason") == "ok"
            and all(type(row.get(k)) is int and row[k] == 0
                    for k in ("reconcile_faults", "reconcile_parked_fills_count")))

for n in (1, 2, 3):
    alias = f"ALPACA_PA{n}"
    path = Path(directory) / f"alpaca_pa{n}_live_automation_status.json"
    try:
        with path.open("rb") as stream:
            data = stream.read(2**20 + 1)
        if len(data) > 2**20:
            raise ValueError("oversized")
        lane = json.loads(data)
    except (OSError, ValueError, RecursionError):
        lane = None
    if not isinstance(lane, dict) or lane.get("account_alias") != alias:
        lane = {}
    parked = lane.get("reconcile_parked_fills_count")
    status = lane.get("reconcile_status")
    proof = doc.get("per_lane", {}).get(alias, {})
    checked = utc(lane.get("inventory_checked_at_utc"))
    perf_gen = doc.get("publication_generation_id")
    lane_gen = lane.get("publication_generation_id")
    proof_gen = proof.get("publication_generation_id")
    gen_mismatch = not (
        isinstance(perf_gen, str) and perf_gen.strip()
        and isinstance(lane_gen, str) and lane_gen == perf_gen
        and isinstance(proof_gen, str) and proof_gen == perf_gen
    )
    if status == "FAILING" or failed(lane) or failed(proof):
        status = "FAILING"
    elif (status != "OK" or not confirmed(lane) or not confirmed(proof)
          or gen_mismatch
          or lane.get("reconcile_caught_up") is not True
          or lane.get("reconcile_cycle_backlog_remaining") is not False
          or checked is None or checked != utc(proof.get("inventory_checked_at_utc"))
          or checked > generated or (datetime.now(timezone.utc) - checked).total_seconds() > int(max_age)
          or (last_failure is not None and checked <= last_failure)):
        status = "UNVERIFIED"
    if status != "OK":
        detail = f"{alias}(reconcile_status={status},reconcile_parked_fills_count={str(parked)[:32]})"
        if any(r.get("inventory_parity_reason") == "share_mismatch" for r in (lane, proof)):
            detail += " inventory_parity=share_mismatch"
        elif last_failure is not None and checked is not None and checked <= last_failure:
            detail += " observer_failed_after_check"
        elif status == "UNVERIFIED":
            if gen_mismatch:
                detail += " publication_generation_mismatch"
            elif (lane.get("inventory_checked_at_utc") is None
                    and lane.get("inventory_parity_reason") == "not_checked"):
                detail += " inventory_confirmation_pending"
            elif checked is None:
                detail += " lane_inventory_timestamp_absent_or_invalid"
            elif checked != utc(proof.get("inventory_checked_at_utc")):
                detail += " inventory_timestamp_not_matched"
            elif checked > generated:
                detail += " inventory_check_after_publication"
            elif (datetime.now(timezone.utc) - checked).total_seconds() > int(max_age):
                detail += " inventory_check_stale"
            else:
                detail += " inventory_confirmation_pending"
        issues.append(detail)

if issues:
    print("DEGRADED", *issues)
    raise SystemExit(1)
if closed:
    raise SystemExit(3)
print("reconcile_health=ok lanes_checked=3 paper_live_deployed=true")
' "$1" "${PAPER_FARM_MANIFEST_MAX_AGE_SECONDS:-600}" "${2:-OPEN}"
  )
}

probe_all_portals() {
  local -a PORTAL_SPECS=(
    "xerj|http://127.0.0.1:19200/"
    "zensical|http://127.0.0.1:18010/"
    "mlflow|http://127.0.0.1:15000/"
    "dagster|http://127.0.0.1:13000/"
    "optuna-dashboard|http://127.0.0.1:18080/"
    "inspect-view|http://127.0.0.1:17575/"
    "prometheus|http://127.0.0.1:19090/"
    "grafana|http://127.0.0.1:13001/"
    "otel-telemetry|http://127.0.0.1:9464/metrics"
    "tearsheets|http://127.0.0.1:18793/"
    "finos-workspace|http://127.0.0.1:11420/"
    "finos-api|http://127.0.0.1:8000/health"
    "openbb-backend|http://127.0.0.1:16900/"
    "duckdb-ui|http://127.0.0.1:4213/"
    "otel-health|http://127.0.0.1:13133/"
  )
  PORTALS_JSON="[]"
  PORTALS_HEALTHY=0
  PORTALS_DOWN=()
  OTEL_NOTE=""
  CADDY_NOTE=""

  local hdr_tmp body_tmp spec
  hdr_tmp="$(mktemp)"
  body_tmp="$(mktemp)"
  # shellcheck disable=SC2064
  trap "rm -f '$hdr_tmp' '$body_tmp'" RETURN

  for spec in "${PORTAL_SPECS[@]}"; do
    local pname="${spec%%|*}"
    local purl="${spec#*|}"
    local code="000"
    local pok="false"
    local pnote=""

    : >"$hdr_tmp"
    : >"$body_tmp"
    if ! code="$(curl --noproxy '*' -sS -m 3 -D "$hdr_tmp" -o "$body_tmp" -w '%{http_code}' "$purl" 2>/dev/null)"; then code=000; fi
    if [[ "$code" =~ ^[23][0-9][0-9]$ ]]; then
      pok="true"
      case "$pname" in
        otel-telemetry)
          local otel_lines
          otel_lines="$(grep -Ec '^otelcol_[A-Za-z0-9_]+' "$body_tmp" || true)"
          if [[ "$otel_lines" -le 0 ]]; then
            pok="false"
          fi
          pnote="otelcol_lines=${otel_lines}"
          OTEL_NOTE="$pnote"
          ;;
        tearsheets)
          local srv_hdr
          srv_hdr="$(awk 'tolower($0) ~ /^server:/ {sub(/^[^:]*:[[:space:]]*/, ""); sub(/\r$/, ""); print; exit}' "$hdr_tmp")"
          if ! grep -qi 'caddy' <<<"$srv_hdr"; then
            pok="false"
          fi
          pnote="server=${srv_hdr}"
          CADDY_NOTE="$pnote"
          ;;
        zensical)
          if ! grep -q 'noesis' "$body_tmp"; then
            pok="false"
            pnote="canonical_title=false"
          else
            pnote="canonical_title=true"
          fi
          ;;
        finos-api)
          if ! grep -Eq '"success"[[:space:]]*:[[:space:]]*true' "$body_tmp"; then
            pok="false"
            pnote="health_ok=false"
          else
            pnote="health_ok=true"
          fi
          ;;
        openbb-backend)
          local obb_widgets
          obb_widgets="$(curl --noproxy '*' -sS -m 3 http://127.0.0.1:16900/widgets.json 2>/dev/null | jq -r 'if type=="object" then length else 0 end' 2>/dev/null || echo "0")"
          if [[ ! "$obb_widgets" =~ ^[0-9]+$ || "$obb_widgets" -lt 10 ]]; then
            pok="false"
          fi
          pnote="widgets=${obb_widgets}"
          ;;
      esac
    else
      pnote="http_code=${code}"
    fi

    if [[ "$pok" == "true" ]]; then
      PORTALS_HEALTHY=$((PORTALS_HEALTHY + 1))
    else
      PORTALS_DOWN+=("${pname}(${code}:${pnote})")
    fi

    PORTALS_JSON="$(jq \
      --arg name "$pname" \
      --arg url "$purl" \
      --argjson status_code "$((10#${code:-0}))" \
      --argjson ok "$pok" \
      --arg note "$pnote" \
      '. + [{name: $name, url: $url, status_code: $status_code, ok: $ok, note: $note}]' \
      <<<"$PORTALS_JSON")"
  done
}

# Owner backup gate (Item 736 Finding #4): the ext4 restic job's latest receipt must report a
# zero exit, a verified test restore and finished_at_utc within TIER0_RESTIC_BACKUP_MAX_AGE_SECS.
# Dual-drive (PR #317 R1 P1-2): when the receipt carries per-repo entries (producer v2
# `primary_z` / `secondary_c`, or `secondary_repo` / `repos[]`), every present entry must be an
# object with status "OK", restic_check_ok true, any restic_copy_ok / verified_restore_ok true
# (secondaries must carry restic_copy_ok true) and its own fresh UTC finished_at_utc; a configured
# secondary physical-drive copy that failed or is stale fails the gate closed.
check_restic_backup_receipt() {
  python3 -I -S -c '
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sys

path, max_age = sys.argv[1:]
def unsafe(reason):
    sys.exit(f"invalid or stale restic backup receipt: {reason}")

if not max_age.isascii() or not max_age.isdecimal() or int(max_age) <= 0:
    unsafe("TIER0_RESTIC_BACKUP_MAX_AGE_SECS must be a positive integer")
try:
    with Path(path).open("rb") as stream:
        raw = stream.read(2**20 + 1)
    if len(raw) > 2**20:
        unsafe("receipt exceeds 1 MiB")
    doc = json.loads(raw)
except (OSError, ValueError) as exc:
    unsafe(f"{path}: {exc}")
if not isinstance(doc, dict):
    unsafe("receipt root must be a JSON object")

def fresh_age(label, stamp):
    if not isinstance(stamp, str) or not stamp or stamp != stamp.strip():
        unsafe(f"missing or invalid {label}finished_at_utc")
    try:
        finished = datetime.fromisoformat(stamp[:-1] + "+00:00" if stamp.endswith(("Z", "z")) else stamp)
    except ValueError:
        unsafe(f"{label}finished_at_utc must be an ISO-8601 timestamp")
    if finished.tzinfo is None or finished.utcoffset() != timedelta(0):
        unsafe(f"{label}finished_at_utc must be a UTC ISO-8601 timestamp")
    age = (datetime.now(timezone.utc) - finished).total_seconds()
    if not -60 <= age <= int(max_age):
        unsafe(f"{label}receipt age {age:.0f}s outside [-60, {max_age}] seconds")
    return age

code = doc.get("exit_code")
if type(code) is not int or code != 0:
    unsafe(f"exit_code must be integer 0, got {code!r}")
if doc.get("verified_restore_ok") is not True:
    unsafe("verified_restore_ok must be true")
stamp = doc.get("finished_at_utc")
age = fresh_age("", stamp)

entries = [(k, doc[k], k != "primary_z") for k in ("primary_z", "secondary_c", "secondary_repo") if k in doc]
if "repos" in doc:
    repos = doc["repos"]
    if not isinstance(repos, list) or not repos:
        unsafe("repos must be a non-empty JSON array when present")
    entries += [(f"repos[{i}]", entry, False) for i, entry in enumerate(repos)]
for label, entry, is_copy in entries:
    if not isinstance(entry, dict):
        unsafe(f"{label} must be a JSON object")
    if entry.get("status") != "OK":
        status = entry.get("status")
        unsafe(f"{label}.status must be OK, got {status!r}")
    if entry.get("restic_check_ok") is not True:
        unsafe(f"{label}.restic_check_ok must be true")
    for flag in ("restic_copy_ok", "verified_restore_ok"):
        required = is_copy and flag == "restic_copy_ok"
        if (required or flag in entry) and entry.get(flag) is not True:
            unsafe(f"{label}.{flag} must be true")
    fresh_age(f"{label}.", entry.get("finished_at_utc"))
dual = ",".join(label for label, _, _ in entries) or "absent"
print(f"exit_code=0 verified_restore_ok=true finished_at_utc={stamp} age_s={age:.0f} dual_drive={dual}")
' "$1" "${TIER0_RESTIC_BACKUP_MAX_AGE_SECS:-129600}"
}

# Consume one systemctl show snapshot. Never infer process success from files,
# or attribute a skipped stage to this invocation using checkout or mtime.
convergence_attempt() {
  local python_bin output
  python_bin=$(reconcile_binary python3) || {
    echo '{"verdict":"unavailable","reason":"python3_unresolved"}'
    return 1
  }
  if ! output=$(timeout -k 1s 5s "$python_bin" -I -S -c '
import datetime, json, pathlib, re, sys

directory = pathlib.Path(sys.argv[1])
props = dict(line.split("=", 1) for line in sys.argv[2].splitlines() if "=" in line)
identity = props.get("InvocationID", "")
missing = "unavailable"

def unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("ambiguous verdict")
    return obj

def stage(name, label):
    if not re.fullmatch("[0-9a-f]{32}", identity) or identity == "0" * 32:
        return {}, "invocation_unavailable"
    try:
        doc = json.loads((directory / name).read_bytes(), object_pairs_hook=unique)
    except FileNotFoundError:
        return {}, label + "_missing"
    except OSError:
        return {}, label + "_unreadable"
    except (ValueError, RecursionError):
        return {}, label + "_invalid"
    if not isinstance(doc, dict):
        return {}, label + "_invalid"
    if doc.get("invocation_id") != identity:
        return {}, label + "_stale"
    code = doc.get("exit_code")
    if type(code) is not int or code not in (0, 1):
        return {}, label + "_invalid"
    if doc.get("verdict") != ("FAIL" if code else "PASS") or doc.get("ok") is not (code == 0):
        return {}, label + "_inconsistent"
    # One invocation covers both commands. Keep a coherent failure, but do not
    # attribute a result to a slot unless its schema and mode match the unit.
    if label == "audit":
        if doc.get("schema_version") != "tier0.multi-runtime-convergence.v1":
            return doc, "audit_schema"
        if doc.get("offline") is not False:
            return doc, "audit_mode"
    else:
        if doc.get("schema_version") != "tier0.sota-multi-runtime-tracking.v1":
            return doc, "tracking_schema"
        if doc.get("mode") != "live" or doc.get("tab_enforced") is not False:
            return doc, "tracking_mode"
    return doc, None

def tab_claim(tab):
    if not isinstance(tab, dict):
        return missing, "tab_missing"
    state = tab.get("verdict")
    if state in ("unverified", missing):
        return state, None
    if state == "verified":
        return "unverified", "tab_legacy_verified"
    if state != "self-attested":
        return missing, "tab_invalid"
    if tab.get("execution_bound") is not False:
        return "unverified", "tab_execution_bound"
    producer = tab.get("producer")
    if not isinstance(producer, str) or not producer.strip():
        return "unverified", "tab_producer"
    revision = tab.get("recorded_revision")
    if not isinstance(revision, str) or not re.fullmatch("[0-9a-f]{40}", revision):
        return "unverified", "tab_revision"
    if tab.get("producer_completed") is not True:
        return "unverified", "tab_completion"
    try:
        end = datetime.datetime.fromisoformat(tab.get("ended_at_utc"))
    except (TypeError, ValueError):
        return "unverified", "tab_end_time"
    if end.tzinfo != datetime.timezone.utc:
        return "unverified", "tab_end_time"
    return state, None

audit, audit_error = stage("multi_runtime_convergence_status.json", "audit")
tracking, tracking_error = stage("sota_multi_runtime_tracking_manifest.json", "tracking")
stage_failed = audit.get("exit_code") == 1 or tracking.get("exit_code") == 1
if audit_error:
    audit = {}
if tracking_error:
    tracking = {}
result = props.get("Result")
code = props.get("ExecMainCode")
status = props.get("ExecMainStatus", "")
observed = int(status) if code == "1" and status.isdecimal() else None
state, tab_error = tab_claim(tracking.get("tab_evidence")) if tracking else (missing, None)
verdict = missing
reason = audit_error or tracking_error or "service_result_unavailable"
if (result and result != "success") or props.get("ActiveState") == "failed":
    verdict, reason = "FAIL", "service_failed"
elif code in ("2", "3") or observed:
    verdict, reason = "FAIL", "process_failed"
elif stage_failed:
    verdict, reason = "FAIL", "stage_failed"
elif (props.get("ActiveState") == "inactive" and result == "success"
      and observed == 0 and audit and tracking):
    verdict, reason = "PASS", None
print(json.dumps(dict(verdict=verdict, reason=reason, audit=audit.get("verdict", missing),
    audit_error=audit_error, tracking_error=tracking_error,
    tracking=tracking.get("verdict", missing), declared_exit_code=tracking.get("exit_code"),
    observed_exit_code=observed, tab=state, tab_error=tab_error),
    separators=(",", ":")))
' "$1" "$2"); then
    echo '{"verdict":"unavailable","reason":"reader_failed"}'
    return 1
  fi
  if ! jq -se 'length == 1 and (.[0].verdict | IN("PASS","FAIL","unavailable"))' <<<"$output" >/dev/null 2>&1; then
    echo '{"verdict":"unavailable","reason":"reader_invalid_output"}'
    return 1
  fi
  printf '%s\n' "$output"
}

if [[ ${BASH_SOURCE[0]} != "$0" ]]; then return 0; fi
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
guard_digest=$(sha256sum < "${BASH_SOURCE[0]}")
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd -P)"
DATA_ROOT="${TIER0_DATA_ROOT:-${REPO_ROOT%/*}/sota-data}"
# Ensure user-systemd calls work under non-login/system-unit contexts when bus exists.
export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"
if [[ -z "${DBUS_SESSION_BUS_ADDRESS:-}" && -S "${XDG_RUNTIME_DIR}/bus" ]]; then
  export DBUS_SESSION_BUS_ADDRESS="unix:path=${XDG_RUNTIME_DIR}/bus"
fi
MANIFEST_PATH="${DATA_ROOT}/manifests/workstation_preflight_resume_manifest.json"
EXPECTED_WSL_DISTRO="${TIER0_WSL_DISTRO:-Noesis-SOTA}"
EXPECTED_CHARTER_SHA="06106453f5f67890c4fa342869add2897f20b7bade06283ee411823261b0a2c2"
EXPECTED_ORIGIN_SLUG="seathatflowsinourveins/noesis"
SYSTEMD_UNITS=(
  "tier0-duckdb-ui"
  "tier0-openbb-backend"
  "tier0-openbb-odp"
  "tier0-ollama-docker-bridge"
  "tier0-paper-farm-execution"
)
# Intentionally retired units (RefuseManualStart=yes under 90-item57-loopback.conf):
# never started or re-enabled on --reconcile; expected inactive in wsl_systemd_services.
RETIRED_SYSTEMD_UNITS=(
  "tier0-openbb-docker-bridge"
  "tier0-openbb-odp-docker-bridge"
)
SYSTEMD_TIMERS=(
  "tier0-compounding-loop.timer"
  "tier0-early-mover-compound.timer"
  "tier0-live-tier1-telemetry.timer"
  "tier0-multi-runtime-convergence.timer"
  "tier0-paper-farm-observe.timer"
  "tier0-workstation-sota-guard.timer"
)
# Item 736 Finding #13: tier0-wsl-cache-reclaim.timer is retired from the required set. It is
# observed and reported (optional=...) but never counted, required or started on --reconcile.
OPTIONAL_SYSTEMD_TIMERS=(
  "tier0-wsl-cache-reclaim.timer"
)

RECONCILE=false
JSON_OUT=false

usage() {
  cat <<'EOF'
Usage: scripts/preflight_resume.sh [--reconcile] [--json] [--manifest <path>]
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --reconcile)
      RECONCILE=true
      shift
      ;;
    --json)
      JSON_OUT=true
      shift
      ;;
    --manifest)
      if [[ $# -lt 2 ]]; then
        echo "Missing argument for --manifest" >&2
        exit 2
      fi
      MANIFEST_PATH="$2"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if ! command -v jq >/dev/null 2>&1; then
  echo "jq is required for scripts/preflight_resume.sh" >&2
  exit 1
fi

GATES_JSON="{}"
FAILURES_JSON="[]"
ACTIONS_JSON="[]"
GATES_PASSED=0
GATES_TOTAL=0

log_line() {
  local tag="$1"
  local msg="$2"
  if [[ "$JSON_OUT" != "true" ]]; then
    printf '[%s] %s\n' "$tag" "$msg"
  fi
}

record_gate() {
  local name="$1"
  local ok="$2"
  local detail="$3"
  GATES_TOTAL=$((GATES_TOTAL + 1))
  if [[ "$ok" == "true" ]]; then
    GATES_PASSED=$((GATES_PASSED + 1))
    log_line "OK" "${name}: ${detail}"
  elif [[ "$ok" == null ]]; then
    log_line "CLOSED" "${name}: ${detail}"
  else
    log_line "FAIL" "${name}: ${detail}"
    FAILURES_JSON="$(jq --arg msg "${name}: ${detail}" '. + [$msg]' <<<"$FAILURES_JSON")"
  fi
  GATES_JSON="$(jq \
    --arg name "$name" \
    --argjson ok "$ok" \
    --arg detail "$detail" \
    '.[$name] = {ok: $ok, detail: $detail}' <<<"$GATES_JSON")"
}

record_action() {
  local action="$1"
  local ok="$2"
  local detail="$3"
  ACTIONS_JSON="$(jq \
    --arg action "$action" \
    --argjson ok "$ok" \
    --arg detail "$detail" \
    '. + [{action: $action, ok: $ok, detail: $detail}]' <<<"$ACTIONS_JSON")"
}

# Validate the actual
# checkout, its sibling data directory and both backing filesystems before any
# reconciliation or manifest publication (including mkdir on a missing mount).
case "$REPO_ROOT" in
  /mnt/z/noesis) layout=disk_z ;;
  "$HOME/noesis") layout=native ;;
  *) layout=unknown ;;
esac
root_fs_ok() {
  case "$layout:$(filesystem_type "$1")" in
    disk_z:9p|disk_z:drvfs|native:ext4) return 0 ;;
    *) return 1 ;;
  esac
}
if [[ "${TIER0_REPO_ROOT:-$REPO_ROOT}" != "$REPO_ROOT" || "$DATA_ROOT" != "${REPO_ROOT%/*}/sota-data" ||
      ! -d "$DATA_ROOT" || "$(realpath -e -- "$DATA_ROOT")" != "$DATA_ROOT" ]] ||
    ! root_fs_ok "$REPO_ROOT" || ! root_fs_ok "$DATA_ROOT"; then
  echo "FAIL disk_z_env: checkout=$REPO_ROOT TIER0_REPO_ROOT=${TIER0_REPO_ROOT:-unset} data=$DATA_ROOT layout=$layout" >&2
  exit 1
fi
export TIER0_REPO_ROOT="$REPO_ROOT" TIER0_DATA_ROOT="$DATA_ROOT"

# 1. Fail-closed zero live broker ports (:4001/:7496/:8798/:8796)
LIVE_BROKER_PORTS_CLEAR=false
LIVE_BROKER_PORTS_REASON="WSL TCP socket inspection failed"
if ! LIVE_HITS=$(wsl_tcp_sockets_on_ports "${FORBIDDEN_LIVE_PORTS[@]}"); then
  record_gate "live_broker_ports_zero" "false" "WSL TCP socket inspection failed"
elif [[ -z $LIVE_HITS ]]; then
  LIVE_BROKER_PORTS_CLEAR=true
  LIVE_BROKER_PORTS_REASON="clear"
  record_gate "live_broker_ports_zero" "true" "listeners=0 forbidden=4001,7496,8798,8796"
else
  LIVE_BROKER_PORTS_REASON="forbidden_sockets_detected"
  record_gate "live_broker_ports_zero" "false" "forbidden_sockets=$LIVE_HITS"
fi

# 2. WSL2 distro check == Noesis-SOTA
ACTUAL_DISTRO="${WSL_DISTRO_NAME:-}"
if [[ -z "$ACTUAL_DISTRO" ]] && command -v wslpath >/dev/null 2>&1; then
  # A service can lack WSL_DISTRO_NAME. WSL resolves its Linux root to the registered distro's UNC share.
  if distro_unc="$(wslpath -m / 2>/dev/null)" && [[ "$distro_unc" =~ ^//(wsl\.localhost|wsl\$)/([^/]+)/?$ ]]; then
    ACTUAL_DISTRO="${BASH_REMATCH[2]}"
  fi
fi
if [[ "$ACTUAL_DISTRO" == "$EXPECTED_WSL_DISTRO" ]]; then
  record_gate "wsl_default_distro" "true" "distro=${ACTUAL_DISTRO} expected=${EXPECTED_WSL_DISTRO}"
else
  record_gate "wsl_default_distro" "false" "distro=${ACTUAL_DISTRO:-unset} expected=${EXPECTED_WSL_DISTRO}"
fi

# Published listeners (including tier0-marimo-workbench.service), trading
# producers and Compose bindings have separate operating owners. Observe them
# below. Only restart an already-enabled, non-parkable internal timer here,
# and only after live broker port observation succeeded with zero traffic.
if [[ "$RECONCILE" == "true" ]]; then
  if [[ "$LIVE_BROKER_PORTS_CLEAR" != "true" ]]; then
    record_action "wsl_systemd_reconcile" "false" "blocked: live_broker_ports_zero not clear (${LIVE_BROKER_PORTS_REASON}); no timers started"
  else
    SYS_OK=true
    RECONCILE_NOTES=()
    for tmr in tier0-live-tier1-telemetry.timer tier0-paper-farm-observe.timer; do
      tenabled_rc=0
      tenabled_state="$(systemctl is-enabled "$tmr" 2>/dev/null)" || tenabled_rc=$?
      if [[ "$tenabled_rc" -ne 0 || ( "$tenabled_state" != "enabled" && "$tenabled_state" != "enabled-runtime" ) ]]; then
        SYS_OK=false
        RECONCILE_NOTES+=("${tmr}:skip_ineligible(rc=${tenabled_rc},enabled=${tenabled_state:-empty})")
        continue
      fi
      tactive_rc=0
      tactive_state="$(systemctl is-active "$tmr" 2>/dev/null)" || tactive_rc=$?
      if [[ "$tactive_rc" -eq 0 && "$tactive_state" == "active" ]]; then
        continue
      elif [[ "$tactive_rc" -eq 3 && "$tactive_state" == "inactive" ]]; then
        if [[ "$(id -u)" -eq 0 ]]; then
          if ! systemctl start "$tmr"; then
            SYS_OK=false
            RECONCILE_NOTES+=("${tmr}:start_failed")
          fi
        else
          if ! sudo -n systemctl start "$tmr"; then
            SYS_OK=false
            RECONCILE_NOTES+=("${tmr}:start_failed")
          fi
        fi
      else
        SYS_OK=false
        RECONCILE_NOTES+=("${tmr}:skip_unreadable_or_non_inactive(rc=${tactive_rc},active=${tactive_state:-empty})")
      fi
    done
    if [[ "${#RECONCILE_NOTES[@]}" -eq 0 ]]; then
      record_action "wsl_systemd_reconcile" "$SYS_OK" "enabled operational timers only; services and Compose bindings observed"
    else
      record_action "wsl_systemd_reconcile" "$SYS_OK" "enabled operational timers only; issues=${RECONCILE_NOTES[*]}"
    fi
  fi

  if [[ -b /dev/sdc && -r /proc/swaps ]]; then
    if ! awk 'NR>1 {print $1}' /proc/swaps | grep -x '/dev/sdc' >/dev/null; then
      log_line "RECONCILE" "Re-enabling WSL /dev/sdc swap..."
      if sudo -n swapon /dev/sdc >/dev/null 2>&1; then
        record_action "wsl_swap_reconcile" "true" "device=/dev/sdc enabled=true"
      else
        record_action "wsl_swap_reconcile" "false" "device=/dev/sdc swapon_failed=true"
      fi
    fi
  fi

  if command -v systemctl >/dev/null 2>&1; then
    if [[ -r /sys/fs/cgroup/user.slice/cpu.weight ]]; then
      CUR_USER_WEIGHT="$(tr -d '[:space:]' </sys/fs/cgroup/user.slice/cpu.weight 2>/dev/null || true)"
      if [[ -n "$CUR_USER_WEIGHT" && "$CUR_USER_WEIGHT" != "200" ]]; then
        if sudo -n systemctl set-property user.slice CPUWeight=200 >/dev/null 2>&1; then
          record_action "cgroup_user_slice_weight" "true" "prev=${CUR_USER_WEIGHT} target=200"
        else
          record_action "cgroup_user_slice_weight" "false" "prev=${CUR_USER_WEIGHT} target=200"
        fi
      fi
    fi
    if [[ -r /sys/fs/cgroup/system.slice/cpu.weight ]]; then
      CUR_SYS_WEIGHT="$(tr -d '[:space:]' </sys/fs/cgroup/system.slice/cpu.weight 2>/dev/null || true)"
      if [[ -n "$CUR_SYS_WEIGHT" && "$CUR_SYS_WEIGHT" != "400" ]]; then
        if sudo -n systemctl set-property system.slice CPUWeight=400 >/dev/null 2>&1; then
          record_action "cgroup_system_slice_weight" "true" "prev=${CUR_SYS_WEIGHT} target=400"
        else
          record_action "cgroup_system_slice_weight" "false" "prev=${CUR_SYS_WEIGHT} target=400"
        fi
      fi
    fi
  fi
fi

# 3. Verify WSL2 systemd services (required active + intentionally retired units)
SYS_ACTIVE=0
SYS_INACTIVE=()
SYS_RETIRED=()
for unit in "${SYSTEMD_UNITS[@]}"; do
  state="$(systemctl is-active "$unit" 2>/dev/null)" || :
  state="${state:-unknown}"
  if [[ "$state" == "active" ]]; then
    SYS_ACTIVE=$((SYS_ACTIVE + 1))
  else
    SYS_INACTIVE+=("${unit}=${state}")
  fi
done
for unit in "${RETIRED_SYSTEMD_UNITS[@]}"; do
  state="$(systemctl is-active "$unit" 2>/dev/null)" || :
  state="${state:-unknown}"
  if [[ "$state" == "inactive" ]]; then
    SYS_RETIRED+=("${unit}=retired")
  else
    SYS_INACTIVE+=("${unit}=${state}(retired_must_be_inactive)")
  fi
done
if [[ "$SYS_ACTIVE" -eq "${#SYSTEMD_UNITS[@]}" && "${#SYS_INACTIVE[@]}" -eq 0 ]]; then
  record_gate "wsl_systemd_services" "true" "active=${SYS_ACTIVE}/${#SYSTEMD_UNITS[@]} retired=${SYS_RETIRED[*]:-none}"
else
  record_gate "wsl_systemd_services" "false" "active=${SYS_ACTIVE}/${#SYSTEMD_UNITS[@]} retired=${SYS_RETIRED[*]:-none} inactive=${SYS_INACTIVE[*]}"
fi

# 3b. Verify WSL2 Tier-0 automation timers (active, enabled, and paired service last Result clean)
TMR_OK=0
TMR_ISSUES=()
TMR_HELD=()
convergence='{"verdict":"unavailable","reason":"timer_parked"}'
for tmr in "${SYSTEMD_TIMERS[@]}"; do
  tstate_rc=0
  tstate="$(systemctl is-active "$tmr" 2>/dev/null)" || tstate_rc=$?
  tstate="${tstate:-unknown}"
  tenabled_rc=0
  tenabled="$(systemctl is-enabled "$tmr" 2>/dev/null)" || tenabled_rc=$?
  tenabled="${tenabled:-unknown}"
  svc="${tmr%.timer}.service"
  sactive_rc=0
  sactive="$(systemctl show -p ActiveState --value "$svc" 2>/dev/null)" || { sactive="unknown"; sactive_rc=1; }
  [[ -n "$sactive" ]] || sactive="empty"
  sload_rc=0
  sload="$(systemctl show -p LoadState --value "$svc" 2>/dev/null)" || { sload="unknown"; sload_rc=1; }
  [[ -n "$sload" ]] || sload="empty"
  case "$tmr" in
    tier0-compounding-loop.timer|tier0-early-mover-compound.timer)
      if [[ ! -f /etc/noesis/item111-d5-research-authorized ]]; then
        if [[ "$tstate" == inactive && "$tenabled" =~ ^(disabled|masked|masked-runtime)$ && "$sactive_rc" -eq 0 && "$sload_rc" -eq 0 && "$sactive" == inactive && "$sload" == loaded ]]; then
          TMR_HELD+=("$tmr(frozen)")
          TMR_OK=$((TMR_OK + 1))
        else
          sresult_rc=0
          sresult="$(systemctl show -p Result --value "$svc" 2>/dev/null)" || { sresult="unknown"; sresult_rc=1; }
          scond_rc=0
          scond_result="$(systemctl show -p ConditionResult --value "$svc" 2>/dev/null)" || { scond_result="unknown"; scond_rc=1; }
          cond_dbus_ok=false
          cond_reason="not_checked"
          if [[ "$sactive_rc" -ne 0 || "$sload_rc" -ne 0 || "$sactive" != inactive || "$sload" != loaded ]]; then
            cond_reason="svc_state_or_load_invalid"
          elif [[ "$sresult_rc" -ne 0 || ( "$sresult" != "success" && -n "$sresult" ) ]]; then
            cond_reason="svc_result_invalid"
          elif [[ "$scond_rc" -ne 0 || ( "$scond_result" != "no" && -n "$scond_result" ) ]]; then
            cond_reason="condition_result_invalid"
          elif ! command -v busctl >/dev/null 2>&1; then
            cond_reason="busctl_unavailable"
          else
            obj_json=""
            obj=""
            cond_json=""
            if ! obj_json="$(busctl --json=short call org.freedesktop.systemd1 /org/freedesktop/systemd1 org.freedesktop.systemd1.Manager GetUnit s "$svc" 2>/dev/null)"; then
              cond_reason="busctl_get_unit_failed"
            elif ! obj="$(jq -r 'if (.data | type == "array") and (.data[0] | type == "string") and (.data[0] | startswith("/")) then .data[0] else empty end' <<<"$obj_json" 2>/dev/null)" || [[ -z "$obj" ]]; then
              cond_reason="busctl_get_unit_invalid"
            elif ! cond_json="$(busctl --json=short get-property org.freedesktop.systemd1 "$obj" org.freedesktop.systemd1.Unit Conditions 2>/dev/null)" || [[ -z "$cond_json" ]]; then
              cond_reason="busctl_get_conditions_failed"
            elif ! jq -e '
              .type == "a(sbbsi)"
              and (.data | type == "array")
              and any(
                .data[]?;
                (type == "array")
                and (length == 5)
                and (.[0] == "ConditionPathExists")
                and (.[1] == false)
                and (.[2] == false)
                and (.[3] == "/etc/noesis/item111-d5-research-authorized")
                and ((.[4] | type == "number") and (.[4] <= 0))
              )
            ' <<<"$cond_json" >/dev/null 2>&1; then
              cond_reason="dbus_condition_missing_or_met"
            else
              cond_dbus_ok=true
              cond_reason="ok"
            fi
          fi
          if [[ "$cond_dbus_ok" == "true" ]]; then
            TMR_HELD+=("$tmr(frozen-condition)")
            TMR_OK=$((TMR_OK + 1))
          else
            TMR_ISSUES+=("$tmr(research frozen,active=$tstate,enabled=$tenabled,svc_state=$sactive,load=$sload,svc_result=${sresult:-empty},cond_result=${scond_result:-empty},cond_dbus=$cond_reason)")
          fi
        fi
        continue
      fi ;;
    tier0-multi-runtime-convergence.timer|tier0-workstation-sota-guard.timer)
      if [[ "$tstate" == inactive && "$tenabled" =~ ^(disabled|masked|masked-runtime)$ &&
            "$sactive_rc" -eq 0 && "$sload_rc" -eq 0 &&
            ( "$sactive" == inactive || ( "$tmr" == tier0-workstation-sota-guard.timer && ( "$sactive" == activating || "$sactive" == failed ) ) ) &&
            "$sload" == loaded ]]; then
        TMR_HELD+=("$tmr(parked)")
        TMR_OK=$((TMR_OK + 1))
        continue
      fi ;;
  esac
  sresult_rc=0
  sresult="$(systemctl show -p Result --value "$svc" 2>/dev/null)" || { sresult="unknown"; sresult_rc=1; }
  sexec_rc=0
  sexec_ts="$(systemctl show -p ExecMainStartTimestampMonotonic --value "$svc" 2>/dev/null)" || { sexec_ts="unknown"; sexec_rc=1; }
  svc_state_ok=false
  if [[ "$sload_rc" -eq 0 && "$sactive_rc" -eq 0 && "$sload" == "loaded" ]]; then
    case "$sactive" in
      inactive|active|activating) svc_state_ok=true ;;
    esac
  fi
  svc_result_ok=false
  if [[ "$svc_state_ok" == "true" && "$sresult_rc" -eq 0 ]]; then
    if [[ "$sresult" == "success" ]] || [[ -z "$sresult" && "$sexec_rc" -eq 0 && "$sexec_ts" == "0" ]]; then
      svc_result_ok=true
    fi
  fi
  if [[ "$tmr" == tier0-multi-runtime-convergence.timer ]]; then
    if properties="$(systemctl show -p InvocationID -p ActiveState -p Result -p ExecMainCode -p ExecMainStatus "$svc" 2>/dev/null)"; then
      # The reader emits a named unavailable result on resolver or interpreter failure.
      # Preserve known failures. Absent evidence alone adds no new timer gate.
      if convergence="$(convergence_attempt "$DATA_ROOT/manifests" "$properties")" &&
         jq -e '.verdict == "FAIL"' <<<"$convergence" >/dev/null 2>&1; then
        svc_result_ok=false
      fi
    else
      convergence='{"verdict":"unavailable","reason":"systemctl_show_failed"}'
    fi
  fi
  # Never feed the previous guard failure back into this run. The timer,
  # service load, state reads and every other paired Result remain mandatory.
  if [[ "$tmr" == tier0-workstation-sota-guard.timer && "$sload" == loaded &&
        "$sload_rc" == 0 && "$sactive_rc" == 0 && "$sresult_rc" == 0 &&
        "$sactive" =~ ^(inactive|active|activating|failed)$ ]]; then
    svc_result_ok=true
  fi
  if [[ "$tstate_rc" -eq 0 && "$tstate" == "active" && "$tenabled_rc" -eq 0 && ( "$tenabled" == "enabled" || "$tenabled" == "enabled-runtime" ) && "$svc_result_ok" == "true" ]]; then
    TMR_OK=$((TMR_OK + 1))
  else
    show_err=""
    if [[ "$sload_rc" -ne 0 || "$sactive_rc" -ne 0 || "$sresult_rc" -ne 0 || "$sexec_rc" -ne 0 ]]; then
      show_err=",show_read_error=true"
    fi
    TMR_ISSUES+=("${tmr}(timer_active=${tstate},enabled=${tenabled},load=${sload},active=${sactive},svc_result=${sresult},exec_ts=${sexec_ts}${show_err})")
  fi
done
TMR_OPTIONAL=()
for tmr in "${OPTIONAL_SYSTEMD_TIMERS[@]}"; do
  ostate="$(systemctl is-active "$tmr" 2>/dev/null)" || :
  oenabled="$(systemctl is-enabled "$tmr" 2>/dev/null)" || :
  TMR_OPTIONAL+=("${tmr}(active=${ostate:-unknown},enabled=${oenabled:-unknown})")
done
if [[ "$TMR_OK" -eq "${#SYSTEMD_TIMERS[@]}" ]]; then
  record_gate "wsl_systemd_timers" "true" "healthy=${TMR_OK}/${#SYSTEMD_TIMERS[@]} held=${TMR_HELD[*]:-none} convergence=$convergence optional=${TMR_OPTIONAL[*]:-none}"
else
  record_gate "wsl_systemd_timers" "false" "healthy=${TMR_OK}/${#SYSTEMD_TIMERS[@]} held=${TMR_HELD[*]:-none} convergence=$convergence optional=${TMR_OPTIONAL[*]:-none} issues=${TMR_ISSUES[*]}"
fi

# 4. Verify Docker Compose stack
# Query the declared alerting profile and its running containers. A held or
# missing consumer is visible even if ten other containers are still healthy.
compose=(docker compose --env-file /dev/null -p docker -f "$REPO_ROOT/docker/compose.sota.yml" --profile alerting)
DOCKER_RUNNING=0
DOCKER_TOTAL=0
DOCKER_UNHEALTHY=()
declare -A seen_services=()
if expected_services=$("${compose[@]}" config --services) &&
    rows=$("${compose[@]}" ps --orphans=false --format '{{.Service}}|{{.State}}|{{.Health}}'); then
  while IFS='|' read -r service state health; do
    [[ -n "$service" ]] || continue
    seen_services["$service"]=1
    DOCKER_TOTAL=$((DOCKER_TOTAL + 1))
    if [[ "$state" == running && ( -z "$health" || "$health" == healthy ) ]]; then
      DOCKER_RUNNING=$((DOCKER_RUNNING + 1))
    else
      DOCKER_UNHEALTHY+=("$service($state,${health:-no_healthcheck})")
    fi
  done <<<"$rows"
  while IFS= read -r service; do
    if [[ -n "$service" && ! -v "seen_services[$service]" ]]; then DOCKER_UNHEALTHY+=("$service(absent)"); fi
  done <<<"$expected_services"
else
  DOCKER_UNHEALTHY+=("compose inspection failed")
fi
if [[ -n "$expected_services" && "$DOCKER_TOTAL" -ge 10 && "$DOCKER_RUNNING" -eq "$DOCKER_TOTAL" && "${#DOCKER_UNHEALTHY[@]}" -eq 0 ]]; then
  record_gate "docker_compose_stack" "true" "running=${DOCKER_RUNNING}/${DOCKER_TOTAL}"
else
  record_gate "docker_compose_stack" "false" "running=${DOCKER_RUNNING}/${DOCKER_TOTAL} unhealthy=${DOCKER_UNHEALTHY[*]:-none}"
fi

# 5. Probe all 15/15 local portals

probe_all_portals
if [[ "$RECONCILE" == "true" && "$PORTALS_HEALTHY" -lt 15 ]]; then
  for _ in 1 2 3 4 5; do
    sleep 3
    probe_all_portals
    [[ "$PORTALS_HEALTHY" -eq 15 ]] && break
  done
fi

if [[ "$PORTALS_HEALTHY" -eq 15 ]]; then
  record_gate "local_portals_15" "true" "healthy=15/15 ${OTEL_NOTE} ${CADDY_NOTE}"
else
  record_gate "local_portals_15" "false" "healthy=${PORTALS_HEALTHY}/15 ${OTEL_NOTE} ${CADDY_NOTE} down=${PORTALS_DOWN[*]}"
fi

# Companion extended loopback portals (non-blocking observability & off-repo Marimo :12718)
EXTENDED_PORTAL_SPECS=(
  "marimo-workbench|http://127.0.0.1:12718/"
  "alertmanager|http://127.0.0.1:19093/-/healthy"
  "ntfy|http://127.0.0.1:18090/v1/health"
  "loki|http://127.0.0.1:3100/ready"
)
EXTENDED_PORTALS_JSON="[]"
EXTENDED_PORTALS_HEALTHY=0
for espec in "${EXTENDED_PORTAL_SPECS[@]}"; do
  epname="${espec%%|*}"
  epurl="${espec#*|}"
  epcode="$(curl -sS -m 3 -o /dev/null -w '%{http_code}' "$epurl" 2>/dev/null || echo "000")"
  epok="false"
  epnote="http_code=${epcode}"
  if [[ "$epcode" =~ ^[23][0-9][0-9]$ ]]; then
    epok="true"
    EXTENDED_PORTALS_HEALTHY=$((EXTENDED_PORTALS_HEALTHY + 1))
    if [[ "$epname" == "marimo-workbench" && "$epcode" == "200" ]]; then
      epnote="passwordless_loopback=true http_code=${epcode}"
    elif [[ "$epname" == "marimo-workbench" && "$epcode" =~ ^30[23]$ ]]; then
      epnote="token_guarded=true http_code=${epcode}"
    fi
  fi
  log_line "INFO" "extended_portal.${epname}: ok=${epok} ${epnote}"
  EXTENDED_PORTALS_JSON="$(jq \
    --arg name "$epname" \
    --arg url "$epurl" \
    --argjson status_code "$((10#${epcode:-0}))" \
    --argjson ok "$epok" \
    --arg note "$epnote" \
    '. + [{name: $name, url: $url, status_code: $status_code, ok: $ok, note: $note}]' \
    <<<"$EXTENDED_PORTALS_JSON")"
done

# 6. Report the repo/data pair validated before reconciliation.
record_gate "disk_z_env" true "layout=$layout TIER0_REPO_ROOT=$REPO_ROOT TIER0_DATA_ROOT=$DATA_ROOT"

BASELINE=df10_daily_20d_baselines.parquet
MIRROR_STATUS=$(sync_hot_mirror "$DATA_ROOT/prewall-lake/derived/$BASELINE" "$HOME/.cache/noesis-hot-lake/derived/$BASELINE")
case $MIRROR_STATUS in
  synced) record_action hot_parquet_sync true sha256_verified ;;
  current) ;;
  *) log_line WARN "hot_parquet_mirror: $MIRROR_STATUS"
     if [[ "$MIRROR_STATUS" == sync_failed ]]; then record_action hot_parquet_sync false "$MIRROR_STATUS"; fi ;;
esac
PROFILE_STATUS=$(runtime_profile_health /etc/profile.d/99-tier0-sota-runtime.sh)
[[ $PROFILE_STATUS == ok ]] || log_line WARN "runtime_profile: $PROFILE_STATUS"

# 7. AGY native MCP config (WSL2 Linux ~/.gemini/config/mcp_config.json first; fallback to repo 6/6 stdio parity)
MNT_C_MOUNTED=false
WIN_USER_HOME=""
if command -v mountpoint >/dev/null 2>&1 && mountpoint -q /mnt/c 2>/dev/null; then
  MNT_C_MOUNTED=true
  for candidate in /mnt/c/Users/*; do
    if [[ -f "${candidate}/.gemini/config/mcp_config.json" ]]; then
      WIN_USER_HOME="$candidate"
      break
    fi
  done
fi
WSL_AGY_MCP_PATH="${HOME}/.gemini/config/mcp_config.json"
AGY_MCP_OK=false
AGY_MCP_DETAIL=""
if [[ -f "$WSL_AGY_MCP_PATH" ]]; then
  AGY_SERVERS="$(jq -r '.mcpServers | keys | sort | join(",")' "$WSL_AGY_MCP_PATH" 2>/dev/null || echo "")"
  MISSING_BINS=0
  while IFS= read -r cmd_bin; do
    [[ -z "$cmd_bin" ]] && continue
    if [[ "$cmd_bin" == /* && ! -x "$cmd_bin" ]]; then
      MISSING_BINS=$((MISSING_BINS + 1))
    fi
  done < <(jq -r '.mcpServers[] | .command // empty' "$WSL_AGY_MCP_PATH" 2>/dev/null || true)
  if [[ "$AGY_SERVERS" == "codebase-memory,edgartools,nautilus-engine,xerj" ]] \
      && ! grep -q '"bash"' "$WSL_AGY_MCP_PATH" \
      && grep -q 'noesis' "$WSL_AGY_MCP_PATH" \
      && [[ "$MISSING_BINS" -eq 0 ]]; then
    AGY_MCP_OK=true
  fi
  AGY_MCP_DETAIL="scope=wsl2_agy servers=${AGY_SERVERS} missing_bins=${MISSING_BINS}"
else
  MCP_PARITY_OK=true
  for cfg in ".mcp.json" ".claude/settings.json" ".gemini/settings.json" ".pi/mcp.json"; do
    cpath="${REPO_ROOT}/${cfg}"
    if [[ ! -f "$cpath" ]]; then
      MCP_PARITY_OK=false
      continue
    fi
    cservers="$(jq -r '.mcpServers | keys | sort | join(",")' "$cpath" 2>/dev/null || echo "")"
    if [[ "$cservers" != "codebase-memory,edgartools,nautilus-engine,xerj" ]] || grep -q '"bash"' "$cpath"; then
      MCP_PARITY_OK=false
    fi
  done
  if [[ ! -f "${REPO_ROOT}/opencode.json" ]]; then
    MCP_PARITY_OK=false
  else
    ocservers="$(jq -r '(.mcp.servers // .mcp) | keys | sort | join(",")' "${REPO_ROOT}/opencode.json" 2>/dev/null || echo "")"
    if [[ "$ocservers" != "codebase-memory,edgartools,nautilus-engine,xerj" ]] || grep -q '"bash"' "${REPO_ROOT}/opencode.json"; then
      MCP_PARITY_OK=false
    fi
  fi
  if [[ ! -f "${REPO_ROOT}/.codex/config.toml" ]] || grep -q 'command = "bash"' "${REPO_ROOT}/.codex/config.toml"; then
    MCP_PARITY_OK=false
  fi
  AGY_MCP_OK="$MCP_PARITY_OK"
  AGY_MCP_DETAIL="scope=repo_6x6_stdio parity=${MCP_PARITY_OK}"
fi
WSL_SKILLS_JSON="${HOME}/.gemini/config/skills.json"
WSL_SKILLS_STATUS="absent"
if [[ -f "$WSL_SKILLS_JSON" ]]; then
  if jq -e '(.entries // []) | any(.path | tostring | test("\\.claude/skills") and test("noesis"))' "$WSL_SKILLS_JSON" >/dev/null 2>&1; then
    WSL_SKILLS_STATUS="ok"
  else
    WSL_SKILLS_STATUS="missing_noesis_entry"
  fi
fi
FNOX_KEY_FILE="${FNOX_AGE_KEY_FILE:-${HOME}/.config/fnox/age.txt}"
FNOX_STATUS="absent"
if [[ -f "${REPO_ROOT}/fnox.toml" ]]; then
  if command -v fnox >/dev/null 2>&1 && [[ -f "$FNOX_KEY_FILE" ]]; then
    FNOX_STATUS="ready"
  else
    FNOX_STATUS="config_only"
  fi
fi
AGY_MCP_DETAIL="${AGY_MCP_DETAIL} skills_json=${WSL_SKILLS_STATUS} fnox=${FNOX_STATUS}"
record_gate "agy_native_mcp_config" "$AGY_MCP_OK" "$AGY_MCP_DETAIL"

# 8. Global Charter SHA-256 (6/6 WSL2 across claude/codex/gemini/opencode/omp/pi; +4 Windows when /mnt/c mounted)
WSL_CHARTER_FILES=(
  "${HOME}/.claude/CLAUDE.md"
  "${HOME}/.codex/AGENTS.md"
  "${HOME}/.gemini/GEMINI.md"
  "${HOME}/.config/opencode/AGENTS.md"
  "${HOME}/.omp/agent/AGENTS.md"
  "${HOME}/.pi/agent/AGENTS.md"
)
CHARTER_FILES=("${WSL_CHARTER_FILES[@]}")
CHARTER_EXPECTED_TOTAL="${#WSL_CHARTER_FILES[@]}"
CHARTER_SCOPE="wsl2_6x6_mnt_c_unmounted"
if [[ "$MNT_C_MOUNTED" == "true" && -d "$WIN_USER_HOME" ]]; then
  CHARTER_FILES+=(
    "${WIN_USER_HOME}/.claude/CLAUDE.md"
    "${WIN_USER_HOME}/.codex/AGENTS.md"
    "${WIN_USER_HOME}/.gemini/GEMINI.md"
    "${WIN_USER_HOME}/.config/opencode/AGENTS.md"
  )
  CHARTER_EXPECTED_TOTAL="${#CHARTER_FILES[@]}"
  CHARTER_SCOPE="windows_4_plus_wsl2_6"
fi
CHARTER_MATCHES=0
for cf in "${CHARTER_FILES[@]}"; do
  if [[ -f "$cf" ]]; then
    csha="$(sha256sum "$cf" | awk '{print $1}')"
    if [[ "$csha" == "$EXPECTED_CHARTER_SHA" ]]; then
      CHARTER_MATCHES=$((CHARTER_MATCHES + 1))
    fi
  fi
done
if [[ "$CHARTER_MATCHES" -eq "$CHARTER_EXPECTED_TOTAL" ]]; then
  record_gate "global_charter_sha256_8x8" "true" "scope=${CHARTER_SCOPE} matched=${CHARTER_MATCHES}/${CHARTER_EXPECTED_TOTAL} expected=${EXPECTED_CHARTER_SHA}"
else
  record_gate "global_charter_sha256_8x8" "false" "scope=${CHARTER_SCOPE} matched=${CHARTER_MATCHES}/${CHARTER_EXPECTED_TOTAL} expected=${EXPECTED_CHARTER_SHA}"
fi

# 9. Immutable risk.py SHA-256
RISK_PATH="${REPO_ROOT}/src/tier0_sota/risk.py"
RISK_SHA="missing"
RISK_OK=false
if [[ -f "$RISK_PATH" ]]; then
  RISK_SHA="$(sha256sum "$RISK_PATH" | awk '{print $1}')"
  [[ "$RISK_SHA" == "$EXPECTED_RISK_SHA" ]] && RISK_OK=true
fi
record_gate "risk_kernel_sha256" "$RISK_OK" "$RISK_SHA"

# 10. Git status & origin (seathatflowsinourveins/noesis)
GIT_ORIGIN="$(git -C "$REPO_ROOT" remote get-url origin 2>/dev/null || echo "")"
GIT_BRANCH="$(git -C "$REPO_ROOT" rev-parse --abbrev-ref HEAD 2>/dev/null || echo "")"
GIT_HEAD="$(git -C "$REPO_ROOT" rev-parse --verify HEAD 2>/dev/null || echo "")"
GIT_STATUS_OUT="$(git -C "$REPO_ROOT" status --porcelain 2>/dev/null || echo "__ERR__")"
GIT_OK=false
GIT_DIRTY=0
GIT_UNMERGED=0
if [[ "$GIT_STATUS_OUT" != "__ERR__" ]]; then
  if [[ -n "$GIT_STATUS_OUT" ]]; then
    GIT_DIRTY="$(printf '%s\n' "$GIT_STATUS_OUT" | wc -l | tr -d ' ')"
    GIT_UNMERGED="$(printf '%s\n' "$GIT_STATUS_OUT" | grep -Ec '^(UU|AA|DD|AU|UA|DU|UD)[[:space:]]' || true)"
  fi
  if [[ "$GIT_ORIGIN" =~ ${EXPECTED_ORIGIN_SLUG}(\.git)?$ && -n "$GIT_BRANCH" && "$GIT_UNMERGED" -eq 0 ]]; then
    GIT_OK=true
  fi
fi
record_gate "git_status_and_origin" "$GIT_OK" "branch=${GIT_BRANCH} head=${GIT_HEAD} origin=${GIT_ORIGIN} dirty=${GIT_DIRTY} unmerged=${GIT_UNMERGED}"

# 11. Paper Farm preflight readiness
PY_BIN=""
if [[ -x "${REPO_ROOT}/.venv/bin/python" ]]; then
  PY_BIN="${REPO_ROOT}/.venv/bin/python"
elif [[ -x "${HOME}/noesis/.venv/bin/python" ]]; then
  PY_BIN="${HOME}/noesis/.venv/bin/python"
fi

PF_OK=false
PF_OUT="python_venv_missing"
PAPER_MANIFESTS_DIR="${TIER0_PAPER_MANIFESTS_DIR:-${DATA_ROOT}/manifests}"
PAPER_CLOSED=false
if [[ -n "$PY_BIN" ]]; then
  if PF_OUT=$(paper_farm_preflight "$PY_BIN" "$REPO_ROOT" "$PAPER_MANIFESTS_DIR" 2>&1); then
    PF_OK=true
  fi
fi
health_rc=0
health=$(check_paper_farm_reconcile_health "$PAPER_MANIFESTS_DIR" "${PF_OUT##*session=}" 2>&1) || health_rc=$?
# Take the validated stamp from this read. Reopening the file could see another publication.
paper_stamp=""
if [[ $health =~ ^schema=tier0\.paper-farm-live-performance\.v1\ generated_at_utc=([^[:space:]]+)\ age_s= ]]; then
  paper_stamp=${BASH_REMATCH[1]}
fi
paper_ok=false
if [[ $PF_OK == true && $health_rc == 0 ]]; then
  paper_ok=true
elif [[ $PF_OK == true && $health_rc == 3 && "$health" == *"session=CLOSED reason="* ]]; then
  PAPER_CLOSED=true
  paper_ok=null
fi
record_gate paper_farm_preflight "$paper_ok" "preflight=$PF_OK reconcile=$health output=$PF_OUT"

# 12. OmniRoute local router (:20128)
OMNI_OK=false
if OMNI_DETAIL=$(probe_omniroute); then
  OMNI_OK=true
fi
record_gate "omniroute_local_router" "$OMNI_OK" "$OMNI_DETAIL"

# 13. Native OAuth & unrestricted Claude models (WSL2 counterpart to .ps1 gate #13 orca_multi_account_readiness)
CLAUDE_MODEL_UNRESTRICTED=false
if [[ -f "${HOME}/.claude/settings.json" ]] && jq -e 'has("availableModels") | not' "${HOME}/.claude/settings.json" >/dev/null 2>&1; then
  CLAUDE_MODEL_UNRESTRICTED=true
fi
LEAKED_ENV=0
for k in ANTHROPIC_API_KEY ANTHROPIC_BASE_URL OPENAI_API_KEY OPENAI_BASE_URL GEMINI_API_KEY; do
  if [[ -n "${!k:-}" ]]; then
    LEAKED_ENV=$((LEAKED_ENV + 1))
  fi
done
if [[ "$CLAUDE_MODEL_UNRESTRICTED" == "true" && "$LEAKED_ENV" -eq 0 ]]; then
  record_gate "claude_native_auth_and_models" "true" "model_unrestricted=true leaked_global_keys=0"
else
  record_gate "claude_native_auth_and_models" "false" "model_unrestricted=${CLAUDE_MODEL_UNRESTRICTED} leaked_global_keys=${LEAKED_ENV}"
fi

# 14. Orca WSL2 headless runtime & Disk-Z worktree readiness (CI-safe skip when Orca absent; strict when installed)
ORCA_CLI_BIN=""
for cand in "${ORCA_CLI_COMMAND:-}" "${HOME}/.local/opt/orca-server/bin/orca-ide" "${HOME}/.local/bin/orca-ide" "${HOME}/.local/bin/orca"; do
  [[ -z "$cand" ]] && continue
  if [[ -x "$cand" && "$(readlink -f "$cand" 2>/dev/null || true)" != "/usr/bin/orca" ]]; then
    ORCA_CLI_BIN="$cand"
    break
  fi
done
ORCA_UNIT_FILE="${HOME}/.config/systemd/user/orca-serve.service"
ORCA_INSTALLED=false
ORCA_NOESIS_WT_BASE=""
ORCA_WT_BASE_REASON="unconfigured"
if [[ -z "$ORCA_CLI_BIN" && ! -f "$ORCA_UNIT_FILE" ]]; then
  record_gate "orca_wsl_runtime_readiness" "true" "orca_not_installed_ci_skip"
else
  ORCA_INSTALLED=true
  ORCA_UNIT_STATE="$(systemctl --user is-active orca-serve.service 2>/dev/null || echo inactive)"
  ORCA_SERVE_PORT="${NOESIS_WSL_ORCA_PORT:-16768}"
  if [[ ! "$ORCA_SERVE_PORT" =~ ^[0-9]+$ ]]; then
    ORCA_SERVE_PORT="16768"
  fi
  ORCA_SS_OUT="$(ss -lntH 2>/dev/null || true)"
  ORCA_PORT_LOOPBACK=false
  ORCA_PORT_WILDCARD=false
  if grep -Eq "(^|[[:space:]])127\\.0\\.0\\.1:${ORCA_SERVE_PORT}[[:space:]]" <<<"$ORCA_SS_OUT"; then
    ORCA_PORT_LOOPBACK=true
  fi
  if grep -Eq "(^|[[:space:]])(0\\.0\\.0\\.0|\\*|\\[::\\]):(${ORCA_SERVE_PORT}|6768)[[:space:]]" <<<"$ORCA_SS_OUT"; then
    ORCA_PORT_WILDCARD=true
  fi
  ORCA_STATUS_JSON=""
  ORCA_SETUPS_JSON=""
  if [[ -n "$ORCA_CLI_BIN" ]]; then
    ORCA_STATUS_JSON="$("$ORCA_CLI_BIN" status --json 2>/dev/null || true)"
    ORCA_SETUPS_JSON="$("$ORCA_CLI_BIN" project setups --json 2>/dev/null || true)"
  fi
  ORCA_HEADLESS_OK=false
  ORCA_DEGRADATIONS_CLEAN=false
  ORCA_RUNTIME_STATE="unknown"
  if [[ -n "$ORCA_STATUS_JSON" ]] && jq -e '.ok == true' <<<"$ORCA_STATUS_JSON" >/dev/null 2>&1; then
    ORCA_RUNTIME_STATE="$(jq -r '.result.runtime.state // "unknown"' <<<"$ORCA_STATUS_JSON" 2>/dev/null || echo "unknown")"
    if jq -e '((.result.runtime.capabilities // .result.capabilities // []) | index("browser.headless.v1")) != null' <<<"$ORCA_STATUS_JSON" >/dev/null 2>&1; then
      ORCA_HEADLESS_OK=true
    fi
    if jq -e '((.result.degradations // []) | length) == 0 and ((.result.runtime.degradations // []) | length) == 0' <<<"$ORCA_STATUS_JSON" >/dev/null 2>&1; then
      ORCA_DEGRADATIONS_CLEAN=true
    fi
  fi
  # Capture the active base once; do not infer a migration from mkdir alone.
  if [[ -n "$ORCA_SETUPS_JSON" ]] && jq -e '.ok == true' <<<"$ORCA_SETUPS_JSON" >/dev/null 2>&1; then
    ORCA_EXACT_MATCH_COUNT="$(jq -r --arg repo "$REPO_ROOT" '
      [.result.setups[]?
        | select(.path == $repo and ((.hostId // "local") == "local") and (.worktreeBasePath | type == "string" and length > 0))
        | .worktreeBasePath]
      | unique | length
    ' <<<"$ORCA_SETUPS_JSON" 2>/dev/null || echo "0")"
    if [[ "$ORCA_EXACT_MATCH_COUNT" == "1" ]]; then
      ORCA_NOESIS_WT_BASE="$(jq -r --arg repo "$REPO_ROOT" '
        ([.result.setups[]?
          | select(.path == $repo and ((.hostId // "local") == "local") and (.worktreeBasePath | type == "string" and length > 0))
          | .worktreeBasePath]
         | unique
         | if length == 1 then .[0] else empty end) // empty
      ' <<<"$ORCA_SETUPS_JSON" 2>/dev/null || true)"
    elif [[ "$ORCA_EXACT_MATCH_COUNT" =~ ^[0-9]+$ && "$ORCA_EXACT_MATCH_COUNT" -gt 1 ]]; then
      ORCA_WT_BASE_REASON="conflicting"
    elif [[ "$ORCA_EXACT_MATCH_COUNT" == "0" ]]; then
      ORCA_PROJECT_ID=""
      if ORCA_ORIGIN_URL="$(git -C "$REPO_ROOT" remote get-url origin 2>/dev/null)" && [[ -n "$ORCA_ORIGIN_URL" ]]; then
        ORCA_PROJECT_ID="$(github_project_id_from_origin "$ORCA_ORIGIN_URL" || true)"
      fi
      if [[ -n "$ORCA_PROJECT_ID" ]]; then
        ORCA_PROJECT_MATCH_COUNT="$(jq -r --arg project_id "$ORCA_PROJECT_ID" '
          [.result.setups[]?
            | select(((.hostId // "local") == "local") and (.projectId == $project_id) and (.worktreeBasePath | type == "string" and length > 0))
            | .worktreeBasePath]
          | unique | length
        ' <<<"$ORCA_SETUPS_JSON" 2>/dev/null || echo "0")"
        if [[ "$ORCA_PROJECT_MATCH_COUNT" == "1" ]]; then
          ORCA_NOESIS_WT_BASE="$(jq -r --arg project_id "$ORCA_PROJECT_ID" '
            ([.result.setups[]?
              | select(((.hostId // "local") == "local") and (.projectId == $project_id) and (.worktreeBasePath | type == "string" and length > 0))
              | .worktreeBasePath]
             | unique
             | if length == 1 then .[0] else empty end) // empty
          ' <<<"$ORCA_SETUPS_JSON" 2>/dev/null || true)"
        elif [[ "$ORCA_PROJECT_MATCH_COUNT" =~ ^[0-9]+$ && "$ORCA_PROJECT_MATCH_COUNT" -gt 1 ]]; then
          ORCA_WT_BASE_REASON="conflicting"
        fi
      fi
    fi
  fi
  if [[ "$ORCA_UNIT_STATE" == "active" \
      && "$ORCA_PORT_LOOPBACK" == "true" \
      && "$ORCA_PORT_WILDCARD" == "false" \
      && "$ORCA_RUNTIME_STATE" == "ready" \
      && "$ORCA_HEADLESS_OK" == "true" \
      && "$ORCA_DEGRADATIONS_CLEAN" == "true" && -n "$ORCA_NOESIS_WT_BASE" ]]; then
    record_gate "orca_wsl_runtime_readiness" "true" "unit=active port=127.0.0.1:${ORCA_SERVE_PORT} runtime=ready browser.headless.v1=true degradations_clean=true"
  else
    record_gate "orca_wsl_runtime_readiness" "false" "unit=${ORCA_UNIT_STATE} loopback_${ORCA_SERVE_PORT}=${ORCA_PORT_LOOPBACK} wildcard=${ORCA_PORT_WILDCARD} runtime=${ORCA_RUNTIME_STATE} browser.headless.v1=${ORCA_HEADLESS_OK} degradations_clean=${ORCA_DEGRADATIONS_CLEAN} worktreeBasePath=${ORCA_NOESIS_WT_BASE}"
  fi
fi
legacy_workspaces=""
if [[ $layout == disk_z ]]; then legacy_workspaces="${REPO_ROOT%/*}/workspaces"; fi
if [[ "$ORCA_INSTALLED" == "true" && -z "$ORCA_NOESIS_WT_BASE" ]]; then
  WORKSPACE_BASE=""
  WORKSPACE_STATUS="$ORCA_WT_BASE_REASON"
  workspace_ok=false
else
  workspace_posture "$ORCA_NOESIS_WT_BASE" "$legacy_workspaces"
  case $WORKSPACE_STATUS in
    native_ext4) workspace_ok=true ;;
    legacy_9p_migration_pending)
      if [[ $layout == disk_z ]]; then
        workspace_ok=true
        log_line WARN "Orca workspace migration pending: $WORKSPACE_BASE"
      else
        workspace_ok=false
      fi
      ;;
    *) workspace_ok=false ;;
  esac
fi
record_gate workspace_storage "$workspace_ok" "base=$WORKSPACE_BASE status=$WORKSPACE_STATUS"

# Owner backup gate: fail closed on a missing, stale or unverified ext4 restic receipt. Only an
# explicit TIER0_RESTIC_BACKUP_GATE=disabled (offline fixtures) skips it, and loudly.
RESTIC_RECEIPT="${TIER0_RESTIC_BACKUP_RECEIPT:-$HOME/.local/state/noesis/restic-backup-latest.json}"
case "${TIER0_RESTIC_BACKUP_GATE:-enforced}" in
  enforced)
    if RESTIC_DETAIL=$(check_restic_backup_receipt "$RESTIC_RECEIPT" 2>&1); then
      record_gate restic_backup_fresh true "receipt=$RESTIC_RECEIPT $RESTIC_DETAIL"
    else
      record_gate restic_backup_fresh false "receipt=$RESTIC_RECEIPT $RESTIC_DETAIL"
    fi
    ;;
  disabled)
    log_line WARN "restic_backup_fresh gate disabled by TIER0_RESTIC_BACKUP_GATE=disabled (receipt=$RESTIC_RECEIPT)"
    ;;
  *)
    record_gate restic_backup_fresh false "unsupported TIER0_RESTIC_BACKUP_GATE=${TIER0_RESTIC_BACKUP_GATE} (expected enforced|disabled)"
    ;;
esac

# Atomically write workstation_preflight_resume_manifest.json
FAIL_COUNT="$(jq 'length' <<<"$FAILURES_JSON")"
if [[ "$FAIL_COUNT" -eq 0 && $PAPER_CLOSED == true ]]; then
  VERDICT="CLOSED"
  PASSED_BOOL=false
  READY_LANES_JSON='[]'
elif [[ "$FAIL_COUNT" -eq 0 && "$GATES_TOTAL" -gt 0 ]]; then
  VERDICT="PASS"
  PASSED_BOOL="true"
  READY_LANES_JSON='["sim-backtest","paper","half-auto-tv","live"]'
else
  VERDICT="FAIL"
  PASSED_BOOL="false"
  READY_LANES_JSON='[]'
fi
# Finding #4: lanes are ready only on PASS; zero ready lanes can never publish PASS.
if [[ $VERDICT == PASS && "$(jq 'length' <<<"$READY_LANES_JSON")" -eq 0 ]]; then
  VERDICT="FAIL"
  PASSED_BOOL="false"
fi
READY_LANES_CSV="$(jq -r 'if length == 0 then "none" else join(",") end' <<<"$READY_LANES_JSON")"

read_cgroup_int_or_null() {
  local p="$1"
  if [[ -r "$p" ]]; then
    local v
    v="$(tr -d '[:space:]' <"$p" 2>/dev/null || true)"
    if [[ "$v" =~ ^[0-9]+$ ]]; then
      printf '%s' "$v"
      return 0
    fi
  fi
  printf 'null'
}

CG_SYS_W="$(read_cgroup_int_or_null /sys/fs/cgroup/system.slice/cpu.weight)"
CG_USR_W="$(read_cgroup_int_or_null /sys/fs/cgroup/user.slice/cpu.weight)"
CG_LIVE_W="$(read_cgroup_int_or_null /sys/fs/cgroup/system.slice/tier0-live-supervisor.service/cpu.weight)"
CG_PAPER_W="$(read_cgroup_int_or_null /sys/fs/cgroup/system.slice/tier0-paper-farm-execution.service/cpu.weight)"

SWAP_SDC_ACTIVE="false"
if [[ -r /proc/swaps ]] && awk 'NR>1 {print $1}' /proc/swaps | grep -x '/dev/sdc' >/dev/null; then
  SWAP_SDC_ACTIVE="true"
fi

report_tmpfs_usage /tmp

OLLAMA_ACTIVE="false"
OLLAMA_FA_JSON="null"
OLLAMA_KV_JSON="null"
if command -v systemctl >/dev/null 2>&1; then
  if systemctl is-active --quiet ollama.service 2>/dev/null; then
    OLLAMA_ACTIVE="true"
  fi
  OLLAMA_ENV="$(systemctl show -p Environment --value ollama.service 2>/dev/null || true)"
  for tok in $OLLAMA_ENV; do
    case "$tok" in
      OLLAMA_FLASH_ATTENTION=*)
        OLLAMA_FA_JSON="$(jq -Rn --arg v "${tok#OLLAMA_FLASH_ATTENTION=}" '$v')"
        ;;
      OLLAMA_KV_CACHE_TYPE=*)
        OLLAMA_KV_JSON="$(jq -Rn --arg v "${tok#OLLAMA_KV_CACHE_TYPE=}" '$v')"
        ;;
    esac
  done
fi

GPU_PROBE_OK="false"
GPU_UTIL_JSON="null"
GPU_MEM_USED_JSON="null"
GPU_MEM_TOTAL_JSON="null"
if command -v nvidia-smi >/dev/null 2>&1; then
  GPU_CSV="$(timeout 2 nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader,nounits 2>/dev/null | head -n 1 | tr -d '[:space:]' || true)"
  if [[ "$GPU_CSV" =~ ^[0-9]+(\.[0-9]+)?,[0-9]+(\.[0-9]+)?,[0-9]+(\.[0-9]+)?$ ]]; then
    IFS=',' read -r GPU_UTIL_JSON GPU_MEM_USED_JSON GPU_MEM_TOTAL_JSON <<<"$GPU_CSV"
    GPU_PROBE_OK="true"
  fi
fi

PEER_WORKTREES_COUNT=$(count_peer_worktrees "$WORKSPACE_BASE" "$legacy_workspaces")

WORKSTATION_RESOURCE_PROFILE="$(jq -n \
  --argjson system_slice "$CG_SYS_W" \
  --argjson user_slice "$CG_USR_W" \
  --argjson live_supervisor "$CG_LIVE_W" \
  --argjson paper_farm_execution "$CG_PAPER_W" \
  --argjson swap_sdc_active "$SWAP_SDC_ACTIVE" \
  --argjson tmp_used_pct "$TMP_USED_PCT" \
  --argjson tmpfs_used_bytes "$TMP_BYTES" \
  --arg tmp_pct_status "$TMP_PCT_STATUS" --arg tmp_bytes_status "$TMP_BYTES_STATUS" \
  --arg mirror "$MIRROR_STATUS" \
  --arg runtime_profile "$PROFILE_STATUS" \
  --argjson ollama_active "$OLLAMA_ACTIVE" \
  --argjson ollama_flash_attention "$OLLAMA_FA_JSON" \
  --argjson ollama_kv_cache_type "$OLLAMA_KV_JSON" \
  --argjson gpu_probe_ok "$GPU_PROBE_OK" \
  --argjson gpu_utilization_pct "$GPU_UTIL_JSON" \
  --argjson gpu_memory_used_mib "$GPU_MEM_USED_JSON" \
  --argjson gpu_memory_total_mib "$GPU_MEM_TOTAL_JSON" \
  --argjson peer_worktrees_count "$PEER_WORKTREES_COUNT" \
  '{
    cgroup_cpu_weight: {
      system_slice: $system_slice,
      user_slice: $user_slice,
      live_supervisor: $live_supervisor,
      paper_farm_execution: $paper_farm_execution
    },
    swap_sdc_active: $swap_sdc_active,
    tmp_used_pct: $tmp_used_pct,
    tmpfs_used_bytes: $tmpfs_used_bytes,
    tmp_used_pct_status: $tmp_pct_status,
    tmpfs_used_bytes_status: $tmp_bytes_status,
    hot_parquet_mirror: $mirror,
    runtime_profile: $runtime_profile,
    ollama_active: $ollama_active,
    ollama_flash_attention: $ollama_flash_attention,
    ollama_kv_cache_type: $ollama_kv_cache_type,
    gpu_probe_ok: $gpu_probe_ok,
    gpu_utilization_pct: $gpu_utilization_pct,
    gpu_memory_used_mib: $gpu_memory_used_mib,
    gpu_memory_total_mib: $gpu_memory_total_mib,
    peer_worktrees_count: $peer_worktrees_count
  }')"

GENERATED_AT="$(date -u +"%Y-%m-%dT%H:%M:%S+00:00")"
# The unit starts a second shell on failure. Only a failed first pass of this
# systemd invocation belongs to that retry. Prior evidence never affects gates.
invocation=${INVOCATION_ID:-}
if [[ ! $invocation =~ ^[0-9a-f]{32}$ ]]; then invocation=""; fi
initial=null
if [[ $RECONCILE == true && -n $invocation && -f $MANIFEST_PATH ]]; then
  if ! initial=$(head -c 1048577 -- "$MANIFEST_PATH" | jq -cse --arg id "$invocation" '
      select(length == 1) | .[0].guard_run | select(.invocation_id == $id)
      | .attempts | select(length == 1) | .[0]
      | select(.reconcile == false and .verdict == "FAIL")
      | {observed_at_utc, reconcile, verdict, paper_generated_at_utc, paper_ok,
         guard_checkout_sha, guard_script_sha256, paper_release}
      | select((tojson | length) < 1024)' 2>/dev/null); then
    initial=null
  fi
fi
MANIFEST_CONTENT="$(jq -n \
  --arg invocation "$invocation" \
  --argjson initial "$initial" \
  --arg checkout "$GIT_HEAD" \
  --arg guard_digest "${guard_digest%% *}" \
  --arg stamp "$paper_stamp" \
  --arg schema_version "tier0.workstation-preflight-resume.v1" \
  --arg generated_at_utc "$GENERATED_AT" \
  --arg platform "wsl2" \
  --arg repo_root "$REPO_ROOT" \
  --arg data_root "$DATA_ROOT" \
  --arg manifest_path "$MANIFEST_PATH" \
  --argjson reconcile_requested "$RECONCILE" \
  --argjson clean_legacy_locked_requested false \
  --arg verdict "$VERDICT" \
  --argjson passed "$PASSED_BOOL" \
  --argjson gates_passed "$GATES_PASSED" \
  --argjson gates_total "$GATES_TOTAL" \
  --argjson portals_healthy "$PORTALS_HEALTHY" \
  --argjson portals_total 15 \
  --argjson portals "$PORTALS_JSON" \
  --argjson extended_portals_healthy "$EXTENDED_PORTALS_HEALTHY" \
  --argjson extended_portals_total "${#EXTENDED_PORTAL_SPECS[@]}" \
  --argjson extended_portals "$EXTENDED_PORTALS_JSON" \
  --argjson reconcile_actions "$ACTIONS_JSON" \
  --argjson failures "$FAILURES_JSON" \
  --argjson gates "$GATES_JSON" \
  --argjson convergence_attempt "$convergence" \
  --argjson ready_lanes "$READY_LANES_JSON" \
  --argjson workstation_resource_profile "$WORKSTATION_RESOURCE_PROFILE" \
  '([$initial | select(. != null)] + [{
      observed_at_utc: $generated_at_utc,
      reconcile: $reconcile_requested,
      verdict: $verdict,
      paper_generated_at_utc: ($stamp | select(length > 0) // null),
      paper_ok: $gates.paper_farm_preflight.ok,
      guard_checkout_sha: ($checkout | select(length > 0) // null),
      guard_script_sha256: $guard_digest,
      # The performance schema does not attest a paper release.
      paper_release: null
    }]) as $attempts |
    ($invocation != "" and $reconcile_requested and $initial == null) as $missing |
    {
    guard_run: {
      invocation_id: ($invocation | select(length > 0) // null),
      initial_attempt_unavailable: $missing,
      final_verdict: (if $invocation != "" and $verdict == "FAIL" and ($reconcile_requested | not)
                      then null else $verdict end),
      attempts: $attempts,
      failed_readings: (if any($attempts[]; .verdict == "FAIL") then 1
                        elif $missing then null else 0 end),
      distinct_paper_snapshots: (if $missing or any($attempts[]; .paper_generated_at_utc == null)
                                 then null else $attempts | map(.paper_generated_at_utc) | unique | length end)
    },
    schema_version: $schema_version,
    generated_at_utc: $generated_at_utc,
    platform: $platform,
    repo_root: $repo_root,
    data_root: $data_root,
    manifest_path: $manifest_path,
    reconcile_requested: $reconcile_requested,
    clean_legacy_locked_requested: $clean_legacy_locked_requested,
    verdict: $verdict,
    passed: $passed,
    live_execution_enabled: false,
    paper_only: true,
    gates_passed: $gates_passed,
    gates_total: $gates_total,
    ready_lanes: $ready_lanes,
    portals_healthy: $portals_healthy,
    portals_total: $portals_total,
    portals: $portals,
    extended_portals_healthy: $extended_portals_healthy,
    extended_portals_total: $extended_portals_total,
    extended_portals: $extended_portals,
    workstation_resource_profile: $workstation_resource_profile,
    convergence_attempt: $convergence_attempt,
    reconcile_actions: $reconcile_actions,
    failures: $failures,
    gates: $gates
  }')"

mkdir -p "$(dirname "$MANIFEST_PATH")"
TMP_MANIFEST="$(mktemp "${MANIFEST_PATH}.tmp.XXXXXX")"
printf '%s\n' "$MANIFEST_CONTENT" >"$TMP_MANIFEST"
mv -f "$TMP_MANIFEST" "$MANIFEST_PATH"

if [[ "$JSON_OUT" == "true" ]]; then
  printf '%s\n' "$MANIFEST_CONTENT"
else
  # The journal retains each attempt and one terminal record per service run,
  # even after the next service invocation replaces the latest manifest.
  if [[ -n $invocation ]]; then
    if [[ $RECONCILE == true || $VERDICT != FAIL ]]; then
      printf 'guard_run=%s\n' "$(jq -c .guard_run <<<"$MANIFEST_CONTENT")"
    else
      printf 'guard_attempt=%s\n' "$(jq -c .guard_run <<<"$MANIFEST_CONTENT")"
    fi
  fi
  printf '[VERDICT: %s] Workstation Preflight & Resume (%d/%d gates, %d/15 portals, lanes=%s) -> %s\n' \
    "$VERDICT" "$GATES_PASSED" "$GATES_TOTAL" "$PORTALS_HEALTHY" "$READY_LANES_CSV" "$MANIFEST_PATH"
fi

if [[ "$VERDICT" != "PASS" && "$VERDICT" != "CLOSED" ]]; then
  exit 1
fi
exit 0
