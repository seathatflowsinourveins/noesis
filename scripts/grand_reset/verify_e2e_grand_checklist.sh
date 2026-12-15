#!/usr/bin/env bash
# Read-only 37-Gate Cross-Plane E2E Verifier (3-Plane Fail-Closed Runner)
# Covers Plane 2 (Mac Layer-A), Plane 1 (WSL2 via SSH :2222), and Plane 3 (Windows Control Plane).
# Zero mutations, zero secrets read/emitted, zero live broker actions, strict fail-closed verification.
#
# Direct-SDK Evidence & Byte-Verified Artifacts:
# - Gate #20 verifies operator-supplied Mac-plane direct-SDK attestation (WSL-issued, plane="mac",
#   issuer_plane="wsl") plus embedded settled receipt pinned against EXPECTED_WSL_METER_SHA256.
# - Gate #27 verifies operator-supplied WSL terminal-grade.json core receipt fields, separate
#   attribution document (WSL_SDK_ATTRIBUTION_PATH) bound by batch_id, and recomputed SHA-256 digests
#   over the actual meter (WSL_SDK_METER_PATH) and grading (WSL_SDK_GRADE_PATH) artifact bytes.
#
# Pending-ADR Departure & Reconciliation Notice (FABLE 575 ADR lane):
# Gates #20 and #27 retire legacy OmniRoute (:20128) in favor of direct official SDK operation and
# treat Bifrost (:8080/:20129) as deferred until measured-need, relay-free admission. Legacy
# references remain in ADR-0018, ADR-0034, ADR-0002, scripts/preflight_resume.sh, justfile,
# evals/dspy_self_reflect.py, and scripts/remote/setup_noesis_windows_tailscale_serve.ps1; the
# superseding ADR addendum retiring :20128 is tracked separately on FABLE 575's ADR lane.
set -euo pipefail

# ---------------------------------------------------------------------------
# Built-in Mode Flags, CLI Overrides & Counters
# Precedence: CLI flags > non-empty process env > --config <file> > public defaults
# ---------------------------------------------------------------------------
CONFIG_FILE="${E2E_CHECKLIST_CONFIG:-}"
FIXTURE_MODE=0
FIXTURE_SYSROOT=""

MAC_ONLY=0
MAC_LISTENER_ONLY=0
WITH_LIVE_SMOKE=0
LIST_GATES_ONLY=0

CLI_MAC_PEER_ENV=""
CLI_MAC_TAILSCALE_IPV4=""
CLI_WSL_BOTS_CSV=""
CLI_WIN_HOST=""
CLI_WSL_SSH_TARGET=""
CLI_WSL_SSH_PORT=""
WIN_HOST_CLI_SET=0
WSL_SSH_CLI_SET=0

PASS=0
HOLD=0
FAIL=0
SKIP=0

# Canonical 37-gate registry (36 default full-run gates + 1 opt-in --with-live-smoke gate = 37 total).
readonly -a CANONICAL_GATE_IDS=(
  "mac_prerequisites_and_mirror_spec_sha256"
  "port_6768_open"
  "port_6770_open"
  "port_6771_closed_gated_on_6768_and_6770"
  "mac_broker_ports_zero"
  "mac_tailscale_6768_listener_and_peer"
  "mac_orca_environments_consolidated"
  "orca_status_ready_all_3_planes"
  "noesis_wsl_bots_reachable"
  "noesis_6_ssot_runtimes_via_mac"
  "windows_orca_zero_bots_option_a"
  "single_automation_host_invariant"
  "mac_6_ssot_runtimes"
  "mac_agy_manifest_18_of_18_x2"
  "mac_agy_hygiene_strict"
  "mac_agy_check_sh_15_of_15"
  "mac_ecosystem_head_and_parity"
  "mac_ecosystem_just_doctor"
  "mac_ecosystem_clean_install_layers"
  "mac_direct_sdk_wsl_evidence_and_omniroute_retired"
  "wsl_ssh_2222_connectivity"
  "wsl_to_mac_tailscale_6768_peer_reachable"
  "wsl_l_minus_1_hardware_cpu_ram_tmp_bbr"
  "wsl_l0_ext4_and_remote_doctor_11_of_11"
  "wsl_l0_systemd_orca_serve_supervisor_listeners"
  "wsl_sota_oom_zram_cgroup_and_ollama_caps"
  "wsl_direct_sdk_key_attribution_meter_and_omniroute_retired"
  "wsl_l1_ollama_embedding_only_and_clean_path"
  "wsl_l2_l3_runtimes_wrappers_codex_config"
  "wsl_l8_pinned_security_scanners_and_tools"
  "wsl_l5_plugins_7_of_7_and_zero_excluded"
  "wsl_l7_skills_8_of_8_symlinks_and_memory"
  "wsl_meta_l6_repos_manifest_hygiene_astgrep"
  "wsl_l10_agy_check_sh"
  "windows_phase3b_receipt_display_defender_vhdx"
  "windows_safety_paper_farm_keepup_shares_tailscale"
  "live_smoke_pr237_and_mac_to_6768"
)

usage() {
  cat <<'EOF'
Usage: verify_e2e_grand_checklist.sh [OPTIONS]

Fail-closed read-only 37-gate E2E verifier across Mac (Plane 2), WSL2
via SSH :2222 (Plane 1), and native Windows Host (Plane 3).

Configuration precedence:
  CLI flags > non-empty process env > --config <local-env-file> > public repo pins.
  Empty environment variables never override or unpin values loaded from --config.
  Deliberate public repo pins (canonical ports, upstream tool/plugin versions, protocol
  constants, public repo slug, and canonical scheduled-task names) carry defaults here;
  all operator-specific coordinates, paths, pools, key/issuer/meter/skill/HEAD pins,
  age thresholds, Bifrost admission version, and unpublished operator task names default
  empty and MUST be supplied locally via --config or env (fail-closed).
  See scripts/grand_reset/e2e_grand_checklist.example.env for a neutral template.

Exit codes:
  0  Live acceptance PASS (FAIL=0, HOLD=0, FIXTURE_MODE=0)
  1  Gate verification failure (FAIL>0 or incomplete gate accounting)
  2  CLI argument, config-file, numeric-bound, or fixture-flag error
  3  Fixture-mode PASS only (FIXTURE_MODE=1; NEVER live acceptance evidence)
  4  Documented operational HOLD (FAIL=0, HOLD>0; e.g. Gate #36 paper-farm hold)

Options:
  --config <file>          Load local KEY=VALUE operator configuration file (never committed).
  --mac-only               Run ONLY Mac-side + Orca Tailnet checks (skip SSH :2222 WSL/Windows checks).
                           Default executes ALL 3 planes fail-closed.
  --mac-listener-only      Run ONLY the 3 early read-only Mac Tailscale IPv4 :6768 listener
                           acceptance gates (#01, #05, #06).
  --mac-peer-env <env>     Override paired peer environment selector for Mac listener acceptance
                           (default: ORCA_ENV_NOESIS / "noesis").
  --mac-tailscale-ip <ip>  Override Mac Tailscale IPv4 (default: dynamic Tailscale/utun lookup).
  --wsl-bots <csv>         Override comma-separated expected WSL fleet roster.
  --with-live-smoke        Also run opt-in Gate #37 (cutover PR merged + Mac->:6768 smoke checks).
  --win-host <ip-or-host>  Override Windows/Tailnet host address.
  --wsl-ssh <user@host>    Override WSL SSH target (default: <WSL_SSH_USER>@<WIN_HOST>).
  --wsl-ssh-port <port>    Override WSL SSH port (default: 2222).
  --list-gates             Print the canonical 37 gate numbers and IDs, then exit 0.
  --fixture-mode           Offline synthetic fixture testing ONLY: prints unmistakable
                           NOT LIVE ACCEPTANCE EVIDENCE banner/summary and exits 3 on pass
                           (1 on FAIL, 2 on CLI error, 4 on HOLD; never exits 0).
  --fixture-sysroot <dir>  Offline fixture testing ONLY (requires --fixture-mode): remap Linux
                           /proc, /etc, /sys reads to <dir>/{proc,etc,sys}.
  -h, --help               Show this help text.
EOF
}

list_gates() {
  local idx=0
  local gate_id
  for gate_id in "${CANONICAL_GATE_IDS[@]}"; do
    idx=$((idx + 1))
    printf '#%02d %s\n' "$idx" "$gate_id"
  done
}

load_config_file() {
  local cfg_path="$1"
  if [[ -z "$cfg_path" ]]; then
    return 0
  fi
  if [[ ! -f "$cfg_path" || ! -r "$cfg_path" ]]; then
    printf '[ERROR] Config file not found or not readable: %s\n' "$cfg_path" >&2
    exit 2
  fi
  local line_no=0
  local raw_line=""
  local line=""
  local key=""
  local val=""
  while IFS= read -r raw_line || [[ -n "$raw_line" ]]; do
    line_no=$((line_no + 1))
    line="${raw_line%$'\r'}"
    # Trim leading whitespace
    line="${line#"${line%%[![:space:]]*}"}"
    [[ -z "$line" || "$line" == \#* ]] && continue
    if [[ "$line" == export\ * ]]; then
      line="${line#export }"
      line="${line#"${line%%[![:space:]]*}"}"
    fi
    if [[ "$line" != *=* ]]; then
      printf '[ERROR] Malformed line %d in config %s (expected KEY=VALUE)\n' "$line_no" "$cfg_path" >&2
      exit 2
    fi
    key="${line%%=*}"
    val="${line#*=}"
    if [[ ! "$key" =~ ^[A-Z][A-Z0-9_]*$ ]]; then
      printf '[ERROR] Invalid config key %s on line %d of %s\n' "$key" "$line_no" "$cfg_path" >&2
      exit 2
    fi
    case "$key" in
      FIXTURE_*|CLI_*|E2E_*|CONFIG_FILE|WSLENV|MAC_ONLY|MAC_LISTENER_ONLY|WITH_LIVE_SMOKE|LIST_GATES_ONLY|WIN_HOST_CLI_SET|WSL_SSH_CLI_SET|PASS|HOLD|FAIL|SKIP|CANONICAL_GATE_IDS|PATH|IFS|HOME|SHELL|PWD|OLDPWD|TMPDIR|ENV|BASH_ENV|BASH_*|LD_*|DYLD_*|PYTHONPATH|PYTHONSTARTUP|PYTHONHOME|CDPATH|GLOBIGNORE|PROMPT_COMMAND|PS[0-9]|SHLVL|UID|EUID|PPID)
        printf '[ERROR] Reserved/internal config key %s is not allowed on line %d of %s\n' "$key" "$line_no" "$cfg_path" >&2
        exit 2
        ;;
    esac
    # Strip optional matching surrounding quotes
    if [[ "$val" =~ ^\"(.*)\"$ ]]; then
      val="${BASH_REMATCH[1]}"
    elif [[ "$val" =~ ^\'(.*)\'$ ]]; then
      val="${BASH_REMATCH[1]}"
    fi
    # Non-empty process environment overrides --config; empty env vars never unpin config values
    if [[ -z "${!key:-}" ]]; then
      printf -v "$key" '%s' "$val"
    fi
  done < "$cfg_path"
}

validate_fixture_sysroot_guard() {
  if [[ -n "$FIXTURE_SYSROOT" && "$FIXTURE_MODE" -ne 1 ]]; then
    printf '[ERROR] --fixture-sysroot requires explicit --fixture-mode (offline fixture runs are not live acceptance evidence)\n' >&2
    exit 2
  fi

  if [[ -n "$FIXTURE_SYSROOT" ]]; then
    if [[ ! -d "${FIXTURE_SYSROOT}/proc" || ! -d "${FIXTURE_SYSROOT}/etc" || ! -d "${FIXTURE_SYSROOT}/sys" ]]; then
      printf '[ERROR] --fixture-sysroot requires existing proc/, etc/, and sys/ subdirectories under %s\n' "$FIXTURE_SYSROOT" >&2
      exit 2
    fi
  fi
}

parse_args() {
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --config)
        [[ $# -ge 2 ]] || { printf '[ERROR] --config requires an argument\n' >&2; exit 2; }
        CONFIG_FILE="$2"
        shift 2
        ;;
      --mac-only)
        MAC_ONLY=1
        shift
        ;;
      --mac-listener-only)
        MAC_LISTENER_ONLY=1
        shift
        ;;
      --mac-peer-env)
        [[ $# -ge 2 ]] || { printf '[ERROR] --mac-peer-env requires an argument\n' >&2; exit 2; }
        CLI_MAC_PEER_ENV="$2"
        shift 2
        ;;
      --mac-tailscale-ip)
        [[ $# -ge 2 ]] || { printf '[ERROR] --mac-tailscale-ip requires an argument\n' >&2; exit 2; }
        CLI_MAC_TAILSCALE_IPV4="$2"
        shift 2
        ;;
      --wsl-bots)
        [[ $# -ge 2 ]] || { printf '[ERROR] --wsl-bots requires an argument\n' >&2; exit 2; }
        CLI_WSL_BOTS_CSV="$2"
        shift 2
        ;;
      --with-live-smoke)
        WITH_LIVE_SMOKE=1
        shift
        ;;
      --win-host)
        [[ $# -ge 2 ]] || { printf '[ERROR] --win-host requires an argument\n' >&2; exit 2; }
        CLI_WIN_HOST="$2"
        WIN_HOST_CLI_SET=1
        shift 2
        ;;
      --wsl-ssh)
        [[ $# -ge 2 ]] || { printf '[ERROR] --wsl-ssh requires an argument\n' >&2; exit 2; }
        CLI_WSL_SSH_TARGET="$2"
        WSL_SSH_CLI_SET=1
        shift 2
        ;;
      --wsl-ssh-port)
        [[ $# -ge 2 ]] || { printf '[ERROR] --wsl-ssh-port requires an argument\n' >&2; exit 2; }
        CLI_WSL_SSH_PORT="$2"
        shift 2
        ;;
      --list-gates)
        LIST_GATES_ONLY=1
        shift
        ;;
      --fixture-mode)
        FIXTURE_MODE=1
        shift
        ;;
      --fixture-sysroot)
        [[ $# -ge 2 ]] || { printf '[ERROR] --fixture-sysroot requires an argument\n' >&2; exit 2; }
        FIXTURE_SYSROOT="$2"
        shift 2
        ;;
      -h|--help)
        usage
        exit 0
        ;;
      *)
        printf '[ERROR] Unknown argument: %s\n' "$1" >&2
        usage >&2
        exit 2
        ;;
    esac
  done

  if [[ "$LIST_GATES_ONLY" -eq 1 ]]; then
    list_gates
    exit 0
  fi

  validate_fixture_sysroot_guard

  load_config_file "$CONFIG_FILE"

  # Defense in depth: re-check fixture-sysroot gating after loading config file
  validate_fixture_sysroot_guard

  # Apply explicit CLI overrides above both env and --config
  if [[ -n "$CLI_MAC_PEER_ENV" ]]; then MAC_PEER_ENV="$CLI_MAC_PEER_ENV"; fi
  if [[ -n "$CLI_MAC_TAILSCALE_IPV4" ]]; then MAC_TAILSCALE_IPV4="$CLI_MAC_TAILSCALE_IPV4"; fi
  if [[ -n "$CLI_WSL_BOTS_CSV" ]]; then EXPECTED_WSL_BOTS_CSV="$CLI_WSL_BOTS_CSV"; fi
  if [[ -n "$CLI_WIN_HOST" ]]; then WIN_HOST="$CLI_WIN_HOST"; fi
  if [[ -n "$CLI_WSL_SSH_TARGET" ]]; then WSL_SSH_TARGET="$CLI_WSL_SSH_TARGET"; fi
  if [[ -n "$CLI_WSL_SSH_PORT" ]]; then WSL_SSH_PORT="$CLI_WSL_SSH_PORT"; fi

  # -------------------------------------------------------------------------
  # Public Repo Pin vs Empty Fail-Closed Operator Input Classification
  # - Deliberate public repo pins: ports, upstream tool/plugin versions, protocol
  #   targets (bbr/fq), public repo slug, canonical task names, interop roots.
  # - Empty fail-closed operator inputs: host coordinates, repos, evidence/artifact
  #   paths, pools, key/issuer/meter/HEAD/skill pins, age windows, Bifrost version,
  #   unpublished operator task names, and forbidden banked-key path lists.
  # -------------------------------------------------------------------------
  WIN_HOST="${WIN_HOST:-}"
  WSL_SSH_USER="${WSL_SSH_USER:-}"
  WSL_SSH_PORT="${WSL_SSH_PORT:-2222}"
  if [[ "$WIN_HOST_CLI_SET" -eq 1 && "$WSL_SSH_CLI_SET" -eq 0 && -n "$WSL_SSH_USER" ]]; then
    WSL_SSH_TARGET="${WSL_SSH_USER}@${WIN_HOST}"
  elif [[ -z "${WSL_SSH_TARGET:-}" && -n "$WSL_SSH_USER" && -n "$WIN_HOST" ]]; then
    WSL_SSH_TARGET="${WSL_SSH_USER}@${WIN_HOST}"
  else
    WSL_SSH_TARGET="${WSL_SSH_TARGET:-}"
  fi

  ORCA_ENV_NOESIS="${ORCA_ENV_NOESIS:-noesis}"
  ORCA_ENV_WIN="${ORCA_ENV_WIN:-$WIN_HOST}"
  EXPECTED_ORCA_VERSION="${EXPECTED_ORCA_VERSION:-1.4.288}"
  EXPECTED_MAC_ORCA_VERSION="${EXPECTED_MAC_ORCA_VERSION:-$EXPECTED_ORCA_VERSION}"
  EXPECTED_WSL_ORCA_VERSION="${EXPECTED_WSL_ORCA_VERSION:-$EXPECTED_ORCA_VERSION}"
  EXPECTED_WIN_ORCA_VERSION="${EXPECTED_WIN_ORCA_VERSION:-$EXPECTED_ORCA_VERSION}"
  ORCA_PORT_WSL_HEADLESS="${ORCA_PORT_WSL_HEADLESS:-6768}"
  ORCA_PORT_WIN="${ORCA_PORT_WIN:-6770}"
  ORCA_PORT_WSL_LEGACY="${ORCA_PORT_WSL_LEGACY:-6771}"
  MAC_BIFROST_PORT="${MAC_BIFROST_PORT:-8080}"
  WSL_BIFROST_PORT="${WSL_BIFROST_PORT:-20129}"
  LEGACY_OMNIROUTE_PORT="${LEGACY_OMNIROUTE_PORT:-20128}"
  EXPECTED_BIFROST_ADMITTED_VERSION="${EXPECTED_BIFROST_ADMITTED_VERSION:-}"
  BIFROST_VERSION_PROBE_PATH="${BIFROST_VERSION_PROBE_PATH:-/version}"
  BIFROST_RELAY_PROBE_PATH="${BIFROST_RELAY_PROBE_PATH:-/codex/v1/responses}"
  if [[ "$WIN_HOST_CLI_SET" -eq 1 ]]; then
    EXPECTED_NOESIS_ENDPOINT="ws://${WIN_HOST}:${ORCA_PORT_WSL_HEADLESS}"
    EXPECTED_WIN_ENDPOINT="ws://${WIN_HOST}:${ORCA_PORT_WIN}"
  else
    EXPECTED_NOESIS_ENDPOINT="${EXPECTED_NOESIS_ENDPOINT:-${WIN_HOST:+ws://${WIN_HOST}:${ORCA_PORT_WSL_HEADLESS}}}"
    EXPECTED_WIN_ENDPOINT="${EXPECTED_WIN_ENDPOINT:-${WIN_HOST:+ws://${WIN_HOST}:${ORCA_PORT_WIN}}}"
  fi

  # Plane 2 Mac listener & fleet roster
  MAC_ORCA_PORT="${MAC_ORCA_PORT:-6768}"
  MAC_TAILSCALE_IPV4="${MAC_TAILSCALE_IPV4:-}"
  TAILSCALE_MAC_APP_BIN="${TAILSCALE_MAC_APP_BIN:-/Applications/Tailscale.app/Contents/MacOS/Tailscale}"
  MAC_ORCA_SERVE_LABEL="${MAC_ORCA_SERVE_LABEL:-com.stablyai.orca.serve}"
  MAC_ORCA_SERVE_PLIST="${MAC_ORCA_SERVE_PLIST:-${HOME}/Library/LaunchAgents/${MAC_ORCA_SERVE_LABEL}.plist}"
  MAC_ORCA_SERVE_LOG="${MAC_ORCA_SERVE_LOG:-${HOME}/Library/Logs/Orca/${MAC_ORCA_SERVE_LABEL}.log}"
  MAC_PEER_ENV="${MAC_PEER_ENV:-}"
  EXPECTED_WSL_BOTS_CSV="${EXPECTED_WSL_BOTS_CSV:-}"

  # Repo & mirror spec coordinates (operator-supplied)
  MAC_AGY_REPO="${MAC_AGY_REPO:-}"
  MAC_ECO_REPO="${MAC_ECO_REPO:-}"
  WSL_AGY_REPO="${WSL_AGY_REPO:-}"
  WSL_ECO_REPO="${WSL_ECO_REPO:-}"
  WSL_NOESIS_REPO="${WSL_NOESIS_REPO:-/path/to/wsl/noesis}"
  WSL_WORKSPACES_ROOT="${WSL_WORKSPACES_ROOT:-}"
  WSL_NOESIS_DOCTOR_PATH="${WSL_NOESIS_DOCTOR_PATH:-}"
  WSL_COLD_BACKUP_PATH="${WSL_COLD_BACKUP_PATH:-}"
  WSL_REMOTE_DOCTOR_RECEIPT_PATH="${WSL_REMOTE_DOCTOR_RECEIPT_PATH:-}"

  MIRROR_SPEC_PATH="${MIRROR_SPEC_PATH:-}"
  EXPECTED_MIRROR_SPEC_SHA256="${EXPECTED_MIRROR_SPEC_SHA256:-}"
  EXPECTED_AGY_HEAD_SHA="${EXPECTED_AGY_HEAD_SHA:-}"
  EXPECTED_MAC_ECO_HEAD_SHA="${EXPECTED_MAC_ECO_HEAD_SHA:-}"

  # Gate #20 & #27 Direct Official SDK Attestation, Byte-Verified Meter/Grade & Attribution (fail-closed)
  MAC_SDK_EVIDENCE_PATH="${MAC_SDK_EVIDENCE_PATH:-}"
  WSL_SDK_METER_RECEIPT_PATH="${WSL_SDK_METER_RECEIPT_PATH:-}"
  WSL_SDK_ATTRIBUTION_PATH="${WSL_SDK_ATTRIBUTION_PATH:-}"
  WSL_SDK_METER_PATH="${WSL_SDK_METER_PATH:-}"
  WSL_SDK_GRADE_PATH="${WSL_SDK_GRADE_PATH:-}"
  SDK_EVIDENCE_MAX_AGE_SECONDS="${SDK_EVIDENCE_MAX_AGE_SECONDS:-}"
  MAX_RECEIPT_AGE_SECONDS="${MAX_RECEIPT_AGE_SECONDS:-${SDK_EVIDENCE_MAX_AGE_SECONDS}}"
  SDK_EVIDENCE_MAX_CLOCK_SKEW_SECONDS="${SDK_EVIDENCE_MAX_CLOCK_SKEW_SECONDS:-60}"
  EXPECTED_SDK_PROJECT_ID="${EXPECTED_SDK_PROJECT_ID:-}"
  EXPECTED_WSL_POOL="${EXPECTED_WSL_POOL:-}"
  EXPECTED_MAC_EVIDENCE_PLANE="${EXPECTED_MAC_EVIDENCE_PLANE:-mac}"
  EXPECTED_WSL_EVIDENCE_PLANE="${EXPECTED_WSL_EVIDENCE_PLANE:-wsl}"
  EXPECTED_EVIDENCE_ISSUER_PLANE="${EXPECTED_EVIDENCE_ISSUER_PLANE:-wsl}"
  EXPECTED_MAC_ALLOWED_ROLES_CSV="${EXPECTED_MAC_ALLOWED_ROLES_CSV:-coordinator,reviewer,observer}"
  EXPECTED_MAC_KEY_ID="${EXPECTED_MAC_KEY_ID:-}"
  EXPECTED_WSL_KEY_ID="${EXPECTED_WSL_KEY_ID:-}"
  EXPECTED_MAC_EVIDENCE_ISSUER_DIGEST="${EXPECTED_MAC_EVIDENCE_ISSUER_DIGEST:-}"
  EXPECTED_WSL_METER_SHA256="${EXPECTED_WSL_METER_SHA256:-}"
  MAC_BANKED_KEY_FORBIDDEN_PATHS_CSV="${MAC_BANKED_KEY_FORBIDDEN_PATHS_CSV:-}"

  # L-1 / L0 Hardware & Kernel Targets (hardware sizing operator-supplied)
  EXPECTED_WSL_VCPUS="${EXPECTED_WSL_VCPUS:-}"
  EXPECTED_WSL_CPU_LIST="${EXPECTED_WSL_CPU_LIST:-}"
  MIN_WSL_MEM_KB="${MIN_WSL_MEM_KB:-}"
  MAX_WSL_TMP_PCT="${MAX_WSL_TMP_PCT:-15}"
  EXPECTED_TCP_CC="${EXPECTED_TCP_CC:-bbr}"
  EXPECTED_DEFAULT_QDISC="${EXPECTED_DEFAULT_QDISC:-fq}"
  EXPECTED_WSL_OLLAMA_EMBED_MODELS_CSV="${EXPECTED_WSL_OLLAMA_EMBED_MODELS_CSV:-nemotron-3.5-embed:8b-q8_0,embeddinggemma-2:740m-q8_0}"

  # L8 / L9 / L10 Pinned Upstream Tool Versions (deliberate public repo pins)
  EXPECTED_OSV_SCANNER_VER="${EXPECTED_OSV_SCANNER_VER:-2.7.1}"
  EXPECTED_SYFT_VER="${EXPECTED_SYFT_VER:-1.57.2}"
  EXPECTED_TRIVY_VER="${EXPECTED_TRIVY_VER:-0.76.2}"
  EXPECTED_RUFF_VER="${EXPECTED_RUFF_VER:-0.17.6}"
  EXPECTED_TY_VER="${EXPECTED_TY_VER:-0.0.113}"
  EXPECTED_AST_GREP_VER="${EXPECTED_AST_GREP_VER:-0.51.3}"
  EXPECTED_GITLEAKS_VER="${EXPECTED_GITLEAKS_VER:-8.30.1}"
  EXPECTED_ZIZMOR_VER="${EXPECTED_ZIZMOR_VER:-1.33.1}"
  EXPECTED_ACTIONLINT_VER="${EXPECTED_ACTIONLINT_VER:-1.7.12}"
  EXPECTED_SHELLCHECK_VER="${EXPECTED_SHELLCHECK_VER:-0.11.0}"
  EXPECTED_PREK_VER="${EXPECTED_PREK_VER:-0.5.12}"
  EXPECTED_SKILLEVALUATOR_VER="${EXPECTED_SKILLEVALUATOR_VER:-1.2.1}"
  EXPECTED_ZENSICAL_VER="${EXPECTED_ZENSICAL_VER:-0.1.4}"

  # L5 Pinned Portable Layer-A Plugin Versions (deliberate public repo pins)
  EXPECTED_AGY_PLUGIN_PRACTICE_VER="${EXPECTED_AGY_PLUGIN_PRACTICE_VER:-3.3.13}"
  EXPECTED_AGY_PLUGIN_CONTEXT7_VER="${EXPECTED_AGY_PLUGIN_CONTEXT7_VER:-1.0.1}"
  EXPECTED_AGY_PLUGIN_PARALLEL_VER="${EXPECTED_AGY_PLUGIN_PARALLEL_VER:-0.10.1}"
  EXPECTED_AGY_PLUGIN_SDK_VER="${EXPECTED_AGY_PLUGIN_SDK_VER:-0.0.9}"
  EXPECTED_AGY_PLUGIN_DEVKNOW_VER="${EXPECTED_AGY_PLUGIN_DEVKNOW_VER:-1.0.4}"
  EXPECTED_AGY_PLUGIN_RAG_VER="${EXPECTED_AGY_PLUGIN_RAG_VER:-1.0.0}"
  EXPECTED_AGY_PLUGIN_CHROME_VER="${EXPECTED_AGY_PLUGIN_CHROME_VER:-1.10.1}"

  # L7 Pinned Exact 8/8 ~/.agents/skills Full-Tree SHA-256 Digests (operator-supplied)
  EXPECTED_SKILL_SHA_ORCA_CLI="${EXPECTED_SKILL_SHA_ORCA_CLI:-}"
  EXPECTED_SKILL_SHA_ORCHESTRATION="${EXPECTED_SKILL_SHA_ORCHESTRATION:-}"
  EXPECTED_SKILL_SHA_RECV_REVIEW="${EXPECTED_SKILL_SHA_RECV_REVIEW:-}"
  EXPECTED_SKILL_SHA_REQ_REVIEW="${EXPECTED_SKILL_SHA_REQ_REVIEW:-}"
  EXPECTED_SKILL_SHA_SEC_AUDIT="${EXPECTED_SKILL_SHA_SEC_AUDIT:-}"
  EXPECTED_SKILL_SHA_SYS_DEBUG="${EXPECTED_SKILL_SHA_SYS_DEBUG:-}"
  EXPECTED_SKILL_SHA_TDD="${EXPECTED_SKILL_SHA_TDD:-}"
  EXPECTED_SKILL_SHA_VERIF="${EXPECTED_SKILL_SHA_VERIF:-}"

  # Plane 3 Windows Control Plane Targets, Integrity & Receiver Controls
  WIN_INTEROP_ROOT="${WIN_INTEROP_ROOT:-/mnt/c}"
  WIN_PHASE3B_RECEIPT_WSL="${WIN_PHASE3B_RECEIPT_WSL:-}"
  EXPECTED_WIN_PHASE3B_RECEIPT_SHA256="${EXPECTED_WIN_PHASE3B_RECEIPT_SHA256:-}"
  WIN_ORCA_EXE="${WIN_ORCA_EXE:-}"
  WIN_ORCA_EXPECTED_SIGNER="${WIN_ORCA_EXPECTED_SIGNER:-CN=SignPath Foundation}"
  WIN_ORCA_VERIFY_FILE_VERSION="${WIN_ORCA_VERIFY_FILE_VERSION:-1}"
  EXPECTED_WIN_ORCA_EXE_SHA256="${EXPECTED_WIN_ORCA_EXE_SHA256:-}"
  WIN_ORCA_ROLLBACK_PATH="${WIN_ORCA_ROLLBACK_PATH:-}"
  EXPECTED_WIN_ORCA_ROLLBACK_SHA256="${EXPECTED_WIN_ORCA_ROLLBACK_SHA256:-}"
  WIN_ORCA_BOTS_DIR="${WIN_ORCA_BOTS_DIR:-}"
  WIN_VHDX_EXT4="${WIN_VHDX_EXT4:-Z:\\WSL\\Noesis-SOTA\\ext4.vhdx}"
  WIN_VHDX_SWAP="${WIN_VHDX_SWAP:-Z:\\WSL\\swap\\swap.vhdx}"
  WIN_EXPECTED_DISPLAY="${WIN_EXPECTED_DISPLAY:-}"
  WIN_STALE_RUNTIME_ID="${WIN_STALE_RUNTIME_ID:-}"
  WIN_PWSH_EXE="${WIN_PWSH_EXE:-}"
  WIN_USERPROFILE_WSL="${WIN_USERPROFILE_WSL:-}"
  WIN_TAILSCALE_EXE="${WIN_TAILSCALE_EXE:-}"
  WIN_AGY_REPO="${WIN_AGY_REPO:-}"
  EXPECTED_WIN_AGY_HEAD_SHA="${EXPECTED_WIN_AGY_HEAD_SHA:-}"
  WIN_PYTHON_EXE="${WIN_PYTHON_EXE:-python}"
  WIN_PREK_EXE="${WIN_PREK_EXE:-prek}"
  EXPECTED_WIN_PREK_VER="${EXPECTED_WIN_PREK_VER:-}"

  # Plane 3 Windows Safety Tasks & Tailscale Serve Parity
  # Canonical task names retain defaults; unpublished operator task names default empty (fail-closed).
  WIN_PAPER_FARM_TASK="${WIN_PAPER_FARM_TASK:-\\Noesis Paper Farm Observation}"
  WIN_PAPER_FARM_OPERATIONAL_HOLD_REASON="${WIN_PAPER_FARM_OPERATIONAL_HOLD_REASON:-}"
  WIN_PAPER_FARM_RESILIENT_TASK="${WIN_PAPER_FARM_RESILIENT_TASK:-}"
  WIN_KEEPUP_TASK="${WIN_KEEPUP_TASK:-\\Noesis Orca Mesh Keep-Up}"
  WIN_CUTOVER_TASK="${WIN_CUTOVER_TASK:-}"
  EXPECTED_TS_SERVE_TCP_COUNT="${EXPECTED_TS_SERVE_TCP_COUNT:-}"
  EXPECTED_TS_SERVE_WEB_COUNT="${EXPECTED_TS_SERVE_WEB_COUNT:-}"
  EXPECTED_TS_SERVE_SHA256="${EXPECTED_TS_SERVE_SHA256:-}"

  # Gate #37 Live Smoke (deliberate public repo pins)
  NOESIS_GITHUB_REPO="${NOESIS_GITHUB_REPO:-seathatflowsinourveins/noesis}"
  NOESIS_CUTOVER_PR="${NOESIS_CUTOVER_PR:-237}"

  # Validate bounded numeric age & clock-skew settings (fail-closed with exit 2 on invalid syntax/range)
  if [[ -n "$SDK_EVIDENCE_MAX_AGE_SECONDS" ]]; then
    if [[ ! "$SDK_EVIDENCE_MAX_AGE_SECONDS" =~ ^[1-9][0-9]*$ ]] || [[ "${#SDK_EVIDENCE_MAX_AGE_SECONDS}" -gt 7 ]] || [[ "$SDK_EVIDENCE_MAX_AGE_SECONDS" -gt 604800 ]]; then
      printf '[ERROR] Invalid SDK_EVIDENCE_MAX_AGE_SECONDS=%s (expected integer 1..604800)\n' "$SDK_EVIDENCE_MAX_AGE_SECONDS" >&2
      exit 2
    fi
  fi
  if [[ -n "$MAX_RECEIPT_AGE_SECONDS" ]]; then
    if [[ ! "$MAX_RECEIPT_AGE_SECONDS" =~ ^[1-9][0-9]*$ ]] || [[ "${#MAX_RECEIPT_AGE_SECONDS}" -gt 7 ]] || [[ "$MAX_RECEIPT_AGE_SECONDS" -gt 604800 ]]; then
      printf '[ERROR] Invalid MAX_RECEIPT_AGE_SECONDS=%s (expected integer 1..604800)\n' "$MAX_RECEIPT_AGE_SECONDS" >&2
      exit 2
    fi
  fi
  if [[ ! "$SDK_EVIDENCE_MAX_CLOCK_SKEW_SECONDS" =~ ^(0|[1-9][0-9]*)$ ]] || [[ "${#SDK_EVIDENCE_MAX_CLOCK_SKEW_SECONDS}" -gt 4 ]] || [[ "$SDK_EVIDENCE_MAX_CLOCK_SKEW_SECONDS" -gt 300 ]]; then
    printf '[ERROR] Invalid SDK_EVIDENCE_MAX_CLOCK_SKEW_SECONDS=%s (expected integer 0..300)\n' "$SDK_EVIDENCE_MAX_CLOCK_SKEW_SECONDS" >&2
    exit 2
  fi
}

require_non_empty() {
  local var_name="$1"
  local val="${!var_name:-}"
  if [[ -z "$val" ]]; then
    printf '  [DETAIL] Required configuration parameter %s is unset/empty (supply via --config or env)\n' "$var_name" >&2
    return 1
  fi
  return 0
}

check_gate() {
  local num="$1"
  local name="$2"
  shift 2
  local rc=0
  "$@" || rc=$?
  if [[ "$rc" -eq 0 ]]; then
    printf '[PASS] #%02d %s\n' "$num" "$name"
    PASS=$((PASS + 1))
  elif [[ "$rc" -eq 44 ]]; then
    printf '[HOLD] #%02d %s\n' "$num" "$name"
    HOLD=$((HOLD + 1))
  else
    printf '[FAIL] #%02d %s\n' "$num" "$name"
    FAIL=$((FAIL + 1))
  fi
}

skip_gate() {
  local num="$1"
  local name="$2"
  local reason="$3"
  printf '[SKIP] #%02d %s (%s)\n' "$num" "$name" "$reason"
  SKIP=$((SKIP + 1))
}

shell_quote_posix() {
  local s="$1"
  local out=""
  while [[ "$s" == *"'"* ]]; do
    out+="${s%%"'"*}'\\''"
    s="${s#*"'"}"
  done
  printf "'%s%s'" "$out" "$s"
}

run_wsl_ssh() {
  require_non_empty WSL_SSH_TARGET || return 1
  local remote_cmd=""
  local arg quoted
  for arg in "$@"; do
    quoted="$(shell_quote_posix "$arg")"
    if [[ -z "$remote_cmd" ]]; then
      remote_cmd="$quoted"
    else
      remote_cmd+=" $quoted"
    fi
  done
  ssh \
    -o BatchMode=yes \
    -o ConnectTimeout=5 \
    -o ServerAliveInterval=5 \
    -o ServerAliveCountMax=2 \
    -p "$WSL_SSH_PORT" \
    "$WSL_SSH_TARGET" \
    "$remote_cmd"
}

# ---------------------------------------------------------------------------
# Section 0: Mac Preflight & Sealed Mirror Spec Digest (#01)
# ---------------------------------------------------------------------------
gate_mac_prerequisites() {
  local tool
  local required_tools=(nc lsof netstat jq python3 orca git shasum awk grep plutil launchctl ifconfig curl)
  if [[ "$MAC_ONLY" -eq 0 && "$MAC_LISTENER_ONLY" -eq 0 ]]; then
    required_tools+=(ssh)
  fi
  for tool in "${required_tools[@]}"; do
    if ! command -v "$tool" >/dev/null 2>&1; then
      printf '  [DETAIL] Required tool missing on Mac PATH: %s\n' "$tool" >&2
      return 1
    fi
  done

  require_non_empty MIRROR_SPEC_PATH || return 1
  require_non_empty EXPECTED_MIRROR_SPEC_SHA256 || return 1

  if [[ ! -f "$MIRROR_SPEC_PATH" ]]; then
    printf '  [DETAIL] Mirror spec not found: %s\n' "$MIRROR_SPEC_PATH" >&2
    return 1
  fi
  local actual_sha
  actual_sha="$(shasum -a 256 "$MIRROR_SPEC_PATH" | awk '{print $1}')" || return 1
  if [[ "$actual_sha" != "$EXPECTED_MIRROR_SPEC_SHA256" ]]; then
    printf '  [DETAIL] Mirror spec SHA-256 mismatch: got %s, want %s\n' "$actual_sha" "$EXPECTED_MIRROR_SPEC_SHA256" >&2
    return 1
  fi
  return 0
}

# ---------------------------------------------------------------------------
# Section 1: Tailnet Port Cutover & Mac Broker Port Invariant (#02..#06)
# ---------------------------------------------------------------------------
gate_port_6768_open() {
  require_non_empty WIN_HOST || return 1
  nc -z -w 3 "$WIN_HOST" "$ORCA_PORT_WSL_HEADLESS" >/dev/null 2>&1
}

gate_port_6770_open() {
  require_non_empty WIN_HOST || return 1
  nc -z -w 3 "$WIN_HOST" "$ORCA_PORT_WIN" >/dev/null 2>&1
}

gate_port_6771_closed_gated() {
  require_non_empty WIN_HOST || return 1
  # Fail closed unless BOTH :6768 and :6770 are reachable first (prevents Tailscale/sandbox false-PASS).
  if ! nc -z -w 3 "$WIN_HOST" "$ORCA_PORT_WSL_HEADLESS" >/dev/null 2>&1; then
    printf '  [DETAIL] Precondition failed: :%s not open on %s; refusing to evaluate :%s closed\n' \
      "$ORCA_PORT_WSL_HEADLESS" "$WIN_HOST" "$ORCA_PORT_WSL_LEGACY" >&2
    return 1
  fi
  if ! nc -z -w 3 "$WIN_HOST" "$ORCA_PORT_WIN" >/dev/null 2>&1; then
    printf '  [DETAIL] Precondition failed: :%s not open on %s; refusing to evaluate :%s closed\n' \
      "$ORCA_PORT_WIN" "$WIN_HOST" "$ORCA_PORT_WSL_LEGACY" >&2
    return 1
  fi

  local probe_out=""
  local rc=0
  probe_out="$(nc -zv -w 3 "$WIN_HOST" "$ORCA_PORT_WSL_LEGACY" 2>&1)" || rc=$?
  if [[ "$rc" -eq 0 ]]; then
    printf '  [DETAIL] Legacy port :%s is still OPEN on %s\n' "$ORCA_PORT_WSL_LEGACY" "$WIN_HOST" >&2
    return 1
  fi
  if printf '%s\n' "$probe_out" | grep -Ei 'operation not permitted|permission denied|no route to host|host is down|network is unreachable' >/dev/null; then
    printf '  [DETAIL] Probe to :%s blocked or unreachable (%s); failing closed\n' "$ORCA_PORT_WSL_LEGACY" "$probe_out" >&2
    return 1
  fi
  if ! printf '%s\n' "$probe_out" | grep -Ei 'connection refused|operation timed out|timed out' >/dev/null; then
    printf '  [DETAIL] Unexpected nc error on :%s (%s); failing closed\n' "$ORCA_PORT_WSL_LEGACY" "$probe_out" >&2
    return 1
  fi
  return 0
}

gate_mac_broker_ports_zero() {
  # Fail closed on lsof availability/exit AND cross-check system-wide netstat -anv -p tcp.
  if ! command -v lsof >/dev/null 2>&1; then
    printf '  [DETAIL] lsof unavailable\n' >&2
    return 1
  fi
  if ! command -v netstat >/dev/null 2>&1; then
    printf '  [DETAIL] netstat unavailable\n' >&2
    return 1
  fi

  local lsof_out
  if ! lsof_out="$(lsof -nP -iTCP -sTCP:LISTEN)"; then
    printf '  [DETAIL] lsof failed (sandbox or permission block); failing closed\n' >&2
    return 1
  fi
  if ! printf '%s\n' "$lsof_out" | awk 'NR == 1 && $1 == "COMMAND" && $2 == "PID" { ok = 1 } END { exit(ok ? 0 : 1) }'; then
    printf '  [DETAIL] lsof output missing expected header; failing closed\n' >&2
    return 1
  fi

  local lsof_hits
  lsof_hits="$(printf '%s\n' "$lsof_out" | awk '
    NR > 1 {
      for (i = 1; i <= NF; i++) {
        if ($i ~ /:(4001|4002|7496|7497|8796|8798|9223)$/) {
          print $0
          break
        }
      }
    }
  ')"
  if [[ -n "$lsof_hits" ]]; then
    printf '  [DETAIL] Forbidden Mac broker/CDP listener(s) detected by lsof:\n%s\n' "$lsof_hits" >&2
    return 1
  fi

  local netstat_out
  if ! netstat_out="$(netstat -anv -p tcp)"; then
    printf '  [DETAIL] netstat failed; failing closed\n' >&2
    return 1
  fi
  local listen_count
  listen_count="$(printf '%s\n' "$netstat_out" | awk '$6 == "LISTEN" { c++ } END { print c + 0 }')"
  if [[ "$listen_count" -lt 1 ]]; then
    printf '  [DETAIL] netstat observed 0 LISTEN rows; failing closed\n' >&2
    return 1
  fi

  local netstat_hits
  netstat_hits="$(printf '%s\n' "$netstat_out" | awk '
    $6 == "LISTEN" {
      port = $4
      sub(/^.*\./, "", port)
      if (port ~ /^(4001|4002|7496|7497|8796|8798|9223)$/) {
        print $0
      }
    }
  ')"
  if [[ -n "$netstat_hits" ]]; then
    printf '  [DETAIL] Forbidden Mac broker/CDP listener(s) detected by netstat:\n%s\n' "$netstat_hits" >&2
    return 1
  fi
  return 0
}

expected_wsl_bots_json() {
  require_non_empty EXPECTED_WSL_BOTS_CSV || return 1
  python3 - "$EXPECTED_WSL_BOTS_CSV" <<'PY'
import json
import sys

bots = sorted({item.strip() for item in sys.argv[1].split(",") if item.strip()})
if not bots:
    sys.stderr.write("  [DETAIL] EXPECTED_WSL_BOTS_CSV is empty\n")
    sys.exit(1)
print(json.dumps(bots))
PY
}

resolve_mac_tailscale_ipv4() {
  local raw_ip=""
  if [[ -n "$MAC_TAILSCALE_IPV4" ]]; then
    raw_ip="$MAC_TAILSCALE_IPV4"
  else
    if command -v tailscale >/dev/null 2>&1; then
      raw_ip="$(tailscale ip -4 2>/dev/null | head -n 1)" || raw_ip=""
    elif [[ -n "$TAILSCALE_MAC_APP_BIN" && -x "$TAILSCALE_MAC_APP_BIN" ]]; then
      raw_ip="$("$TAILSCALE_MAC_APP_BIN" ip -4 2>/dev/null | head -n 1)" || raw_ip=""
    fi
    if [[ -z "$raw_ip" || "$raw_ip" == *"failed"* || "$raw_ip" == *"Failed"* ]]; then
      raw_ip="$(ifconfig | awk '/^utun[0-9]+:/{in_utun=1; next} /^[a-z0-9]+:/{in_utun=0} in_utun && $1 == "inet" && $2 ~ /^100\./{print $2}')" || raw_ip=""
    fi
  fi

  python3 - "$raw_ip" <<'PY'
import ipaddress
import sys

candidates = sorted({line.strip() for line in sys.argv[1].splitlines() if line.strip()})
cgnat = ipaddress.ip_network("100.64.0.0/10")
valid = []
for cand in candidates:
    try:
        addr = ipaddress.ip_address(cand)
    except ValueError:
        continue
    if addr.version == 4 and addr in cgnat:
        valid.append(str(addr))

if len(valid) != 1:
    sys.stderr.write(
        f"  [DETAIL] Expected exactly 1 Mac Tailscale IPv4 (100.64.0.0/10), resolved: {valid!r}\n"
    )
    sys.exit(1)
print(valid[0])
PY
}

gate_mac_tailscale_6768_listener_and_peer() {
  local mac_ts_ip
  mac_ts_ip="$(resolve_mac_tailscale_ipv4)" || return 1

  # 1. Confirm launchd service plist and live launchd state bind ONLY Tailscale IPv4 on TCP 6768 with --refuse-public
  if [[ ! -f "$MAC_ORCA_SERVE_PLIST" ]]; then
    printf '  [DETAIL] Mac Orca serve plist missing: %s\n' "$MAC_ORCA_SERVE_PLIST" >&2
    return 1
  fi

  local plist_args_json
  if ! plist_args_json="$(plutil -convert json -o - "$MAC_ORCA_SERVE_PLIST" | jq '{Label, ProgramArguments}')"; then
    printf '  [DETAIL] Failed reading non-secret ProgramArguments from %s\n' "$MAC_ORCA_SERVE_PLIST" >&2
    return 1
  fi

  local launchd_print uid
  uid="$(id -u)" || return 1
  if ! launchd_print="$(launchctl print "gui/${uid}/${MAC_ORCA_SERVE_LABEL}" 2>&1)"; then
    printf '  [DETAIL] launchctl print gui/%s/%s failed (service not loaded or sandbox blocked)\n' \
      "$uid" "$MAC_ORCA_SERVE_LABEL" >&2
    return 1
  fi

  if ! python3 - "$mac_ts_ip" "$MAC_ORCA_PORT" "$MAC_ORCA_SERVE_LABEL" "$MAC_ORCA_SERVE_LOG" "$plist_args_json" "$launchd_print" <<'PY'
import json
import os
import re
import sys

mac_ip, port, label, log_path, plist_raw, launchd_raw = sys.argv[1:7]
plist = json.loads(plist_raw)
args = plist.get("ProgramArguments") or []
if plist.get("Label") != label:
    sys.stderr.write(f"  [DETAIL] Plist Label={plist.get('Label')!r} != {label!r}\n")
    sys.exit(1)

def flag_value(argv, flag):
    vals = []
    for idx, tok in enumerate(argv):
        if tok == flag and idx + 1 < len(argv):
            vals.append(argv[idx + 1])
        elif tok.startswith(flag + "="):
            vals.append(tok.split("=", 1)[1])
    return vals

binds = flag_value(args, "--bind")
ports = flag_value(args, "--port")
if binds != [mac_ip]:
    sys.stderr.write(f"  [DETAIL] Plist --bind values {binds!r} != [{mac_ip!r}]\n")
    sys.exit(1)
if ports != [port]:
    sys.stderr.write(f"  [DETAIL] Plist --port values {ports!r} != [{port!r}]\n")
    sys.exit(1)
if "--refuse-public" not in args or "--allow-public" in args:
    sys.stderr.write("  [DETAIL] Plist must include --refuse-public and omit --allow-public\n")
    sys.exit(1)

if not re.search(r"^\s*state\s*=\s*running\s*$", launchd_raw, re.MULTILINE):
    sys.stderr.write(f"  [DETAIL] launchd service {label} is not in state = running\n")
    sys.exit(1)
pid_m = re.search(r"^\s*pid\s*=\s*([1-9][0-9]*)\s*$", launchd_raw, re.MULTILINE)
if not pid_m:
    sys.stderr.write(f"  [DETAIL] launchd service {label} has no active live PID\n")
    sys.exit(1)

if not os.path.isfile(log_path):
    sys.stderr.write(f"  [DETAIL] Mac serve startup log not found: {log_path}\n")
    sys.exit(1)

with open(log_path, "r", encoding="utf-8", errors="replace") as fh:
    log_text = fh.read()

# Isolate the latest startup attempt (read-only; never emit raw log lines or pairing tokens)
markers = [m.start() for m in re.finditer(r"(?m)^\[serve\] (?:using Electron serve|Starting)", log_text)]
tail_block = log_text[markers[-1]:] if markers else log_text[-16384:]

if "Orca is already running for this userData profile" in tail_block:
    sys.stderr.write("  [DETAIL] Mac serve startup log shows desktop Orca still holding profile (handoff incomplete)\n")
    sys.exit(1)

forbidden_ep = re.search(
    rf"(?:0\.0\.0\.0|\*|\[::\]|::|127\.0\.0\.1):{re.escape(port)}\b",
    tail_block,
)
if forbidden_ep:
    sys.stderr.write(f"  [DETAIL] Mac serve startup log reports non-Tailscale endpoint: {forbidden_ep.group(0)}\n")
    sys.exit(1)

expected_ep = re.search(
    rf"(?:ws://|http://|\b){re.escape(mac_ip)}:{re.escape(port)}\b",
    tail_block,
)
if not expected_ep:
    sys.stderr.write(
        f"  [DETAIL] Mac serve startup log missing bound startup endpoint {mac_ip}:{port} in latest startup block\n"
    )
    sys.exit(1)
PY
  then
    return 1
  fi

  # 2. Confirm Mac TCP 6768 listening socket shows Tailscale IPv4 ONLY (dual lsof + netstat cross-check)
  local lsof_6768 netstat_tcp
  if ! lsof_6768="$(lsof -nP -iTCP:"${MAC_ORCA_PORT}" -sTCP:LISTEN)"; then
    printf '  [DETAIL] lsof found no TCP :%s listener on Mac (or permission blocked)\n' "$MAC_ORCA_PORT" >&2
    return 1
  fi
  if ! netstat_tcp="$(netstat -anv -p tcp)"; then
    printf '  [DETAIL] netstat -anv -p tcp failed on Mac\n' >&2
    return 1
  fi

  if ! python3 - "$mac_ts_ip" "$MAC_ORCA_PORT" "$lsof_6768" "$netstat_tcp" <<'PY'
import sys

mac_ip, port, lsof_raw, netstat_raw = sys.argv[1:5]

lsof_lines = [ln for ln in lsof_raw.splitlines() if ln.strip()]
if not lsof_lines or not lsof_lines[0].startswith("COMMAND"):
    sys.stderr.write("  [DETAIL] lsof TCP listener output missing COMMAND header\n")
    sys.exit(1)
if len(lsof_lines) < 2:
    sys.stderr.write(f"  [DETAIL] No active Mac TCP :{port} listener found by lsof\n")
    sys.exit(1)

want_lsof = f"{mac_ip}:{port}"
bad_lsof = []
found_lsof = 0
for ln in lsof_lines[1:]:
    parts = ln.split()
    if len(parts) < 9:
        bad_lsof.append(ln)
        continue
    name_tok = parts[-2] if parts[-1] == "(LISTEN)" else parts[-1]
    proto_tok = parts[4]
    if proto_tok != "IPv4" or name_tok != want_lsof:
        bad_lsof.append(f"{parts[0]}/{parts[1]} {proto_tok} {name_tok}")
    else:
        found_lsof += 1

if bad_lsof or found_lsof < 1:
    sys.stderr.write(
        f"  [DETAIL] Mac lsof TCP :{port} listeners must be IPv4 {want_lsof} only; found={found_lsof}, violations={bad_lsof}\n"
    )
    sys.exit(1)

want_netstat = f"{mac_ip}.{port}"
suffix = f".{port}"
bad_netstat = []
found_netstat = 0
for ln in netstat_raw.splitlines():
    parts = ln.split()
    if len(parts) < 6:
        continue
    proto, local_addr, state = parts[0], parts[3], parts[5]
    if state != "LISTEN" or not local_addr.endswith(suffix):
        continue
    if proto != "tcp4" or local_addr != want_netstat:
        bad_netstat.append(f"{proto} {local_addr}")
    else:
        found_netstat += 1

if bad_netstat or found_netstat < 1:
    sys.stderr.write(
        f"  [DETAIL] Mac netstat TCP :{port} listeners must be tcp4 {want_netstat} only; found={found_netstat}, violations={bad_netstat}\n"
    )
    sys.exit(1)
PY
  then
    return 1
  fi

  # 3. Verify local Mac Orca status AND a read-only paired peer connection (plus expected WSL fleet roster)
  check_single_orca_status "mac-local" "$EXPECTED_MAC_ORCA_VERSION" orca status --json || return 1

  local peer_env="${MAC_PEER_ENV:-$ORCA_ENV_NOESIS}"
  check_single_orca_status "paired-peer(${peer_env})" "$EXPECTED_WSL_ORCA_VERSION" orca --environment "$peer_env" status --json || return 1

  local peer_bots_json expected_bots_json
  expected_bots_json="$(expected_wsl_bots_json)" || return 1
  if ! peer_bots_json="$(orca --environment "$peer_env" bot list --json)"; then
    printf '  [DETAIL] Paired peer bot list check failed for environment %s\n' "$peer_env" >&2
    return 1
  fi
  if ! printf '%s\n' "$peer_bots_json" | jq -e \
    --argjson expected "$expected_bots_json" '
    .ok == true
    and ((.result.bots // null) | type == "array")
    and ([.result.bots[] | select((.server == null) and (.client == null)) | .name] | sort) == $expected
  ' >/dev/null; then
    printf '  [DETAIL] Paired peer %s bot roster does not match expected WSL fleet (%s)\n' \
      "$peer_env" "$EXPECTED_WSL_BOTS_CSV" >&2
    return 1
  fi

  return 0
}

gate_wsl_to_mac_tailscale_6768_peer_reachable() {
  local mac_ts_ip
  mac_ts_ip="$(resolve_mac_tailscale_ipv4)" || return 1
  run_wsl_ssh bash -s -- "$mac_ts_ip" "$MAC_ORCA_PORT" <<'REMOTE_EOF'
set -euo pipefail
export PATH="$HOME/.local/share/mise/shims:$HOME/.local/bin:$HOME/.bun/bin:/usr/local/bin:/usr/bin:/bin:$PATH"
mac_ip="$1"
mac_port="$2"
if command -v nc >/dev/null 2>&1; then
  if ! nc -z -w 4 "$mac_ip" "$mac_port" >/dev/null 2>&1; then
    printf 'FAIL: WSL cannot reach Mac Tailscale listener %s:%s\n' "$mac_ip" "$mac_port" >&2
    exit 1
  fi
else
  python3 - "$mac_ip" "$mac_port" <<'PY'
import socket
import sys

ip, port = sys.argv[1], int(sys.argv[2])
try:
    with socket.create_connection((ip, port), timeout=4):
        pass
except OSError as exc:
    sys.stderr.write(f"FAIL: WSL cannot reach Mac Tailscale listener {ip}:{port} ({exc})\n")
    sys.exit(1)
PY
fi
REMOTE_EOF
}

# ---------------------------------------------------------------------------
# Section 2: 3-Plane Orca Fleet, Environments & Single-Automation-Host (#07..#12)
# ---------------------------------------------------------------------------
gate_mac_orca_environments_consolidated() {
  require_non_empty ORCA_ENV_NOESIS || return 1
  require_non_empty ORCA_ENV_WIN || return 1
  require_non_empty EXPECTED_NOESIS_ENDPOINT || return 1
  require_non_empty EXPECTED_WIN_ENDPOINT || return 1

  local env_json
  if ! env_json="$(orca environment list --json)"; then
    printf '  [DETAIL] orca environment list --json failed\n' >&2
    return 1
  fi
  if ! printf '%s\n' "$env_json" | jq -e \
    --arg noesis_env "$ORCA_ENV_NOESIS" \
    --arg win_env "$ORCA_ENV_WIN" \
    --arg noesis_ep "$EXPECTED_NOESIS_ENDPOINT" \
    --arg win_ep "$EXPECTED_WIN_ENDPOINT" \
    --arg legacy_port ":${ORCA_PORT_WSL_LEGACY}" '
    .ok == true
    and ((.result.environments // null) | type == "array")
    and (([.result.environments[].name] | sort) == ([$win_env, $noesis_env] | sort))
    and (any(.result.environments[]; .name == $noesis_env and any(.endpoints[]?; .endpoint == $noesis_ep)))
    and (any(.result.environments[]; .name == $win_env and any(.endpoints[]?; .endpoint == $win_ep)))
    and (all(.result.environments[].endpoints[]?; ((.endpoint // "") | contains($legacy_port)) | not))
  ' >/dev/null; then
    printf '  [DETAIL] Mac orca environment list not consolidated to %s (%s) + %s (%s)\n' \
      "$ORCA_ENV_NOESIS" "$EXPECTED_NOESIS_ENDPOINT" "$ORCA_ENV_WIN" "$EXPECTED_WIN_ENDPOINT" >&2
    return 1
  fi
  return 0
}

check_single_orca_status() {
  local label="$1"
  local expected_ver="$2"
  shift 2
  require_non_empty WIN_STALE_RUNTIME_ID || return 1
  local status_json
  if ! status_json="$("$@")"; then
    printf '  [DETAIL] orca status --json failed for %s\n' "$label" >&2
    return 1
  fi
  if ! printf '%s\n' "$status_json" | jq -e \
    --arg ver "$expected_ver" \
    --arg stale_rt "$WIN_STALE_RUNTIME_ID" '
    .ok == true
    and .result.runtime.state == "ready"
    and .result.runtime.reachable == true
    and .result.runtime.appVersion == $ver
    and .result.graph.state == "ready"
    and (.result.runtime.runtimeId != $stale_rt)
  ' >/dev/null; then
    printf '  [DETAIL] %s Orca status not ready/v%s or stale runtimeId\n' "$label" "$expected_ver" >&2
    return 1
  fi
  return 0
}

gate_orca_status_ready_all_3_planes() {
  require_non_empty ORCA_ENV_NOESIS || return 1
  require_non_empty ORCA_ENV_WIN || return 1

  check_single_orca_status "mac-local" "$EXPECTED_MAC_ORCA_VERSION" orca status --json || return 1
  check_single_orca_status "wsl-noesis" "$EXPECTED_WSL_ORCA_VERSION" orca --environment "$ORCA_ENV_NOESIS" status --json || return 1
  check_single_orca_status "windows-host" "$EXPECTED_WIN_ORCA_VERSION" orca --environment "$ORCA_ENV_WIN" status --json || return 1

  # Confirm Windows desktop app is running on :6770.
  local win_status
  win_status="$(orca --environment "$ORCA_ENV_WIN" status --json)" || return 1
  if ! printf '%s\n' "$win_status" | jq -e '.result.app.running == true' >/dev/null; then
    printf '  [DETAIL] Windows Orca.exe app.running != true\n' >&2
    return 1
  fi

  # Windows 51 receiver controls (full 3-plane mode): Authenticode Valid, expected signer,
  # version/digest pin, and rollback binary preserved strictly outside orca-updater\.
  if [[ "$MAC_ONLY" -eq 0 ]]; then
    require_non_empty WIN_ORCA_EXE || return 1
    require_non_empty WIN_ORCA_EXPECTED_SIGNER || return 1
    run_wsl_ssh bash -s -- \
      "$WIN_ORCA_EXE" \
      "$WIN_ORCA_EXPECTED_SIGNER" \
      "$EXPECTED_WIN_ORCA_VERSION" \
      "$WIN_ORCA_VERIFY_FILE_VERSION" \
      "$EXPECTED_WIN_ORCA_EXE_SHA256" \
      "$WIN_ORCA_ROLLBACK_PATH" \
      "$EXPECTED_WIN_ORCA_ROLLBACK_SHA256" \
      "$WIN_PWSH_EXE" \
      "$WIN_USERPROFILE_WSL" \
      "$WIN_INTEROP_ROOT" <<'REMOTE_EOF' || return 1
set -euo pipefail
export PATH="$HOME/.local/share/mise/shims:$HOME/.local/bin:$HOME/.bun/bin:/usr/local/bin:/usr/bin:/bin:$PATH"
win_orca_exe="$1"
expected_signer="$2"
expected_ver="$3"
verify_file_ver="$4"
expected_exe_sha="$5"
rollback_path="$6"
expected_rollback_sha="$7"
win_pwsh_override="$8"
win_profile_wsl="$9"
win_interop_root="${10}"

ps_bin=""
if [ -n "$win_pwsh_override" ]; then
  if [ -x "$win_pwsh_override" ]; then
    ps_bin="$win_pwsh_override"
  else
    echo "FAIL: configured WIN_PWSH_EXE not executable: $win_pwsh_override" >&2
    exit 1
  fi
elif cand="$(command -v pwsh.exe 2>/dev/null)" && [ -x "$cand" ]; then
  ps_bin="$cand"
elif [ -x "${win_interop_root}/Program Files/PowerShell/7/pwsh.exe" ]; then
  ps_bin="${win_interop_root}/Program Files/PowerShell/7/pwsh.exe"
elif [ -n "$win_profile_wsl" ] && [ -x "${win_profile_wsl}/AppData/Local/Microsoft/WindowsApps/pwsh.exe" ]; then
  ps_bin="${win_profile_wsl}/AppData/Local/Microsoft/WindowsApps/pwsh.exe"
elif [ -x "${win_interop_root}/Windows/System32/WindowsPowerShell/v1.0/powershell.exe" ]; then
  ps_bin="${win_interop_root}/Windows/System32/WindowsPowerShell/v1.0/powershell.exe"
else
  echo "FAIL: Windows PowerShell interop binary not found" >&2
  exit 1
fi

run_ps_encoded() {
  local ps_exec="$1"
  local ps_b64
  ps_b64="$(python3 -c 'import base64, sys; print(base64.b64encode(sys.stdin.read().encode("utf-16le")).decode("ascii"))')"
  "$ps_exec" -NoProfile -NonInteractive -EncodedCommand "$ps_b64" < /dev/null
}

(
  export E2E_WIN_ORCA_EXE="$win_orca_exe"
  export E2E_WIN_ORCA_SIGNER="$expected_signer"
  export E2E_WIN_ORCA_VER="$expected_ver"
  export E2E_WIN_ORCA_VERIFY_VER="$verify_file_ver"
  export E2E_WIN_ORCA_SHA256="$expected_exe_sha"
  export E2E_WIN_ORCA_ROLLBACK="$rollback_path"
  export E2E_WIN_ORCA_ROLLBACK_SHA256="$expected_rollback_sha"
  export WSLENV="E2E_WIN_ORCA_EXE:E2E_WIN_ORCA_SIGNER:E2E_WIN_ORCA_VER:E2E_WIN_ORCA_VERIFY_VER:E2E_WIN_ORCA_SHA256:E2E_WIN_ORCA_ROLLBACK:E2E_WIN_ORCA_ROLLBACK_SHA256"
  run_ps_encoded "$ps_bin"
) <<'PS_EOF'
$ErrorActionPreference = "Stop"
$orcaExe = $env:E2E_WIN_ORCA_EXE
$expectedSigner = $env:E2E_WIN_ORCA_SIGNER
$expectedVer = $env:E2E_WIN_ORCA_VER
$verifyVer = $env:E2E_WIN_ORCA_VERIFY_VER
$expectedSha = $env:E2E_WIN_ORCA_SHA256
$rollbackPath = $env:E2E_WIN_ORCA_ROLLBACK
$expectedRollbackSha = $env:E2E_WIN_ORCA_ROLLBACK_SHA256

if (-not (Test-Path -LiteralPath $orcaExe)) {
  throw "Windows Orca.exe missing at $orcaExe"
}

$sig = Get-AuthenticodeSignature -LiteralPath $orcaExe
if ($null -eq $sig -or [string]$sig.Status -ne "Valid") {
  throw "Windows Orca.exe Authenticode signature invalid: status=$($sig.Status)"
}
$subj = if ($null -ne $sig.SignerCertificate) { [string]$sig.SignerCertificate.Subject } else { "" }
if ($subj -notlike "*$expectedSigner*") {
  throw "Windows Orca.exe signer mismatch: got '$subj', want substring '$expectedSigner'"
}

if ($verifyVer -eq "1" -and -not [string]::IsNullOrWhiteSpace($expectedVer)) {
  $vi = (Get-Item -LiteralPath $orcaExe).VersionInfo
  $prodVer = [string]$vi.ProductVersion
  $fileVer = [string]$vi.FileVersion
  if (($prodVer -notlike "$expectedVer*") -and ($fileVer -notlike "$expectedVer*")) {
    throw "Windows Orca.exe version mismatch: ProductVersion='$prodVer' FileVersion='$fileVer' want '$expectedVer'"
  }
}

if (-not [string]::IsNullOrWhiteSpace($expectedSha)) {
  $actualSha = (Get-FileHash -LiteralPath $orcaExe -Algorithm SHA256).Hash.ToLowerInvariant()
  if ($actualSha -ne $expectedSha.ToLowerInvariant()) {
    throw "Windows Orca.exe SHA-256 mismatch: got $actualSha, want $expectedSha"
  }
}

if (-not [string]::IsNullOrWhiteSpace($rollbackPath)) {
  if (-not (Test-Path -LiteralPath $rollbackPath)) {
    throw "Windows Orca rollback binary missing at $rollbackPath"
  }
  $resolvedRollback = (Resolve-Path -LiteralPath $rollbackPath).Path
  if ($resolvedRollback -match "(?i)(^|[\\/])orca-updater([\\/]|$)") {
    throw "Windows Orca rollback binary must reside outside orca-updater\: $resolvedRollback"
  }
  if (-not [string]::IsNullOrWhiteSpace($expectedRollbackSha)) {
    $rbSha = (Get-FileHash -LiteralPath $resolvedRollback -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($rbSha -ne $expectedRollbackSha.ToLowerInvariant()) {
      throw "Windows Orca rollback SHA-256 mismatch: got $rbSha, want $expectedRollbackSha"
    }
  }
}
PS_EOF
REMOTE_EOF
  fi
  return 0
}

gate_noesis_wsl_bots_reachable() {
  require_non_empty ORCA_ENV_NOESIS || return 1
  local bots_json expected_bots_json
  expected_bots_json="$(expected_wsl_bots_json)" || return 1
  if ! bots_json="$(orca --environment "$ORCA_ENV_NOESIS" bot list --json)"; then
    printf '  [DETAIL] orca --environment %s bot list --json failed\n' "$ORCA_ENV_NOESIS" >&2
    return 1
  fi
  if ! printf '%s\n' "$bots_json" | jq -e \
    --argjson expected "$expected_bots_json" '
    .ok == true
    and ((.result.bots // null) | type == "array")
    and ([.result.bots[] | select((.server == null) and (.client == null)) | .name] | sort) == $expected
  ' >/dev/null; then
    printf '  [DETAIL] WSL noesis bot list does not match expected sorted WSL fleet (%s)\n' "$EXPECTED_WSL_BOTS_CSV" >&2
    return 1
  fi
  return 0
}

gate_windows_orca_zero_bots_option_a() {
  require_non_empty ORCA_ENV_WIN || return 1
  local win_bots_json expected_bots_json
  expected_bots_json="$(expected_wsl_bots_json)" || return 1
  if ! win_bots_json="$(orca --environment "$ORCA_ENV_WIN" bot list --json)"; then
    printf '  [DETAIL] orca --environment %s bot list --json failed\n' "$ORCA_ENV_WIN" >&2
    return 1
  fi
  # Option A invariant: 0 local bots on Windows :6770.
  if ! printf '%s\n' "$win_bots_json" | jq -e \
    --argjson expected_wsl "$expected_bots_json" '
    .ok == true
    and ((.result.bots // null) | type == "array")
    and ([.result.bots[] | select((.server == null) and (.client == null))] | length == 0)
    and (all(.result.bots[]; (.server != null) and (.name as $n | $expected_wsl | index($n) != null)))
  ' >/dev/null; then
    printf '  [DETAIL] Windows :6770 violates Option A zero-local-bot invariant\n' >&2
    return 1
  fi

  # Windows 51 receiver control (full 3-plane mode): local Windows .orca\bots dir must be absent or empty.
  if [[ "$MAC_ONLY" -eq 0 ]]; then
    run_wsl_ssh bash -s -- \
      "$WIN_ORCA_BOTS_DIR" \
      "$WIN_PWSH_EXE" \
      "$WIN_USERPROFILE_WSL" \
      "$WIN_INTEROP_ROOT" <<'REMOTE_EOF' || return 1
set -euo pipefail
export PATH="$HOME/.local/share/mise/shims:$HOME/.local/bin:$HOME/.bun/bin:/usr/local/bin:/usr/bin:/bin:$PATH"
win_bots_dir="$1"
win_pwsh_override="$2"
win_profile_wsl="$3"
win_interop_root="$4"

ps_bin=""
if [ -n "$win_pwsh_override" ]; then
  if [ -x "$win_pwsh_override" ]; then
    ps_bin="$win_pwsh_override"
  else
    echo "FAIL: configured WIN_PWSH_EXE not executable: $win_pwsh_override" >&2
    exit 1
  fi
elif cand="$(command -v pwsh.exe 2>/dev/null)" && [ -x "$cand" ]; then
  ps_bin="$cand"
elif [ -x "${win_interop_root}/Program Files/PowerShell/7/pwsh.exe" ]; then
  ps_bin="${win_interop_root}/Program Files/PowerShell/7/pwsh.exe"
elif [ -n "$win_profile_wsl" ] && [ -x "${win_profile_wsl}/AppData/Local/Microsoft/WindowsApps/pwsh.exe" ]; then
  ps_bin="${win_profile_wsl}/AppData/Local/Microsoft/WindowsApps/pwsh.exe"
elif [ -x "${win_interop_root}/Windows/System32/WindowsPowerShell/v1.0/powershell.exe" ]; then
  ps_bin="${win_interop_root}/Windows/System32/WindowsPowerShell/v1.0/powershell.exe"
else
  echo "FAIL: Windows PowerShell interop binary not found" >&2
  exit 1
fi

run_ps_encoded() {
  local ps_exec="$1"
  local ps_b64
  ps_b64="$(python3 -c 'import base64, sys; print(base64.b64encode(sys.stdin.read().encode("utf-16le")).decode("ascii"))')"
  "$ps_exec" -NoProfile -NonInteractive -EncodedCommand "$ps_b64" < /dev/null
}

(
  export E2E_WIN_ORCA_BOTS_DIR="$win_bots_dir"
  export WSLENV="E2E_WIN_ORCA_BOTS_DIR"
  run_ps_encoded "$ps_bin"
) <<'PS_EOF'
$ErrorActionPreference = "Stop"
$botsDir = $env:E2E_WIN_ORCA_BOTS_DIR
if ([string]::IsNullOrWhiteSpace($botsDir)) {
  $botsDir = Join-Path $env:USERPROFILE ".orca\bots"
}
if (Test-Path -LiteralPath $botsDir) {
  $entries = @(Get-ChildItem -LiteralPath $botsDir -Force -ErrorAction Stop)
  if ($entries.Count -gt 0) {
    $names = ($entries | ForEach-Object { $_.Name }) -join ", "
    throw "Windows .orca\bots directory violates Option A (must be empty): $botsDir contains [$names]"
  }
}
PS_EOF
REMOTE_EOF
  fi
  return 0
}

gate_single_automation_host_invariant() {
  require_non_empty ORCA_ENV_WIN || return 1
  require_non_empty ORCA_ENV_NOESIS || return 1

  local win_auto_json wsl_auto_json mac_auto_json
  if ! win_auto_json="$(orca --environment "$ORCA_ENV_WIN" automations list --json)"; then
    printf '  [DETAIL] Windows automations list --json failed\n' >&2
    return 1
  fi
  if ! wsl_auto_json="$(orca --environment "$ORCA_ENV_NOESIS" automations list --json)"; then
    printf '  [DETAIL] WSL noesis automations list --json failed\n' >&2
    return 1
  fi
  if ! mac_auto_json="$(orca automations list --json)"; then
    printf '  [DETAIL] Mac local automations list --json failed\n' >&2
    return 1
  fi

  if ! printf '%s\n' "$win_auto_json" | jq -e '
    .ok == true
    and ((.result.automations // null) | type == "array")
    and ([.result.automations[] | select(.enabled == true)] | length == 0)
  ' >/dev/null; then
    printf '  [DETAIL] Windows :6770 has >= 1 enabled automation (expected 0)\n' >&2
    return 1
  fi

  if ! printf '%s\n' "$wsl_auto_json" | jq -e '
    .ok == true
    and ((.result.automations // null) | type == "array")
    and ([.result.automations[] | select(.enabled == true)] | length > 0)
    and ((.result.orphanCount // 0) == 0)
  ' >/dev/null; then
    printf '  [DETAIL] WSL noesis has 0 enabled automations or non-zero orphanCount\n' >&2
    return 1
  fi

  if ! printf '%s\n' "$mac_auto_json" | jq -e '
    .ok == true
    and ((.result.automations // null) | type == "array")
    and ((.result.orphanCount // 0) == 0)
  ' >/dev/null; then
    printf '  [DETAIL] Mac local automations list invalid or non-zero orphanCount\n' >&2
    return 1
  fi

  # Assert zero enabled automation overlap (by id or name) between Mac and WSL noesis.
  if ! jq -ne \
    --argjson mac "$mac_auto_json" \
    --argjson wsl "$wsl_auto_json" '
    ($mac.result.automations | map(select(.enabled == true) | .id)) as $m_ids
    | ($wsl.result.automations | map(select(.enabled == true) | .id)) as $w_ids
    | ($mac.result.automations | map(select(.enabled == true) | .name)) as $m_names
    | ($wsl.result.automations | map(select(.enabled == true) | .name)) as $w_names
    | ([$m_ids[] | . as $x | select(($w_ids | index($x)) != null)] | length == 0)
    and ([$m_names[] | . as $x | select(($w_names | index($x)) != null)] | length == 0)
  ' >/dev/null; then
    printf '  [DETAIL] Duplicate enabled automation overlap detected between Mac and WSL noesis\n' >&2
    return 1
  fi
  return 0
}

# ---------------------------------------------------------------------------
# Section 3: Mac Layer-A Canonical SOTA Gates (#13..#20)
# ---------------------------------------------------------------------------
gate_mac_6_ssot_runtimes() {
  local agents_json
  if ! agents_json="$(orca agent installed --json)"; then
    printf '  [DETAIL] Mac orca agent installed --json failed\n' >&2
    return 1
  fi
  printf '%s\n' "$agents_json" | jq -e '
    .ok == true
    and (([.result.agents[].id] | sort) == ["antigravity","claude","claude-agent-teams","codex","opencode","pi"])
  ' >/dev/null
}

gate_noesis_6_ssot_runtimes() {
  require_non_empty ORCA_ENV_NOESIS || return 1
  local agents_json
  if ! agents_json="$(orca --environment "$ORCA_ENV_NOESIS" agent installed --json)"; then
    printf '  [DETAIL] Mac->%s orca agent installed --json failed\n' "$ORCA_ENV_NOESIS" >&2
    return 1
  fi
  printf '%s\n' "$agents_json" | jq -e '
    .ok == true
    and (([.result.agents[].id] | sort) == ["antigravity","claude","claude-agent-teams","codex","opencode","pi"])
  ' >/dev/null
}

gate_mac_agy_manifest_18_of_18_x2() {
  require_non_empty MAC_AGY_REPO || return 1
  require_non_empty EXPECTED_AGY_HEAD_SHA || return 1
  local head_sha
  head_sha="$(git -C "$MAC_AGY_REPO" rev-parse HEAD)" || return 1
  if [[ "$head_sha" != "$EXPECTED_AGY_HEAD_SHA" ]]; then
    printf '  [DETAIL] Mac agy-sota-convergence HEAD mismatch: got %s, want %s\n' "$head_sha" "$EXPECTED_AGY_HEAD_SHA" >&2
    return 1
  fi
  python3 "${MAC_AGY_REPO}/scripts/verify_manifest.py" --verify >/dev/null || return 1
  python3 "${MAC_AGY_REPO}/scripts/verify_manifest.py" --verify >/dev/null || return 1
  return 0
}

gate_mac_agy_hygiene_strict() {
  require_non_empty MAC_AGY_REPO || return 1
  local hygiene_json
  hygiene_json="$(python3 "${MAC_AGY_REPO}/scripts/audit_ecosystem_hygiene.py" --json --strict)" || return 1
  if ! printf '%s\n' "$hygiene_json" | jq -e '
    .summary.status == "PASS"
    and .summary.incomplete_coverage == false
    and .summary.severity_counts.HIGH == 0
    and .security_boundary.secrets_accessed == false
    and .context_manifest_scorecard.global_charter.within_45L_1600c == true
  ' >/dev/null; then
    printf '  [DETAIL] Mac audit_ecosystem_hygiene.py failed strict scorecard assertions\n' >&2
    return 1
  fi
  return 0
}

gate_mac_agy_check_sh_15_of_15() {
  require_non_empty MAC_AGY_REPO || return 1
  (cd "$MAC_AGY_REPO" && bash scripts/check.sh >/dev/null)
}

gate_mac_ecosystem_head_and_parity() {
  require_non_empty MAC_ECO_REPO || return 1
  require_non_empty EXPECTED_MAC_ECO_HEAD_SHA || return 1
  local head_sha
  head_sha="$(git -C "$MAC_ECO_REPO" rev-parse HEAD)" || return 1
  if [[ "$head_sha" != "$EXPECTED_MAC_ECO_HEAD_SHA" ]]; then
    printf '  [DETAIL] Mac mac-sota-ecosystem HEAD mismatch: got %s, want %s\n' "$head_sha" "$EXPECTED_MAC_ECO_HEAD_SHA" >&2
    return 1
  fi
  (cd "$MAC_ECO_REPO" && python3 scripts/sync_mac_manifest.py --check >/dev/null) || return 1
  (cd "$MAC_ECO_REPO" && python3 scripts/check_upstream_drift.py --check-parity >/dev/null) || return 1
  return 0
}

gate_mac_ecosystem_just_doctor() {
  require_non_empty MAC_ECO_REPO || return 1
  (cd "$MAC_ECO_REPO" && just doctor >/dev/null)
}

gate_mac_ecosystem_clean_install_layers() {
  require_non_empty MAC_ECO_REPO || return 1
  (cd "$MAC_ECO_REPO" && bash scripts/verify_clean_install_layers.sh >/dev/null)
}

# Gate #20 (in-place replacement for gate_mac_bifrost_8080_and_omniroute_retired):
# Verifies operator-supplied Mac-plane direct-SDK attestation (WSL-issued, plane="mac",
# issuer_plane="wsl") with explicit provider request/project observables, embedded settled
# meter receipt pinned to EXPECTED_WSL_METER_SHA256, and zero raw banked keys on Mac.
# Preserves OmniRoute :20128 listener + launchd retirement predicates, rejects consumer-OAuth
# relays and wildcard binds, and classifies absent Mac Bifrost :8080 as DEFERRED (absent); if
# a Bifrost listener is present, fails closed unless strictly loopback, admitted via explicit
# EXPECTED_BIFROST_ADMITTED_VERSION, /v1/models returns JSON object, and relay probe returns
# HTTP refusal (403/404/405/410).
# Pending-ADR Departure Notice: retiring :20128 departs from legacy references in ADR-0018,
# ADR-0034, ADR-0002, scripts/preflight_resume.sh, justfile, evals/dspy_self_reflect.py, and
# scripts/remote/setup_noesis_windows_tailscale_serve.ps1 (superseding ADR addendum tracked on
# FABLE 575's ADR lane).
gate_mac_direct_sdk_wsl_evidence_and_omniroute_retired() {
  require_non_empty MAC_SDK_EVIDENCE_PATH || return 1
  require_non_empty EXPECTED_SDK_PROJECT_ID || return 1
  require_non_empty EXPECTED_WSL_POOL || return 1
  require_non_empty EXPECTED_MAC_KEY_ID || return 1
  require_non_empty EXPECTED_MAC_EVIDENCE_ISSUER_DIGEST || return 1
  require_non_empty EXPECTED_WSL_METER_SHA256 || return 1
  require_non_empty SDK_EVIDENCE_MAX_AGE_SECONDS || return 1

  # 1. Fail-closed verification that Mac does NOT hold raw WSL banked key files.
  local raw_forbidden_path
  IFS=',' read -r -a forbidden_paths <<< "$MAC_BANKED_KEY_FORBIDDEN_PATHS_CSV"
  for raw_forbidden_path in ${forbidden_paths[@]+"${forbidden_paths[@]}"}; do
    local fpath="${raw_forbidden_path#"${raw_forbidden_path%%[![:space:]]*}"}"
    fpath="${fpath%"${fpath##*[![:space:]]}"}"
    [[ -z "$fpath" ]] && continue
    if [[ -e "$fpath" || -L "$fpath" ]]; then
      printf '  [DETAIL] Raw WSL banked key file MUST NOT exist on Mac: %s\n' "$fpath" >&2
      return 1
    fi
  done

  # 2. Fail-closed validation of operator-supplied WSL-issued Mac-plane direct-SDK attestation.
  if [[ ! -f "$MAC_SDK_EVIDENCE_PATH" || ! -r "$MAC_SDK_EVIDENCE_PATH" ]]; then
    printf '  [DETAIL] FAIL: ABSENT Mac WSL-issued direct-SDK evidence: %s\n' "$MAC_SDK_EVIDENCE_PATH" >&2
    return 1
  fi

  if ! python3 - \
    "$MAC_SDK_EVIDENCE_PATH" \
    "$SDK_EVIDENCE_MAX_AGE_SECONDS" \
    "$SDK_EVIDENCE_MAX_CLOCK_SKEW_SECONDS" \
    "$EXPECTED_MAC_EVIDENCE_PLANE" \
    "$EXPECTED_EVIDENCE_ISSUER_PLANE" \
    "$EXPECTED_MAC_ALLOWED_ROLES_CSV" \
    "$EXPECTED_SDK_PROJECT_ID" \
    "$EXPECTED_WSL_POOL" \
    "$EXPECTED_MAC_KEY_ID" \
    "$EXPECTED_MAC_EVIDENCE_ISSUER_DIGEST" \
    "$EXPECTED_WSL_METER_SHA256" <<'PY'
import datetime
from decimal import Decimal, InvalidOperation
import hashlib
import json
import pathlib
import re
import sys

(
    evidence_path,
    max_age_raw,
    max_skew_raw,
    want_plane,
    want_issuer_plane,
    allowed_roles_csv,
    want_project_id,
    want_pool,
    want_key_id,
    want_issuer_digest,
    want_meter_sha,
) = sys.argv[1:12]

try:
    max_age_s = int(max_age_raw)
    if max_age_s <= 0 or max_age_s > 604800:
        raise ValueError("out of range")
except ValueError:
    sys.exit(f"  [DETAIL] Invalid SDK_EVIDENCE_MAX_AGE_SECONDS={max_age_raw!r}")

try:
    max_skew_s = int(max_skew_raw)
    if max_skew_s < 0 or max_skew_s > 300:
        raise ValueError("out of range")
except ValueError:
    sys.exit(f"  [DETAIL] Invalid SDK_EVIDENCE_MAX_CLOCK_SKEW_SECONDS={max_skew_raw!r}")

raw_text = pathlib.Path(evidence_path).read_text(encoding="utf-8")
secret_rx = re.compile(
    r"(?:sk-ant-[A-Za-z0-9_-]{8,}|sk-proj-[A-Za-z0-9_-]{8,}|sk-live-[A-Za-z0-9_-]{8,}|"
    r"AIzaSy[A-Za-z0-9_-]{10,}|-----BEGIN [A-Z ]*PRIVATE KEY-----|ghp_[A-Za-z0-9]{16,}|"
    r"github_pat_[A-Za-z0-9_]{16,}|oauth_refresh_token\s*[:=]\s*[\"']?[A-Za-z0-9._-]{12,})"
)
if secret_rx.search(raw_text):
    sys.exit("  [DETAIL] Raw secret material detected inside Mac direct-SDK evidence file")

try:
    data = json.loads(raw_text)
except json.JSONDecodeError as exc:
    sys.exit(f"  [DETAIL] Invalid JSON in Mac evidence {evidence_path}: {exc}")

if not isinstance(data, dict):
    sys.exit("  [DETAIL] Mac evidence root must be a JSON object")

# Explicitly reject bare WSL-only receipts masquerading as Mac-plane evidence.
if data.get("plane") != want_plane:
    sys.exit(
        f"  [DETAIL] Mac evidence plane mismatch: got {data.get('plane')!r}, want {want_plane!r} "
        "(WSL-only receipts cannot stand in for Mac plane evidence)"
    )
if data.get("issuer_plane") != want_issuer_plane:
    sys.exit(
        f"  [DETAIL] Mac evidence issuer_plane mismatch: got {data.get('issuer_plane')!r}, want {want_issuer_plane!r}"
    )

allowed_roles = {r.strip() for r in allowed_roles_csv.split(",") if r.strip()}
role = data.get("role")
if not isinstance(role, str) or role not in allowed_roles:
    sys.exit(f"  [DETAIL] Mac evidence role {role!r} not in permitted roles {sorted(allowed_roles)}")

if data.get("transport_mode") != "direct_official_sdk":
    sys.exit(f"  [DETAIL] Mac evidence transport_mode={data.get('transport_mode')!r} != 'direct_official_sdk'")
if data.get("auth_mode") != "api_key_only":
    sys.exit(f"  [DETAIL] Mac evidence auth_mode={data.get('auth_mode')!r} != 'api_key_only'")
if data.get("consumer_oauth_relay") is not False:
    sys.exit(f"  [DETAIL] Mac evidence consumer_oauth_relay must be false, got {data.get('consumer_oauth_relay')!r}")
if data.get("wsl_retains_banked_keys") is not True:
    sys.exit("  [DETAIL] Mac evidence must attest wsl_retains_banked_keys=true")
if data.get("mac_holds_banked_keys") is not False:
    sys.exit("  [DETAIL] Mac evidence must attest mac_holds_banked_keys=false")

DIRECT_ROUTES = {"direct_official_sdk"}
TERMINAL_SETTLED_STATES = {
    "settled",
    "completed",
    "complete",
    "ended",
    "final",
    "finalized",
    "closed",
    "graded",
    "passed",
    "pass",
    "ok",
    "succeeded",
    "terminal",
    "terminal_settled",
}

def check_no_proxy_or_relay_contradiction(obj, label):
    if "transport_mode" in obj and obj["transport_mode"] != "direct_official_sdk":
        sys.exit(f"  [DETAIL] {label}.transport_mode={obj['transport_mode']!r} contradicts direct_official_sdk")
    if "auth_mode" in obj and obj["auth_mode"] != "api_key_only":
        sys.exit(f"  [DETAIL] {label}.auth_mode={obj['auth_mode']!r} contradicts api_key_only")
    if "consumer_oauth_relay" in obj and obj["consumer_oauth_relay"] is not False:
        sys.exit(f"  [DETAIL] {label}.consumer_oauth_relay must be false, got {obj['consumer_oauth_relay']!r}")
    for rk in ("route", "sdk_route"):
        if rk in obj:
            rv = obj[rk]
            if not isinstance(rv, str) or rv.strip().lower() not in DIRECT_ROUTES:
                sys.exit(f"  [DETAIL] {label}.{rk}={rv!r} contradicts direct_official_sdk route")
    for pk in ("proxy", "via_proxy", "uses_proxy", "proxy_url", "relay", "oauth_relay", "relay_mode"):
        if pk in obj:
            pv = obj[pk]
            if pv is False or pv is None:
                continue
            if isinstance(pv, str) and pv.strip().lower() in {"", "none", "false"}:
                continue
            sys.exit(f"  [DETAIL] {label}.{pk}={pv!r} declares prohibited proxy or relay route")

def check_terminal_settlement_fields(obj, label):
    for sk in (
        "disposition",
        "status",
        "settlement_status",
        "settlement_state",
        "state",
        "batch_status",
        "processing_status",
        "terminal_status",
        "outcome",
    ):
        if sk in obj:
            sv = obj[sk]
            if not isinstance(sv, str) or sv.strip().lower() not in TERMINAL_SETTLED_STATES:
                sys.exit(f"  [DETAIL] {label}.{sk}={sv!r} is not an affirmative terminal settled state")
    for bk in ("settled", "is_settled", "finalized", "completed", "complete", "terminal"):
        if bk in obj and obj[bk] is not True:
            sys.exit(f"  [DETAIL] {label}.{bk}={obj[bk]!r} must be true")
    if "settlement" in obj:
        st = obj["settlement"]
        if isinstance(st, dict):
            check_terminal_settlement_fields(st, f"{label}.settlement")
        elif isinstance(st, str):
            if st.strip().lower() not in TERMINAL_SETTLED_STATES:
                sys.exit(f"  [DETAIL] {label}.settlement={st!r} is not an affirmative terminal settled state")
        elif st is not True:
            sys.exit(f"  [DETAIL] {label}.settlement={st!r} is not an affirmative terminal settled state")

check_no_proxy_or_relay_contradiction(data, "Mac evidence")
check_terminal_settlement_fields(data, "Mac evidence")

def parse_utc(ts_val, label):
    if not isinstance(ts_val, str) or not ts_val.strip():
        sys.exit(f"  [DETAIL] Mac evidence missing timestamp {label}")
    norm = ts_val.strip()
    if norm.endswith("Z"):
        norm = norm[:-1] + "+00:00"
    try:
        dt = datetime.datetime.fromisoformat(norm)
    except ValueError as exc:
        sys.exit(f"  [DETAIL] Mac evidence invalid ISO-8601 {label}={ts_val!r}: {exc}")
    if dt.tzinfo is None:
        sys.exit(f"  [DETAIL] Mac evidence {label} must be timezone-aware UTC")
    dt_utc = dt.astimezone(datetime.timezone.utc)
    now = datetime.datetime.now(datetime.timezone.utc)
    age_s = (now - dt_utc).total_seconds()
    if age_s < -max_skew_s:
        sys.exit(f"  [DETAIL] Mac evidence {label} is in the future ({age_s:.1f}s; max skew {max_skew_s}s)")
    if age_s > max_age_s:
        sys.exit(f"  [DETAIL] Mac evidence {label} is stale (age={age_s:.1f}s > max={max_age_s}s)")
    return dt_utc

issued_dt = parse_utc(data.get("issued_at"), "issued_at")

outer_proj = data.get("project_id") or data.get("workspace_id")
if not isinstance(outer_proj, str) or outer_proj != want_project_id:
    sys.exit(f"  [DETAIL] Mac evidence project_id/workspace_id={outer_proj!r} != {want_project_id!r}")
if "workspace_id" in data:
    ws_id = data["workspace_id"]
    if not isinstance(ws_id, str) or not ws_id.strip():
        sys.exit("  [DETAIL] Mac evidence workspace_id must be a non-empty string")

attr = data.get("key_attribution")
if not isinstance(attr, dict):
    sys.exit("  [DETAIL] Mac evidence missing key_attribution object")
if attr.get("project_scope") != want_project_id:
    sys.exit(f"  [DETAIL] Mac evidence key_attribution.project_scope={attr.get('project_scope')!r} != {want_project_id!r}")
if attr.get("pool") != want_pool:
    sys.exit(f"  [DETAIL] Mac evidence key_attribution.pool={attr.get('pool')!r} != {want_pool!r}")
if attr.get("custody_plane") != want_issuer_plane:
    sys.exit(f"  [DETAIL] Mac evidence key_attribution.custody_plane={attr.get('custody_plane')!r} != {want_issuer_plane!r}")
key_id = attr.get("key_id")
if not isinstance(key_id, str) or not key_id.strip():
    sys.exit("  [DETAIL] Mac evidence key_attribution.key_id must be non-empty")
if key_id != want_key_id:
    sys.exit(f"  [DETAIL] Mac evidence key_id={key_id!r} != {want_key_id!r}")

# Verify embedded WSL-issued meter_receipt (terminal-grade.json core fields + direct-SDK observables)
receipt = data.get("meter_receipt")
if not isinstance(receipt, dict):
    sys.exit("  [DETAIL] Mac evidence missing meter_receipt object")
check_no_proxy_or_relay_contradiction(receipt, "Mac evidence meter_receipt")
check_terminal_settlement_fields(receipt, "Mac evidence meter_receipt")

rid = receipt.get("batch_id") or receipt.get("receipt_id")
if not isinstance(rid, str) or not rid.strip():
    sys.exit("  [DETAIL] Mac evidence meter_receipt missing batch_id/receipt_id")
if not isinstance(receipt.get("operator_record"), str) or not receipt["operator_record"].strip():
    sys.exit("  [DETAIL] Mac evidence meter_receipt missing non-empty operator_record")
if not isinstance(receipt.get("model"), str) or not receipt["model"].strip():
    sys.exit("  [DETAIL] Mac evidence meter_receipt missing non-empty model")
if receipt.get("pool") != want_pool:
    sys.exit(f"  [DETAIL] Mac evidence meter_receipt.pool={receipt.get('pool')!r} != {want_pool!r}")
if "plane" in receipt and receipt["plane"] not in {want_plane, want_issuer_plane}:
    sys.exit(
        f"  [DETAIL] Mac evidence meter_receipt.plane={receipt['plane']!r} "
        f"contradicts planes {sorted({want_plane, want_issuer_plane})}"
    )
if "project_id" in receipt and receipt["project_id"] != want_project_id:
    sys.exit(
        f"  [DETAIL] Mac evidence meter_receipt.project_id={receipt['project_id']!r} != {want_project_id!r}"
    )
if "workspace_id" in receipt:
    rws = receipt["workspace_id"]
    if not isinstance(rws, str) or not rws.strip():
        sys.exit("  [DETAIL] Mac evidence meter_receipt.workspace_id must be a non-empty string")
outer_req_id = data.get("request_id") or data.get("provider_request_id")
receipt_req_id = receipt.get("request_id") or receipt.get("provider_request_id")
effective_req_id = receipt_req_id or outer_req_id
if not isinstance(effective_req_id, str) or not effective_req_id.strip():
    sys.exit("  [DETAIL] Mac evidence missing non-empty provider request observable (request_id/provider_request_id)")
if outer_req_id and receipt_req_id and outer_req_id != receipt_req_id:
    sys.exit(
        f"  [DETAIL] Mac evidence outer request_id={outer_req_id!r} != meter_receipt {receipt_req_id!r}"
    )
if "key_id" in receipt and receipt["key_id"] != key_id:
    sys.exit(f"  [DETAIL] Mac evidence meter_receipt.key_id={receipt['key_id']!r} != {key_id!r}")
if "key_attribution" in receipt:
    rka = receipt["key_attribution"]
    if not isinstance(rka, dict):
        sys.exit("  [DETAIL] Mac evidence meter_receipt.key_attribution must be an object")
    if "project_scope" in rka and rka["project_scope"] != want_project_id:
        sys.exit(f"  [DETAIL] Mac evidence meter_receipt.key_attribution.project_scope={rka['project_scope']!r} != {want_project_id!r}")
    if "pool" in rka and rka["pool"] != want_pool:
        sys.exit(f"  [DETAIL] Mac evidence meter_receipt.key_attribution.pool={rka['pool']!r} != {want_pool!r}")
    if "custody_plane" in rka and rka["custody_plane"] != want_issuer_plane:
        sys.exit(f"  [DETAIL] Mac evidence meter_receipt.key_attribution.custody_plane={rka['custody_plane']!r} != {want_issuer_plane!r}")
    if "key_id" in rka and rka["key_id"] != key_id:
        sys.exit(f"  [DETAIL] Mac evidence meter_receipt.key_attribution.key_id={rka['key_id']!r} != {key_id!r}")

receipt_end_ts = receipt.get("ended_utc") or receipt.get("completed_utc")
receipt_ended_dt = parse_utc(receipt_end_ts, "meter_receipt.ended_utc")
if issued_dt < receipt_ended_dt:
    sys.exit(
        f"  [DETAIL] Mac evidence issued_at ({issued_dt.isoformat()}) precedes "
        f"meter_receipt.ended_utc ({receipt_ended_dt.isoformat()})"
    )

hex64_rx = re.compile(r"^[0-9a-f]{64}$")
meter_sha = receipt.get("meter_sha256")
if not isinstance(meter_sha, str) or not hex64_rx.match(meter_sha):
    sys.exit(f"  [DETAIL] Mac evidence meter_receipt.meter_sha256 invalid: {meter_sha!r}")
if meter_sha != want_meter_sha:
    sys.exit(
        f"  [DETAIL] Mac evidence meter_receipt.meter_sha256={meter_sha} != EXPECTED_WSL_METER_SHA256 {want_meter_sha}"
    )
if "meter_sha256" in data and data["meter_sha256"] != meter_sha:
    sys.exit(
        f"  [DETAIL] Mac evidence outer meter_sha256={data['meter_sha256']!r} != receipt {meter_sha!r}"
    )
ga_sha = receipt.get("grading_artifact_sha256")
if not isinstance(ga_sha, str) or not hex64_rx.match(ga_sha):
    sys.exit(f"  [DETAIL] Mac evidence meter_receipt.grading_artifact_sha256 invalid/missing: {ga_sha!r}")

usage = receipt.get("usage_totals")
if not isinstance(usage, dict):
    sys.exit("  [DETAIL] Mac evidence meter_receipt missing usage_totals object")
required_tok_keys = ("input", "output", "write_1h", "write_5m", "read")
for tok_key in required_tok_keys:
    if tok_key not in usage:
        sys.exit(f"  [DETAIL] Mac evidence meter_receipt.usage_totals missing required counter {tok_key!r}")
    v = usage[tok_key]
    if isinstance(v, bool) or not isinstance(v, int) or v < 0:
        sys.exit(f"  [DETAIL] Mac evidence meter_receipt.usage_totals.{tok_key} invalid: {v!r}")
if usage["input"] + usage["output"] <= 0:
    sys.exit("  [DETAIL] Mac evidence meter_receipt.usage_totals must record input + output > 0")

def parse_dec(val, label):
    if isinstance(val, bool) or val is None:
        sys.exit(f"  [DETAIL] Mac evidence missing numeric field {label}")
    try:
        d = Decimal(str(val))
    except InvalidOperation:
        sys.exit(f"  [DETAIL] Mac evidence invalid decimal {label}={val!r}")
    if not d.is_finite():
        sys.exit(f"  [DETAIL] Mac evidence non-finite decimal {label}={val!r}")
    return d

metered_usd = parse_dec(receipt.get("metered_usd"), "meter_receipt.metered_usd")
if metered_usd <= Decimal("0"):
    sys.exit(f"  [DETAIL] Mac evidence meter_receipt.metered_usd must be > 0, got {metered_usd}")
if "released_unspent_usd" in receipt:
    released_unspent_usd = parse_dec(receipt.get("released_unspent_usd"), "meter_receipt.released_unspent_usd")
    if released_unspent_usd < Decimal("0"):
        sys.exit(f"  [DETAIL] Mac evidence meter_receipt.released_unspent_usd must be >= 0, got {released_unspent_usd}")
outstanding_usd = parse_dec(receipt.get("outstanding_usd"), "meter_receipt.outstanding_usd")
if outstanding_usd != Decimal("0"):
    sys.exit(f"  [DETAIL] Mac evidence meter_receipt.outstanding_usd must be 0, got {outstanding_usd}")
if "paid_card_usd" not in receipt:
    sys.exit("  [DETAIL] Mac evidence meter_receipt missing explicit paid_card_usd")
paid_card_usd = parse_dec(receipt.get("paid_card_usd"), "meter_receipt.paid_card_usd")
if paid_card_usd != Decimal("0"):
    sys.exit(f"  [DETAIL] Mac evidence meter_receipt.paid_card_usd must be 0, got {paid_card_usd}")

# Canonical binding digest verification
binding_sha = data.get("binding_sha256")
if not isinstance(binding_sha, str) or not hex64_rx.match(binding_sha):
    sys.exit(f"  [DETAIL] Mac evidence binding_sha256 invalid/missing: {binding_sha!r}")
payload_for_hash = {k: v for k, v in data.items() if k != "binding_sha256"}
expected_binding = hashlib.sha256(
    json.dumps(payload_for_hash, sort_keys=True, separators=(",", ":")).encode("utf-8")
).hexdigest()
if binding_sha != expected_binding:
    sys.exit(f"  [DETAIL] Mac evidence binding_sha256 mismatch: got {binding_sha}, computed {expected_binding}")

if data.get("issuer_digest") != want_issuer_digest:
    sys.exit(
        f"  [DETAIL] Mac evidence issuer_digest={data.get('issuer_digest')!r} != {want_issuer_digest!r}"
    )
PY
  then
    return 1
  fi

  # 3. Preserve legacy OmniRoute :20128 listener + launchd retirement predicates AND zero wildcard bind.
  local lsof_all launch_list
  if ! lsof_all="$(lsof -nP -iTCP -sTCP:LISTEN)"; then
    printf '  [DETAIL] lsof failed on Mac; failing closed\n' >&2
    return 1
  fi
  if ! printf '%s\n' "$lsof_all" | awk 'NR == 1 && $1 == "COMMAND" && $2 == "PID" { ok = 1 } END { exit(ok ? 0 : 1) }'; then
    printf '  [DETAIL] lsof output missing COMMAND PID header; failing closed\n' >&2
    return 1
  fi

  if printf '%s\n' "$lsof_all" | awk -v p=":${LEGACY_OMNIROUTE_PORT}" 'NR > 1 { for (i=1; i<=NF; i++) if (length($i) >= length(p) && substr($i, length($i)-length(p)+1) == p) { found = 1; exit 0 } } END { exit(found ? 0 : 1) }'; then
    printf '  [DETAIL] Legacy OmniRoute port :%s still listening on Mac\n' "$LEGACY_OMNIROUTE_PORT" >&2
    return 1
  fi

  if ! launch_list="$(launchctl list 2>/dev/null)"; then
    printf '  [DETAIL] launchctl list failed on Mac; failing closed\n' >&2
    return 1
  fi
  if grep -qiE 'omniroute|consumer-oauth-relay|oauth-relay' <<< "$launch_list"; then
    printf '  [DETAIL] Legacy omniroute or consumer-OAuth relay LaunchAgent still registered on Mac\n' >&2
    return 1
  fi

  # 4. Deferred Bifrost :8080 on Mac (DEFERRED when absent; fail-closed measured-need admission when present).
  local lsof_bifrost
  lsof_bifrost="$(printf '%s\n' "$lsof_all" | awk -v p=":${MAC_BIFROST_PORT}" 'NR > 1 { for (i=1; i<=NF; i++) if (length($i) >= length(p) && substr($i, length($i)-length(p)+1) == p) { print $0; break } }')"
  if [[ -z "$lsof_bifrost" ]]; then
    printf '  [INFO] Mac Bifrost: DEFERRED (absent)\n'
  else
    if ! python3 - "$lsof_bifrost" "$MAC_BIFROST_PORT" <<'PY'
import sys

rows_text, port = sys.argv[1], sys.argv[2]
suffix = f":{port}"
loopback_hosts = {"127.0.0.1", "[::1]", "::1", "localhost"}
matched = 0
for raw_line in rows_text.splitlines():
    line = raw_line.strip()
    if not line:
        continue
    tokens = [tok for tok in line.split() if tok.endswith(suffix)]
    if not tokens:
        sys.exit(f"  [DETAIL] Mac Bifrost :{port} unparseable listener row: {line}")
    for tok in tokens:
        matched += 1
        host = tok[: -len(suffix)]
        if host not in loopback_hosts:
            sys.exit(
                f"  [DETAIL] Mac Bifrost :{port} has non-loopback listener {tok!r} (every listener must bind strictly loopback)"
            )
if matched < 1:
    sys.exit(f"  [DETAIL] Mac Bifrost :{port} listener check matched 0 rows")
PY
    then
      return 1
    fi
    if [[ -z "$EXPECTED_BIFROST_ADMITTED_VERSION" ]]; then
      printf '  [DETAIL] Unadmitted Mac Bifrost listener present on :%s (set EXPECTED_BIFROST_ADMITTED_VERSION after measured-need relay-free admission)\n' \
        "$MAC_BIFROST_PORT" >&2
      return 1
    fi
    local version_body
    if ! version_body="$(curl --noproxy '*' -fsS --max-time 5 "http://127.0.0.1:${MAC_BIFROST_PORT}${BIFROST_VERSION_PROBE_PATH}")"; then
      printf '  [DETAIL] Mac Bifrost version probe http://127.0.0.1:%s%s failed\n' \
        "$MAC_BIFROST_PORT" "$BIFROST_VERSION_PROBE_PATH" >&2
      return 1
    fi
    if ! python3 - "$version_body" "$EXPECTED_BIFROST_ADMITTED_VERSION" <<'PY'
import json
import sys

raw, want = sys.argv[1].strip(), sys.argv[2].strip()
actual = ""
if raw.startswith("{"):
    try:
        doc = json.loads(raw)
    except json.JSONDecodeError as exc:
        sys.exit(f"  [DETAIL] Mac Bifrost version probe returned malformed JSON: {exc}")
    if isinstance(doc, dict):
        for k in ("version", "admitted_version", "bifrost_version"):
            v = doc.get(k)
            if isinstance(v, str) and v.strip():
                actual = v.strip()
                break
else:
    actual = raw.splitlines()[0].strip() if raw else ""
if actual != want:
    sys.exit(f"  [DETAIL] Mac Bifrost version mismatch: got {actual!r}, want {want!r}")
PY
    then
      return 1
    fi
    local models_json
    if ! models_json="$(curl --noproxy '*' -fsS --max-time 5 "http://127.0.0.1:${MAC_BIFROST_PORT}/v1/models")"; then
      printf '  [DETAIL] Mac Bifrost http://127.0.0.1:%s/v1/models failed\n' "$MAC_BIFROST_PORT" >&2
      return 1
    fi
    if ! printf '%s\n' "$models_json" | jq -e 'type == "object"' >/dev/null; then
      printf '  [DETAIL] Mac Bifrost /v1/models did not return a JSON object\n' >&2
      return 1
    fi
    local relay_code
    if ! relay_code="$(curl --noproxy '*' -sS -o /dev/null -w '%{http_code}' --max-time 5 "http://127.0.0.1:${MAC_BIFROST_PORT}${BIFROST_RELAY_PROBE_PATH}")"; then
      printf '  [DETAIL] Mac Bifrost consumer-OAuth relay probe http://127.0.0.1:%s%s failed\n' \
        "$MAC_BIFROST_PORT" "$BIFROST_RELAY_PROBE_PATH" >&2
      return 1
    fi
    case "$relay_code" in
      403|404|405|410)
        ;;
      *)
        printf '  [DETAIL] Mac Bifrost consumer-OAuth relay route %s returned HTTP %s (must refuse with 403/404/405/410)\n' \
          "$BIFROST_RELAY_PROBE_PATH" "$relay_code" >&2
        return 1
        ;;
    esac
  fi
  return 0
}

# ---------------------------------------------------------------------------
# Section 4: Remote WSL2 Root/Kernel/Hardware + L0-L10 Gates via SSH :2222 (#21..#34)
# ---------------------------------------------------------------------------
gate_wsl_ssh_2222_connectivity() {
  require_non_empty WIN_HOST || return 1
  require_non_empty WSL_SSH_TARGET || return 1
  nc -z -w 3 "$WIN_HOST" "$WSL_SSH_PORT" >/dev/null 2>&1 || return 1
  local os_name
  os_name="$(run_wsl_ssh uname -s)" || return 1
  [[ "$os_name" == "Linux" ]]
}

gate_wsl_hardware_kernel_tmp_bbr() {
  require_non_empty EXPECTED_WSL_VCPUS || return 1
  require_non_empty EXPECTED_WSL_CPU_LIST || return 1
  require_non_empty MIN_WSL_MEM_KB || return 1

  local proc_root="/proc"
  local etc_root="/etc"
  if [[ -n "$FIXTURE_SYSROOT" ]]; then
    proc_root="${FIXTURE_SYSROOT}/proc"
    etc_root="${FIXTURE_SYSROOT}/etc"
  fi

  run_wsl_ssh bash -s -- \
    "$EXPECTED_WSL_VCPUS" \
    "$EXPECTED_WSL_CPU_LIST" \
    "$MIN_WSL_MEM_KB" \
    "$MAX_WSL_TMP_PCT" \
    "$EXPECTED_TCP_CC" \
    "$EXPECTED_DEFAULT_QDISC" \
    "$proc_root" \
    "$etc_root" <<'REMOTE_EOF'
set -euo pipefail
export PATH="$HOME/.local/share/mise/shims:$HOME/.local/bin:$HOME/.bun/bin:/usr/local/bin:/usr/bin:/bin:$PATH"
want_vcpus="$1"
want_cpu_list="$2"
min_mem_kb="$3"
max_tmp_pct="$4"
want_tcp_cc="$5"
want_qdisc="$6"
proc_root="$7"
etc_root="$8"

uid_num="$(id -u)"
export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/${uid_num}}"
export DBUS_SESSION_BUS_ADDRESS="${DBUS_SESSION_BUS_ADDRESS:-unix:path=${XDG_RUNTIME_DIR}/bus}"

all_cpus="$(nproc --all)"
avail_cpus="$(nproc)"
if [ "$all_cpus" -ne "$want_vcpus" ]; then
  echo "FAIL: nproc --all=$all_cpus (want $want_vcpus)" >&2
  exit 1
fi
if [ "$avail_cpus" -ne "$want_vcpus" ]; then
  echo "FAIL: nproc=$avail_cpus (want $want_vcpus; CPU clamp detected)" >&2
  exit 1
fi

self_cpus_list="$(awk -F':\t' '$1 == "Cpus_allowed_list" { print $2; exit }' "${proc_root}/self/status")"
if [ "$self_cpus_list" != "$want_cpu_list" ]; then
  echo "FAIL: shell Cpus_allowed_list=$self_cpus_list (want $want_cpu_list)" >&2
  exit 1
fi

orca_pid="$(systemctl --user show -p MainPID --value orca-serve.service)"
if [ -z "$orca_pid" ] || [ "$orca_pid" -le 0 ]; then
  echo "FAIL: orca-serve.service MainPID invalid ($orca_pid)" >&2
  exit 1
fi
orca_cpus_list="$(awk -F':\t' '$1 == "Cpus_allowed_list" { print $2; exit }' "${proc_root}/${orca_pid}/status")"
if [ "$orca_cpus_list" != "$want_cpu_list" ]; then
  echo "FAIL: orca-serve Cpus_allowed_list=$orca_cpus_list (want $want_cpu_list)" >&2
  exit 1
fi

orca_unit_env="$(systemctl --user show -p Environment --value orca-serve.service)"
python3 - "$proc_root" "$orca_pid" "$orca_unit_env" \
  "${OMP_NUM_THREADS:-}" \
  "${OPENBLAS_NUM_THREADS:-}" \
  "${POLARS_MAX_THREADS:-}" \
  "${RAYON_NUM_THREADS:-}" <<'PY'
import pathlib, shlex, sys

proc_root = sys.argv[1]
orca_pid = sys.argv[2]
unit_env_str = sys.argv[3]
allow_keys = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "POLARS_MAX_THREADS", "RAYON_NUM_THREADS")
shell_vals = dict(zip(allow_keys, sys.argv[4:8]))
clamped = []

def check_val(src_label, k, v):
    try:
        if int(v) <= 8:
            clamped.append(f"{src_label}:{k}={v}")
    except ValueError:
        clamped.append(f"{src_label}:{k}={v}")

for k, v in shell_vals.items():
    if v:
        check_val("shell", k, v)

env_path = pathlib.Path(proc_root) / orca_pid / "environ"
try:
    raw_proc_env = env_path.read_bytes()
except OSError as exc:
    sys.exit(f"FAIL: unable to read {env_path}: {exc}")

for entry in raw_proc_env.split(b"\x00"):
    if b"=" not in entry:
        continue
    kb, vb = entry.split(b"=", 1)
    k = kb.decode("utf-8", errors="replace")
    if k in shell_vals:
        v = vb.decode("utf-8", errors="replace")
        if v:
            check_val("orca-serve-proc", k, v)

for tok in shlex.split(unit_env_str):
    if "=" not in tok:
        continue
    k, v = tok.split("=", 1)
    if k in shell_vals and v:
        check_val("orca-serve-unit", k, v)

if clamped:
    sys.exit(f"FAIL: thread-env clamp detected: {', '.join(clamped)}")
PY

mem_total_kb="$(awk '$1 == "MemTotal:" { print $2; exit }' "${proc_root}/meminfo")"
if [ -z "$mem_total_kb" ] || [ "$mem_total_kb" -lt "$min_mem_kb" ]; then
  echo "FAIL: MemTotal=${mem_total_kb:-0} kB (< ${min_mem_kb} kB)" >&2
  exit 1
fi

tmp_pct="$(df -P /tmp | awk 'NR == 2 { gsub(/%/, "", $5); print $5 }')"
if [ -z "$tmp_pct" ] || [ "$tmp_pct" -ge "$max_tmp_pct" ]; then
  echo "FAIL: /tmp usage ${tmp_pct:-unknown}% (>= ${max_tmp_pct}%)" >&2
  exit 1
fi
if [ ! -f "${etc_root}/tmpfiles.d/99-tier0-review-tmp.conf" ] && [ ! -f "${etc_root}/tmpfiles.d/tmp.conf" ]; then
  echo "FAIL: missing ${etc_root}/tmpfiles.d review cleanup rule (expected 99-tier0-review-tmp.conf or tmp.conf)" >&2
  exit 1
fi
if grep -RqsE '^[[:space:]]*x[[:space:]]+/tmp/pytest-of-\*' "${etc_root}/tmpfiles.d/" 2>/dev/null; then
  echo "FAIL: stale 'x /tmp/pytest-of-*' exclusion still present in ${etc_root}/tmpfiles.d/" >&2
  exit 1
fi

tcp_cc="$(sysctl -n net.ipv4.tcp_congestion_control)"
qdisc="$(sysctl -n net.core.default_qdisc)"
if [ "$tcp_cc" != "$want_tcp_cc" ]; then
  echo "FAIL: net.ipv4.tcp_congestion_control=$tcp_cc (want $want_tcp_cc)" >&2
  exit 1
fi
if [ "$qdisc" != "$want_qdisc" ]; then
  echo "FAIL: net.core.default_qdisc=$qdisc (want $want_qdisc)" >&2
  exit 1
fi
if ! grep -RqsE '^[[:space:]]*tcp_bbr([[:space:]]|$)' "${etc_root}/modules-load.d/" 2>/dev/null; then
  echo "FAIL: tcp_bbr missing from ${etc_root}/modules-load.d/" >&2
  exit 1
fi
if ! grep -RqsE '^[[:space:]]*sch_fq([[:space:]]|$)' "${etc_root}/modules-load.d/" 2>/dev/null; then
  echo "FAIL: sch_fq missing from ${etc_root}/modules-load.d/" >&2
  exit 1
fi
REMOTE_EOF
}

gate_wsl_ext4_and_remote_doctor_11_of_11() {
  require_non_empty MAX_RECEIPT_AGE_SECONDS || return 1
  local proc_root="/proc"
  if [[ -n "$FIXTURE_SYSROOT" ]]; then
    proc_root="${FIXTURE_SYSROOT}/proc"
  fi
  run_wsl_ssh bash -s -- \
    "$WSL_NOESIS_REPO" \
    "$WSL_NOESIS_DOCTOR_PATH" \
    "$WSL_WORKSPACES_ROOT" \
    "$WSL_COLD_BACKUP_PATH" \
    "$WSL_REMOTE_DOCTOR_RECEIPT_PATH" \
    "$MAX_RECEIPT_AGE_SECONDS" \
    "$SDK_EVIDENCE_MAX_CLOCK_SKEW_SECONDS" \
    "$proc_root" <<'REMOTE_EOF'
set -euo pipefail
export PATH="$HOME/.local/share/mise/shims:$HOME/.local/bin:$HOME/.bun/bin:/usr/local/bin:/usr/bin:/bin:$PATH"
noesis_repo="$1"
doctor_override="$2"
ws_override="$3"
cold_backup_path="$4"
doctor_receipt_path="$5"
max_receipt_age_s="$6"
max_clock_skew_s="$7"
proc_root="$8"

workspaces_root="${ws_override:-${NOESIS_WORKSPACES_ROOT:-${TIER0_WORKSPACES_DIR:-$HOME/workspaces}}}"
if [ ! -d "$workspaces_root" ]; then
  echo "FAIL: workspaces root directory missing: $workspaces_root" >&2
  exit 1
fi
resolved_ws="$(readlink -f "$workspaces_root")"
if [ -z "$resolved_ws" ] || [ ! -d "$resolved_ws" ]; then
  echo "FAIL: unable to resolve workspaces root realpath: $workspaces_root" >&2
  exit 1
fi

doctor_script=""
selection_method="none"
if [ -n "$doctor_override" ]; then
  doctor_script="$doctor_override"
  selection_method="override"
else
  if [ -f "${resolved_ws}/noesis/scripts/remote/noesis_remote_doctor.sh" ]; then
    doctor_script="${resolved_ws}/noesis/scripts/remote/noesis_remote_doctor.sh"
    selection_method="repo-remote"
  elif [ -n "$noesis_repo" ] && [ -f "${noesis_repo}/scripts/remote/noesis_remote_doctor.sh" ]; then
    doctor_script="${noesis_repo}/scripts/remote/noesis_remote_doctor.sh"
    selection_method="repo-remote"
  elif [ -f "${resolved_ws}/noesis/scripts/noesis_remote_doctor.sh" ]; then
    doctor_script="${resolved_ws}/noesis/scripts/noesis_remote_doctor.sh"
    selection_method="repo-legacy"
  elif [ -n "$noesis_repo" ] && [ -f "${noesis_repo}/scripts/noesis_remote_doctor.sh" ]; then
    doctor_script="${noesis_repo}/scripts/noesis_remote_doctor.sh"
    selection_method="repo-legacy"
  fi
fi

doctor_realpath=""
if [ -n "$doctor_script" ] && [ -f "$doctor_script" ]; then
  doctor_realpath="$(readlink -f "$doctor_script")"
fi

# Phase 1: Path-aware mount verification (workspace + chosen doctor + active-vs-cold isolation)
# MUST pass completely BEFORE executing the chosen doctor.
python3 - \
  "$workspaces_root" \
  "$resolved_ws" \
  "$doctor_script" \
  "$selection_method" \
  "$doctor_realpath" \
  "$cold_backup_path" \
  "$proc_root" <<'PY'
import os
import re
import subprocess
import sys

(
    ws_raw,
    resolved_ws,
    doctor_candidate,
    selection_method,
    doctor_realpath,
    cold_backup_raw,
    proc_root,
) = sys.argv[1:8]

DRVFS_PATH_RX = re.compile(r"(?:^/mnt/[A-Za-z](?:/|$)|^[A-Za-z]:[\\/]|^//)")
FORBIDDEN_SRC_FS_RX = re.compile(
    r"(?:^|[^a-z0-9])(9p|drvfs|v9fs|wslfs|cifs|smb3?)(?:[^a-z0-9]|$)",
    re.IGNORECASE,
)
FORBIDDEN_SRC_PATH_RX = re.compile(
    r"(?:/mnt/[A-Za-z](?:/|$|\])|[A-Za-z]:[\\/]|^//)",
)
BRACKET_BIND_RX = re.compile(r"^(.*)\[([^\]]+)\]$")


def is_same_or_subpath(cand: str, base: str) -> bool:
    if not cand or not base:
        return False
    c = os.path.normpath(cand)
    b = os.path.normpath(base)
    return c == b or c.startswith(b.rstrip("/") + "/")


def query_findmnt(path: str) -> tuple[bool, str, str, str, str]:
    proc = subprocess.run(
        ["findmnt", "-no", "FSTYPE,SOURCE,TARGET", "-T", path],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return False, "", "", "", f"findmnt failed (rc={proc.returncode}): {proc.stderr.strip()}"
    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    if not lines:
        return False, "", "", "", "findmnt returned empty output"
    line = lines[0]
    tokens = line.split()
    if len(tokens) == 1:
        return True, tokens[0], "", "", ""
    if len(tokens) == 2:
        return True, tokens[0], "", tokens[1], ""
    fstype = tokens[0]
    if tokens[-1].startswith("/"):
        target = tokens[-1]
        source = " ".join(tokens[1:-1])
    else:
        source = tokens[1]
        target = " ".join(tokens[2:])
    return True, fstype, source, target, ""


def parse_mountinfo_for(path: str, proc_dir: str) -> tuple[str, str, str] | None:
    mi_path = os.path.join(proc_dir, "self", "mountinfo")
    if not os.path.isfile(mi_path):
        return None
    best_len = -1
    best_entry: tuple[str, str, str] | None = None
    norm = os.path.normpath(path)
    try:
        with open(mi_path, encoding="utf-8", errors="replace") as fh:
            for line in fh:
                left, sep, right = line.partition(" - ")
                if not sep:
                    continue
                lparts = left.split()
                rparts = right.split()
                if len(lparts) < 5 or len(rparts) < 2:
                    continue
                mnt_root = lparts[3].encode("utf-8").decode("unicode_escape")
                mnt_point = lparts[4].encode("utf-8").decode("unicode_escape")
                fstype = rparts[0]
                mnt_source = rparts[1]
                if norm == mnt_point or norm.startswith(mnt_point.rstrip("/") + "/") or mnt_point == "/":
                    if len(mnt_point) > best_len:
                        best_len = len(mnt_point)
                        best_entry = (fstype, mnt_source, mnt_root)
    except OSError:
        return None
    return best_entry


def verify_ext4_mount(path: str, label: str, depth: int = 0) -> tuple[str, str, str, list[str]]:
    errs: list[str] = []
    norm = os.path.normpath(path)
    if DRVFS_PATH_RX.search(norm):
        errs.append(f"{label} resolves to Windows/DrvFs path: {norm}")

    ok, fstype, source, target, qerr = query_findmnt(norm)
    if not ok:
        errs.append(f"{label} ({norm}): {qerr}")
        return fstype or "unknown", source or "unknown", target or "unknown", errs

    if fstype.lower() != "ext4":
        errs.append(f"{label} ({norm}) fstype={fstype!r} (want 'ext4')")

    if not source:
        errs.append(f"{label} ({norm}) findmnt SOURCE is empty; refusing unverified mount source")
    else:
        if FORBIDDEN_SRC_FS_RX.search(source) or FORBIDDEN_SRC_PATH_RX.search(source):
            errs.append(f"{label} ({norm}) mount source redirects to DrvFs/9p/Windows: {source!r}")

        backing_candidates: list[str] = []
        bm = BRACKET_BIND_RX.match(source)
        if bm:
            dev_part, bind_subpath = bm.group(1).strip(), bm.group(2).strip()
            if FORBIDDEN_SRC_FS_RX.search(dev_part) or FORBIDDEN_SRC_PATH_RX.search(dev_part):
                errs.append(f"{label} ({norm}) bind device redirects to DrvFs/9p: {dev_part!r}")
            if FORBIDDEN_SRC_FS_RX.search(bind_subpath) or FORBIDDEN_SRC_PATH_RX.search(bind_subpath):
                errs.append(f"{label} ({norm}) bind subpath redirects to DrvFs/9p: {bind_subpath!r}")
            if bind_subpath.startswith("/") and not bind_subpath.startswith("/dev/"):
                backing_candidates.append(bind_subpath)
        elif source.startswith("/") and not source.startswith("/dev/"):
            backing_candidates.append(source)

        if depth < 3:
            for bpath in backing_candidates:
                bnorm = os.path.normpath(bpath)
                if bnorm == norm:
                    continue
                if DRVFS_PATH_RX.search(bnorm):
                    errs.append(f"{label} ({norm}) bind-mount backing path is DrvFs: {bnorm}")
                    continue
                if os.path.exists(bnorm):
                    _, _, _, berrs = verify_ext4_mount(bnorm, f"{label} bind-source", depth + 1)
                    errs.extend(berrs)

    mi_entry = parse_mountinfo_for(norm, proc_root)
    if mi_entry is not None:
        mi_fs, mi_src, mi_root = mi_entry
        if mi_fs.lower() != "ext4":
            errs.append(f"{label} ({norm}) mountinfo fstype={mi_fs!r} (want 'ext4')")
        if FORBIDDEN_SRC_FS_RX.search(mi_src) or FORBIDDEN_SRC_PATH_RX.search(mi_src):
            errs.append(f"{label} ({norm}) mountinfo source={mi_src!r} redirects to DrvFs/9p")
        if FORBIDDEN_SRC_PATH_RX.search(mi_root):
            errs.append(f"{label} ({norm}) mountinfo root={mi_root!r} redirects to DrvFs/9p")

    return fstype, source, target, errs


errors: list[str] = []

ws_fstype, ws_source, ws_target, ws_errs = verify_ext4_mount(resolved_ws, "workspaces_root")
errors.extend(ws_errs)
if DRVFS_PATH_RX.search(os.path.normpath(ws_raw)):
    errors.append(f"workspaces_root raw path references DrvFs/9p: {ws_raw}")

cold_realpath = ""
cold_fstype = "none"
cold_source = "none"
if cold_backup_raw:
    cold_realpath = os.path.realpath(cold_backup_raw)
    if os.path.exists(cold_realpath):
        c_ok, c_fs, c_src, _, _ = query_findmnt(cold_realpath)
        cold_fstype = c_fs if c_ok and c_fs else "unknown"
        cold_source = c_src if c_ok and c_src else "unknown"
    else:
        cold_fstype = "unmounted_ref"
        cold_source = "none"
    if is_same_or_subpath(ws_raw, cold_backup_raw) or is_same_or_subpath(resolved_ws, cold_realpath):
        errors.append(
            f"active workspaces_root ({resolved_ws}) overlaps cold backup ({cold_realpath})"
        )

doc_fstype = "missing"
doc_source = "missing"
if not doctor_candidate or not doctor_realpath or not os.path.isfile(doctor_realpath):
    errors.append(
        f"noesis_remote_doctor.sh not found (candidate={doctor_candidate!r}, selection_method={selection_method})"
    )
else:
    if cold_backup_raw and (
        is_same_or_subpath(doctor_candidate, cold_backup_raw)
        or is_same_or_subpath(doctor_realpath, cold_realpath)
    ):
        errors.append(
            f"active doctor ({doctor_candidate} -> {doctor_realpath}) targets cold backup ({cold_backup_raw} -> {cold_realpath}); refusing execution"
        )
    if DRVFS_PATH_RX.search(os.path.normpath(doctor_candidate)):
        errors.append(f"active doctor candidate references DrvFs/9p path: {doctor_candidate}")
    doc_fstype, doc_source, _, doc_errs = verify_ext4_mount(doctor_realpath, "chosen_doctor")
    errors.extend(doc_errs)
    doc_parent = os.path.dirname(doctor_realpath)
    if doc_parent:
        _, _, _, parent_errs = verify_ext4_mount(doc_parent, "chosen_doctor_parent")
        errors.extend(parent_errs)
    cand_parent = os.path.dirname(os.path.abspath(doctor_candidate))
    if cand_parent and os.path.normpath(cand_parent) != os.path.normpath(doc_parent):
        _, _, _, cand_parent_errs = verify_ext4_mount(cand_parent, "chosen_doctor_candidate_parent")
        errors.extend(cand_parent_errs)

print(
    f"  [INFO] gate24 workspace_realpath={resolved_ws} workspace_fstype={ws_fstype} "
    f"workspace_source={ws_source} workspace_target={ws_target} "
    f"doctor_candidate={doctor_candidate or 'none'} selection_method={selection_method} "
    f"doctor_realpath={doctor_realpath or 'none'} doctor_fstype={doc_fstype} "
    f"doctor_source={doc_source} cold_backup_path={cold_backup_raw or 'none'} "
    f"cold_backup_realpath={cold_realpath or 'none'} cold_backup_fstype={cold_fstype} "
    f"cold_backup_source={cold_source} cold_backup_executed=false"
)

if errors:
    for err in errors:
        sys.stderr.write(f"FAIL: {err}\n")
    sys.exit(1)
PY

# Derive verified ext4 repo root so upstream noesis_remote_doctor.sh never falls back to a DrvFs/9p default.
case "$doctor_realpath" in
  */scripts/remote/noesis_remote_doctor.sh)
    doctor_repo_root="${doctor_realpath%/scripts/remote/noesis_remote_doctor.sh}"
    ;;
  */scripts/noesis_remote_doctor.sh)
    doctor_repo_root="${doctor_realpath%/scripts/noesis_remote_doctor.sh}"
    ;;
  *)
    doctor_repo_root="$(dirname "$doctor_realpath")"
    ;;
esac

doctor_rc=0
doctor_out="$(NOESIS_WORKSPACES_ROOT="$resolved_ws" NOESIS_REPO_ROOT="$doctor_repo_root" bash "$doctor_realpath" < /dev/null)" || doctor_rc=$?
if [ "$doctor_rc" -ne 0 ]; then
  echo "FAIL: chosen doctor ${doctor_realpath} exited non-zero (rc=${doctor_rc})" >&2
  exit 1
fi

# Phase 2: Fail-closed doctor output & authenticated current receipt validation.
python3 - \
  "$doctor_out" \
  "$doctor_receipt_path" \
  "$max_receipt_age_s" \
  "$max_clock_skew_s" \
  "$resolved_ws" \
  "$doctor_realpath" \
  "$selection_method" <<'PY'
import datetime
import hashlib
import json
import os
import pathlib
import re
import sys

(
    doctor_out,
    receipt_path,
    max_age_raw,
    max_skew_raw,
    resolved_ws,
    doctor_realpath,
    selection_method,
) = sys.argv[1:8]

try:
    max_age_s = int(max_age_raw)
    if max_age_s <= 0 or max_age_s > 604800:
        raise ValueError("out of range")
except ValueError:
    sys.exit(f"FAIL: invalid MAX_RECEIPT_AGE_SECONDS={max_age_raw!r}")

try:
    max_skew_s = int(max_skew_raw)
    if max_skew_s < 0 or max_skew_s > 300:
        raise ValueError("out of range")
except ValueError:
    sys.exit(f"FAIL: invalid SDK_EVIDENCE_MAX_CLOCK_SKEW_SECONDS={max_skew_raw!r}")

secret_rx = re.compile(
    r"(?:sk-ant-[A-Za-z0-9_-]{8,}|sk-proj-[A-Za-z0-9_-]{8,}|sk-live-[A-Za-z0-9_-]{8,}|"
    r"AIzaSy[A-Za-z0-9_-]{10,}|-----BEGIN [A-Z ]*PRIVATE KEY-----|ghp_[A-Za-z0-9]{16,}|"
    r"github_pat_[A-Za-z0-9_]{16,}|oauth_refresh_token\s*[:=]\s*[\"']?[A-Za-z0-9._-]{12,})"
)
hex64_rx = re.compile(r"^[0-9a-f]{64}$")
drvfs_rx = re.compile(r"(?:^/mnt/[A-Za-z](?:/|$)|^[A-Za-z]:[\\/]|^//)")

stripped = doctor_out.strip()
if not stripped:
    sys.exit("FAIL: chosen doctor emitted empty stdout")
if secret_rx.search(doctor_out):
    sys.exit("FAIL: raw secret leakage detected in chosen doctor stdout")


def parse_utc(ts_val: object, label: str) -> datetime.datetime:
    if not isinstance(ts_val, str) or not ts_val.strip():
        sys.exit(f"FAIL: {label} missing timestamp_utc/checked_utc")
    norm = ts_val.strip()
    if norm.endswith("Z"):
        norm = norm[:-1] + "+00:00"
    try:
        dt = datetime.datetime.fromisoformat(norm)
    except ValueError as exc:
        sys.exit(f"FAIL: {label} invalid ISO-8601 timestamp {ts_val!r}: {exc}")
    if dt.tzinfo is None:
        sys.exit(f"FAIL: {label} timestamp must be timezone-aware UTC: {ts_val!r}")
    dt_utc = dt.astimezone(datetime.timezone.utc)
    now = datetime.datetime.now(datetime.timezone.utc)
    age_s = (now - dt_utc).total_seconds()
    if age_s < -max_skew_s:
        sys.exit(f"FAIL: {label} timestamp is in the future ({age_s:.1f}s; max skew {max_skew_s}s)")
    if age_s > max_age_s:
        sys.exit(f"FAIL: {label} is stale (age={age_s:.1f}s > max={max_age_s}s)")
    return dt_utc


def canonical_sha256(obj: dict[str, object]) -> str:
    body = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(body).hexdigest()


def is_strict_int(val: object) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def check_11_of_11_counts(doc: dict[str, object], label: str) -> None:
    if "verdict" in doc:
        vv = doc["verdict"]
        if not isinstance(vv, str) or vv.strip().lower() not in {"pass", "passed"}:
            sys.exit(f"FAIL: {label} verdict={vv!r} is not PASS")
    if "ok" in doc and doc["ok"] is not True:
        sys.exit(f"FAIL: {label} ok={doc['ok']!r} must be true")
    if "failures" in doc:
        fails = doc["failures"]
        if not isinstance(fails, list) or len(fails) != 0:
            sys.exit(f"FAIL: {label} failures must be empty list, got {fails!r}")

    has_passed_int = False
    has_checks_passed_int = False

    if "passed" in doc and doc["passed"] is not None:
        passed_val = doc["passed"]
        if is_strict_int(passed_val):
            if passed_val != 11:
                sys.exit(f"FAIL: {label} passed={passed_val!r} (want 11)")
            has_passed_int = True
        elif passed_val is True:
            cp_for_bool = doc.get("checks_passed")
            if not is_strict_int(cp_for_bool) or cp_for_bool != 11:
                sys.exit(
                    f"FAIL: {label} passed=true requires integer checks_passed==11, got {cp_for_bool!r}"
                )
        else:
            sys.exit(f"FAIL: {label} passed={passed_val!r} must be integer 11 or true")

    if "checks_passed" in doc and doc["checks_passed"] is not None:
        checks_passed = doc["checks_passed"]
        if not is_strict_int(checks_passed) or checks_passed != 11:
            sys.exit(f"FAIL: {label} checks_passed={checks_passed!r} (want integer 11)")
        has_checks_passed_int = True

    if not has_passed_int and not has_checks_passed_int:
        sys.exit(f"FAIL: {label} missing integer passed==11 or checks_passed==11")

    if "checks_total" in doc and doc["checks_total"] is not None:
        checks_total = doc["checks_total"]
        if not is_strict_int(checks_total) or checks_total != 11:
            sys.exit(f"FAIL: {label} checks_total={checks_total!r} (want integer 11)")

    if "total" in doc and doc["total"] is not None:
        total_val = doc["total"]
        if not is_strict_int(total_val) or total_val != 11:
            sys.exit(f"FAIL: {label} total={total_val!r} (want integer 11)")

    if "failed" not in doc:
        sys.exit(f"FAIL: {label} missing integer failed==0")
    failed_val = doc["failed"]
    if not is_strict_int(failed_val) or failed_val != 0:
        sys.exit(f"FAIL: {label} failed={failed_val!r} (want integer 0)")

    if "checks_failed" in doc and doc["checks_failed"] is not None:
        checks_failed = doc["checks_failed"]
        if not is_strict_int(checks_failed) or checks_failed != 0:
            sys.exit(f"FAIL: {label} checks_failed={checks_failed!r} (want integer 0)")

    for skip_key in ("skipped", "checks_skipped"):
        if skip_key in doc and doc[skip_key] is not None:
            skip_val = doc[skip_key]
            if not is_strict_int(skip_val) or skip_val != 0:
                sys.exit(f"FAIL: {label} {skip_key}={skip_val!r} (want integer 0)")

    if "errors" in doc and doc["errors"] is not None:
        err_val = doc["errors"]
        if not (
            (is_strict_int(err_val) and err_val == 0)
            or (isinstance(err_val, list) and len(err_val) == 0)
        ):
            sys.exit(f"FAIL: {label} errors={err_val!r} (want integer 0 or empty list)")

    if "checks" in doc and doc["checks"] is not None:
        checks_val = doc["checks"]
        if not isinstance(checks_val, list) or len(checks_val) != 11:
            sys.exit(
                f"FAIL: {label} checks must be a list of length 11, got {type(checks_val).__name__}"
                + (f" len={len(checks_val)}" if isinstance(checks_val, list) else "")
            )
        for idx, item in enumerate(checks_val):
            if not isinstance(item, dict):
                sys.exit(f"FAIL: {label} checks[{idx}] must be an object, got {item!r}")
            has_pass_signal = False
            for bool_key in ("passed", "ok"):
                if bool_key in item:
                    has_pass_signal = True
                    if item[bool_key] is not True:
                        sys.exit(
                            f"FAIL: {label} checks[{idx}].{bool_key}={item[bool_key]!r} must be true"
                        )
            for status_key in ("status", "verdict", "result"):
                if status_key in item:
                    has_pass_signal = True
                    sv = item[status_key]
                    if not isinstance(sv, str) or sv.strip().lower() not in {"pass", "passed", "ok"}:
                        sys.exit(
                            f"FAIL: {label} checks[{idx}].{status_key}={sv!r} is not passing"
                        )
            if not has_pass_signal:
                sys.exit(
                    f"FAIL: {label} checks[{idx}] missing passing indicator (passed/ok/status/verdict/result)"
                )


def validate_authenticated_receipt(doc: dict[str, object], label: str) -> None:
    if doc.get("legacy") is True:
        sys.exit(f"FAIL: {label} marked legacy=true; rejecting legacy receipt")
    if "schema_version" in doc:
        sv = doc["schema_version"]
        if not isinstance(sv, str) or not sv.strip() or sv.strip().lower() in {"legacy", "v0", "0"}:
            sys.exit(f"FAIL: {label} invalid/legacy schema_version={sv!r}")

    parse_utc(doc.get("timestamp_utc") or doc.get("checked_utc"), label)
    check_11_of_11_counts(doc, label)

    ws_val = doc.get("workspace_root")
    if not isinstance(ws_val, str) or not ws_val.strip():
        sys.exit(f"FAIL: {label} missing workspace_root")
    if drvfs_rx.search(os.path.normpath(ws_val)) or os.path.normpath(ws_val) != os.path.normpath(resolved_ws):
        sys.exit(f"FAIL: {label} workspace_root={ws_val!r} != resolved ext4 workspace {resolved_ws!r}")

    doc_val = doc.get("doctor_path")
    if not isinstance(doc_val, str) or not doc_val.strip():
        sys.exit(f"FAIL: {label} missing doctor_path")
    if drvfs_rx.search(os.path.normpath(doc_val)) or os.path.normpath(doc_val) != os.path.normpath(doctor_realpath):
        sys.exit(f"FAIL: {label} doctor_path={doc_val!r} != resolved ext4 doctor {doctor_realpath!r}")

    fs_val = doc.get("mount_fstype")
    if fs_val != "ext4":
        sys.exit(f"FAIL: {label} mount_fstype={fs_val!r} != 'ext4'")
    if "workspace_fstype" in doc and doc["workspace_fstype"] != "ext4":
        sys.exit(f"FAIL: {label} workspace_fstype={doc['workspace_fstype']!r} != 'ext4'")
    if "doctor_fstype" in doc and doc["doctor_fstype"] != "ext4":
        sys.exit(f"FAIL: {label} doctor_fstype={doc['doctor_fstype']!r} != 'ext4'")
    if "selection_method" in doc and doc["selection_method"] != selection_method:
        sys.exit(
            f"FAIL: {label} selection_method={doc['selection_method']!r} != {selection_method!r}"
        )
    if "doctor_sha256" in doc:
        dsha = doc["doctor_sha256"]
        actual_dsha = hashlib.sha256(pathlib.Path(doctor_realpath).read_bytes()).hexdigest()
        if not isinstance(dsha, str) or not hex64_rx.match(dsha) or dsha != actual_dsha:
            sys.exit(f"FAIL: {label} doctor_sha256={dsha!r} != actual {actual_dsha!r}")

    has_receipt_sha = "receipt_sha256" in doc
    has_binding_sha = "binding_sha256" in doc
    if not has_receipt_sha and not has_binding_sha:
        sys.exit(f"FAIL: {label} missing authenticated receipt_sha256 or binding_sha256 digest")

    if has_receipt_sha:
        rsha = doc["receipt_sha256"]
        if not isinstance(rsha, str) or not hex64_rx.match(rsha):
            sys.exit(f"FAIL: {label} receipt_sha256 invalid: {rsha!r}")
        payload = {k: v for k, v in doc.items() if k not in {"receipt_sha256", "binding_sha256"}}
        expected = canonical_sha256(payload)
        if rsha != expected:
            sys.exit(f"FAIL: {label} receipt_sha256 mismatch: got {rsha}, computed {expected}")

    if has_binding_sha:
        bsha = doc["binding_sha256"]
        if not isinstance(bsha, str) or not hex64_rx.match(bsha):
            sys.exit(f"FAIL: {label} binding_sha256 invalid: {bsha!r}")
        payload = {k: v for k, v in doc.items() if k != "binding_sha256"}
        expected = canonical_sha256(payload)
        if bsha != expected:
            sys.exit(f"FAIL: {label} binding_sha256 mismatch: got {bsha}, computed {expected}")


def load_receipt_file(path_str: str) -> dict[str, object]:
    fp = pathlib.Path(path_str)
    if not fp.is_file():
        sys.exit(f"FAIL: ABSENT WSL remote doctor receipt: {path_str}")
    try:
        raw = fp.read_text(encoding="utf-8")
    except OSError as exc:
        sys.exit(f"FAIL: unable to read WSL remote doctor receipt {path_str}: {exc}")
    if secret_rx.search(raw):
        sys.exit(f"FAIL: raw secret leakage detected in WSL remote doctor receipt: {path_str}")
    try:
        doc = json.loads(raw)
    except json.JSONDecodeError as exc:
        sys.exit(f"FAIL: malformed JSON in WSL remote doctor receipt ({path_str}): {exc}")
    if not isinstance(doc, dict):
        sys.exit("FAIL: WSL remote doctor receipt root must be a JSON object")
    return doc


if stripped.startswith("{"):
    try:
        stdout_doc = json.loads(stripped)
    except json.JSONDecodeError as exc:
        sys.exit(f"FAIL: malformed JSON in chosen doctor stdout: {exc}")
    if not isinstance(stdout_doc, dict):
        sys.exit("FAIL: chosen doctor JSON stdout must be a JSON object")

    if receipt_path:
        check_11_of_11_counts(stdout_doc, "chosen doctor stdout")
        receipt_doc = load_receipt_file(receipt_path)
        validate_authenticated_receipt(receipt_doc, "WSL remote doctor receipt")
        for key in (
            "workspace_root",
            "doctor_path",
            "mount_fstype",
            "receipt_sha256",
            "binding_sha256",
            "timestamp_utc",
            "checked_utc",
        ):
            if key in stdout_doc and key in receipt_doc and stdout_doc[key] != receipt_doc[key]:
                sys.exit(
                    f"FAIL: doctor stdout {key}={stdout_doc[key]!r} contradicts receipt {receipt_doc[key]!r}"
                )
    else:
        validate_authenticated_receipt(stdout_doc, "chosen doctor stdout receipt")
else:
    if re.search(r"\[FAIL\]|\[VERDICT:\s*FAIL\]|\bFAIL=[1-9]", doctor_out):
        sys.exit("FAIL: noesis_remote_doctor.sh reported failure lines")
    if "[VERDICT: PASS] Noesis Remote Doctor (11/11 checks passed)" not in doctor_out:
        sys.exit(
            "FAIL: noesis_remote_doctor.sh emitted legacy/unrecognized text lacking current "
            "'[VERDICT: PASS] Noesis Remote Doctor (11/11 checks passed)' marker"
        )
    ok_checks = re.findall(r"(?m)^\[OK\]\s+([a-z0-9_]+):", doctor_out)
    unique_ok = set(ok_checks)
    if len(unique_ok) != 11 or "orca_worktree_base_path" not in unique_ok or "orca_agent_permission_safe" not in unique_ok:
        sys.exit(
            f"FAIL: noesis_remote_doctor.sh emitted incomplete/legacy check set "
            f"(unique [OK] checks={len(unique_ok)}, require 11 including orca_worktree_base_path and orca_agent_permission_safe)"
        )
    if not receipt_path:
        sys.exit(
            "FAIL: noesis_remote_doctor.sh emitted unauthenticated text-only output without "
            "a current authenticated doctor receipt (set WSL_REMOTE_DOCTOR_RECEIPT_PATH or emit authenticated JSON receipt)"
        )
    receipt_doc = load_receipt_file(receipt_path)
    validate_authenticated_receipt(receipt_doc, "WSL remote doctor receipt")
PY
REMOTE_EOF
}

gate_wsl_systemd_and_listeners() {
  local proc_root="/proc"
  if [[ -n "$FIXTURE_SYSROOT" ]]; then
    proc_root="${FIXTURE_SYSROOT}/proc"
  fi
  run_wsl_ssh bash -s -- "$ORCA_PORT_WSL_HEADLESS" "$ORCA_PORT_WSL_LEGACY" "$proc_root" <<'REMOTE_EOF'
set -euo pipefail
export PATH="$HOME/.local/share/mise/shims:$HOME/.local/bin:$HOME/.bun/bin:/usr/local/bin:/usr/bin:/bin:$PATH"
headless_port="$1"
legacy_port="$2"
proc_root="$3"
uid_num="$(id -u)"
export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/${uid_num}}"
export DBUS_SESSION_BUS_ADDRESS="${DBUS_SESSION_BUS_ADDRESS:-unix:path=${XDG_RUNTIME_DIR}/bus}"

# 1. orca-serve.service limits, accounting & live process Agent Teams env / non-empty clean PATH
orca_props="$(systemctl --user show orca-serve.service \
  -p ActiveState -p MainPID -p LimitNOFILE -p TasksMax -p MemoryAccounting -p CPUAccounting)"
python3 - "$proc_root" "$orca_props" <<'PY'
import pathlib, sys

proc_root = sys.argv[1]
props = {}
for line in sys.argv[2].splitlines():
    if "=" in line:
        k, v = line.split("=", 1)
        props[k] = v

if props.get("ActiveState") != "active":
    sys.exit(f"FAIL: orca-serve.service ActiveState={props.get('ActiveState')!r} (want 'active')")
if props.get("LimitNOFILE") != "1048576":
    sys.exit(f"FAIL: orca-serve.service LimitNOFILE={props.get('LimitNOFILE')!r} (want '1048576')")
if props.get("TasksMax") not in {"infinity", "18446744073709551615"}:
    sys.exit(f"FAIL: orca-serve.service TasksMax={props.get('TasksMax')!r} (want 'infinity')")
if props.get("MemoryAccounting") != "yes":
    sys.exit(f"FAIL: orca-serve.service MemoryAccounting={props.get('MemoryAccounting')!r} (want 'yes')")
if props.get("CPUAccounting") != "yes":
    sys.exit(f"FAIL: orca-serve.service CPUAccounting={props.get('CPUAccounting')!r} (want 'yes')")

main_pid_str = props.get("MainPID", "")
if not main_pid_str.isdigit() or int(main_pid_str) <= 0:
    sys.exit(f"FAIL: orca-serve.service MainPID invalid ({main_pid_str!r})")

allow_keys = {
    "CLAUDE_CODE_EXPERIMENTAL_AGENT_TEAMS",
    "CLAUDE_CODE_SUBAGENT_MODEL",
    "GIT_TERMINAL_PROMPT",
    "ORCA_TERMINAL_MEMORY_MAX",
    "ORCA_TERMINAL_MEMORY_SWAP_MAX",
    "PATH",
}
env_path = pathlib.Path(proc_root) / main_pid_str / "environ"
try:
    raw_proc_env = env_path.read_bytes()
except OSError as exc:
    sys.exit(f"FAIL: unable to read {env_path}: {exc}")

env_map = {}
for entry in raw_proc_env.split(b"\x00"):
    if b"=" not in entry:
        continue
    kb, vb = entry.split(b"=", 1)
    k = kb.decode("utf-8", errors="replace")
    if k in allow_keys:
        env_map[k] = vb.decode("utf-8", errors="replace")

required_env = {
    "CLAUDE_CODE_EXPERIMENTAL_AGENT_TEAMS": "1",
    "CLAUDE_CODE_SUBAGENT_MODEL": "opus",
    "GIT_TERMINAL_PROMPT": "0",
    "ORCA_TERMINAL_MEMORY_MAX": "16G",
    "ORCA_TERMINAL_MEMORY_SWAP_MAX": "0",
}
for k, want in required_env.items():
    if env_map.get(k) != want:
        sys.exit(f"FAIL: orca-serve.service process env {k}={env_map.get(k)!r} (want {want!r})")

path_val = env_map.get("PATH", "")
if not path_val:
    sys.exit("FAIL: orca-serve.service process PATH is empty/missing")
for bad in (".venv", "stub-bin", "alpaca-sota-mcp/bin"):
    if bad in path_val:
        sys.exit(f"FAIL: orca-serve.service process PATH contains forbidden segment {bad!r}")
PY

# 2. orca-wsl-gui.service retired
gui_active="$(systemctl --user show -p ActiveState --value orca-wsl-gui.service)"
gui_unit_state="$(systemctl --user show -p UnitFileState --value orca-wsl-gui.service)"
if [ "$gui_active" = "active" ]; then
  echo "FAIL: legacy orca-wsl-gui.service is still active" >&2
  exit 1
fi
if [ "$gui_unit_state" = "enabled" ]; then
  echo "FAIL: legacy orca-wsl-gui.service is still enabled (must be masked/disabled)" >&2
  exit 1
fi

# 3. tier0-live-supervisor.service strictly read-only active + cgroup isolation
sup_sys_load="$(systemctl show -p LoadState --value tier0-live-supervisor.service)"
sup_usr_load="$(systemctl --user show -p LoadState --value tier0-live-supervisor.service)"
sup_props=""
if [ "$sup_sys_load" = "loaded" ]; then
  sup_props="$(systemctl show tier0-live-supervisor.service -p ActiveState -p CPUWeight -p MemoryMax)"
elif [ "$sup_usr_load" = "loaded" ]; then
  sup_props="$(systemctl --user show tier0-live-supervisor.service -p ActiveState -p CPUWeight -p MemoryMax)"
else
  echo "FAIL: tier0-live-supervisor.service not found in system or user systemd" >&2
  exit 1
fi
python3 - "$sup_props" <<'PY'
import sys
props = {}
for line in sys.argv[1].splitlines():
    if "=" in line:
        k, v = line.split("=", 1)
        props[k] = v
if props.get("ActiveState") != "active":
    sys.exit(f"FAIL: tier0-live-supervisor.service ActiveState={props.get('ActiveState')!r} (want 'active')")
if props.get("CPUWeight") != "500":
    sys.exit(f"FAIL: tier0-live-supervisor.service CPUWeight={props.get('CPUWeight')!r} (want '500')")
if props.get("MemoryMax") != "4294967296":
    sys.exit(f"FAIL: tier0-live-supervisor.service MemoryMax={props.get('MemoryMax')!r} (want '4294967296' / 4G)")
PY

# 4. ss -tlnp listener invariants
ss_out="$(ss -tlnp)"
python3 - "$ss_out" "$headless_port" "$legacy_port" <<'PY'
import re, sys

lines = [ln for ln in sys.argv[1].splitlines() if ln.strip().startswith("LISTEN")]
headless_port = sys.argv[2]
legacy_port = sys.argv[3]
if not lines:
    sys.exit("FAIL: ss -tlnp returned 0 LISTEN rows")

forbidden_ports = {"4001", "4002", "7496", "7497", "8796", "8798", "9223"}
loopback_headless_found = False

for ln in lines:
    parts = ln.split()
    if len(parts) < 4:
        continue
    local_addr = parts[3]
    m = re.match(r"^(.*):(\d+)$", local_addr)
    if not m:
        continue
    host, port = m.group(1), m.group(2)
    if port == headless_port:
        if host in {"127.0.0.1", "[::1]"}:
            loopback_headless_found = True
        else:
            sys.exit(f"FAIL: non-loopback Orca listener on :{headless_port}: {local_addr}")
    if port == legacy_port:
        sys.exit(f"FAIL: legacy WSLg Orca listener still bound on :{legacy_port}: {local_addr}")
    if port in forbidden_ports:
        sys.exit(f"FAIL: forbidden broker/CDP listener on WSL: {ln}")

if not loopback_headless_found:
    sys.exit(f"FAIL: 127.0.0.1:{headless_port} headless Orca listener not found in ss -tlnp")
PY
REMOTE_EOF
}

gate_wsl_sota_oom_zram_cgroup_and_ollama_caps() {
  local sys_root="/sys"
  if [[ -n "$FIXTURE_SYSROOT" ]]; then
    sys_root="${FIXTURE_SYSROOT}/sys"
  fi
  run_wsl_ssh bash -s -- "$sys_root" <<'REMOTE_EOF'
set -euo pipefail
export PATH="$HOME/.local/share/mise/shims:$HOME/.local/bin:$HOME/.bun/bin:/usr/local/bin:/usr/bin:/bin:$PATH"
sys_root="$1"

live_props="$(systemctl show tier0-live-supervisor.service -p OOMScoreAdjust -p MemoryMin -p MemoryLow -p ManagedOOMPreference)"
paper_props="$(systemctl show tier0-paper-farm-execution.service -p OOMScoreAdjust -p ManagedOOMPreference)"
orca_props="$(systemctl --user show orca-serve.service -p ManagedOOMPreference -p Environment)"
ollama_props="$(systemctl show ollama.service -p Environment)"
oomd_state="$(systemctl is-active systemd-oomd.service 2>/dev/null)" || oomd_state="inactive"
swapon_out="$(swapon --show=NAME,TYPE,PRIO --noheadings 2>/dev/null)" || swapon_out=""
zram_alg="$(cat "${sys_root}/block/zram0/comp_algorithm" 2>/dev/null)" || zram_alg=""
tmp_total_kb="$(df -Pk /tmp | awk 'NR == 2 { print $2 }')"

python3 - \
  "$live_props" \
  "$paper_props" \
  "$orca_props" \
  "$ollama_props" \
  "$oomd_state" \
  "$swapon_out" \
  "$zram_alg" \
  "$tmp_total_kb" <<'PY'
import shlex
import sys

live_raw, paper_raw, orca_raw, ollama_raw, oomd_state, swapon_raw, zram_alg, tmp_kb_raw = sys.argv[1:9]

def parse_props(raw):
    out = {}
    for ln in raw.splitlines():
        if "=" in ln:
            k, v = ln.split("=", 1)
            out[k] = v
    return out

def parse_env(env_str):
    out = {}
    for tok in shlex.split(env_str or ""):
        if "=" in tok:
            k, v = tok.split("=", 1)
            out[k] = v
    return out

live = parse_props(live_raw)
if live.get("OOMScoreAdjust") != "-500":
    sys.exit(f"FAIL: tier0-live-supervisor.service OOMScoreAdjust={live.get('OOMScoreAdjust')!r} (want '-500')")
if live.get("MemoryMin") != "536870912":
    sys.exit(f"FAIL: tier0-live-supervisor.service MemoryMin={live.get('MemoryMin')!r} (want '536870912' / 512M)")
if live.get("MemoryLow") != "1073741824":
    sys.exit(f"FAIL: tier0-live-supervisor.service MemoryLow={live.get('MemoryLow')!r} (want '1073741824' / 1G)")
if live.get("ManagedOOMPreference") != "omit":
    sys.exit(f"FAIL: tier0-live-supervisor.service ManagedOOMPreference={live.get('ManagedOOMPreference')!r} (want 'omit')")

paper = parse_props(paper_raw)
if paper.get("OOMScoreAdjust") != "-500":
    sys.exit(f"FAIL: tier0-paper-farm-execution.service OOMScoreAdjust={paper.get('OOMScoreAdjust')!r} (want '-500')")
if paper.get("ManagedOOMPreference") != "omit":
    sys.exit(f"FAIL: tier0-paper-farm-execution.service ManagedOOMPreference={paper.get('ManagedOOMPreference')!r} (want 'omit')")

if oomd_state.strip() != "active":
    sys.exit(f"FAIL: systemd-oomd.service state={oomd_state!r} (want 'active')")

if not any(ln.split() and ln.split()[0] == "/dev/zram0" for ln in swapon_raw.splitlines()):
    sys.exit(f"FAIL: /dev/zram0 not active in swapon --show: {swapon_raw!r}")
if "[lzo-rle]" not in zram_alg:
    sys.exit(f"FAIL: /dev/zram0 active algorithm missing [lzo-rle]: {zram_alg!r}")

try:
    tmp_kb = int(tmp_kb_raw)
except ValueError:
    sys.exit(f"FAIL: unable to parse /tmp size kB: {tmp_kb_raw!r}")
if tmp_kb > 12582912:
    sys.exit(f"FAIL: /tmp tmpfs size={tmp_kb} kB (> 12582912 kB / 12 GiB cap)")

orca = parse_props(orca_raw)
if orca.get("ManagedOOMPreference") != "avoid":
    sys.exit(f"FAIL: orca-serve.service ManagedOOMPreference={orca.get('ManagedOOMPreference')!r} (want 'avoid')")
orca_env = parse_env(orca.get("Environment", ""))
if orca_env.get("ORCA_TERMINAL_PROCESS_CEILING") != "512":
    sys.exit(
        f"FAIL: orca-serve.service ORCA_TERMINAL_PROCESS_CEILING={orca_env.get('ORCA_TERMINAL_PROCESS_CEILING')!r} (want '512')"
    )

ollama_env = parse_env(parse_props(ollama_raw).get("Environment", ""))
if ollama_env.get("OLLAMA_MAX_LOADED_MODELS") != "1":
    sys.exit(
        f"FAIL: ollama.service OLLAMA_MAX_LOADED_MODELS={ollama_env.get('OLLAMA_MAX_LOADED_MODELS')!r} (want '1')"
    )
if "/usr/lib/wsl/lib" not in ollama_env.get("LD_LIBRARY_PATH", ""):
    sys.exit("FAIL: ollama.service missing LD_LIBRARY_PATH=/usr/lib/wsl/lib for WSL2 CUDA")
PY
REMOTE_EOF
}

# Gate #27 (in-place replacement for gate_wsl_bifrost_20129_and_omniroute_retired):
# Verifies operator-supplied WSL direct-SDK attestation and settled terminal-grade.json core
# receipt fields paired with separate attribution document (WSL_SDK_ATTRIBUTION_PATH, bound by
# batch_id), recomputing SHA-256 over the actual meter (WSL_SDK_METER_PATH) and grading
# (WSL_SDK_GRADE_PATH) artifact bytes against EXPECTED_WSL_METER_SHA256 / grading_artifact_sha256.
# Preserves OmniRoute :20128 listener + loopback HTTP + systemd retirement predicates, rejects
# consumer-OAuth relays and wildcard :8080/:20129 binds, and classifies absent WSL Bifrost :20129
# as DEFERRED (absent); if present, fails closed unless strictly loopback, admitted via explicit
# EXPECTED_BIFROST_ADMITTED_VERSION, /v1/models returns JSON object, and relay probe returns HTTP
# refusal (403/404/405/410).
# Pending-ADR Departure Notice: retiring :20128 departs from legacy references in ADR-0018,
# ADR-0034, ADR-0002, scripts/preflight_resume.sh, justfile, evals/dspy_self_reflect.py, and
# scripts/remote/setup_noesis_windows_tailscale_serve.ps1 (superseding ADR addendum tracked on
# FABLE 575's ADR lane).
gate_wsl_direct_sdk_key_attribution_meter_and_omniroute_retired() {
  require_non_empty WSL_SDK_METER_RECEIPT_PATH || return 1
  require_non_empty WSL_SDK_METER_PATH || return 1
  require_non_empty WSL_SDK_GRADE_PATH || return 1
  require_non_empty EXPECTED_SDK_PROJECT_ID || return 1
  require_non_empty EXPECTED_WSL_POOL || return 1
  require_non_empty EXPECTED_WSL_KEY_ID || return 1
  require_non_empty EXPECTED_WSL_METER_SHA256 || return 1
  require_non_empty SDK_EVIDENCE_MAX_AGE_SECONDS || return 1

  run_wsl_ssh bash -s -- \
    "$WSL_SDK_METER_RECEIPT_PATH" \
    "$WSL_SDK_ATTRIBUTION_PATH" \
    "$WSL_SDK_METER_PATH" \
    "$WSL_SDK_GRADE_PATH" \
    "$SDK_EVIDENCE_MAX_AGE_SECONDS" \
    "$SDK_EVIDENCE_MAX_CLOCK_SKEW_SECONDS" \
    "$EXPECTED_WSL_EVIDENCE_PLANE" \
    "$EXPECTED_SDK_PROJECT_ID" \
    "$EXPECTED_WSL_POOL" \
    "$EXPECTED_WSL_KEY_ID" \
    "$EXPECTED_WSL_METER_SHA256" \
    "$WSL_BIFROST_PORT" \
    "$LEGACY_OMNIROUTE_PORT" \
    "$EXPECTED_BIFROST_ADMITTED_VERSION" \
    "$BIFROST_VERSION_PROBE_PATH" \
    "$BIFROST_RELAY_PROBE_PATH" <<'REMOTE_EOF'
set -euo pipefail
export PATH="$HOME/.local/share/mise/shims:$HOME/.local/bin:$HOME/.bun/bin:/usr/local/bin:/usr/bin:/bin:$PATH"
receipt_path="$1"
attribution_path="$2"
meter_path="$3"
grade_path="$4"
max_age_s="$5"
max_skew_s="$6"
want_plane="$7"
want_project_id="$8"
want_pool="$9"
want_key_id="${10}"
want_meter_sha="${11}"
bifrost_port="${12}"
omni_port="${13}"
expected_bifrost_ver="${14}"
bifrost_ver_path="${15}"
bifrost_relay_path="${16}"

if [ ! -f "$receipt_path" ] || [ ! -r "$receipt_path" ]; then
  echo "FAIL: ABSENT WSL banked meter receipt: $receipt_path" >&2
  exit 1
fi
if [ ! -f "$meter_path" ] || [ ! -r "$meter_path" ]; then
  echo "FAIL: ABSENT WSL SDK meter artifact: $meter_path" >&2
  exit 1
fi
if [ ! -f "$grade_path" ] || [ ! -r "$grade_path" ]; then
  echo "FAIL: ABSENT WSL SDK grading artifact: $grade_path" >&2
  exit 1
fi
if [ -n "$attribution_path" ] && { [ ! -f "$attribution_path" ] || [ ! -r "$attribution_path" ]; }; then
  echo "FAIL: ABSENT WSL SDK key-attribution evidence: $attribution_path" >&2
  exit 1
fi

python3 - \
  "$receipt_path" \
  "$attribution_path" \
  "$meter_path" \
  "$grade_path" \
  "$max_age_s" \
  "$max_skew_s" \
  "$want_plane" \
  "$want_project_id" \
  "$want_pool" \
  "$want_key_id" \
  "$want_meter_sha" <<'PY'
import datetime
from decimal import Decimal, InvalidOperation
import hashlib
import json
import pathlib
import re
import sys

(
    receipt_path,
    attribution_path,
    meter_path,
    grade_path,
    max_age_raw,
    max_skew_raw,
    want_plane,
    want_project_id,
    want_pool,
    want_key_id,
    want_meter_sha,
) = sys.argv[1:12]

try:
    max_age_s = int(max_age_raw)
    if max_age_s <= 0 or max_age_s > 604800:
        raise ValueError("out of range")
except ValueError:
    sys.exit(f"FAIL: invalid SDK_EVIDENCE_MAX_AGE_SECONDS={max_age_raw!r}")

try:
    max_skew_s = int(max_skew_raw)
    if max_skew_s < 0 or max_skew_s > 300:
        raise ValueError("out of range")
except ValueError:
    sys.exit(f"FAIL: invalid SDK_EVIDENCE_MAX_CLOCK_SKEW_SECONDS={max_skew_raw!r}")

secret_rx = re.compile(
    r"(?:sk-ant-[A-Za-z0-9_-]{8,}|sk-proj-[A-Za-z0-9_-]{8,}|sk-live-[A-Za-z0-9_-]{8,}|"
    r"AIzaSy[A-Za-z0-9_-]{10,}|-----BEGIN [A-Z ]*PRIVATE KEY-----|ghp_[A-Za-z0-9]{16,}|"
    r"github_pat_[A-Za-z0-9_]{16,}|oauth_refresh_token\s*[:=]\s*[\"']?[A-Za-z0-9._-]{12,})"
)
hex64_rx = re.compile(r"^[0-9a-f]{64}$")

def load_clean_json(path_str, label):
    raw = pathlib.Path(path_str).read_text(encoding="utf-8")
    if secret_rx.search(raw):
        sys.exit(f"FAIL: raw secret leakage detected in {label}: {path_str}")
    try:
        doc = json.loads(raw)
    except json.JSONDecodeError as exc:
        sys.exit(f"FAIL: invalid JSON in {label} ({path_str}): {exc}")
    if not isinstance(doc, dict):
        sys.exit(f"FAIL: {label} root must be a JSON object")
    return doc

def parse_utc(ts_val, label):
    if not isinstance(ts_val, str) or not ts_val.strip():
        sys.exit(f"FAIL: missing timestamp {label}")
    norm = ts_val.strip()
    if norm.endswith("Z"):
        norm = norm[:-1] + "+00:00"
    try:
        dt = datetime.datetime.fromisoformat(norm)
    except ValueError as exc:
        sys.exit(f"FAIL: invalid ISO-8601 {label}={ts_val!r}: {exc}")
    if dt.tzinfo is None:
        sys.exit(f"FAIL: {label} must be timezone-aware UTC")
    dt_utc = dt.astimezone(datetime.timezone.utc)
    now = datetime.datetime.now(datetime.timezone.utc)
    age_s = (now - dt_utc).total_seconds()
    if age_s < -max_skew_s:
        sys.exit(f"FAIL: {label} is in the future ({age_s:.1f}s; max skew {max_skew_s}s)")
    if age_s > max_age_s:
        sys.exit(f"FAIL: {label} is stale (age={age_s:.1f}s > max={max_age_s}s)")
    return dt_utc

def parse_dec(val, label):
    if isinstance(val, bool) or val is None:
        sys.exit(f"FAIL: missing numeric field {label}")
    try:
        d = Decimal(str(val))
    except InvalidOperation:
        sys.exit(f"FAIL: invalid decimal {label}={val!r}")
    if not d.is_finite():
        sys.exit(f"FAIL: non-finite decimal {label}={val!r}")
    return d

DIRECT_ROUTES = {"direct_official_sdk"}
TERMINAL_SETTLED_STATES = {
    "settled",
    "completed",
    "complete",
    "ended",
    "final",
    "finalized",
    "closed",
    "graded",
    "passed",
    "pass",
    "ok",
    "succeeded",
    "terminal",
    "terminal_settled",
}

def check_no_proxy_or_relay_contradiction(obj, label):
    if "transport_mode" in obj and obj["transport_mode"] != "direct_official_sdk":
        sys.exit(f"FAIL: {label} transport_mode={obj['transport_mode']!r} != 'direct_official_sdk'")
    if "auth_mode" in obj and obj["auth_mode"] != "api_key_only":
        sys.exit(f"FAIL: {label} auth_mode={obj['auth_mode']!r} != 'api_key_only'")
    if "consumer_oauth_relay" in obj and obj["consumer_oauth_relay"] is not False:
        sys.exit(f"FAIL: {label} consumer_oauth_relay must be false, got {obj['consumer_oauth_relay']!r}")
    for rk in ("route", "sdk_route"):
        if rk in obj:
            rv = obj[rk]
            if not isinstance(rv, str) or rv.strip().lower() not in DIRECT_ROUTES:
                sys.exit(f"FAIL: {label} {rk}={rv!r} contradicts direct_official_sdk route")
    for pk in ("proxy", "via_proxy", "uses_proxy", "proxy_url", "relay", "oauth_relay", "relay_mode"):
        if pk in obj:
            pv = obj[pk]
            if pv is False or pv is None:
                continue
            if isinstance(pv, str) and pv.strip().lower() in {"", "none", "false"}:
                continue
            sys.exit(f"FAIL: {label} {pk}={pv!r} declares prohibited proxy or relay route")

def check_terminal_settlement_fields(obj, label):
    for sk in (
        "disposition",
        "status",
        "settlement_status",
        "settlement_state",
        "state",
        "batch_status",
        "processing_status",
        "terminal_status",
        "outcome",
    ):
        if sk in obj:
            sv = obj[sk]
            if not isinstance(sv, str) or sv.strip().lower() not in TERMINAL_SETTLED_STATES:
                sys.exit(f"FAIL: {label} {sk}={sv!r} is not an affirmative terminal settled state")
    for bk in ("settled", "is_settled", "finalized", "completed", "complete", "terminal"):
        if bk in obj and obj[bk] is not True:
            sys.exit(f"FAIL: {label} {bk}={obj[bk]!r} must be true")
    if "settlement" in obj:
        st = obj["settlement"]
        if isinstance(st, dict):
            check_terminal_settlement_fields(st, f"{label} settlement")
        elif isinstance(st, str):
            if st.strip().lower() not in TERMINAL_SETTLED_STATES:
                sys.exit(f"FAIL: {label} settlement={st!r} is not an affirmative terminal settled state")
        elif st is not True:
            sys.exit(f"FAIL: {label} settlement={st!r} is not an affirmative terminal settled state")

def has_explicit_direct_sdk_route(obj):
    if obj.get("consumer_oauth_relay") is not False:
        return False
    if obj.get("auth_mode") != "api_key_only":
        return False
    return obj.get("transport_mode") == "direct_official_sdk"

receipt = load_clean_json(receipt_path, "WSL meter receipt")

# Validate terminal-grade.json core receipt fields
batch_id = receipt.get("batch_id") or receipt.get("receipt_id")
if not isinstance(batch_id, str) or not batch_id.strip():
    sys.exit("FAIL: WSL meter receipt missing non-empty batch_id/receipt_id")
receipt_end_ts = receipt.get("ended_utc") or receipt.get("completed_utc")
parse_utc(receipt_end_ts, "ended_utc")

if not isinstance(receipt.get("operator_record"), str) or not receipt["operator_record"].strip():
    sys.exit("FAIL: WSL meter receipt missing non-empty operator_record")
if not isinstance(receipt.get("model"), str) or not receipt["model"].strip():
    sys.exit("FAIL: WSL meter receipt missing non-empty model")
if receipt.get("pool") != want_pool:
    sys.exit(f"FAIL: WSL meter receipt pool={receipt.get('pool')!r} != {want_pool!r}")
if "plane" in receipt and receipt["plane"] != want_plane:
    sys.exit(f"FAIL: WSL meter receipt plane={receipt['plane']!r} != {want_plane!r}")

check_no_proxy_or_relay_contradiction(receipt, "WSL meter receipt")
check_terminal_settlement_fields(receipt, "WSL meter receipt")

meter_sha = receipt.get("meter_sha256")
if not isinstance(meter_sha, str) or not hex64_rx.match(meter_sha):
    sys.exit(f"FAIL: WSL meter receipt meter_sha256 invalid/missing: {meter_sha!r}")
if meter_sha != want_meter_sha:
    sys.exit(f"FAIL: WSL meter receipt meter_sha256={meter_sha} != EXPECTED_WSL_METER_SHA256 {want_meter_sha}")

actual_meter_sha = hashlib.sha256(pathlib.Path(meter_path).read_bytes()).hexdigest()
if actual_meter_sha != meter_sha:
    sys.exit(
        f"FAIL: WSL meter artifact byte SHA-256={actual_meter_sha} != receipt meter_sha256={meter_sha}"
    )

ga_sha = receipt.get("grading_artifact_sha256")
if not isinstance(ga_sha, str) or not hex64_rx.match(ga_sha):
    sys.exit(f"FAIL: WSL meter receipt grading_artifact_sha256 invalid/missing: {ga_sha!r}")

actual_grade_sha = hashlib.sha256(pathlib.Path(grade_path).read_bytes()).hexdigest()
if actual_grade_sha != ga_sha:
    sys.exit(
        f"FAIL: WSL grading artifact byte SHA-256={actual_grade_sha} != receipt grading_artifact_sha256={ga_sha}"
    )

usage = receipt.get("usage_totals")
if not isinstance(usage, dict):
    sys.exit("FAIL: WSL meter receipt missing usage_totals object")
required_tok_keys = ("input", "output", "write_1h", "write_5m", "read")
for tok_key in required_tok_keys:
    if tok_key not in usage:
        sys.exit(f"FAIL: WSL meter receipt usage_totals missing required counter {tok_key!r}")
    v = usage[tok_key]
    if isinstance(v, bool) or not isinstance(v, int) or v < 0:
        sys.exit(f"FAIL: WSL meter receipt usage_totals.{tok_key} invalid: {v!r}")
if usage["input"] + usage["output"] <= 0:
    sys.exit("FAIL: WSL meter receipt usage_totals must record input + output > 0")

metered_usd = parse_dec(receipt.get("metered_usd"), "metered_usd")
if metered_usd <= Decimal("0"):
    sys.exit(f"FAIL: WSL meter receipt metered_usd must be > 0, got {metered_usd}")
if "released_unspent_usd" in receipt:
    released_unspent_usd = parse_dec(receipt.get("released_unspent_usd"), "released_unspent_usd")
    if released_unspent_usd < Decimal("0"):
        sys.exit(f"FAIL: WSL meter receipt released_unspent_usd must be >= 0, got {released_unspent_usd}")
outstanding_usd = parse_dec(receipt.get("outstanding_usd"), "outstanding_usd")
if outstanding_usd != Decimal("0"):
    sys.exit(f"FAIL: WSL meter receipt outstanding_usd must be 0, got {outstanding_usd}")
if "paid_card_usd" not in receipt:
    sys.exit("FAIL: WSL meter receipt missing explicit paid_card_usd")
paid_card_usd = parse_dec(receipt.get("paid_card_usd"), "paid_card_usd")
if paid_card_usd != Decimal("0"):
    sys.exit(f"FAIL: WSL meter receipt paid_card_usd must be 0, got {paid_card_usd}")

if "binding_sha256" in receipt:
    b_sha = receipt["binding_sha256"]
    if not isinstance(b_sha, str) or not hex64_rx.match(b_sha):
        sys.exit(f"FAIL: WSL meter receipt binding_sha256 invalid: {b_sha!r}")
    payload_for_hash = {k: v for k, v in receipt.items() if k != "binding_sha256"}
    computed = hashlib.sha256(
        json.dumps(payload_for_hash, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    if b_sha != computed:
        sys.exit(f"FAIL: WSL meter receipt binding_sha256 mismatch: got {b_sha}, computed {computed}")

def validate_key_attribution_obj(ka, label):
    if not isinstance(ka, dict):
        sys.exit(f"FAIL: {label} missing key_attribution object")
    if ka.get("project_scope") != want_project_id:
        sys.exit(f"FAIL: {label} key_attribution.project_scope={ka.get('project_scope')!r} != {want_project_id!r}")
    if ka.get("pool") != want_pool:
        sys.exit(f"FAIL: {label} key_attribution.pool={ka.get('pool')!r} != {want_pool!r}")
    if ka.get("custody_plane") != want_plane:
        sys.exit(f"FAIL: {label} key_attribution.custody_plane={ka.get('custody_plane')!r} != {want_plane!r}")
    kid = ka.get("key_id")
    if not isinstance(kid, str) or not kid.strip():
        sys.exit(f"FAIL: {label} key_attribution.key_id must be non-empty")
    if kid != want_key_id:
        sys.exit(f"FAIL: {label} key_id={kid!r} != {want_key_id!r}")
    return kid

# Validate project-scoped key attribution, batch_id binding & direct SDK observables:
# (1) Separate attribution document (WSL_SDK_ATTRIBUTION_PATH) paired with terminal-grade.json, OR
# (2) Complete embedded key_attribution + direct_official_sdk route + observables inside the receipt.
receipt_req_id = receipt.get("request_id") or receipt.get("provider_request_id")
if attribution_path:
    attr_doc = load_clean_json(attribution_path, "WSL SDK attribution evidence")
    parse_utc(attr_doc.get("issued_at") or attr_doc.get("recorded_at"), "attribution.issued_at")
    if attr_doc.get("plane") != want_plane:
        sys.exit(f"FAIL: WSL attribution plane={attr_doc.get('plane')!r} != {want_plane!r}")
    check_no_proxy_or_relay_contradiction(attr_doc, "WSL attribution")
    check_terminal_settlement_fields(attr_doc, "WSL attribution")
    if not has_explicit_direct_sdk_route(attr_doc):
        sys.exit(
            "FAIL: WSL attribution missing explicit direct official SDK route evidence "
            "(require transport_mode='direct_official_sdk', auth_mode='api_key_only', consumer_oauth_relay=false)"
        )
    attr_batch_id = attr_doc.get("batch_id")
    if not isinstance(attr_batch_id, str) or not attr_batch_id.strip():
        sys.exit("FAIL: WSL attribution missing non-empty batch_id")
    if attr_batch_id != batch_id:
        sys.exit(f"FAIL: WSL attribution batch_id={attr_batch_id!r} != receipt batch_id={batch_id!r}")
    attr_proj = attr_doc.get("project_id") or attr_doc.get("workspace_id")
    if not isinstance(attr_proj, str) or attr_proj != want_project_id:
        sys.exit(f"FAIL: WSL attribution project_id/workspace_id={attr_proj!r} != {want_project_id!r}")
    if attr_doc.get("pool") != want_pool:
        sys.exit(f"FAIL: WSL attribution pool={attr_doc.get('pool')!r} != {want_pool!r}")
    if attr_doc.get("meter_sha256") != meter_sha:
        sys.exit(f"FAIL: WSL attribution meter_sha256={attr_doc.get('meter_sha256')!r} != receipt {meter_sha!r}")
    attr_req_id = attr_doc.get("request_id") or attr_doc.get("provider_request_id")
    effective_req_id = receipt_req_id or attr_req_id
    if not isinstance(effective_req_id, str) or not effective_req_id.strip():
        sys.exit("FAIL: WSL SDK evidence missing non-empty provider request observable (request_id/provider_request_id)")
    if receipt_req_id and attr_req_id and receipt_req_id != attr_req_id:
        sys.exit(f"FAIL: WSL attribution request_id={attr_req_id!r} != receipt {receipt_req_id!r}")
    attr_kid = validate_key_attribution_obj(attr_doc.get("key_attribution"), "WSL attribution")
    if "project_id" in receipt and receipt["project_id"] != want_project_id:
        sys.exit(f"FAIL: WSL receipt project_id={receipt['project_id']!r} != {want_project_id!r}")
    if "key_attribution" in receipt:
        rec_kid = validate_key_attribution_obj(receipt["key_attribution"], "WSL receipt")
        if rec_kid != attr_kid:
            sys.exit(f"FAIL: WSL receipt key_id={rec_kid!r} != attribution key_id={attr_kid!r}")
    if "binding_sha256" in attr_doc:
        ab_sha = attr_doc["binding_sha256"]
        if not isinstance(ab_sha, str) or not hex64_rx.match(ab_sha):
            sys.exit(f"FAIL: WSL attribution binding_sha256 invalid: {ab_sha!r}")
        ap_hash = {k: v for k, v in attr_doc.items() if k != "binding_sha256"}
        acomp = hashlib.sha256(
            json.dumps(ap_hash, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        if ab_sha != acomp:
            sys.exit(f"FAIL: WSL attribution binding_sha256 mismatch: got {ab_sha}, computed {acomp}")
else:
    rec_proj = receipt.get("project_id") or receipt.get("workspace_id")
    if not isinstance(rec_proj, str) or rec_proj != want_project_id:
        sys.exit(
            f"FAIL: WSL receipt project_id/workspace_id={rec_proj!r} != {want_project_id!r} "
            "(plain receipt without WSL_SDK_ATTRIBUTION_PATH requires embedded project_id/workspace_id, key_attribution, and direct SDK route)"
        )
    if not isinstance(receipt_req_id, str) or not receipt_req_id.strip():
        sys.exit("FAIL: WSL meter receipt missing non-empty provider request observable (request_id/provider_request_id)")
    validate_key_attribution_obj(receipt.get("key_attribution"), "WSL receipt")
    if not has_explicit_direct_sdk_route(receipt):
        sys.exit(
            "FAIL: WSL receipt missing explicit direct official SDK route evidence "
            "(require transport_mode='direct_official_sdk', auth_mode='api_key_only', consumer_oauth_relay=false, "
            "or pair terminal-grade.json receipt with WSL_SDK_ATTRIBUTION_PATH)"
        )
PY

# Verify listeners: OmniRoute :20128 absent, :8080 never wildcard, deferred Bifrost :20129 strictly loopback if present.
ss_out="$(ss -tln)"
bifrost_present=0
py_rc=0
python3 - "$ss_out" "$bifrost_port" "$omni_port" <<'PY' || py_rc=$?
import re
import sys

ss_text, bifrost_port, omni_port = sys.argv[1], sys.argv[2], sys.argv[3]
listen_rows = 0
bifrost_loopback = False
loopback_hosts = {"127.0.0.1", "[::1]", "::1", "localhost"}
bifrost_suffix = f":{bifrost_port}"
for line in ss_text.splitlines():
    cols = line.split()
    if len(cols) < 4 or cols[0] != "LISTEN":
        continue
    listen_rows += 1
    local_addr = cols[3]
    if local_addr.endswith(bifrost_suffix):
        host = local_addr[: -len(bifrost_suffix)]
        if host in {"0.0.0.0", "*", "[::]", "::"}:
            sys.exit(f"FAIL: WSL Bifrost bound to wildcard {local_addr}")
        if host in loopback_hosts:
            bifrost_loopback = True
        else:
            sys.exit(f"FAIL: WSL Bifrost bound to non-loopback {local_addr}")
    if re.search(r'(?:^0\.0\.0\.0|\*|\[\:\:\]):8080$', local_addr):
        sys.exit(f"FAIL: WSL :8080 (Optuna) exposed on wildcard {local_addr}")
    if re.search(rf':{re.escape(omni_port)}$', local_addr):
        sys.exit(f"FAIL: Legacy OmniRoute port :{omni_port} still listening locally ({local_addr})")
if listen_rows < 1:
    sys.exit("FAIL: ss -tln returned 0 LISTEN rows; failing closed")
if bifrost_loopback:
    sys.exit(42)
PY
if [ "$py_rc" -eq 42 ]; then
  bifrost_present=1
elif [ "$py_rc" -ne 0 ]; then
  exit "$py_rc"
fi

# Deferred WSL Bifrost :20129: DEFERRED (absent) passes; if present, enforce measured-need relay-free admission.
if [ "$bifrost_present" -eq 0 ]; then
  echo "  [INFO] WSL Bifrost: DEFERRED (absent)"
else
  if [ -z "$expected_bifrost_ver" ]; then
    echo "FAIL: Unadmitted WSL Bifrost listener present on :${bifrost_port} (set EXPECTED_BIFROST_ADMITTED_VERSION after measured-need relay-free admission)" >&2
    exit 1
  fi
  if ! version_body="$(curl --noproxy '*' -fsS --max-time 5 "http://127.0.0.1:${bifrost_port}${bifrost_ver_path}")"; then
    echo "FAIL: WSL Bifrost version probe http://127.0.0.1:${bifrost_port}${bifrost_ver_path} failed" >&2
    exit 1
  fi
  python3 - "$version_body" "$expected_bifrost_ver" <<'PY'
import json
import sys

raw, want = sys.argv[1].strip(), sys.argv[2].strip()
actual = ""
if raw.startswith("{"):
    try:
        doc = json.loads(raw)
    except json.JSONDecodeError as exc:
        sys.exit(f"FAIL: WSL Bifrost version probe returned malformed JSON: {exc}")
    if isinstance(doc, dict):
        for k in ("version", "admitted_version", "bifrost_version"):
            v = doc.get(k)
            if isinstance(v, str) and v.strip():
                actual = v.strip()
                break
else:
    actual = raw.splitlines()[0].strip() if raw else ""
if actual != want:
    sys.exit(f"FAIL: WSL Bifrost version mismatch: got {actual!r}, want {want!r}")
PY
  if ! models_json="$(curl --noproxy '*' -fsS --max-time 5 "http://127.0.0.1:${bifrost_port}/v1/models")"; then
    echo "FAIL: WSL Bifrost http://127.0.0.1:${bifrost_port}/v1/models failed" >&2
    exit 1
  fi
  python3 - "$models_json" <<'PY'
import json
import sys

data = json.loads(sys.argv[1])
if not isinstance(data, dict):
    sys.exit("FAIL: WSL Bifrost /v1/models did not return JSON object")
PY
  if ! relay_code="$(curl --noproxy '*' -sS -o /dev/null -w '%{http_code}' --max-time 5 "http://127.0.0.1:${bifrost_port}${bifrost_relay_path}")"; then
    echo "FAIL: WSL Bifrost consumer-OAuth relay probe http://127.0.0.1:${bifrost_port}${bifrost_relay_path} failed" >&2
    exit 1
  fi
  case "$relay_code" in
    403|404|405|410)
      ;;
    *)
      echo "FAIL: WSL Bifrost consumer-OAuth relay route ${bifrost_relay_path} returned HTTP ${relay_code} (must refuse with 403/404/405/410)" >&2
      exit 1
      ;;
  esac
fi

# Preserve legacy OmniRoute :20128 loopback HTTP retirement predicate.
if curl --noproxy '*' -fsS --max-time 2 "http://127.0.0.1:${omni_port}/v1/models" >/dev/null 2>&1; then
  printf 'FAIL: Legacy OmniRoute :%s still answering HTTP on mirrored loopback\n' "$omni_port" >&2
  exit 1
fi

# Reject active OmniRoute or consumer-OAuth relay systemd services (fail-closed if inventory fails).
sys_rc=0
sys_units="$(systemctl list-units --type=service --state=active --no-legend --no-pager)" || sys_rc=$?
if [ "$sys_rc" -ne 0 ]; then
  echo "FAIL: system systemd service enumeration failed (rc=$sys_rc); cannot attest OmniRoute retirement" >&2
  exit 1
fi
usr_rc=0
usr_units="$(systemctl --user list-units --type=service --state=active --no-legend --no-pager)" || usr_rc=$?
if [ "$usr_rc" -ne 0 ]; then
  echo "FAIL: user systemd service enumeration failed (rc=$usr_rc); cannot attest OmniRoute retirement" >&2
  exit 1
fi
if printf '%s\n%s\n' "$sys_units" "$usr_units" | grep -qiE 'omniroute|consumer-oauth-relay|oauth-relay'; then
  echo "FAIL: active omniroute or consumer-OAuth relay systemd unit detected on WSL" >&2
  exit 1
fi
REMOTE_EOF
}

gate_wsl_ollama_embedding_only() {
  run_wsl_ssh bash -s -- "$EXPECTED_WSL_OLLAMA_EMBED_MODELS_CSV" <<'REMOTE_EOF'
set -euo pipefail
export PATH="$HOME/.local/share/mise/shims:$HOME/.local/bin:/usr/local/bin:/usr/bin:/bin:$PATH"
expected_models_csv="$1"

ollama_list_out="$(ollama list)"
python3 - "$ollama_list_out" "$expected_models_csv" <<'PY'
import sys

lines = [ln.strip() for ln in sys.argv[1].splitlines() if ln.strip()]
if len(lines) < 2:
    sys.exit("FAIL: ollama list returned 0 models")
models = [ln.split()[0] for ln in lines[1:]]
non_embed = [m for m in models if "embed" not in m.lower()]
if non_embed:
    sys.exit(f"FAIL: non-embedding Ollama model(s) present on WSL: {non_embed}")
required = {m.strip() for m in sys.argv[2].split(",") if m.strip()}
missing = sorted(required - set(models))
if missing:
    sys.exit(f"FAIL: required WSL CUDA embedding model(s) missing: {missing} (present={models})")
PY

ollama_unit="$(systemctl cat ollama.service)"
if printf '%s\n' "$ollama_unit" | grep -E 'Environment=.*PATH=.*\.venv' >/dev/null; then
  echo "FAIL: ollama.service PATH still contains stale .venv entry" >&2
  exit 1
fi
REMOTE_EOF
}

gate_wsl_runtimes_wrappers_codex() {
  run_wsl_ssh bash -s <<'REMOTE_EOF'
set -euo pipefail
export PATH="$HOME/.local/share/mise/shims:$HOME/.local/bin:$HOME/.bun/bin:$HOME/.local/npm-global/bin:/usr/local/bin:/usr/bin:/bin:$PATH"

orca_bin=""
if command -v orca-ide >/dev/null 2>&1; then
  orca_bin="$(command -v orca-ide)"
elif cand_orca="$(command -v orca 2>/dev/null)"; then
  real_orca="$(readlink -f "$cand_orca")"
  python3 - "$cand_orca" "$real_orca" <<'PY'
import pathlib, re, sys

cand, real = sys.argv[1:3]
if cand in {"/usr/bin/orca", "/bin/orca"} or real in {"/usr/bin/orca", "/bin/orca"}:
    sys.exit(f"FAIL: refusing GNOME screen reader binary: {cand} -> {real}")
head = pathlib.Path(real).read_bytes()[:512].decode("utf-8", errors="ignore")
if re.search(r"(python.*orca|gnome|at-spi|orca\.orca)", head, re.IGNORECASE):
    sys.exit(f"FAIL: refusing GNOME screen reader script: {cand} -> {real}")
PY
  orca_bin="$cand_orca"
else
  echo "FAIL: neither orca-ide nor verified StablyAI orca CLI found on WSL PATH" >&2
  exit 1
fi
agents_json="$("$orca_bin" agent installed --json)"
printf '%s\n' "$agents_json" | jq -e '
  .ok == true
  and (([.result.agents[].id] | sort) == ["antigravity","claude","claude-agent-teams","codex","opencode","pi"])
' >/dev/null

agy --version >/dev/null
agy acp --help >/dev/null

# Verify 0 retired/banned global binaries on PATH.
# On WSL, allow only the active LLM_HARNESS_MANIFEST.json oh-my-pi executable
# or its native mise shim. Inspect the provider without running an unknown omp.
for b in omp rtk muse dsh omc omx qmd oh-my-codex oh-my-claude-sisyphus ruflo claude-flow hcom bmad-method; do
  if hit="$(command -v "$b" 2>/dev/null)"; then
    if [[ "$b" == omp ]] && mise_bin="$(command -v mise)" &&
       provider="$(mise which omp --plugin)" && [[ "$provider" == oh-my-pi ]] &&
       backend="$(mise tool oh-my-pi --backend)" && [[ "$backend" == github:can1357/oh-my-pi ]] &&
       active_omp="$(mise which omp)" && [[ -f "$active_omp" && -x "$active_omp" ]] &&
       [[ "$hit" -ef "$active_omp" || "$hit" -ef "$mise_bin" ]]; then
      continue
    fi
    echo "FAIL: banned/retired binary present on WSL PATH: $b -> $hit" >&2
    exit 1
  fi
done

# Zero-secret check: inspect non-secret ~/.codex/config.toml and directory/filename listings only.
python3 - <<'PY'
import pathlib, re, sys, tomllib

home = pathlib.Path.home()
codex_cfg = home / ".codex" / "config.toml"
if not codex_cfg.is_file():
    sys.exit(f"FAIL: missing {codex_cfg}")

raw = codex_cfg.read_text(encoding="utf-8")
banned_re = re.compile(r"(oh-my-codex|oh-my-claude-sisyphus|ruflo|claude-flow|\bhcom\b|bmad-method)", re.IGNORECASE)
if m := banned_re.search(raw):
    sys.exit(f"FAIL: banned wrapper reference {m.group(0)!r} found in {codex_cfg}")

data = tomllib.loads(raw)
agents = data.get("agents")
if not isinstance(agents, dict) or "reviewer" not in agents or "explorer" not in agents:
    sys.exit("FAIL: ~/.codex/config.toml missing [agents.reviewer] and/or [agents.explorer]")

features = data.get("features")
if not isinstance(features, dict):
    sys.exit("FAIL: ~/.codex/config.toml missing [features]")
if features.get("mcp_lazy_stdio_startup") is not True:
    sys.exit("FAIL: ~/.codex/config.toml features.mcp_lazy_stdio_startup != true")
if features.get("fast_mode") is not True:
    sys.exit("FAIL: ~/.codex/config.toml features.fast_mode != true")
if data.get("service_tier") != "priority":
    sys.exit(f"FAIL: ~/.codex/config.toml service_tier={data.get('service_tier')!r} (want 'priority')")

projects = data.get("projects")
if isinstance(projects, dict):
    stale = [k for k in projects if "/mnt/z/workspaces" in k.lower()]
    if stale:
        sys.exit(f"FAIL: dead /mnt/z/workspaces project entries remain in ~/.codex/config.toml: {stale[:5]}")

scan_dirs = [
    home / ".claude" / "plugins",
    home / ".claude" / "agents",
    home / ".codex" / "agents",
    home / ".gemini" / "config" / "plugins",
    home / ".config" / "opencode",
]
for d in scan_dirs:
    if not d.is_dir():
        continue
    for ent in sorted(d.iterdir()):
        if banned_re.search(ent.name):
            sys.exit(f"FAIL: banned wrapper artifact present: {ent}")
PY
REMOTE_EOF
}

gate_wsl_l8_tool_pins() {
  run_wsl_ssh bash -s -- \
    "$EXPECTED_OSV_SCANNER_VER" \
    "$EXPECTED_SYFT_VER" \
    "$EXPECTED_TRIVY_VER" \
    "$EXPECTED_RUFF_VER" \
    "$EXPECTED_TY_VER" \
    "$EXPECTED_AST_GREP_VER" \
    "$EXPECTED_GITLEAKS_VER" \
    "$EXPECTED_ZIZMOR_VER" \
    "$EXPECTED_ACTIONLINT_VER" \
    "$EXPECTED_SHELLCHECK_VER" \
    "$EXPECTED_PREK_VER" \
    "$EXPECTED_SKILLEVALUATOR_VER" \
    "$EXPECTED_ZENSICAL_VER" <<'REMOTE_EOF'
set -euo pipefail
export PATH="$HOME/.local/share/mise/shims:$HOME/.local/bin:$HOME/.bun/bin:/usr/local/bin:/usr/bin:/bin:$PATH"

assert_ver() {
  local tool="$1"
  local actual="$2"
  local want="$3"
  if [ "$actual" != "$want" ]; then
    echo "FAIL: ${tool} version mismatch: got '${actual}', want '${want}'" >&2
    exit 1
  fi
}

osv_ver="$(osv-scanner --version | awk 'NR == 1 { print $NF }')"
assert_ver "osv-scanner" "$osv_ver" "$1"

syft_ver="$(syft --version | awk 'NR == 1 { print $NF }')"
assert_ver "syft" "$syft_ver" "$2"

trivy_ver="$(trivy --version | awk '/^Version:/ && !f { print $2; f = 1 }')"
assert_ver "trivy" "$trivy_ver" "$3"

ruff_ver="$(ruff --version | awk 'NR == 1 { print $2 }')"
assert_ver "ruff" "$ruff_ver" "$4"

ty_ver="$(ty --version | awk 'NR == 1 { print $2 }')"
assert_ver "ty" "$ty_ver" "$5"

sg_ver="$(ast-grep --version | awk 'NR == 1 { print $2 }')"
assert_ver "ast-grep" "$sg_ver" "$6"

gl_ver="$(gitleaks version | awk 'NR == 1 { sub(/^v/, "", $1); print $1 }')"
assert_ver "gitleaks" "$gl_ver" "$7"

zm_ver="$(zizmor --version | awk 'NR == 1 { print $2 }')"
assert_ver "zizmor" "$zm_ver" "$8"

al_ver="$(actionlint -version | awk 'NR == 1 { print $1 }')"
assert_ver "actionlint" "$al_ver" "$9"

sc_ver="$(shellcheck --version | awk '/^version:/ && !f { print $2; f = 1 }')"
assert_ver "shellcheck" "$sc_ver" "${10}"

pk_ver="$(prek --version | awk 'NR == 1 { print $2 }')"
assert_ver "prek" "$pk_ver" "${11}"

se_ver="$(skillevaluator --version | awk 'NR == 1 { print $NF }')"
assert_ver "skillevaluator" "$se_ver" "${12}"

zn_ver="$(zensical --version | awk 'NR == 1 { print $NF }')"
assert_ver "zensical" "$zn_ver" "${13}"
REMOTE_EOF
}

gate_wsl_l5_plugins_7_of_7() {
  run_wsl_ssh bash -s -- \
    "$EXPECTED_AGY_PLUGIN_PRACTICE_VER" \
    "$EXPECTED_AGY_PLUGIN_CHROME_VER" \
    "$EXPECTED_AGY_PLUGIN_CONTEXT7_VER" \
    "$EXPECTED_AGY_PLUGIN_RAG_VER" \
    "$EXPECTED_AGY_PLUGIN_SDK_VER" \
    "$EXPECTED_AGY_PLUGIN_DEVKNOW_VER" \
    "$EXPECTED_AGY_PLUGIN_PARALLEL_VER" <<'REMOTE_EOF'
set -euo pipefail
export PATH="$HOME/.local/share/mise/shims:$HOME/.local/bin:/usr/local/bin:/usr/bin:/bin:$PATH"

for p in agy-sota-practice context7 parallel google-antigravity-sdk google-developer-knowledge general-research-rag chrome-devtools-plugin; do
  val_json="$(agy plugin validate --strict --json "$HOME/.gemini/config/plugins/$p")"
  printf '%s\n' "$val_json" | jq -es 'length == 1 and .[0].findings == []' >/dev/null
done

plugin_list_json="$(agy plugin list --json)"
printf '%s\n' "$plugin_list_json" | jq -e \
  --arg v_practice "$1" \
  --arg v_chrome "$2" \
  --arg v_context7 "$3" \
  --arg v_rag "$4" \
  --arg v_sdk "$5" \
  --arg v_devknow "$6" \
  --arg v_parallel "$7" '
  ([.[] | {name, version, enabled}] | sort_by(.name)) == [
    {"name": "agy-sota-practice", "version": $v_practice, "enabled": true},
    {"name": "chrome-devtools-plugin", "version": $v_chrome, "enabled": false},
    {"name": "context7", "version": $v_context7, "enabled": true},
    {"name": "general-research-rag", "version": $v_rag, "enabled": false},
    {"name": "google-antigravity-sdk", "version": $v_sdk, "enabled": false},
    {"name": "google-developer-knowledge", "version": $v_devknow, "enabled": false},
    {"name": "parallel", "version": $v_parallel, "enabled": true}
  ]
' >/dev/null

# Ensure astral AND all 4 Mac-only/excluded plugins are completely absent.
for ex in astral creative-av-sota-mcp touchdesigner-sota-mcp egm noesis-remote-bridge; do
  if [ -e "$HOME/.gemini/config/plugins/$ex" ] || [ -L "$HOME/.gemini/config/plugins/$ex" ]; then
    echo "FAIL: excluded/stale plugin present on WSL: $ex" >&2
    exit 1
  fi
done
REMOTE_EOF
}

gate_wsl_l7_skills_and_memory() {
  require_non_empty WSL_AGY_REPO || return 1
  require_non_empty EXPECTED_SKILL_SHA_ORCA_CLI || return 1
  require_non_empty EXPECTED_SKILL_SHA_ORCHESTRATION || return 1
  require_non_empty EXPECTED_SKILL_SHA_RECV_REVIEW || return 1
  require_non_empty EXPECTED_SKILL_SHA_REQ_REVIEW || return 1
  require_non_empty EXPECTED_SKILL_SHA_SEC_AUDIT || return 1
  require_non_empty EXPECTED_SKILL_SHA_SYS_DEBUG || return 1
  require_non_empty EXPECTED_SKILL_SHA_TDD || return 1
  require_non_empty EXPECTED_SKILL_SHA_VERIF || return 1

  run_wsl_ssh bash -s -- \
    "$WSL_AGY_REPO" \
    "$EXPECTED_SKILL_SHA_ORCA_CLI" \
    "$EXPECTED_SKILL_SHA_ORCHESTRATION" \
    "$EXPECTED_SKILL_SHA_RECV_REVIEW" \
    "$EXPECTED_SKILL_SHA_REQ_REVIEW" \
    "$EXPECTED_SKILL_SHA_SEC_AUDIT" \
    "$EXPECTED_SKILL_SHA_SYS_DEBUG" \
    "$EXPECTED_SKILL_SHA_TDD" \
    "$EXPECTED_SKILL_SHA_VERIF" <<'REMOTE_EOF'
set -euo pipefail
export PATH="$HOME/.local/share/mise/shims:$HOME/.local/bin:$HOME/.bun/bin:/usr/local/bin:/usr/bin:/bin:$PATH"
agy_repo="$1"
shift

python3 - "$HOME/.agents/skills" "$@" <<'PY'
import hashlib, pathlib, sys

root = pathlib.Path(sys.argv[1])
if not root.is_dir():
    sys.exit(f"FAIL: missing {root}")

expected = {
    "orca-cli": sys.argv[2],
    "orchestration": sys.argv[3],
    "receiving-code-review": sys.argv[4],
    "requesting-code-review": sys.argv[5],
    "security-audit": sys.argv[6],
    "systematic-debugging": sys.argv[7],
    "test-driven-development": sys.argv[8],
    "verification-before-completion": sys.argv[9],
}
actual_entries = sorted(p.name for p in root.iterdir() if not p.name.startswith("."))
if actual_entries != sorted(expected):
    sys.exit(f"FAIL: ~/.agents/skills set mismatch (expected exact 8): {actual_entries}")

for name, want in expected.items():
    d = root / name
    if not d.is_dir() or d.is_symlink():
        sys.exit(f"FAIL: skill entry must be a real directory: {d}")
    files = sorted(f for f in d.rglob("*") if f.is_file())
    body = "".join(f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.relative_to(d).as_posix()}\n" for f in files)
    got = hashlib.sha256(body.encode("utf-8")).hexdigest()
    if got != want:
        sys.exit(f"FAIL: full-tree sha256 mismatch for {name}: got {got}, want {want}")
PY

want_real="$(readlink -f "$HOME/.agents/skills")"
for d in "$HOME/.claude/skills" "$HOME/.codex/skills" "$HOME/.config/opencode/skills" "$HOME/.pi/agent/skills"; do
  if [ ! -L "$d" ]; then
    echo "FAIL: skill symlink missing or not a symlink: $d" >&2
    exit 1
  fi
  target_real="$(readlink -f "$d")"
  if [ "$target_real" != "$want_real" ]; then
    echo "FAIL: skill symlink mismatch: $d -> $target_real (want $want_real)" >&2
    exit 1
  fi
done

for empty_dir in "$HOME/.gemini/skills" "$HOME/.gemini/antigravity-cli/skills"; do
  if [ -e "$empty_dir" ] || [ -L "$empty_dir" ]; then
    if [ ! -d "$empty_dir" ] || [ -L "$empty_dir" ]; then
      echo "FAIL: unexpected non-directory or symlink at $empty_dir" >&2
      exit 1
    fi
    if [ -n "$(find "$empty_dir" -mindepth 1 -maxdepth 1 -print -quit)" ]; then
      echo "FAIL: $empty_dir must be empty" >&2
      exit 1
    fi
  fi
done

cbm_projects_json="$(codebase-memory-mcp cli --quiet list_projects --detail stats --limit 500 --format json)"
cbm_proj="$(printf '%s\n' "$cbm_projects_json" | jq -r --arg root "$agy_repo" '
  [.projects[] | select(.root_path == $root and (.nodes // 0) > 0 and (.edges // 0) > 0 and (.size_bytes // 0) > 0) | .name]
  | if length == 1 then .[0] else "" end
')"
if [ -z "$cbm_proj" ]; then
  echo "FAIL: codebase-memory-mcp missing unique persisted non-empty graph for $agy_repo" >&2
  exit 1
fi
cbm_status_json="$(codebase-memory-mcp cli --quiet index_status --project "$cbm_proj" --format json)"
printf '%s\n' "$cbm_status_json" | jq -e --arg root "$agy_repo" '
  .status == "ready" and .root_path == $root and (.nodes // 0) > 0 and (.edges // 0) > 0
' >/dev/null

XERJ_DISABLE_FEEDBACK=true xerj autoindex status --url http://127.0.0.1:9200 >/dev/null
REMOTE_EOF
}

gate_wsl_repos_manifest_hygiene_astgrep() {
  require_non_empty WSL_AGY_REPO || return 1
  require_non_empty WSL_ECO_REPO || return 1
  require_non_empty EXPECTED_AGY_HEAD_SHA || return 1
  require_non_empty EXPECTED_MAC_ECO_HEAD_SHA || return 1

  run_wsl_ssh bash -s -- \
    "$WSL_AGY_REPO" \
    "$WSL_ECO_REPO" \
    "$EXPECTED_AGY_HEAD_SHA" \
    "$EXPECTED_MAC_ECO_HEAD_SHA" <<'REMOTE_EOF'
set -euo pipefail
export PATH="$HOME/.local/share/mise/shims:$HOME/.local/bin:$HOME/.bun/bin:/usr/local/bin:/usr/bin:/bin:$PATH"
agy_repo="$1"
eco_repo="$2"
want_agy_sha="$3"
want_eco_sha="$4"

got_agy_sha="$(git -C "$agy_repo" rev-parse HEAD)"
if [ "$got_agy_sha" != "$want_agy_sha" ]; then
  echo "FAIL: WSL agy-sota-convergence HEAD mismatch: got $got_agy_sha, want $want_agy_sha" >&2
  exit 1
fi
got_eco_sha="$(git -C "$eco_repo" rev-parse HEAD)"
if [ "$got_eco_sha" != "$want_eco_sha" ]; then
  echo "FAIL: WSL mac-sota-ecosystem HEAD mismatch: got $got_eco_sha, want $want_eco_sha" >&2
  exit 1
fi

python3 "${agy_repo}/scripts/verify_manifest.py" --verify >/dev/null
python3 "${agy_repo}/scripts/verify_manifest.py" --verify >/dev/null
python3 "${eco_repo}/scripts/sync_mac_manifest.py" --check >/dev/null

hygiene_json="$(python3 "${agy_repo}/scripts/audit_ecosystem_hygiene.py" --json --strict)"
printf '%s\n' "$hygiene_json" | jq -e '
  .summary.status == "PASS"
  and .summary.incomplete_coverage == false
  and .summary.severity_counts.HIGH == 0
  and .security_boundary.secrets_accessed == false
  and .context_manifest_scorecard.global_charter.within_45L_1600c == true
' >/dev/null

(cd "$agy_repo" && ast-grep scan >/dev/null && ast-grep scan --no-ignore hidden >/dev/null)
REMOTE_EOF
}

gate_wsl_agy_check_sh() {
  require_non_empty WSL_AGY_REPO || return 1
  run_wsl_ssh bash -s -- "$WSL_AGY_REPO" <<'REMOTE_EOF'
set -euo pipefail
export PATH="$HOME/.local/share/mise/shims:$HOME/.local/bin:$HOME/.bun/bin:/usr/local/bin:/usr/bin:/bin:$PATH"
agy_repo="$1"
(cd "$agy_repo" && bash scripts/check.sh >/dev/null)
REMOTE_EOF
}

# ---------------------------------------------------------------------------
# Section 5: Windows Control Plane Verification (#35..#36)
# ---------------------------------------------------------------------------
gate_windows_phase3b_receipt_and_desktop() {
  require_non_empty WIN_PHASE3B_RECEIPT_WSL || return 1
  require_non_empty WIN_ORCA_EXE || return 1
  require_non_empty WIN_VHDX_EXT4 || return 1
  require_non_empty WIN_VHDX_SWAP || return 1
  require_non_empty WIN_EXPECTED_DISPLAY || return 1
  require_non_empty WIN_STALE_RUNTIME_ID || return 1

  run_wsl_ssh bash -s -- \
    "$WIN_PHASE3B_RECEIPT_WSL" \
    "$EXPECTED_WIN_PHASE3B_RECEIPT_SHA256" \
    "$WIN_ORCA_EXE" \
    "$WIN_VHDX_EXT4" \
    "$WIN_VHDX_SWAP" \
    "$WIN_EXPECTED_DISPLAY" \
    "$WIN_STALE_RUNTIME_ID" \
    "$ORCA_PORT_WSL_HEADLESS" \
    "$ORCA_PORT_WSL_LEGACY" \
    "$WIN_PWSH_EXE" \
    "$WIN_USERPROFILE_WSL" \
    "$WIN_AGY_REPO" \
    "$EXPECTED_WIN_AGY_HEAD_SHA" \
    "$WIN_PYTHON_EXE" \
    "$WIN_PREK_EXE" \
    "$EXPECTED_WIN_PREK_VER" \
    "$WIN_INTEROP_ROOT" <<'REMOTE_EOF'
set -euo pipefail
export PATH="$HOME/.local/share/mise/shims:$HOME/.local/bin:$HOME/.bun/bin:/usr/local/bin:/usr/bin:/bin:$PATH"
receipt_path="$1"
expected_receipt_sha="$2"
win_orca_exe="$3"
vhdx_ext4="$4"
vhdx_swap="$5"
want_display="$6"
stale_runtime="$7"
headless_port="$8"
legacy_port="$9"
win_pwsh_override="${10}"
win_profile_wsl="${11}"
win_agy_repo="${12}"
expected_win_agy_sha="${13}"
win_python_exe="${14}"
win_prek_exe="${15}"
expected_win_prek_ver="${16}"
win_interop_root="${17}"

# 1. Fail-closed verification of elevated Phase-3B receipt.
if [ ! -f "$receipt_path" ]; then
  echo "FAIL: ABSENT Windows Phase 3b receipt: $receipt_path" >&2
  exit 1
fi
python3 - "$receipt_path" "$expected_receipt_sha" "$win_orca_exe" "$vhdx_ext4" "$vhdx_swap" "$want_display" <<'PY'
import hashlib, json, pathlib, sys

receipt_file, expected_sha, orca_exe, vhdx_ext4, vhdx_swap, want_display = sys.argv[1:7]
raw_bytes = pathlib.Path(receipt_file).read_bytes()
if expected_sha:
    actual_sha = hashlib.sha256(raw_bytes).hexdigest()
    if actual_sha != expected_sha.lower():
        sys.exit(f"FAIL: Phase 3b receipt SHA-256 mismatch: got {actual_sha}, want {expected_sha}")

raw = raw_bytes.decode("utf-8-sig")
data = json.loads(raw)
if not isinstance(data, dict):
    sys.exit("FAIL: Phase 3b receipt root must be a JSON object")

status_val = str(data.get("status", "")).strip().lower()
if data.get("ok") is False or data.get("passed") is False or status_val in {"fail", "failed", "error"}:
    sys.exit("FAIL: Phase 3b receipt reports failure status")

affirmative = (
    data.get("ok") is True
    or data.get("passed") is True
    or status_val in {"pass", "passed", "ok", "success", "succeeded", "complete", "completed"}
)
if not affirmative:
    sys.exit("FAIL: Phase 3b receipt missing affirmative top-level ok/passed/status success marker")

def collect_strings(obj, out):
    if isinstance(obj, str):
        out.append(obj)
    elif isinstance(obj, list):
        for item in obj:
            collect_strings(item, out)
    elif isinstance(obj, dict):
        for k, v in obj.items():
            if k.lower() in {"ok", "passed"} and v is False:
                sys.exit(f"FAIL: Phase 3b receipt nested check {k}=false")
            if k.lower() == "status" and str(v).strip().lower() in {"fail", "failed", "error"}:
                sys.exit(f"FAIL: Phase 3b receipt nested status={v!r}")
            collect_strings(v, out)

strings = []
collect_strings(data, strings)
norm_strings = [s.replace("/", "\\").lower() for s in strings]
joined = "\n".join(norm_strings)

for label, needle in (
    ("target display", want_display.lower()),
    ("Orca.exe path", orca_exe.replace("/", "\\").lower()),
    ("ext4.vhdx Defender exclusion", vhdx_ext4.replace("/", "\\").lower()),
    ("swap.vhdx Defender exclusion", vhdx_swap.replace("/", "\\").lower()),
):
    if needle not in joined:
        sys.exit(f"FAIL: Phase 3b receipt missing attestation for {label} ({needle})")
PY

# 2. Live read-only Windows host desktop, Defender, pairing, agy 18/18 x2, and prek checks.
ps_bin=""
if [ -n "$win_pwsh_override" ]; then
  if [ -x "$win_pwsh_override" ]; then
    ps_bin="$win_pwsh_override"
  else
    echo "FAIL: configured WIN_PWSH_EXE not executable: $win_pwsh_override" >&2
    exit 1
  fi
elif cand="$(command -v pwsh.exe 2>/dev/null)" && [ -x "$cand" ]; then
  ps_bin="$cand"
elif [ -x "${win_interop_root}/Program Files/PowerShell/7/pwsh.exe" ]; then
  ps_bin="${win_interop_root}/Program Files/PowerShell/7/pwsh.exe"
elif [ -n "$win_profile_wsl" ] && [ -x "${win_profile_wsl}/AppData/Local/Microsoft/WindowsApps/pwsh.exe" ]; then
  ps_bin="${win_profile_wsl}/AppData/Local/Microsoft/WindowsApps/pwsh.exe"
elif [ -x "${win_interop_root}/Windows/System32/WindowsPowerShell/v1.0/powershell.exe" ]; then
  ps_bin="${win_interop_root}/Windows/System32/WindowsPowerShell/v1.0/powershell.exe"
else
  echo "FAIL: Windows PowerShell interop binary not found" >&2
  exit 1
fi

run_ps_encoded() {
  local ps_exec="$1"
  local ps_b64
  ps_b64="$(python3 -c 'import base64, sys; print(base64.b64encode(sys.stdin.read().encode("utf-16le")).decode("ascii"))')"
  "$ps_exec" -NoProfile -NonInteractive -EncodedCommand "$ps_b64" < /dev/null
}

(
  export E2E_WIN_ORCA_EXE="$win_orca_exe"
  export E2E_WIN_VHDX_EXT4="$vhdx_ext4"
  export E2E_WIN_VHDX_SWAP="$vhdx_swap"
  export E2E_WIN_STALE_RT="$stale_runtime"
  export E2E_HEADLESS_PORT="$headless_port"
  export E2E_LEGACY_PORT="$legacy_port"
  export E2E_WIN_AGY_REPO="$win_agy_repo"
  export E2E_WIN_AGY_SHA="$expected_win_agy_sha"
  export E2E_WIN_PYTHON_EXE="$win_python_exe"
  export E2E_WIN_PREK_EXE="$win_prek_exe"
  export E2E_WIN_PREK_VER="$expected_win_prek_ver"
  export WSLENV="E2E_WIN_ORCA_EXE:E2E_WIN_VHDX_EXT4:E2E_WIN_VHDX_SWAP:E2E_WIN_STALE_RT:E2E_HEADLESS_PORT:E2E_LEGACY_PORT:E2E_WIN_AGY_REPO:E2E_WIN_AGY_SHA:E2E_WIN_PYTHON_EXE:E2E_WIN_PREK_EXE:E2E_WIN_PREK_VER"
  run_ps_encoded "$ps_bin"
) <<'PS_EOF'
$ErrorActionPreference = "Stop"
$orcaExe = $env:E2E_WIN_ORCA_EXE
$vhdxExt4 = $env:E2E_WIN_VHDX_EXT4
$vhdxSwap = $env:E2E_WIN_VHDX_SWAP
$staleRt = $env:E2E_WIN_STALE_RT
$headlessPort = $env:E2E_HEADLESS_PORT
$legacyPort = $env:E2E_LEGACY_PORT
$winAgyRepo = $env:E2E_WIN_AGY_REPO
$winAgySha = $env:E2E_WIN_AGY_SHA
$winPython = $env:E2E_WIN_PYTHON_EXE
$winPrek = $env:E2E_WIN_PREK_EXE
$winPrekVer = $env:E2E_WIN_PREK_VER

if (-not (Test-Path -LiteralPath $orcaExe)) {
  throw "Orca.exe missing at $orcaExe"
}

# Read-only live witness check (no hardcoded PIDs): verify Orca desktop process is active.
$orcaProcs = @(Get-Process -Name "Orca" -ErrorAction SilentlyContinue | Where-Object { $_.Id -gt 0 })
if ($orcaProcs.Count -lt 1) {
  throw "No live Windows Orca process detected"
}

$legacyLinks = @(
  (Join-Path $env:APPDATA "Microsoft\Windows\Start Menu\Programs\Startup\Orca WSL.lnk"),
  (Join-Path $env:USERPROFILE "Desktop\Orca WSL.lnk"),
  (Join-Path $env:PUBLIC "Desktop\Orca WSL.lnk")
)
foreach ($lnk in $legacyLinks) {
  if (Test-Path -LiteralPath $lnk) {
    throw "Legacy Orca WSL.lnk still present: $lnk"
  }
}

# Cross-check live Defender ExclusionPath when visible (non-admin may return null; receipt above is mandatory).
$mp = Get-MpPreference -ErrorAction SilentlyContinue
if ($null -ne $mp -and $null -ne $mp.ExclusionPath -and $mp.ExclusionPath.Count -gt 0) {
  $normEx = @($mp.ExclusionPath | ForEach-Object { $_.Trim().ToLowerInvariant() })
  foreach ($wantPath in @($vhdxExt4, $vhdxSwap)) {
    if ($normEx -notcontains $wantPath.ToLowerInvariant()) {
      throw "Live Defender ExclusionPath missing $wantPath"
    }
  }
}

# Confirm Windows Orca pairing store dropped stale runtime & :6771 and points to headless :6768.
$orcaCliPath = $null
$orcaCmd = Get-Command orca.exe, orca.cmd, orca -ErrorAction SilentlyContinue | Select-Object -First 1
if ($null -ne $orcaCmd) {
  $orcaCliPath = $orcaCmd.Source
} else {
  $orcaDir = Split-Path -Parent $orcaExe
  foreach ($rel in @("resources\bin\orca.exe", "resources\bin\orca.cmd", "bin\orca.exe")) {
    $candCli = Join-Path $orcaDir $rel
    if (Test-Path -LiteralPath $candCli) {
      $orcaCliPath = $candCli
      break
    }
  }
}
if ([string]::IsNullOrWhiteSpace($orcaCliPath)) {
  throw "Windows orca CLI not found to verify pairing store"
}
$envRaw = & $orcaCliPath environment list --json
if ($LASTEXITCODE -ne 0) {
  throw "Windows orca environment list --json exited $LASTEXITCODE"
}
$envText = ($envRaw -join "`n").Trim()
if ([string]::IsNullOrWhiteSpace($envText)) {
  throw "Windows orca environment list --json returned empty output"
}
$envObj = $envText | ConvertFrom-Json
if (-not $envObj.ok) {
  throw "Windows orca environment list --json ok != true"
}
$foundHeadless = $false
foreach ($e in $envObj.result.environments) {
  if ($e.runtimeId -eq $staleRt) {
    throw "Windows Orca still paired to stale runtimeId $staleRt"
  }
  foreach ($ep in $e.endpoints) {
    if ($ep.endpoint -match (":" + $legacyPort + "($|/)")) {
      throw "Windows Orca still carries legacy :$legacyPort endpoint"
    }
    if ($ep.endpoint -match (":" + $headlessPort + "($|/)")) {
      $foundHeadless = $true
    }
  }
}
if (-not $foundHeadless) {
  throw "Windows Orca environment list missing :$headlessPort endpoint"
}

# Configurable Windows agy-sota-convergence 18/18 x2 parity check.
if (-not [string]::IsNullOrWhiteSpace($winAgyRepo)) {
  $verifyScript = Join-Path $winAgyRepo "scripts\verify_manifest.py"
  if (-not (Test-Path -LiteralPath $verifyScript)) {
    throw "Windows agy-sota-convergence verify_manifest.py missing at $verifyScript"
  }
  if (-not [string]::IsNullOrWhiteSpace($winAgySha)) {
    $gotWinSha = (& git -C $winAgyRepo rev-parse HEAD 2>&1 | Out-String).Trim()
    if ($LASTEXITCODE -ne 0 -or $gotWinSha -ne $winAgySha) {
      throw "Windows agy-sota-convergence HEAD mismatch: got '$gotWinSha', want '$winAgySha'"
    }
  }
  for ($runIdx = 1; $runIdx -le 2; $runIdx++) {
    $out = & $winPython $verifyScript --verify 2>&1
    if ($LASTEXITCODE -ne 0) {
      throw "Windows agy-sota-convergence verify_manifest.py run #$runIdx exited $LASTEXITCODE"
    }
    $outText = ($out -join "`n")
    if ($outText -match "(?i)\[FAIL\]|FAIL=[1-9]") {
      throw "Windows agy-sota-convergence verify_manifest.py run #$runIdx reported failures"
    }
  }
}

# Configurable pinned Windows prek version check.
if (-not [string]::IsNullOrWhiteSpace($winPrekVer)) {
  $prekOut = & $winPrek --version 2>&1
  if ($LASTEXITCODE -ne 0) {
    throw "Windows prek --version exited $LASTEXITCODE"
  }
  $prekFirst = (($prekOut -join "`n").Trim() -split "\r?\n")[0]
  $prekToks = ($prekFirst -split "\s+")
  $actualPrekVer = if ($prekToks.Count -ge 2) { $prekToks[1].Trim() } else { $prekFirst.Trim() }
  if ($actualPrekVer -ne $winPrekVer) {
    throw "Windows prek version mismatch: got '$actualPrekVer', want '$winPrekVer'"
  }
}
PS_EOF
REMOTE_EOF
}

gate_windows_safety_and_tailscale_serve() {
  require_non_empty WIN_PAPER_FARM_TASK || return 1
  require_non_empty WIN_PAPER_FARM_RESILIENT_TASK || return 1
  require_non_empty WIN_KEEPUP_TASK || return 1
  require_non_empty WIN_CUTOVER_TASK || return 1

  run_wsl_ssh bash -s -- \
    "$WIN_PAPER_FARM_TASK" \
    "$WIN_PAPER_FARM_OPERATIONAL_HOLD_REASON" \
    "$WIN_PAPER_FARM_RESILIENT_TASK" \
    "$WIN_KEEPUP_TASK" \
    "$WIN_CUTOVER_TASK" \
    "$ORCA_PORT_WSL_HEADLESS" \
    "$ORCA_PORT_WSL_LEGACY" \
    "$WIN_PWSH_EXE" \
    "$WIN_USERPROFILE_WSL" \
    "$WIN_INTEROP_ROOT" \
    "$WIN_TAILSCALE_EXE" \
    "$EXPECTED_TS_SERVE_TCP_COUNT" \
    "$EXPECTED_TS_SERVE_WEB_COUNT" \
    "$EXPECTED_TS_SERVE_SHA256" <<'REMOTE_EOF'
set -euo pipefail
export PATH="$HOME/.local/share/mise/shims:$HOME/.local/bin:$HOME/.bun/bin:/usr/local/bin:/usr/bin:/bin:$PATH"
paper_farm_task="$1"
paper_farm_hold_reason="$2"
resilient_task="$3"
keepup_task="$4"
cutover_task="$5"
headless_port="$6"
legacy_port="$7"
win_pwsh_override="$8"
win_profile_wsl="$9"
win_interop_root="${10}"
win_ts_override="${11}"
want_ts_tcp_count="${12}"
want_ts_web_count="${13}"
want_ts_sha256="${14}"

ps_bin=""
if [ -n "$win_pwsh_override" ]; then
  if [ -x "$win_pwsh_override" ]; then
    ps_bin="$win_pwsh_override"
  else
    echo "FAIL: configured WIN_PWSH_EXE not executable: $win_pwsh_override" >&2
    exit 1
  fi
elif cand="$(command -v pwsh.exe 2>/dev/null)" && [ -x "$cand" ]; then
  ps_bin="$cand"
elif [ -x "${win_interop_root}/Program Files/PowerShell/7/pwsh.exe" ]; then
  ps_bin="${win_interop_root}/Program Files/PowerShell/7/pwsh.exe"
elif [ -n "$win_profile_wsl" ] && [ -x "${win_profile_wsl}/AppData/Local/Microsoft/WindowsApps/pwsh.exe" ]; then
  ps_bin="${win_profile_wsl}/AppData/Local/Microsoft/WindowsApps/pwsh.exe"
elif [ -x "${win_interop_root}/Windows/System32/WindowsPowerShell/v1.0/powershell.exe" ]; then
  ps_bin="${win_interop_root}/Windows/System32/WindowsPowerShell/v1.0/powershell.exe"
else
  echo "FAIL: Windows PowerShell interop binary not found" >&2
  exit 1
fi

run_ps_encoded() {
  local ps_exec="$1"
  local ps_b64
  ps_b64="$(python3 -c 'import base64, sys; print(base64.b64encode(sys.stdin.read().encode("utf-16le")).decode("ascii"))')"
  "$ps_exec" -NoProfile -NonInteractive -EncodedCommand "$ps_b64" < /dev/null
}

ps_rc=0
(
  export E2E_PAPER_FARM_TASK="$paper_farm_task"
  export E2E_PAPER_FARM_HOLD_REASON="$paper_farm_hold_reason"
  export E2E_RESILIENT_TASK="$resilient_task"
  export E2E_KEEPUP_TASK="$keepup_task"
  export E2E_CUTOVER_TASK="$cutover_task"
  export WSLENV="E2E_PAPER_FARM_TASK:E2E_PAPER_FARM_HOLD_REASON:E2E_RESILIENT_TASK:E2E_KEEPUP_TASK:E2E_CUTOVER_TASK"
  run_ps_encoded "$ps_bin"
) <<'PS_EOF' || ps_rc=$?
$ErrorActionPreference = "Stop"
$paperTask = $env:E2E_PAPER_FARM_TASK.TrimStart("\")
$holdReason = $env:E2E_PAPER_FARM_HOLD_REASON
$resilientTask = $env:E2E_RESILIENT_TASK.TrimStart("\")
$keepupTask = $env:E2E_KEEPUP_TASK.TrimStart("\")
$cutoverTask = $env:E2E_CUTOVER_TASK.TrimStart("\")
$paperFarmHold = $false

function Test-IsAccessDeniedError {
  param($ErrRecord)
  $msg = "$($ErrRecord.Exception.Message) $($ErrRecord.FullyQualifiedErrorId)"
  return ($msg -match "Access is denied|UnauthorizedAccess|PermissionDenied|0x80070005")
}

function Test-IsSchtasksNotFound {
  param([string]$Text)
  if ([string]::IsNullOrWhiteSpace($Text)) {
    return $false
  }
  if ($Text -match "Access is denied|UnauthorizedAccess|PermissionDenied|0x80070005|RPC server is unavailable|service is not running|service cannot be started|not available|unavailable|not recognized|command not found|cannot execute|timed out|subsystem|Class not registered") {
    return $false
  }
  return ($Text -match "cannot find the (file|path) specified|task.*(does not exist|not found)|does not exist|TaskNotFound|ObjectNotFound|No MSFT_ScheduledTask|0x80070002|0x80070003")
}

function Get-SchtasksStatus {
  param([string]$TaskFullName)
  $prevEap = $ErrorActionPreference
  $ErrorActionPreference = "Continue"
  try {
    $global:LASTEXITCODE = 0
    $out = & schtasks.exe /Query /TN $TaskFullName /FO LIST 2>&1
    $rc = if ($null -eq $LASTEXITCODE) { 1 } else { [int]$LASTEXITCODE }
  } catch {
    $ErrorActionPreference = $prevEap
    return @{ Found = $false; ConfirmedNotFound = $false; Rc = 1; Text = "$($_.Exception.Message)"; Status = "" }
  }
  $ErrorActionPreference = $prevEap
  $lines = @($out | ForEach-Object { "$_" })
  $text = ($lines -join "`n")
  if ($rc -ne 0) {
    $confirmedNotFound = Test-IsSchtasksNotFound $text
    return @{ Found = $false; ConfirmedNotFound = $confirmedNotFound; Rc = $rc; Text = $text; Status = "" }
  }
  $status = ""
  foreach ($ln in $lines) {
    if ($ln -match "^\s*Status:\s*(.+?)\s*$") {
      $status = $Matches[1].Trim()
      break
    }
  }
  return @{ Found = $true; ConfirmedNotFound = $false; Rc = 0; Text = $text; Status = $status }
}

# 1a. \Noesis Paper Farm Observation default contract: Ready or Running (Settings.Enabled=true) = [PASS].
#     Disabled (Settings.Enabled=false) without WIN_PAPER_FARM_OPERATIONAL_HOLD_REASON = [FAIL] #36.
#     Disabled with explicit WIN_PAPER_FARM_OPERATIONAL_HOLD_REASON records [HOLD] #36 (never [PASS]).
$pfState = $null
$pfEnabled = $null
try {
  $pf = Get-ScheduledTask -TaskPath "\" -TaskName $paperTask -ErrorAction Stop
  $pfState = [string]$pf.State
  $pfEnabled = [bool]$pf.Settings.Enabled
} catch {
  if (Test-IsAccessDeniedError $_) {
    $q = Get-SchtasksStatus "\$paperTask"
    if (-not $q.Found -or [string]::IsNullOrWhiteSpace($q.Status)) {
      throw "schtasks fallback failed for \$paperTask (rc=$($q.Rc)): $($q.Text)"
    }
    $pfState = $q.Status
    $pfEnabled = ($q.Status -ne "Disabled")
  } else {
    throw
  }
}
if (($pfState -eq "Ready" -or $pfState -eq "Running") -and $pfEnabled -eq $true) {
  $paperFarmHold = $false
} elseif ($pfState -eq "Disabled" -and $pfEnabled -eq $false -and -not [string]::IsNullOrWhiteSpace($holdReason)) {
  $paperFarmHold = $true
  [Console]::Error.WriteLine("  [HOLD] Paper farm task \$paperTask is Disabled under documented operational hold: $holdReason")
} else {
  throw "Paper farm task \$paperTask must be Ready or Running (Settings.Enabled=true), or Disabled with non-empty WIN_PAPER_FARM_OPERATIONAL_HOLD_REASON; found state=$pfState enabled=$pfEnabled"
}

# 1b. \Noesis-Paper-Farm-Observe-Resilient MUST be ABSENT (confirmed task-not-found; fail closed on access denied or unavailable subsystem).
$resQ = Get-SchtasksStatus "\$resilientTask"
if ($resQ.Found) {
  throw "Legacy resilient paper farm task \$resilientTask must be absent, found Status=$($resQ.Status)"
}
if ($resQ.Rc -eq 0) {
  throw "schtasks unexpectedly exited 0 for \$resilientTask (expected non-zero / absent)"
}
if (-not $resQ.ConfirmedNotFound) {
  throw "Unable to confirm absence of \$resilientTask (rc=$($resQ.Rc); inaccessible or indeterminate task-query result): $($resQ.Text)"
}

# 1c. \Noesis Orca Mesh Keep-Up MUST be Disabled (Settings.Enabled=false).
$kuState = $null
$kuEnabled = $null
try {
  $ku = Get-ScheduledTask -TaskPath "\" -TaskName $keepupTask -ErrorAction Stop
  $kuState = [string]$ku.State
  $kuEnabled = [bool]$ku.Settings.Enabled
} catch {
  if (Test-IsAccessDeniedError $_) {
    $q = Get-SchtasksStatus "\$keepupTask"
    if (-not $q.Found -or [string]::IsNullOrWhiteSpace($q.Status)) {
      throw "schtasks fallback failed for \$keepupTask (rc=$($q.Rc)): $($q.Text)"
    }
    $kuState = $q.Status
    $kuEnabled = ($q.Status -ne "Disabled")
  } else {
    throw
  }
}
if ($kuState -ne "Disabled" -or $kuEnabled -ne $false) {
  throw "Keep-Up task \$keepupTask must be Disabled (Settings.Enabled=false); found state=$kuState enabled=$kuEnabled"
}

# 1d. \SOTA-WSL2-Cutover MUST be Ready with triggers_enabled=0.
$cutState = $null
$cutTriggersEnabled = $null
try {
  $ct = Get-ScheduledTask -TaskPath "\" -TaskName $cutoverTask -ErrorAction Stop
  $cutState = [string]$ct.State
  $cutTriggersEnabled = @($ct.Triggers | Where-Object { $null -ne $_ -and $_.Enabled -eq $true }).Count
} catch {
  if (Test-IsAccessDeniedError $_) {
    $q = Get-SchtasksStatus "\$cutoverTask"
    if (-not $q.Found -or [string]::IsNullOrWhiteSpace($q.Status)) {
      throw "schtasks fallback failed for \$cutoverTask (rc=$($q.Rc)): $($q.Text)"
    }
    $cutState = $q.Status
    $xmlRaw = & schtasks.exe /Query /TN "\$cutoverTask" /XML 2>&1
    if ($LASTEXITCODE -ne 0) {
      throw "schtasks /XML fallback failed for \$cutoverTask"
    }
    [xml]$taskXml = ($xmlRaw -join "`n")
    $enabledNodes = 0
    if ($null -ne $taskXml.Task.Triggers) {
      foreach ($child in $taskXml.Task.Triggers.ChildNodes) {
        if ($child.NodeType -eq "Element") {
          $enNode = $child.SelectSingleNode("*[local-name()='Enabled']")
          if ($null -eq $enNode -or $enNode.InnerText.Trim().ToLowerInvariant() -ne "false") {
            $enabledNodes++
          }
        }
      }
    }
    $cutTriggersEnabled = $enabledNodes
  } else {
    throw
  }
}
if ($cutState -ne "Ready" -or $cutTriggersEnabled -ne 0) {
  throw "Cutover task \$cutoverTask must be Ready with triggers_enabled=0; found state=$cutState triggers_enabled=$cutTriggersEnabled"
}

# 1e. Zero unprotected SMB shares (CIM first; fail-closed read-only net.exe share fallback when non-elevated).
$defaultSharePattern = "^(ADMIN\$|IPC\$|print\$|FAX\$|[A-Za-z]\$)$"
$smbCimChecked = $false
try {
  $shares = Get-SmbShare -ErrorAction Stop | Where-Object { $_.Name -notmatch $defaultSharePattern }
  foreach ($sh in $shares) {
    $acl = Get-SmbShareAccess -Name $sh.Name -ErrorAction Stop
    $open = $acl | Where-Object {
      $_.AccessControlType -eq "Allow" -and $_.AccountName -match "^(Everyone|BUILTIN\\Guests|NT AUTHORITY\\ANONYMOUS LOGON)$"
    }
    if ($open) {
      throw "Unprotected SMB share detected: $($sh.Name)"
    }
  }
  $smbCimChecked = $true
} catch {
  if (-not (Test-IsAccessDeniedError $_)) {
    throw
  }
}

if (-not $smbCimChecked) {
  $netRaw = & net.exe share 2>&1
  if ($LASTEXITCODE -ne 0) {
    throw "net.exe share fallback failed (rc=$LASTEXITCODE): $($netRaw -join ' ')"
  }
  $inTable = $false
  $allShares = @()
  foreach ($ln in $netRaw) {
    if ($ln -match "^-{5,}\s*$") {
      $inTable = $true
      continue
    }
    if (-not $inTable) { continue }
    if ($ln -match "^The command completed successfully") { break }
    if ([string]::IsNullOrWhiteSpace($ln)) { continue }
    if ($ln -match "^(\S+)") {
      $allShares += $Matches[1]
    }
  }
  if ($allShares.Count -lt 1) {
    throw "net.exe share fallback parsed 0 shares; failing closed"
  }
  $userShares = @($allShares | Where-Object { $_ -notmatch $defaultSharePattern })
  if ($userShares.Count -gt 0) {
    throw "Non-default SMB share(s) present while non-elevated (cannot verify ACLs; failing closed): $($userShares -join ', ')"
  }
}

if ($paperFarmHold) {
  exit 44
}
PS_EOF

if [ "$ps_rc" -ne 0 ] && [ "$ps_rc" -ne 44 ]; then
  exit 1
fi

# 2. Structured tailscale.exe serve status --json verification:
#    AllowFunnel=null (0 Funnel), :6768 -> 127.0.0.1:6768 present, :6771 absent, 0 broker ports,
#    and optional configurable Serve parity checks (TCP count, Web count, canonical SHA-256).
ts_bin=""
if [ -n "$win_ts_override" ]; then
  if [ -x "$win_ts_override" ]; then
    ts_bin="$win_ts_override"
  else
    echo "FAIL: configured WIN_TAILSCALE_EXE not executable: $win_ts_override" >&2
    exit 1
  fi
elif [ -x "${win_interop_root}/Program Files/Tailscale/tailscale.exe" ]; then
  ts_bin="${win_interop_root}/Program Files/Tailscale/tailscale.exe"
elif ts_found="$(command -v tailscale.exe 2>/dev/null)" && [ -x "$ts_found" ]; then
  ts_bin="$ts_found"
elif ts_found="$(command -v tailscale 2>/dev/null)" && [ -x "$ts_found" ]; then
  ts_bin="$ts_found"
fi
if [ -z "$ts_bin" ] || [ ! -x "$ts_bin" ]; then
  echo "FAIL: tailscale CLI not found on Windows interop or WSL" >&2
  exit 1
fi

ts_serve_json="$("$ts_bin" serve status --json < /dev/null | tr -d '\r')"
python3 - "$ts_serve_json" "$headless_port" "$legacy_port" "$want_ts_tcp_count" "$want_ts_web_count" "$want_ts_sha256" <<'PY'
import hashlib
import json
import re
import sys

raw, headless_port, legacy_port, want_tcp_raw, want_web_raw, want_sha = sys.argv[1:7]
if not raw.strip():
    sys.exit("FAIL: tailscale serve status --json returned empty output")
try:
    data = json.loads(raw)
except json.JSONDecodeError as exc:
    sys.exit(f"FAIL: tailscale serve status --json invalid JSON: {exc}")
if not isinstance(data, dict):
    sys.exit("FAIL: tailscale serve status --json root must be a JSON object")

# AllowFunnel must be null, absent, or strictly 0 truthy entries.
allow_funnel = data.get("AllowFunnel")
if allow_funnel is not None:
    if isinstance(allow_funnel, dict):
        enabled_funnels = [k for k, v in allow_funnel.items() if bool(v)]
        if enabled_funnels:
            sys.exit(f"FAIL: Tailscale Funnel enabled on {enabled_funnels} (must be 0 Funnel)")
    elif bool(allow_funnel):
        sys.exit(f"FAIL: Tailscale AllowFunnel non-null/truthy: {allow_funnel!r}")

tcp_map = data.get("TCP") or {}
web_map = data.get("Web") or {}
if not isinstance(tcp_map, dict) or not isinstance(web_map, dict):
    sys.exit("FAIL: tailscale serve status --json TCP/Web must be JSON objects")

# Verify :6768 -> 127.0.0.1:6768 TCP forward present.
headless_entry = tcp_map.get(str(headless_port))
if not isinstance(headless_entry, dict):
    sys.exit(f"FAIL: tailscale serve status --json missing TCP:{headless_port}")
tcp_fwd = str(headless_entry.get("TCPForward", "")).strip()
if tcp_fwd not in {f"127.0.0.1:{headless_port}", f"tcp://127.0.0.1:{headless_port}"}:
    sys.exit(
        f"FAIL: tailscale serve TCP:{headless_port} forward={tcp_fwd!r} (want 127.0.0.1:{headless_port})"
    )

# Verify :6771 absent and 0 forbidden broker/CDP ports exposed anywhere in TCP or Web.
forbidden_ports = {str(legacy_port), "4001", "4002", "7496", "7497", "8796", "8798", "9223"}
for tcp_port, tcp_cfg in tcp_map.items():
    if str(tcp_port) in forbidden_ports:
        sys.exit(f"FAIL: forbidden/legacy TCP port :{tcp_port} present in tailscale serve status")
    fwd_str = json.dumps(tcp_cfg)
    for bad in forbidden_ports:
        if re.search(rf":{re.escape(bad)}\b", fwd_str):
            sys.exit(f"FAIL: forbidden/legacy port :{bad} referenced in TCP forward {tcp_port}")

for web_hostport, web_cfg in web_map.items():
    for bad in forbidden_ports:
        if re.search(rf":{re.escape(bad)}\b", str(web_hostport)) or re.search(rf":{re.escape(bad)}\b", json.dumps(web_cfg)):
            sys.exit(f"FAIL: forbidden/legacy port :{bad} present in tailscale serve Web route {web_hostport}")

if want_tcp_raw:
    want_tcp = int(want_tcp_raw)
    if len(tcp_map) != want_tcp:
        sys.exit(f"FAIL: tailscale serve TCP count={len(tcp_map)} != expected {want_tcp}")

if want_web_raw:
    want_web = int(want_web_raw)
    if len(web_map) != want_web:
        sys.exit(f"FAIL: tailscale serve Web count={len(web_map)} != expected {want_web}")

if want_sha:
    actual_sha = hashlib.sha256(
        json.dumps(data, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    if actual_sha != want_sha.lower():
        sys.exit(f"FAIL: tailscale serve canonical SHA-256={actual_sha} != expected {want_sha}")
PY
if [ "$ps_rc" -eq 44 ]; then
  exit 44
fi
REMOTE_EOF
}

# ---------------------------------------------------------------------------
# Section 6 (Opt-In --with-live-smoke): Post-Cutover PR & Live Runtime Smoke (#37)
# ---------------------------------------------------------------------------
gate_live_smoke_pr237_and_runtimes() {
  require_non_empty NOESIS_GITHUB_REPO || return 1
  require_non_empty NOESIS_CUTOVER_PR || return 1
  require_non_empty ORCA_ENV_NOESIS || return 1

  if ! command -v gh >/dev/null 2>&1; then
    printf '  [DETAIL] gh CLI required for --with-live-smoke PR #%s merge check\n' "$NOESIS_CUTOVER_PR" >&2
    return 1
  fi
  local pr_json
  pr_json="$(gh pr view "$NOESIS_CUTOVER_PR" --repo "$NOESIS_GITHUB_REPO" --json state,mergedAt)" || return 1
  if ! printf '%s\n' "$pr_json" | jq -e '.state == "MERGED" and (.mergedAt != null)' >/dev/null; then
    printf '  [DETAIL] %s#%s is not MERGED yet\n' "$NOESIS_GITHUB_REPO" "$NOESIS_CUTOVER_PR" >&2
    return 1
  fi

  local wsl_agents
  wsl_agents="$(orca --environment "$ORCA_ENV_NOESIS" agent installed --json)" || return 1
  if ! printf '%s\n' "$wsl_agents" | jq -e '
    .ok == true
    and (([.result.agents[].id] | sort) == ["antigravity","claude","claude-agent-teams","codex","opencode","pi"])
  ' >/dev/null; then
    printf '  [DETAIL] Mac->noesis:6768 agent installed check failed\n' >&2
    return 1
  fi

  local wsl_repos
  wsl_repos="$(orca --environment "$ORCA_ENV_NOESIS" repo list --json)" || return 1
  if ! printf '%s\n' "$wsl_repos" | jq -e '.ok == true' >/dev/null; then
    printf '  [DETAIL] Mac->noesis:6768 repo list --json failed\n' >&2
    return 1
  fi
  return 0
}

main() {
  parse_args "$@"

  if [[ "$FIXTURE_MODE" -eq 1 ]]; then
    printf '=== FIXTURE MODE — NOT LIVE ACCEPTANCE EVIDENCE ===\n'
  fi

  # Separate early Mac-listener-only mode (preserves exact 3 early listener checks without altering full 37-gate run)
  if [[ "$MAC_LISTENER_ONLY" -eq 1 ]]; then
    printf '=== Mac Listener Acceptance Verification (Read-Only Tailscale IPv4 :%s + Paired Peer) ===\n' "$MAC_ORCA_PORT"
    check_gate 1 "mac_prerequisites_and_mirror_spec_sha256" gate_mac_prerequisites
    check_gate 5 "mac_broker_ports_zero" gate_mac_broker_ports_zero
    check_gate 6 "mac_tailscale_6768_listener_and_peer" gate_mac_tailscale_6768_listener_and_peer
    local listener_total=$((PASS + HOLD + FAIL + SKIP))
    printf '=== E2E Gate Summary: PASS=%d HOLD=%d FAIL=%d SKIP=%d TOTAL=%d ===\n' "$PASS" "$HOLD" "$FAIL" "$SKIP" "$listener_total"
    if [[ "$FIXTURE_MODE" -eq 1 ]]; then
      printf 'FIXTURE_MODE=1 (NOT LIVE ACCEPTANCE EVIDENCE)\n'
    fi
    if [[ "$FAIL" -gt 0 ]]; then
      return 1
    elif [[ "$HOLD" -gt 0 ]]; then
      return 4
    elif [[ "$FIXTURE_MODE" -eq 1 ]]; then
      return 3
    fi
    return 0
  fi

  if [[ "$MAC_ONLY" -eq 1 ]]; then
    printf '=== 37-Gate Cross-Plane E2E Verification (Mac-Only Opt-In Mode) ===\n'
  else
    printf '=== 37-Gate Cross-Plane E2E Verification (Full 3-Plane Fail-Closed: Mac + WSL SSH :%s + Windows) ===\n' "$WSL_SSH_PORT"
  fi

  # Section 0: Preflight (#01)
  check_gate 1 "mac_prerequisites_and_mirror_spec_sha256" gate_mac_prerequisites

  # Section 1: Tailnet Port Cutover, Mac Tailscale :6768 Listener & Broker Invariant (#02..#06)
  check_gate 2 "port_6768_open" gate_port_6768_open
  check_gate 3 "port_6770_open" gate_port_6770_open
  check_gate 4 "port_6771_closed_gated_on_6768_and_6770" gate_port_6771_closed_gated
  check_gate 5 "mac_broker_ports_zero" gate_mac_broker_ports_zero
  check_gate 6 "mac_tailscale_6768_listener_and_peer" gate_mac_tailscale_6768_listener_and_peer

  # Section 2: 3-Plane Orca Fleet, Environments & Single-Automation-Host (#07..#12)
  check_gate 7 "mac_orca_environments_consolidated" gate_mac_orca_environments_consolidated
  check_gate 8 "orca_status_ready_all_3_planes" gate_orca_status_ready_all_3_planes
  check_gate 9 "noesis_wsl_bots_reachable" gate_noesis_wsl_bots_reachable
  check_gate 10 "noesis_6_ssot_runtimes_via_mac" gate_noesis_6_ssot_runtimes
  check_gate 11 "windows_orca_zero_bots_option_a" gate_windows_orca_zero_bots_option_a
  check_gate 12 "single_automation_host_invariant" gate_single_automation_host_invariant

  # Section 3: Mac Layer-A Canonical SOTA Gates (#13..#20)
  check_gate 13 "mac_6_ssot_runtimes" gate_mac_6_ssot_runtimes
  check_gate 14 "mac_agy_manifest_18_of_18_x2" gate_mac_agy_manifest_18_of_18_x2
  check_gate 15 "mac_agy_hygiene_strict" gate_mac_agy_hygiene_strict
  check_gate 16 "mac_agy_check_sh_15_of_15" gate_mac_agy_check_sh_15_of_15
  check_gate 17 "mac_ecosystem_head_and_parity" gate_mac_ecosystem_head_and_parity
  check_gate 18 "mac_ecosystem_just_doctor" gate_mac_ecosystem_just_doctor
  check_gate 19 "mac_ecosystem_clean_install_layers" gate_mac_ecosystem_clean_install_layers
  check_gate 20 "mac_direct_sdk_wsl_evidence_and_omniroute_retired" gate_mac_direct_sdk_wsl_evidence_and_omniroute_retired

  # Section 4 & 5: Remote WSL2 + Windows Control Plane Verification (#21..#36, default FAIL-CLOSED)
  if [[ "$MAC_ONLY" -eq 0 ]]; then
    check_gate 21 "wsl_ssh_2222_connectivity" gate_wsl_ssh_2222_connectivity
    check_gate 22 "wsl_to_mac_tailscale_6768_peer_reachable" gate_wsl_to_mac_tailscale_6768_peer_reachable
    check_gate 23 "wsl_l_minus_1_hardware_cpu_ram_tmp_bbr" gate_wsl_hardware_kernel_tmp_bbr
    check_gate 24 "wsl_l0_ext4_and_remote_doctor_11_of_11" gate_wsl_ext4_and_remote_doctor_11_of_11
    check_gate 25 "wsl_l0_systemd_orca_serve_supervisor_listeners" gate_wsl_systemd_and_listeners
    check_gate 26 "wsl_sota_oom_zram_cgroup_and_ollama_caps" gate_wsl_sota_oom_zram_cgroup_and_ollama_caps
    check_gate 27 "wsl_direct_sdk_key_attribution_meter_and_omniroute_retired" gate_wsl_direct_sdk_key_attribution_meter_and_omniroute_retired
    check_gate 28 "wsl_l1_ollama_embedding_only_and_clean_path" gate_wsl_ollama_embedding_only
    check_gate 29 "wsl_l2_l3_runtimes_wrappers_codex_config" gate_wsl_runtimes_wrappers_codex
    check_gate 30 "wsl_l8_pinned_security_scanners_and_tools" gate_wsl_l8_tool_pins
    check_gate 31 "wsl_l5_plugins_7_of_7_and_zero_excluded" gate_wsl_l5_plugins_7_of_7
    check_gate 32 "wsl_l7_skills_8_of_8_symlinks_and_memory" gate_wsl_l7_skills_and_memory
    check_gate 33 "wsl_meta_l6_repos_manifest_hygiene_astgrep" gate_wsl_repos_manifest_hygiene_astgrep
    check_gate 34 "wsl_l10_agy_check_sh" gate_wsl_agy_check_sh
    check_gate 35 "windows_phase3b_receipt_display_defender_vhdx" gate_windows_phase3b_receipt_and_desktop
    check_gate 36 "windows_safety_paper_farm_keepup_shares_tailscale" gate_windows_safety_and_tailscale_serve
  else
    skip_gate 21 "wsl_ssh_2222_connectivity" "--mac-only explicitly requested"
    skip_gate 22 "wsl_to_mac_tailscale_6768_peer_reachable" "--mac-only explicitly requested"
    skip_gate 23 "wsl_l_minus_1_hardware_cpu_ram_tmp_bbr" "--mac-only explicitly requested"
    skip_gate 24 "wsl_l0_ext4_and_remote_doctor_11_of_11" "--mac-only explicitly requested"
    skip_gate 25 "wsl_l0_systemd_orca_serve_supervisor_listeners" "--mac-only explicitly requested"
    skip_gate 26 "wsl_sota_oom_zram_cgroup_and_ollama_caps" "--mac-only explicitly requested"
    skip_gate 27 "wsl_direct_sdk_key_attribution_meter_and_omniroute_retired" "--mac-only explicitly requested"
    skip_gate 28 "wsl_l1_ollama_embedding_only_and_clean_path" "--mac-only explicitly requested"
    skip_gate 29 "wsl_l2_l3_runtimes_wrappers_codex_config" "--mac-only explicitly requested"
    skip_gate 30 "wsl_l8_pinned_security_scanners_and_tools" "--mac-only explicitly requested"
    skip_gate 31 "wsl_l5_plugins_7_of_7_and_zero_excluded" "--mac-only explicitly requested"
    skip_gate 32 "wsl_l7_skills_8_of_8_symlinks_and_memory" "--mac-only explicitly requested"
    skip_gate 33 "wsl_meta_l6_repos_manifest_hygiene_astgrep" "--mac-only explicitly requested"
    skip_gate 34 "wsl_l10_agy_check_sh" "--mac-only explicitly requested"
    skip_gate 35 "windows_phase3b_receipt_display_defender_vhdx" "--mac-only explicitly requested"
    skip_gate 36 "windows_safety_paper_farm_keepup_shares_tailscale" "--mac-only explicitly requested"
  fi

  # Section 6: Opt-in post-cutover live smoke (#37)
  if [[ "$WITH_LIVE_SMOKE" -eq 1 ]]; then
    check_gate 37 "live_smoke_pr237_and_mac_to_6768" gate_live_smoke_pr237_and_runtimes
  else
    skip_gate 37 "live_smoke_pr237_and_mac_to_6768" "opt-in via --with-live-smoke"
  fi

  local total=$((PASS + HOLD + FAIL + SKIP))
  printf '=== E2E Gate Summary: PASS=%d HOLD=%d FAIL=%d SKIP=%d TOTAL=%d ===\n' "$PASS" "$HOLD" "$FAIL" "$SKIP" "$total"
  if [[ "$FIXTURE_MODE" -eq 1 ]]; then
    printf 'FIXTURE_MODE=1 (NOT LIVE ACCEPTANCE EVIDENCE)\n'
  fi
  if [[ "$FAIL" -gt 0 || "$total" -ne "${#CANONICAL_GATE_IDS[@]}" ]]; then
    return 1
  elif [[ "$HOLD" -gt 0 ]]; then
    return 4
  elif [[ "$FIXTURE_MODE" -eq 1 ]]; then
    return 3
  fi
  return 0
}

main "$@"
