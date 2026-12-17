# Banked API Keys & Off-Hot-Path SOTA Framework Runbook (`noesis`)

**Scope:** Zero-plaintext banked API key scaffolding (`jdx/fnox` + `age`) for off-hot-path SOTA frameworks (`Promptfoo`, `Inspect AI`, `DSPy/GEPA`, `Pydantic AI`, `DBOS`, `evals/edgar_catalyst_workflow.py`) while strictly preserving first-party OAuth for interactive CLIs, zero LLM calls on the trading hot path, and immutable `src/tier0_sota/risk.py`.

---

## 1. Three-Lane Auth & Routing Split (`LLM_HARNESS_MANIFEST.json`)

| Lane | Workload | Auth & Transport | Non-Negotiable Guardrails |
| :--- | :--- | :--- | :--- |
| **Lane 1 — Interactive First-Party OAuth** | Interactive `Antigravity`, `Claude Code`, `Codex`, `Gemini CLI`, `OpenCode`, `Pi` | **Native first-party OAuth login preserved** | `native_login_preserved: true`, `zero_global_api_key_override: true`, `never_override_interactive_cli: true`, **OAuth strictly off any gateway (`interactive_oauth_admitted: false`, fail-closed `exit=3`)** |
| **Lane 2 — Programmatic Off-Hot-Path SOTA Frameworks** | `Promptfoo`, `Inspect AI`, `DSPy/GEPA`, `Pydantic AI`, `DBOS`, `evals/edgar_catalyst_workflow.py` | `fnox exec --profile banked_api --no-defaults -- <cmd>` + **seamless `direct` ↔ `omniroute-direct` switch** (`BANKED_API_TRANSPORT`, official SDKs `anthropic`, `openai`, `google-genai` OR loopback `http://127.0.0.1:20128`) | Allowed providers: `["anthropic", "openai", "google"]`; quality-first frontier default `gemini-4-neon` (via `TIER0_EDGAR_CATALYST_MODEL` / `TIER0_PROMPTFOO_MODEL`), high-throughput `gemini-4-hydrogen` (requires PR `#429` `evals/decimal_meter.py` pricing/bounds + explicit `--config evals/promptfoo_live/promptfooconfig.live.hydrogen.yaml` until a post-`#429` follow-up maps `DEFAULT_GOOGLE_LIVE_CONFIGS_BY_MODEL`), and `gemini-embedding-2` strictly for embedding/clustering workloads (retired Gemini 3.x models prohibited on new runs); API-key-only on OmniRoute (`OMNIROUTE_EMERGENCY_FALLBACK=false`, loopback `127.0.0.1`, zero `combo/*`); single WSL2 funded SQLite ledger (`funding.sqlite3`) + configurable UTC monthly pool cap (`TIER0_BANKED_API_POOL_MONTHLY_CAP_USD=200.00` frontier / `$25.00` standard default, `80%` non-blocking soft rotation alert, `$20.00/day` runaway-loop breaker) |
| **Lane 3 — Zero-LLM Trading Hot Path** | Scanner, `NautilusTrader v2` engine, Paper Farm, `risk.py` | **Deterministic code only (`0` LLM API calls)** | `src/tier0_sota/risk.py` SHA-256 `ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847` immutable; `LIVE_EXECUTION_ENABLED=false` |

### OmniRoute Seamless Banked-API Switch (`127.0.0.1:20128`)

- **Admitted for Banked API Keys Only (Owner Policy):** Loopback OmniRoute (`http://127.0.0.1:20128`, `binding=omniroute-direct`) is **admitted for Lane-2 `banked_api` workloads** (`local_automation_router.banked_api_keys_admitted: true`, `api_key_only: true`, `combo_routing_permitted: false`, `OMNIROUTE_EMERGENCY_FALLBACK=false`).
- **Native Interactive OAuth Preserved (`interactive_oauth_admitted: false`):** Consumer OAuth logins for `Antigravity`, `Claude Code`, `Codex`, `Gemini CLI`, `OpenCode`, and `Pi` remain **100% native first-party login** (`native_login_preserved: true`, `oauth_off_gateway_required: true`). `dispatch_route.py gateway --binding omniroute-direct --candidate interactive-oauth` stays fail-closed (`exit=3` `{"decision": "hold"}`).
- **Seamless `direct` ↔ `omniroute-direct` Switch (`BANKED_API_TRANSPORT`):** Banked workloads default to `BANKED_API_TRANSPORT=direct` (official SDKs `anthropic`, `openai`, `google-genai`) with quality-first frontier chat/reasoning defaults (`TIER0_EDGAR_CATALYST_MODEL=gemini-4-neon`, `TIER0_PROMPTFOO_MODEL=gemini-4-neon`) and per-call Decimal spend metering (`evals/decimal_meter.py`). High-throughput `gemini-4-hydrogen` requires PR `#429` (`evals/decimal_meter.py` pricing and thinking-token bounds) plus explicit `--config evals/promptfoo_live/promptfooconfig.live.hydrogen.yaml` (it fails closed on `main`, and remains explicit-`--config` until a post-`#429` follow-up adds `"gemini-4-hydrogen"` to `DEFAULT_GOOGLE_LIVE_CONFIGS_BY_MODEL` in `scripts/run_promptfoo_live.py`). Embedding and clustering workloads use `gemini-embedding-2` separately (never set `gemini-embedding-2` for `TIER0_EDGAR_CATALYST_MODEL` or `TIER0_PROMPTFOO_MODEL`). Retired Gemini 3.x IDs remain strictly prohibited on new workloads and are queued for atomic removal from PR `#429`/`#442`-owned files post-merge. Switching to `BANKED_API_TRANSPORT=omniroute-direct` fails closed unless `OMNIROUTE_EMERGENCY_FALLBACK=false`, the target origin is strictly loopback `127.0.0.1`, zero `combo/*` model/path routing is requested, and zero consumer OAuth overrides are present:

```bash
# Seamless Lane-2 transport selection (never affects Lane-1 native interactive OAuth)
# Direct official SDKs (default, quality-first frontier model + $200/mo pool cap + $20/day breaker):
fnox exec --profile banked_api --no-defaults -- env \
  BANKED_API_TRANSPORT=direct \
  TIER0_EDGAR_CATALYST_MODEL=gemini-4-neon \
  TIER0_EDGAR_CATALYST_DAILY_BUDGET_USD=20.00 \
  TIER0_BANKED_API_POOL_MONTHLY_CAP_USD=200.00 \
  uv run --no-sync python evals/edgar_catalyst_workflow.py --help

# Loopback OmniRoute API-key-only binding (explicit opt-in switch; emergency fallback disabled):
fnox exec --profile banked_api --no-defaults -- env \
  BANKED_API_TRANSPORT=omniroute-direct \
  OMNIROUTE_EMERGENCY_FALLBACK=false \
  uv run --no-sync python evals/dspy_self_reflect.py --help

# Verify fail-closed gateway admission contract via dispatch_route.py
python3 "$HOME/.gemini/config/plugins/agy-sota-practice/skills/cross-session-handoff/scripts/dispatch_route.py" gateway --binding omniroute-direct --candidate api-key --workload "eval-smoke" --model "anthropic/claude-fable-5-2"
```

---

## 2. Storing Encrypted Banked Keys (`fnox` `banked_api` Profile)

The tracked project `fnox.toml` declares `[profiles.banked_api]` (matching the live WSL2 `~/.config/fnox/config.toml` profile and production `docker/systemd/tier0-sota-*.service` units) without declaring key entries inside the tracked file. Under `fnox 1.50+`, declaring a key in project `fnox.toml` shadows user-level `~/.config/fnox/config.toml`; keeping key declarations in user-level config (or untracked `fnox.local.toml`) avoids shadowing and keeps all ciphertexts out of Git history.

Store each provider key interactively via hidden TTY prompt (never pass raw key values on the command line or in shell dotfiles):

```bash
# Recommended: store age-encrypted ciphertexts in user-level ~/.config/fnox/config.toml
fnox set --global --profile banked_api ANTHROPIC_API_KEY --provider age
fnox set --global --profile banked_api OPENAI_API_KEY --provider age
fnox set --global --profile banked_api GEMINI_API_KEY --provider age

# Optional workspace-local override (keep fnox.local.toml untracked; never commit)
# fnox set --profile banked_api ANTHROPIC_API_KEY --provider age -c fnox.local.toml
```

> **Fail-Closed Google Key Rule (`evals/decimal_meter.py` vs CI `run-gemini-cli`):** Use **`GEMINI_API_KEY`** exclusively for Google banked runs. For all local and SDK banked runs, **never** set `GOOGLE_API_KEY`, `PALM_API_KEY`, `VERTEX_API_KEY`, or `GOOGLE_GENAI_USE_VERTEXAI` — `resolve_google_api_key()` fails closed if any of those variables is present (even empty) to prevent silent billing against an unintended account. In GitHub Actions (`multi-model-sota.yml`), upstream `google-github-actions/run-gemini-cli@f77273f4` internally exports `GOOGLE_API_KEY=""` and `GOOGLE_GENAI_USE_VERTEXAI="false"` inside its composite run step; the workflow isolates `GEMINI_API_KEY` strictly inside the protected `sota-evals` job (`gemini-google-banked`, explicit `provider=google-gemini` only; zero `GEMINI_API_KEY` in `sota-automation`), omits `google_api_key`, sets `use_vertex_ai: "false"` and `use_gemini_code_assist: "false"`, and pins `settings.security.auth.selectedType = "gemini-api-key"` so Gemini CLI authenticates strictly via `GEMINI_API_KEY`.

Verify profile configuration without echoing secret values:

```bash
fnox check --profile banked_api
fnox --profile banked_api env --json --describe
```

---

## 3. Per-Command Injection (`fnox exec --profile banked_api --no-defaults -- ...`)

Never `export ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, or `GEMINI_API_KEY` globally in `~/.bashrc`, `~/.zshrc`, or systemd user environments (`zero_global_api_key_override: true`). Inject credentials strictly into a single off-hot-path child command with `--no-defaults` (preventing top-level market-data, FRED, and EDGAR secrets from being layered into LLM eval subprocesses, matching `docker/systemd/tier0-sota-promptfoo-regression.service` and `docker/systemd/tier0-sota-pydantic-dbos-edgar.service`):

```bash
# Verify presence inside child process without printing secret values
fnox exec --profile banked_api --no-defaults -- sh -c 'for v in ANTHROPIC_API_KEY OPENAI_API_KEY GEMINI_API_KEY; do eval "[ -n \"\${$v:-}\" ]" && echo "$v=SET" || echo "$v=UNSET"; done'

# Off-hot-path SOTA framework runs (direct official SDKs)
fnox exec --profile banked_api --no-defaults -- uv run --no-sync python evals/dspy_self_reflect.py --help
fnox exec --profile banked_api --no-defaults -- uv run --no-sync python evals/edgar_catalyst_workflow.py --help
```

---

## 4. Single WSL2 Funded Spend Ledgers (Fail-Closed Accounting)

Every paid off-hot-path workload must reserve worst-case spend before dispatch and reconcile against provider-verified usage receipts afterward:

### A. Cross-Plane SQLite Funding Ledger (`dispatch_route.py funded`)

Hosted on native WSL2 `ext4` inside a private `0700` directory (`funding.sqlite3` created exclusively at mode `0600` using rollback journal; zero WAL/SHM drift):

```bash
DISPATCH_ROUTE="$HOME/.gemini/config/plugins/agy-sota-practice/skills/cross-session-handoff/scripts/dispatch_route.py"
LEDGER_DIR="$HOME/.local/state/noesis-funded-ledger"
mkdir -p -m 0700 "$LEDGER_DIR"

# 1. One-time exclusive ledger initialization (prints {"decision": "initialized", "ledgerId": "..."})
python3 "$DISPATCH_ROUTE" funded init --ledger-dir "$LEDGER_DIR"

# 2. Reserve worst-case bound before a paid workload (signed grant JSON on stdin)
python3 "$DISPATCH_ROUTE" funded reserve \
  --ledger-dir "$LEDGER_DIR" \
  --workload "<workload-id>" \
  --product "<product>" \
  --model "<exact-model-id>" < grant.json

# 3. Reconcile terminal provider-verified usage receipt after completion
python3 "$DISPATCH_ROUTE" funded reconcile \
  --ledger-dir "$LEDGER_DIR" \
  --workload "<workload-id>" \
  --product "<product>" \
  --model "<exact-model-id>" < receipt_grant.json
```

### B. Noesis Monthly Pool Cap Ledger (`evals.banked_api_pool_ledger`, Configurable `$200.00` Frontier / `$25.00` Legacy Default)

Enforces the configurable UTC monthly pool ceiling (`TIER0_BANKED_API_POOL_MONTHLY_CAP_USD`, defaulting to `$25.00` via `BANKED_API_POOL_MONTHLY_CAP_USD` for legacy pools and `$200.00` via `BANKED_API_POOL_FRONTIER_MONTHLY_CAP_USD` in systemd frontier units), emits non-blocking **`80%` soft rotation alert telemetry** (`utilization_pct`, `soft_alert_threshold_usd`, `soft_alert_triggered`, e.g. `$160.00` on a `$200.00` pool so operators rotate `Pool 1 -> Pool 2` before hitting the cap), pairs with the `$20.00/day` runaway-loop daily breaker, and serializes writes with `fcntl` in `$TIER0_DATA_ROOT/manifests/banked_api_pool_ledger.<label>.jsonl`:

```bash
export TIER0_DATA_ROOT="${TIER0_DATA_ROOT:-$HOME/sota-data}"
export TIER0_BANKED_API_POOL_LABEL="WSL-G01"
export TIER0_BANKED_API_POOL_MONTHLY_CAP_USD="200.00"

# Open monthly pool ledger with verified month-to-date spend (and $200.00 frontier cap)
uv run --no-sync python -m evals.banked_api_pool_ledger open \
  --pool "$TIER0_BANKED_API_POOL_LABEL" \
  --month-to-date-spend-usd 0.00 \
  --monthly-cap-usd 200.00 \
  --reason "initial WSL-G01 frontier pool opening"

# Inspect current monthly spend, remaining headroom, and 80% rotation alert telemetry
uv run --no-sync python -m evals.banked_api_pool_ledger show --monthly-cap-usd 200.00

# Record an out-of-band adjustment if the same key was billed elsewhere
uv run --no-sync python -m evals.banked_api_pool_ledger adjust \
  --amount-usd 0.00 \
  --monthly-cap-usd 200.00 \
  --reason "manual billing reconciliation"
```

---

## 5. Budget-Capped GitHub Actions Environment (`sota-evals`)

For opt-in CI evaluation runs, scope banked API keys strictly to a dedicated, protected GitHub Actions environment (`sota-evals`) with hard provider-console monthly spend caps (`$25` floor / `$0` unapproved card liability) and required human reviewers:

```bash
# Interactive hidden-input secret upload (zero plaintext values in shell history)
gh secret set --env sota-evals ANTHROPIC_API_KEY
gh secret set --env sota-evals OPENAI_API_KEY
gh secret set --env sota-evals GEMINI_API_KEY

# Verify secret names only (never prints values)
gh secret list --env sota-evals
```

Keep default PR CI (`t4-promptfoo.yml`, `ci.yml`) credential-free and offline; never inject `sota-evals` secrets into untrusted pull request runs or `sota-automation` jobs (`.github/workflows/multi-model-sota.yml` splits `gemini-omniroute` in `sota-automation` with zero `GEMINI_API_KEY` from `gemini-google-banked` in protected `sota-evals` gated strictly on `inputs.provider == 'google-gemini'`).
