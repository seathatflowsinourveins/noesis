# Banked API Keys & Off-Hot-Path SOTA Framework Runbook (`noesis`)

**Scope:** Zero-plaintext banked API key scaffolding (`jdx/fnox` + `age`) for off-hot-path SOTA frameworks (`Promptfoo`, `Inspect AI`, `DSPy/GEPA`, `Pydantic AI`, `DBOS`, `evals/edgar_catalyst_workflow.py`) while strictly preserving first-party OAuth for interactive CLIs, zero LLM calls on the trading hot path, and immutable `src/tier0_sota/risk.py`.

---

## 1. Three-Lane Auth & Routing Split (`LLM_HARNESS_MANIFEST.json`)

| Lane | Workload | Auth & Transport | Non-Negotiable Guardrails |
| :--- | :--- | :--- | :--- |
| **Lane 1 — Interactive First-Party OAuth** | Interactive `Antigravity`, `Claude Code`, `Codex`, `Gemini CLI`, `OpenCode`, `Pi` | **Native first-party OAuth login preserved** | `native_login_preserved: true`, `zero_global_api_key_override: true`, `never_override_interactive_cli: true`, **OAuth strictly off any gateway (`interactive_oauth_admitted: false`, fail-closed `exit=3`)** |
| **Lane 2 — Programmatic Off-Hot-Path SOTA Frameworks** | `Promptfoo`, `Inspect AI`, `DSPy/GEPA`, `Pydantic AI`, `DBOS`, `evals/edgar_catalyst_workflow.py` | `fnox exec --profile banked_api --no-defaults -- <cmd>` + **seamless `direct` ↔ `omniroute-direct` switch** (official SDKs `anthropic`, `openai`, `google-genai` OR loopback `http://127.0.0.1:20128`) | Allowed providers: `["anthropic", "openai", "google"]`; API-key-only on OmniRoute (`OMNIROUTE_EMERGENCY_FALLBACK=false`, zero combo routing); single WSL2 funded SQLite ledger (`funding.sqlite3`) + `$25.00` monthly JSONL pool cap (`evals.banked_api_pool_ledger`) |
| **Lane 3 — Zero-LLM Trading Hot Path** | Scanner, `NautilusTrader v2` engine, Paper Farm, `risk.py` | **Deterministic code only (`0` LLM API calls)** | `src/tier0_sota/risk.py` SHA-256 `ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847` immutable; `LIVE_EXECUTION_ENABLED=false` |

### OmniRoute Seamless Banked-API Switch (`127.0.0.1:20128`)

- **Admitted for Banked API Keys Only (Owner Policy):** Loopback OmniRoute (`http://127.0.0.1:20128`, `binding=omniroute-direct`) is **admitted for Lane-2 `banked_api` workloads** (`local_automation_router.banked_api_keys_admitted: true`, `api_key_only: true`, `combo_routing_permitted: false`, `OMNIROUTE_EMERGENCY_FALLBACK=false`).
- **Native Interactive OAuth Preserved (`interactive_oauth_admitted: false`):** Consumer OAuth logins for `Antigravity`, `Claude Code`, `Codex`, `Gemini CLI`, `OpenCode`, and `Pi` remain **100% native first-party login** (`native_login_preserved: true`, `oauth_off_gateway_required: true`). `dispatch_route.py gateway --binding omniroute-direct --candidate interactive-oauth` stays fail-closed (`exit=3` `{"decision": "hold"}`).
- **Seamless `direct` ↔ `omniroute-direct` Switch:** Banked workloads use official SDKs (`anthropic`, `openai`, `google-genai`) with explicit model IDs and per-call spend metering (`evals/decimal_meter.py`), and can switch seamlessly per invocation between `direct` provider endpoints and loopback `omniroute-direct` (`http://127.0.0.1:20128`) via explicit env/flag with `OMNIROUTE_EMERGENCY_FALLBACK=false`:

```bash
# Seamless Lane-2 transport selection (never affects Lane-1 native interactive OAuth)
# Direct official SDKs (default):
fnox exec --profile banked_api --no-defaults -- env BANKED_API_TRANSPORT=direct uv run --no-sync python evals/edgar_catalyst_workflow.py --help

# Loopback OmniRoute API-key-only binding (explicit opt-in switch; emergency fallback disabled):
fnox exec --profile banked_api --no-defaults -- env BANKED_API_TRANSPORT=omniroute-direct OMNIROUTE_EMERGENCY_FALLBACK=false uv run --no-sync python evals/dspy_self_reflect.py --help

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

> **Fail-Closed Google Key Rule (`evals/decimal_meter.py`):** Use **`GEMINI_API_KEY`** exclusively for Google banked runs. **Never** set `GOOGLE_API_KEY`, `PALM_API_KEY`, `VERTEX_API_KEY`, or `GOOGLE_GENAI_USE_VERTEXAI` — `resolve_google_api_key()` fails closed if any of those variables is present (even empty) to prevent silent billing against an unintended account.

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

### B. Noesis Monthly Pool Cap Ledger (`evals.banked_api_pool_ledger`, `$25.00` UTC Cap)

Enforces the `$25.00` monthly pool ceiling (`BANKED_API_POOL_MONTHLY_CAP_USD`) with `fcntl` serialization in `$TIER0_DATA_ROOT/manifests/banked_api_pool_ledger.<label>.jsonl`:

```bash
export TIER0_DATA_ROOT="${TIER0_DATA_ROOT:-$HOME/sota-data}"
export TIER0_BANKED_API_POOL_LABEL="WSL-G01"

# Open monthly pool ledger with verified month-to-date spend
uv run --no-sync python -m evals.banked_api_pool_ledger open \
  --pool "$TIER0_BANKED_API_POOL_LABEL" \
  --month-to-date-spend-usd 0.00 \
  --reason "initial WSL-G01 pool opening"

# Inspect current monthly spend and remaining headroom
uv run --no-sync python -m evals.banked_api_pool_ledger show

# Record an out-of-band adjustment if the same key was billed elsewhere
uv run --no-sync python -m evals.banked_api_pool_ledger adjust \
  --amount-usd 0.00 \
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

Keep default PR CI (`t4-promptfoo.yml`, `ci.yml`) credential-free and offline; never inject `sota-evals` secrets into untrusted pull request runs.
