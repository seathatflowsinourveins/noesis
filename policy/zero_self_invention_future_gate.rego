package tier0.zero_self_invention

import rego.v1

# Declarative OSI OPA Rego v1 permanent future-prevention policy for `noesis`.
# Separate package from `policy/live_surface.rego` (`package live_surface`) so
# base-anchored `policy-gate.yml` (`opa test policy -v`) evaluates both without
# coupling or touching `ARCHITECTURE_MANIFEST.json` / `src/tier0_sota/risk.py`.

sole_own_logic_path := "src/tier0_sota/risk.py"

allowed_how_non_risk := {"install", "integrate", "build-on"}

retired_runners := {
	"evals/sota_frameworks_power_router.py",
	"evals/banked_api_failover.py",
	"evals/tiers_review_policy.py",
}

banned_libraries := {
	"yfinance",
	"quantstats",
	"backtrader",
	"backtesting",
	"mlfinlab",
	"tcapy",
	"vollib",
	"py_vollib",
	"abides",
	"tradingview_ta",
	"tradingview_screener",
	"tvdatafeed",
	"tradingview_scraper",
	"pandas_datareader",
	"talib",
	"vectorbt",
	"zipline",
	"pypfopt",
	"pyportfolioopt",
	"riskfolio",
	"alphalens",
	"wandb",
	"clearml",
	"neptune",
	"prefect",
	"deepeval",
	"streamlit",
	"finrl",
	"fingpt",
	"rdagent",
	"rd_agent",
	"sktime",
	"freqtrade",
	"ccxt",
	"hummingbot",
	"jesse",
	"pybroker",
	"pynecore",
	"pandas_ta",
}

firewalled_pr_review_frameworks := {
	"pr-agent",
	"qodo-merge",
	"kodus-ai",
	"kodus",
	"klaussy-agents",
	"klaussy",
	"pr-af",
	"agentfield",
	"proval",
	"block-review",
	"zeroshot",
	"mira-reviewer",
	"legoreview",
	"lego-review",
}

forbidden_live_ports := {4001, 7496, 8796, 8798, 9223}

valid_promotion_stages := {"SIM", "PAPER", "LIVE_ELIGIBLE"}

default allow := false

allow if {
	count(deny) == 0
}

# 1. Runtime Python provenance: 100% mapped; sole own-logic == risk.py.
deny contains msg if {
	some path, entry in input.upstream_map.files
	endswith(path, ".py")
	not valid_py_entry(path, entry)
	msg := sprintf("invalid provenance entry for %s (how=%v)", [path, entry.how])
}

valid_py_entry(path, entry) if {
	entry.how in allowed_how_non_risk
	path != sole_own_logic_path
	is_string(entry.upstream)
	count(trim_space(entry.upstream)) > 0
}

valid_py_entry(path, entry) if {
	path == sole_own_logic_path
	entry.how == "own-logic"
	is_string(entry.upstream)
	entry.upstream == "own-logic"
}

deny contains msg if {
	some path in input.tracked_runtime_py
	not input.upstream_map.files[path]
	msg := sprintf("unmapped runtime Python file violates ZSI gate: %s", [path])
}

# 2. Debt register monotonic ratchet (<= 6) and zero resurrection of retired runners.
deny contains msg if {
	reg := input.upstream_map.self_invention_debt_register
	reg.ratchet_cap > 6
	msg := sprintf("noesis debt register ratchet_cap exceeded ceiling 6: %d", [reg.ratchet_cap])
}

deny contains msg if {
	reg := input.upstream_map.self_invention_debt_register
	count(reg.runners) > reg.ratchet_cap
	msg := sprintf("noesis debt runners (%d) exceed ratchet_cap (%d)", [count(reg.runners), reg.ratchet_cap])
}

deny contains msg if {
	some path in input.tracked_runtime_py
	path in retired_runners
	msg := sprintf("retired runner resurrected on disk: %s", [path])
}

deny contains msg if {
	some runner in input.upstream_map.self_invention_debt_register.retired_runners
	runner.path in input.tracked_runtime_py
	msg := sprintf("manifest-retired runner resurrected on disk: %s", [runner.path])
}

# 3. Lossless adaptive per-symbol & risk boundary invariants (fail-closed defaults).
deny contains msg if {
	input.risk_profile.max_stop_loss_pct > 0.0200
	msg := sprintf("max_stop_loss_pct exceeds Rule-612 cap 0.0200: %v", [input.risk_profile.max_stop_loss_pct])
}

deny contains msg if {
	input.risk_profile.unprotected_shares_count > 0
	msg := sprintf("unprotected_shares_count must be 0: %d", [input.risk_profile.unprotected_shares_count])
}

deny contains msg if {
	input.risk_profile.live_execution_enabled != false
	msg := "live_execution_enabled must default to false (fail-closed)"
}

deny contains msg if {
	input.risk_profile.flatten_first_auto_reverse != true
	msg := "flatten_first_auto_reverse must remain enabled"
}

deny contains msg if {
	input.risk_profile.require_per_symbol_evidence != true
	msg := "per-symbol SIM -> PAPER -> LIVE_ELIGIBLE evidence gate required"
}

deny contains msg if {
	input.risk_profile.high_liquidity_gate_enabled != true
	msg := "high-liquidity gating required for adaptive lossless fast-sell"
}

deny contains msg if {
	input.risk_profile.live_to_sim_paper_compounding != true
	msg := "evidenced LIVE -> SIM/PAPER compounding feedback must remain enabled"
}

deny contains msg if {
	some sym in input.risk_profile.symbols
	not sym.stage in valid_promotion_stages
	msg := sprintf("invalid per-symbol promotion stage for %s: %v", [sym.symbol, sym.stage])
}

# 4. Forbidden live broker endpoints/ports, TradingView CDP :9223, banned libs & PR tools.
deny contains msg if {
	some ep in input.endpoints
	contains(lower(ep), "api.alpaca.markets")
	not contains(lower(ep), "paper-api.alpaca.markets")
	msg := sprintf("live Alpaca endpoint prohibited: %s", [ep])
}

deny contains msg if {
	some port in input.bound_ports
	port in forbidden_live_ports
	msg := sprintf("forbidden live broker or TradingView CDP port: %d", [port])
}

deny contains msg if {
	some dep in input.dependencies
	lower(dep) in banned_libraries
	msg := sprintf("banned or legacy trading library prohibited: %s", [dep])
}

deny contains msg if {
	some dep in input.dependencies
	lower(dep) in firewalled_pr_review_frameworks
	msg := sprintf("firewalled PR review framework prohibited: %s", [dep])
}
