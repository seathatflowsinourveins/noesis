package tier0.zero_self_invention

import rego.v1

# Declarative OSI OPA Rego v1 permanent future-prevention policy for `noesis`.
# Separate package from `policy/live_surface.rego` (`package live_surface`).
# Fails closed on missing/malformed inputs, omitted fields, unaccepted ADRs,
# normalized banned/firewalled packages, non-zero unprotected shares, or URL
# authority spoofing.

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
	"py-vollib",
	"abides",
	"tradingview-ta",
	"tradingview-screener",
	"tvdatafeed",
	"tradingview-scraper",
	"pandas-datareader",
	"talib",
	"ta-lib",
	"vectorbt",
	"zipline",
	"zipline-reloaded",
	"pypfopt",
	"pyportfolioopt",
	"riskfolio",
	"riskfolio-lib",
	"alphalens",
	"alphalens-reloaded",
	"ib-async",
	"pandas-ta-classic",
	"wandb",
	"clearml",
	"neptune",
	"prefect",
	"deepeval",
	"streamlit",
	"dash",
	"gradio",
	"nicegui",
	"mkdocs",
	"mkdocs-material",
	"black",
	"isort",
	"flake8",
	"bandit",
	"mypy",
	"pyright",
	"pre-commit",
	"osv-scanner",
	"finrl",
	"fingpt",
	"rdagent",
	"rd-agent",
	"sktime",
	"freqtrade",
	"ccxt",
	"hummingbot",
	"jesse",
	"pybroker",
	"pynecore",
	"pandas-ta",
}

firewalled_pr_review_frameworks := {
	"pr-agent",
	"qodo-merge",
	"kodus-ai",
	"kodus",
	"klaussy-agents",
	"klaussy",
	"klaussy-review",
	"pr-af",
	"agentfield",
	"proval",
	"block-review",
	"zeroshot",
	"mira-reviewer",
	"mira-ai",
	"mira",
	"legoreview",
	"lego-review",
}

forbidden_live_ports := {4001, 7496, 8796, 8798, 9223}

valid_promotion_stages := {"SIM", "PAPER", "LIVE_ELIGIBLE"}

valid_compounding_schemas := {
	"tier0.philosophy-compounding-manifest.v1",
	"tier0.compounding-feedback-policy.v1",
}

normalize_pkg(name) := lower(regex.replace(trim_space(name), `[-_.]+`, "-"))

default allow := false

required_input_valid if {
	is_array(input.tracked_runtime_py)
	count(input.tracked_runtime_py) > 0
	is_array(input.accepted_adrs)
	count(input.accepted_adrs) > 0
	is_object(input.upstream_map)
	is_object(input.upstream_map.files)
	is_object(input.upstream_map.self_invention_debt_register)
	is_number(input.upstream_map.self_invention_debt_register.ratchet_cap)
	is_array(input.upstream_map.self_invention_debt_register.runners)
	is_array(input.upstream_map.self_invention_debt_register.retired_runners)
	is_number(input.previous_ratchet_cap)
	is_array(input.previous_runners)
	is_object(input.risk_profile)
	is_number(input.risk_profile.max_stop_loss_pct)
	is_number(input.risk_profile.unprotected_shares_count)
	is_boolean(input.risk_profile.live_execution_enabled)
	is_boolean(input.risk_profile.flatten_first_auto_reverse)
	is_boolean(input.risk_profile.require_per_symbol_evidence)
	is_boolean(input.risk_profile.high_liquidity_gate_enabled)
	is_boolean(input.risk_profile.live_to_sim_paper_compounding)
	is_array(input.risk_profile.symbols)
	is_array(input.endpoints)
	is_array(input.bound_ports)
	is_array(input.dependencies)
	is_object(input.compounding_profile)
	is_boolean(input.compounding_profile.deterministic_repeat_on_loss)
	is_boolean(input.compounding_profile.compounding_reflection_enabled)
	is_boolean(input.compounding_profile.quarantine_stepdown_enabled)
	is_boolean(input.compounding_profile.paper_lanes_ungated_by_live)
	is_number(input.compounding_profile.custom_html_js_dashboard_files)
	is_array(input.compounding_profile.dashboard_bind_hosts)
	count(input.compounding_profile.dashboard_bind_hosts) > 0
	is_string(input.compounding_profile.manifest_schema)
}

# Element-level type validation for all required input arrays (P2 #7).
deny contains msg if {
	some x in input.tracked_runtime_py
	not is_string(x)
	msg := sprintf("tracked_runtime_py entry must be a string: %v", [x])
}

deny contains msg if {
	some x in input.accepted_adrs
	not is_string(x)
	msg := sprintf("accepted_adrs entry must be a string: %v", [x])
}

deny contains msg if {
	some x in input.previous_runners
	not is_string(x)
	msg := sprintf("previous_runners entry must be a string: %v", [x])
}

deny contains msg if {
	some x in input.endpoints
	not is_string(x)
	msg := sprintf("endpoint entry must be a string: %v", [x])
}

deny contains msg if {
	some x in input.bound_ports
	not is_number(x)
	msg := sprintf("bound_ports entry must be a number: %v", [x])
}

deny contains msg if {
	some x in input.dependencies
	not is_string(x)
	msg := sprintf("dependency entry must be a string: %v", [x])
}

deny contains msg if {
	some sym in input.risk_profile.symbols
	not valid_symbol_obj(sym)
	msg := sprintf("risk_profile.symbols entry must be object with string symbol and stage: %v", [sym])
}

valid_symbol_obj(sym) if {
	is_object(sym)
	is_string(sym.symbol)
	count(trim_space(sym.symbol)) > 0
	is_string(sym.stage)
}

# Require mandatory risk kernel in both tracked inventory and upstream_map (P2 #9).
deny contains "mandatory risk kernel missing from tracked_runtime_py" if {
	required_input_valid
	not sole_own_logic_path in input.tracked_runtime_py
}

deny contains "mandatory risk kernel missing from upstream_map.files" if {
	required_input_valid
	not is_object(input.upstream_map.files[sole_own_logic_path])
}

allow if {
	required_input_valid
	count(deny) == 0
}

deny contains "missing or malformed required OPA input schema" if {
	not required_input_valid
}

# 1. Runtime Python provenance: 100% mapped; object entries; valid ADR; sole own-logic == risk.py.
deny contains msg if {
	some path, entry in input.upstream_map.files
	endswith(path, ".py")
	not is_object(entry)
	msg := sprintf("malformed non-object provenance entry for %s: %v", [path, entry])
}

deny contains msg if {
	some path, entry in input.upstream_map.files
	endswith(path, ".py")
	is_object(entry)
	not valid_py_entry(path, entry)
	how := object.get(entry, "how", "<missing>")
	adr := object.get(entry, "adr", "<missing>")
	msg := sprintf("invalid provenance entry for %s (how=%v, adr=%v)", [path, how, adr])
}

valid_py_entry(path, entry) if {
	entry.how in allowed_how_non_risk
	path != sole_own_logic_path
	is_string(entry.upstream)
	count(trim_space(entry.upstream)) > 0
	is_string(entry.adr)
	entry.adr in input.accepted_adrs
}

valid_py_entry(path, entry) if {
	path == sole_own_logic_path
	entry.how == "own-logic"
	is_string(entry.upstream)
	entry.upstream == "own-logic"
	is_string(entry.adr)
	entry.adr in input.accepted_adrs
}

deny contains msg if {
	some path in input.tracked_runtime_py
	not input.upstream_map.files[path]
	msg := sprintf("unmapped runtime Python file violates ZSI gate: %s", [path])
}

# 2. Strict monotonic debt register ratchet (<= 6, <= previous, zero-slack, no new IDs).
deny contains msg if {
	reg := input.upstream_map.self_invention_debt_register
	reg.ratchet_cap > 6
	msg := sprintf("noesis debt register ratchet_cap exceeded ceiling 6: %d", [reg.ratchet_cap])
}

deny contains msg if {
	reg := input.upstream_map.self_invention_debt_register
	reg.ratchet_cap > input.previous_ratchet_cap
	msg := sprintf("noesis debt register ratchet_cap increased: %d > %d", [reg.ratchet_cap, input.previous_ratchet_cap])
}

deny contains msg if {
	reg := input.upstream_map.self_invention_debt_register
	count(reg.runners) != reg.ratchet_cap
	msg := sprintf("noesis debt runners (%d) violate zero-slack ratchet_cap (%d)", [count(reg.runners), reg.ratchet_cap])
}

deny contains msg if {
	runner_paths := {r.path | some r in input.upstream_map.self_invention_debt_register.runners}
	count(runner_paths) != count(input.upstream_map.self_invention_debt_register.runners)
	msg := "noesis debt register contains duplicate runner paths"
}

deny contains msg if {
	prev_set := {p | some p in input.previous_runners}
	some r in input.upstream_map.self_invention_debt_register.runners
	not r.path in prev_set
	msg := sprintf("noesis debt register admitted unapproved runner: %s", [r.path])
}

deny contains msg if {
	cur_set := {r.path | some r in input.upstream_map.self_invention_debt_register.runners}
	some p in input.previous_runners
	p in input.tracked_runtime_py
	not p in cur_set
	msg := sprintf("noesis frozen runner dropped while still tracked: %s", [p])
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

# 3. Lossless adaptive per-symbol & risk boundary invariants (exact fail-closed checks).
deny contains msg if {
	input.risk_profile.max_stop_loss_pct > 0.0200
	msg := sprintf("max_stop_loss_pct exceeds Rule-612 cap 0.0200: %v", [input.risk_profile.max_stop_loss_pct])
}

deny contains msg if {
	input.risk_profile.max_stop_loss_pct <= 0
	msg := sprintf("max_stop_loss_pct must be positive: %v", [input.risk_profile.max_stop_loss_pct])
}

deny contains msg if {
	input.risk_profile.unprotected_shares_count != 0
	msg := sprintf("unprotected_shares_count must be exactly 0: %v", [input.risk_profile.unprotected_shares_count])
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
	valid_symbol_obj(sym)
	not sym.stage in valid_promotion_stages
	msg := sprintf("invalid per-symbol promotion stage for %s: %v", [sym.symbol, sym.stage])
}

# Validate debt register entries fail closed (P2 #15).
deny contains msg if {
	some r in input.upstream_map.self_invention_debt_register.runners
	not valid_runner_obj(r)
	msg := sprintf("malformed debt register runner entry: %v", [r])
}

deny contains msg if {
	some r in input.upstream_map.self_invention_debt_register.retired_runners
	not valid_runner_obj(r)
	msg := sprintf("malformed retired_runners entry: %v", [r])
}

valid_runner_obj(r) if {
	is_object(r)
	is_string(r.path)
	count(trim_space(r.path)) > 0
}

# 4. Forbidden live broker host authority (not substring!), ports, normalized banned libs.
deny contains msg if {
	some ep in input.endpoints
	is_string(ep)
	regex.match(`(?i)^(?:https?|wss?|tcp)://(?:[^/@?#]*@)?api\.alpaca\.markets\.?(?::[0-9]*)?(?:[/?#]|$)`, trim_space(ep))
	msg := "live Alpaca endpoint authority prohibited"
}

deny contains msg if {
	some port in input.bound_ports
	is_number(port)
	port in forbidden_live_ports
	msg := sprintf("forbidden live broker or TradingView CDP port: %d", [port])
}

deny contains msg if {
	some dep in input.dependencies
	is_string(dep)
	normalize_pkg(dep) in banned_libraries
	msg := sprintf("banned or legacy trading library prohibited: %s", [dep])
}

deny contains msg if {
	some dep in input.dependencies
	is_string(dep)
	normalize_pkg(dep) in firewalled_pr_review_frameworks
	msg := sprintf("firewalled PR review framework prohibited: %s", [dep])
}

# 5. Anti-stagnation compounding & pure-OSI loopback dashboard invariants (W123).
deny contains "deterministic repetition of losing setups/handbooks prohibited" if {
	input.compounding_profile.deterministic_repeat_on_loss != false
}

deny contains "live compounding reflection & adaptive handbook evolution required" if {
	input.compounding_profile.compounding_reflection_enabled != true
}

deny contains "real QUARANTINED/STEPPED_DOWN/PROMOTED_WINNER feedback policy required" if {
	input.compounding_profile.quarantine_stepdown_enabled != true
}

deny contains "autonomous 24/5 Paper/JEV lanes must remain ungated by Live merit" if {
	input.compounding_profile.paper_lanes_ungated_by_live != true
}

deny contains msg if {
	input.compounding_profile.custom_html_js_dashboard_files != 0
	msg := sprintf("custom hand-written HTML/JS/CSS dashboards prohibited; use pure OSI dashboards (found=%v)", [input.compounding_profile.custom_html_js_dashboard_files])
}

deny contains msg if {
	some host in input.compounding_profile.dashboard_bind_hosts
	not is_string(host)
	msg := sprintf("dashboard/control-plane bind host must be a string: %v", [host])
}

deny contains msg if {
	some host in input.compounding_profile.dashboard_bind_hosts
	is_string(host)
	trim_space(host) != "127.0.0.1"
	msg := sprintf("dashboard/control-plane bind host must be 127.0.0.1 loopback only: %s", [host])
}

deny contains msg if {
	not input.compounding_profile.manifest_schema in valid_compounding_schemas
	msg := sprintf("invalid or unregistered compounding manifest schema: %v", [input.compounding_profile.manifest_schema])
}
