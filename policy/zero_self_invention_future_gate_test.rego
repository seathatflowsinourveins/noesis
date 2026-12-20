package tier0.zero_self_invention_test

import rego.v1

import data.tier0.zero_self_invention as zsi

base_input := {
	"tracked_runtime_py": [
		"src/tier0_sota/risk.py",
		"src/tier0_sota/engine.py",
	],
	"upstream_map": {
		"files": {
			"src/tier0_sota/risk.py": {"how": "own-logic", "upstream": "own-logic"},
			"src/tier0_sota/engine.py": {"how": "build-on", "upstream": "nautilus_trader"},
		},
		"self_invention_debt_register": {
			"ratchet_cap": 6,
			"runners": [
				{"path": "evals/banked_api_sota/planner.py"},
				{"path": "evals/jev_decision_engine.py"},
				{"path": "evals/pr_review_eval_v2/ast_diff_context.py"},
				{"path": "evals/pr_review_eval_v2/meter_and_grade.py"},
				{"path": "scripts/orca_account_failover.py"},
				{"path": "scripts/run_promptfoo_live.py"},
			],
			"retired_runners": [
				{"path": "evals/sota_frameworks_power_router.py"},
				{"path": "evals/banked_api_failover.py"},
				{"path": "evals/tiers_review_policy.py"},
			],
		},
	},
	"risk_profile": {
		"max_stop_loss_pct": 0.0200,
		"unprotected_shares_count": 0,
		"live_execution_enabled": false,
		"flatten_first_auto_reverse": true,
		"require_per_symbol_evidence": true,
		"high_liquidity_gate_enabled": true,
		"live_to_sim_paper_compounding": true,
		"symbols": [
			{"symbol": "NVDA", "stage": "PAPER"},
		],
	},
	"endpoints": ["https://paper-api.alpaca.markets"],
	"bound_ports": [],
	"dependencies": ["nautilus_trader", "alpaca-py", "skfolio", "mapie", "z3-solver"],
}

test_valid_noesis_baseline_allows if {
	zsi.allow with input as base_input
	count(zsi.deny) == 0 with input as base_input
}

test_non_risk_own_logic_denied if {
	bad := json.patch(base_input, [{"op": "replace", "path": "/upstream_map/files/src~1tier0_sota~1engine.py/how", "value": "own-logic"}])
	not zsi.allow with input as bad
}

test_unmapped_runtime_py_denied if {
	bad := json.patch(base_input, [{"op": "add", "path": "/tracked_runtime_py/-", "value": "scripts/custom_bot.py"}])
	not zsi.allow with input as bad
}

test_ratchet_cap_above_6_denied if {
	bad := json.patch(base_input, [{"op": "replace", "path": "/upstream_map/self_invention_debt_register/ratchet_cap", "value": 7}])
	not zsi.allow with input as bad
}

test_retired_runner_resurrection_denied if {
	bad := json.patch(base_input, [{"op": "add", "path": "/tracked_runtime_py/-", "value": "evals/tiers_review_policy.py"}])
	not zsi.allow with input as bad
}

test_stop_loss_above_2pct_denied if {
	bad := json.patch(base_input, [{"op": "replace", "path": "/risk_profile/max_stop_loss_pct", "value": 0.0250}])
	not zsi.allow with input as bad
}

test_unprotected_shares_denied if {
	bad := json.patch(base_input, [{"op": "replace", "path": "/risk_profile/unprotected_shares_count", "value": 1}])
	not zsi.allow with input as bad
}

test_live_execution_true_denied if {
	bad := json.patch(base_input, [{"op": "replace", "path": "/risk_profile/live_execution_enabled", "value": true}])
	not zsi.allow with input as bad
}

test_live_alpaca_endpoint_denied if {
	live_ep := concat(".", ["https://api", "alpaca", "markets"])
	bad := json.patch(base_input, [{"op": "add", "path": "/endpoints/-", "value": live_ep}])
	not zsi.allow with input as bad
}

test_tv_cdp_port_9223_denied if {
	bad := json.patch(base_input, [{"op": "add", "path": "/bound_ports/-", "value": 9223}])
	not zsi.allow with input as bad
}

test_banned_library_denied if {
	bad := json.patch(base_input, [{"op": "add", "path": "/dependencies/-", "value": "vectorbt"}])
	not zsi.allow with input as bad
}

test_firewalled_pr_review_denied if {
	bad := json.patch(base_input, [{"op": "add", "path": "/dependencies/-", "value": "kodus-ai"}])
	not zsi.allow with input as bad
}

test_invalid_symbol_stage_denied if {
	bad := json.patch(base_input, [{"op": "replace", "path": "/risk_profile/symbols/0/stage", "value": "UNVERIFIED"}])
	not zsi.allow with input as bad
}
