package tier0.zero_self_invention_test

import rego.v1

import data.tier0.zero_self_invention as zsi

base_input := {
	"tracked_runtime_py": [
		"src/tier0_sota/risk.py",
		"src/tier0_sota/engine.py",
	],
	"accepted_adrs": ["ADR-0005", "ADR-0029"],
	"upstream_map": {
		"files": {
			"src/tier0_sota/risk.py": {"how": "own-logic", "upstream": "own-logic", "adr": "ADR-0005"},
			"src/tier0_sota/engine.py": {"how": "build-on", "upstream": "nautilus_trader", "adr": "ADR-0029"},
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
	"previous_ratchet_cap": 6,
	"previous_runners": [
		"evals/banked_api_sota/planner.py",
		"evals/jev_decision_engine.py",
		"evals/pr_review_eval_v2/ast_diff_context.py",
		"evals/pr_review_eval_v2/meter_and_grade.py",
		"scripts/orca_account_failover.py",
		"scripts/run_promptfoo_live.py",
	],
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
	"compounding_profile": {
		"deterministic_repeat_on_loss": false,
		"compounding_reflection_enabled": true,
		"quarantine_stepdown_enabled": true,
		"paper_lanes_ungated_by_live": true,
		"custom_html_js_dashboard_files": 0,
		"dashboard_bind_hosts": ["127.0.0.1", "127.0.0.1"],
		"manifest_schema": "tier0.philosophy-compounding-manifest.v1",
	},
}

test_valid_noesis_baseline_allows if {
	zsi.allow with input as base_input
	count(zsi.deny) == 0 with input as base_input
}

test_empty_input_denied_fail_closed if {
	not zsi.allow with input as {}
	count(zsi.deny) > 0 with input as {}
}

test_omitted_live_execution_flag_denied if {
	bad := json.patch(base_input, [{"op": "remove", "path": "/risk_profile/live_execution_enabled"}])
	not zsi.allow with input as bad
}

test_negative_unprotected_shares_denied if {
	bad := json.patch(base_input, [{"op": "replace", "path": "/risk_profile/unprotected_shares_count", "value": -1}])
	not zsi.allow with input as bad
}

test_omitted_how_denied if {
	bad := json.patch(base_input, [{"op": "remove", "path": "/upstream_map/files/src~1tier0_sota~1engine.py/how"}])
	not zsi.allow with input as bad
}

test_unaccepted_adr_denied if {
	bad := json.patch(base_input, [{"op": "replace", "path": "/upstream_map/files/src~1tier0_sota~1engine.py/adr", "value": "ADR-9999"}])
	not zsi.allow with input as bad
}

test_non_risk_own_logic_denied if {
	bad := json.patch(base_input, [{"op": "replace", "path": "/upstream_map/files/src~1tier0_sota~1engine.py/how", "value": "own-logic"}])
	not zsi.allow with input as bad
}

test_unmapped_runtime_py_denied if {
	bad := json.patch(base_input, [{"op": "add", "path": "/tracked_runtime_py/-", "value": "scripts/custom_bot.py"}])
	not zsi.allow with input as bad
}

test_ratchet_cap_increase_above_prev_denied if {
	bad := json.patch(base_input, [
		{"op": "replace", "path": "/previous_ratchet_cap", "value": 5},
		{"op": "replace", "path": "/upstream_map/self_invention_debt_register/ratchet_cap", "value": 6},
	])
	not zsi.allow with input as bad
}

test_new_runner_identity_denied if {
	bad := json.patch(base_input, [
		{"op": "replace", "path": "/upstream_map/self_invention_debt_register/runners/5", "value": {"path": "scripts/new.py"}},
	])
	not zsi.allow with input as bad
}

test_slack_ratchet_cap_denied if {
	bad := json.patch(base_input, [{"op": "remove", "path": "/upstream_map/self_invention_debt_register/runners/5"}])
	not zsi.allow with input as bad
}

test_retired_runner_resurrection_denied if {
	bad := json.patch(base_input, [
		{"op": "add", "path": "/tracked_runtime_py/-", "value": "evals/tiers_review_policy.py"},
		{
			"op": "add",
			"path": "/upstream_map/files/evals~1tiers_review_policy.py",
			"value": {"how": "build-on", "upstream": "alibaba/open-code-review", "adr": "ADR-0029"},
		},
	])
	not zsi.allow with input as bad
	some m in zsi.deny with input as bad
	contains(m, "retired")
}

test_stop_loss_above_2pct_denied if {
	bad := json.patch(base_input, [{"op": "replace", "path": "/risk_profile/max_stop_loss_pct", "value": 0.0250}])
	not zsi.allow with input as bad
}

test_live_alpaca_host_with_paper_query_spoof_denied if {
	spoof := concat("", [concat(".", ["https://api", "alpaca", "markets"]), "/v2/orders?ref=", concat(".", ["paper-api", "alpaca", "markets"])])
	bad := json.patch(base_input, [{"op": "add", "path": "/endpoints/-", "value": spoof}])
	not zsi.allow with input as bad
}

test_tv_cdp_port_9223_denied if {
	bad := json.patch(base_input, [{"op": "add", "path": "/bound_ports/-", "value": 9223}])
	not zsi.allow with input as bad
}

test_normalized_banned_libs_and_pr_tools_denied if {
	bad1 := json.patch(base_input, [{"op": "add", "path": "/dependencies/-", "value": "ta-lib"}])
	not zsi.allow with input as bad1
	bad2 := json.patch(base_input, [{"op": "add", "path": "/dependencies/-", "value": "tradingview-ta"}])
	not zsi.allow with input as bad2
	bad3 := json.patch(base_input, [{"op": "add", "path": "/dependencies/-", "value": "pr_agent"}])
	not zsi.allow with input as bad3
	bad4 := json.patch(base_input, [{"op": "add", "path": "/dependencies/-", "value": "mira-ai"}])
	not zsi.allow with input as bad4
}

test_invalid_symbol_stage_denied if {
	bad := json.patch(base_input, [{"op": "replace", "path": "/risk_profile/symbols/0/stage", "value": "UNVERIFIED"}])
	not zsi.allow with input as bad
}

test_missing_compounding_profile_denied if {
	bad := object.remove(base_input, ["compounding_profile"])
	not zsi.allow with input as bad
}

test_deterministic_repeat_on_loss_denied if {
	bad := json.patch(base_input, [{"op": "replace", "path": "/compounding_profile/deterministic_repeat_on_loss", "value": true}])
	not zsi.allow with input as bad
}

test_compounding_reflection_disabled_denied if {
	bad := json.patch(base_input, [{"op": "replace", "path": "/compounding_profile/compounding_reflection_enabled", "value": false}])
	not zsi.allow with input as bad
}

test_quarantine_stepdown_disabled_denied if {
	bad := json.patch(base_input, [{"op": "replace", "path": "/compounding_profile/quarantine_stepdown_enabled", "value": false}])
	not zsi.allow with input as bad
}

test_paper_lanes_gated_by_live_denied if {
	bad := json.patch(base_input, [{"op": "replace", "path": "/compounding_profile/paper_lanes_ungated_by_live", "value": false}])
	not zsi.allow with input as bad
}

test_custom_html_js_dashboard_files_denied if {
	bad := json.patch(base_input, [{"op": "replace", "path": "/compounding_profile/custom_html_js_dashboard_files", "value": 1}])
	not zsi.allow with input as bad
}

test_non_loopback_dashboard_bind_host_denied if {
	bad := json.patch(base_input, [{"op": "replace", "path": "/compounding_profile/dashboard_bind_hosts", "value": ["0.0.0.0"]}])
	not zsi.allow with input as bad
}

test_empty_dashboard_bind_hosts_denied if {
	bad := json.patch(base_input, [{"op": "replace", "path": "/compounding_profile/dashboard_bind_hosts", "value": []}])
	not zsi.allow with input as bad
}

test_invalid_compounding_manifest_schema_denied if {
	bad := json.patch(base_input, [{"op": "replace", "path": "/compounding_profile/manifest_schema", "value": "custom.unverified.v0"}])
	not zsi.allow with input as bad
}

test_canonical_banned_distribution_names_denied if {
	every pkg in ["riskfolio-lib", "zipline-reloaded", "alphalens-reloaded", "ib_async", "pandas-ta-classic", "dash"] {
		bad := json.patch(base_input, [{"op": "add", "path": "/dependencies/-", "value": pkg}])
		not zsi.allow with input as bad
	}
}

test_malformed_array_elements_denied if {
	bad_port := json.patch(base_input, [{"op": "replace", "path": "/bound_ports", "value": ["4001"]}])
	not zsi.allow with input as bad_port
	bad_ep := json.patch(base_input, [{"op": "replace", "path": "/endpoints", "value": [5]}])
	not zsi.allow with input as bad_ep
	bad_dep := json.patch(base_input, [{"op": "replace", "path": "/dependencies", "value": [{"name": "ta-lib"}]}])
	not zsi.allow with input as bad_dep
	bad_sym_null := json.patch(base_input, [{"op": "replace", "path": "/risk_profile/symbols", "value": [null]}])
	not zsi.allow with input as bad_sym_null
	bad_sym_missing := json.patch(base_input, [{"op": "replace", "path": "/risk_profile/symbols", "value": [{"stage": "UNVERIFIED"}]}])
	not zsi.allow with input as bad_sym_missing
}

test_non_object_provenance_entries_denied if {
	bad_null := json.patch(base_input, [{"op": "replace", "path": "/upstream_map/files/src~1tier0_sota~1engine.py", "value": null}])
	not zsi.allow with input as bad_null
	bad_str := json.patch(base_input, [{"op": "replace", "path": "/upstream_map/files/src~1tier0_sota~1engine.py", "value": "broken"}])
	not zsi.allow with input as bad_str
}

test_empty_inventory_and_missing_risk_denied if {
	bad_empty := json.patch(base_input, [
		{"op": "replace", "path": "/tracked_runtime_py", "value": []},
		{"op": "replace", "path": "/upstream_map/files", "value": {}},
		{"op": "replace", "path": "/accepted_adrs", "value": []},
	])
	not zsi.allow with input as bad_empty
	bad_no_risk := json.patch(base_input, [
		{"op": "replace", "path": "/tracked_runtime_py", "value": ["src/tier0_sota/engine.py"]},
		{"op": "remove", "path": "/upstream_map/files/src~1tier0_sota~1risk.py"},
	])
	not zsi.allow with input as bad_no_risk
}

test_alpaca_trailing_dot_and_empty_userinfo_denied if {
	dot_url := concat("", [concat(".", ["https://api", "alpaca", "markets"]), "./v2/orders"])
	bad_dot := json.patch(base_input, [{"op": "add", "path": "/endpoints/-", "value": dot_url}])
	not zsi.allow with input as bad_dot
	empty_ui := concat("", ["https://@", concat(".", ["api", "alpaca", "markets"]), "/v2/orders"])
	bad_ui := json.patch(base_input, [{"op": "add", "path": "/endpoints/-", "value": empty_ui}])
	not zsi.allow with input as bad_ui
}

test_alpaca_empty_port_denied if {
	empty_port := concat("", [concat(".", ["https://api", "alpaca", "markets"]), ":/v2/orders"])
	bad := json.patch(base_input, [{"op": "add", "path": "/endpoints/-", "value": empty_port}])
	not zsi.allow with input as bad
}

test_malformed_retired_runners_denied if {
	bad := json.patch(base_input, [{"op": "replace", "path": "/upstream_map/self_invention_debt_register/retired_runners", "value": [null]}])
	not zsi.allow with input as bad
	bad_runner := json.patch(base_input, [{"op": "replace", "path": "/upstream_map/self_invention_debt_register/runners", "value": [{"path": "  "}]}])
	not zsi.allow with input as bad_runner
}
