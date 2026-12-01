package live_surface_test

import data.live_surface as policy
import rego.v1

dynamic := "TIER0_LIVE_DYNAMIC_CONFIDENCE_SIZING_ENABLED"
leverage := "TIER0_LIVE_AUTO_LEVERAGE_HIGH_CONFIDENCE_ENABLED"
micro := "TIER0_LIVE_MICRO_1SHARE_ENABLED"
control := "LIVE_EXECUTION_ENABLED"
cap := "TIER0_LIVE_MAX_NOTIONAL_PCT"
risk := "TIER0_LIVE_RISK_PER_TRADE_PCT"
portfolio := "TIER0_LIVE_MAX_PORTFOLIO_NOTIONAL_PCT"
flags := {control: "false", micro: "true", dynamic: "false", leverage: "false", cap: "0.20", risk: "0.0050", portfolio: "0.60"}
prefix := "exec fnox exec --profile live --no-defaults -- env -u APCA_API_KEY_ID -u APCA_API_SECRET_KEY "
runner := " \"/example/bin/python\" -P -B -m tier0_sota.live.runner --supervise-live"
evidence := [{"kind": "test", "ref": "tests/example.py"}]
unit_error := "unit must assign each of the seven live flags once in the fnox env argument list"
recipe_error := "live-up must assign each of the seven live flags once in the fnox env argument list"
base_error := "sizing requires all four evidenced checklist items to have passed on the base commit"
manifest_error := "head manifest schema, checklist, stage, quantity or launch_flags disagrees with the launch state"
evidence_error := "change checklist evidence and launch flags in separate pull requests"
separation_error := "change the policy separately from the unit, live-up recipe and stage manifest"
description_error := "stage, scanner_entry_max_qty and launch_flags may change only with the launch flags"

launch(f) := concat("", [prefix, concat(" ", sort([sprintf("%s=%s", [k, v]) | some k, v in f])), runner])
checklist(passed, refs) := [{"id": id, "requirement": "Evidence for this exit condition", "passed": passed, "evidence": refs} | some id in ["record", "shared_sizer", "sim_e2e", "protection"]]
e2e := {"schema_version": "tier0.live_e2e_stage.v1", "adr": "ADR-0045", "stage": "E2E", "scanner_entry_max_qty": 1, "launch_flags": object.filter(flags, {control, micro, dynamic, leverage}), "exit_checklist": checklist(false, []), "exit_checklist_passed": false}
ready := object.union(e2e, {"exit_checklist": checklist(true, evidence), "exit_checklist_passed": true})
sized := object.union(flags, {dynamic: "true", leverage: "true", micro: "false"})
automatic := object.union(ready, {"stage": "AUTOMATIC_SIZING", "scanner_entry_max_qty": null, "launch_flags": object.filter(sized, {control, micro, dynamic, leverage})})
current := {"unit": launch(flags), "live_up": launch(flags), "base_manifest": e2e, "head_manifest": e2e, "previous_unit": launch(flags), "previous_live_up": launch(flags), "previous_manifest": e2e, "changed_paths": []}
exit_pr := object.union(current, {"unit": launch(sized), "live_up": launch(sized), "head_manifest": automatic, "base_manifest": ready, "previous_manifest": ready, "changed_paths": [policy.unit_path, "justfile", policy.manifest_path]})

violations(i) := result if result := policy.deny with input as i

test_current_e2e_and_legitimate_two_pr_exit if {
	violations(current) == set()
	violations(object.union(current, {"head_manifest": ready, "changed_paths": [policy.manifest_path]})) == set()
	violations(exit_pr) == set()
}

test_one_assignment_after_single_prefix[case] if {
	target := concat("", [dynamic, "=false"])
	some case, text in {
		"quoted_value_duplicate": replace(current.unit, target, concat(" ", [target, concat("", [dynamic, "=\"true\""])])),
		"quoted_word_duplicate": replace(current.unit, target, concat(" ", [target, concat("", ["'", dynamic, "=true'"])])),
		"environment_directive": concat("\n", [concat("", ["Environment=", dynamic, "=true"]), current.unit]),
		"earlier_assignment": concat("\n", [target, current.unit]),
		"outside_only": concat("\n", [target, replace(current.unit, target, "")]),
		"unlisted_after_prefix": replace(current.unit, target, concat(" ", [target, "TIER0_LIVE_EXTRA=true"])),
		"unlisted_environment": concat("\n", ["Environment=TIER0_LIVE_EXTRA=false", current.unit]),
		"missing_flag": replace(current.unit, target, ""),
		"after_runner": concat("", [replace(current.unit, target, ""), " ", target]),
		"second_fnox": concat("\n", [current.unit, "fnox  exec --profile live"]),
		"different_profile": replace(current.unit, "--profile live", "--profile paper"),
		"non_assignment_argv": replace(current.unit, target, concat(" ", ["/bin/env", target])),
		"missing_runner": replace(current.unit, runner, ""),
	}
	unit_error in violations(object.union(current, {"unit": text}))
	recipe_error in violations(object.union(current, {"live_up": text}))
}

test_quoted_literal_and_line_continuation if {
	text := replace(current.unit, concat("", [dynamic, "=false"]), concat("", ["\\\n  ", dynamic, "=\"false\""]))
	violations(object.union(current, {"unit": text})) == set()
}

test_launch_paths_must_agree if {
	"unit and live-up flags differ" in violations(object.union(current, {"unit": launch(object.union(flags, {cap: "0.1"}))}))
}

test_disallowed_switches[name] if {
	some name in {dynamic, leverage, micro}
	text := launch(object.union(flags, {name: "maybe"}))
	sprintf("%s must be true or false", [name]) in violations(object.union(current, {"unit": text, "live_up": text}))
}

test_live_execution_stays_off if {
	text := launch(object.union(flags, {control: "true"}))
	"LIVE_EXECUTION_ENABLED must be false" in violations(object.union(current, {"unit": text, "live_up": text}))
}

test_caps[name][value] if {
	some name, limit in {cap: 0.20, risk: 0.0050, portfolio: 0.60}
	some value in ["0", "-0.01", sprintf("%v", [limit + 0.0001]), "bogus"]
	text := launch(object.union(flags, {name: value}))
	sprintf("%s must be positive and at most %v", [name, limit]) in violations(object.union(current, {"unit": text, "live_up": text}))
}

test_smaller_caps_pass if {
	text := launch(object.union(flags, {cap: ".01", risk: "1e-4", portfolio: "+0.10"}))
	violations(object.union(current, {"unit": text, "live_up": text})) == set()
}

test_only_evidenced_base_authorizes_sizing[case] if {
	some case, base in {
		"not_passed": e2e,
		"missing_or_unparseable": null,
		"summary_false": object.union(ready, {"exit_checklist_passed": false}),
		"summary_only": object.union(e2e, {"exit_checklist_passed": true}),
		"empty_evidence": object.union(ready, {"exit_checklist": checklist(true, [])}),
		"no_items": object.union(ready, {"exit_checklist": []}),
		"invalid_evidence": object.union(ready, {"exit_checklist": checklist(true, [{"kind": "comment", "ref": "abc"}])}),
	}

	# The head claims every item passed in every case.
	base_error in violations(object.union(exit_pr, {"base_manifest": base}))
}

test_missing_base_does_not_block_safe_e2e if {
	violations(object.union(current, {"base_manifest": null})) == set()
}

test_evidence_and_flags_separate[case] if {
	some case, previous in {
		"passed": object.union(ready, {"exit_checklist": checklist(false, evidence)}),
		"evidence": object.union(ready, {"exit_checklist": checklist(true, [{"kind": "commit", "ref": "abc"}])}),
		"aggregate": object.union(ready, {"exit_checklist_passed": false}),
	}
	evidence_error in violations(object.union(exit_pr, {"previous_manifest": previous}))
}

test_description_only_change[field] if {
	some field, v in {"stage": "AUTOMATIC_SIZING", "scanner_entry_max_qty": 2, "launch_flags": object.union(e2e.launch_flags, {dynamic: "true"})}
	result := violations(object.union(current, {"changed_paths": [policy.manifest_path], "head_manifest": object.union(e2e, {field: v})}))
	description_error in result
	manifest_error in result
}

test_head_truth_table[case] if {
	some case, update in {
		"schema": {"schema_version": "unknown"},
		"adr": {"adr": "wrong"},
		"extra": {"unknown": true},
		"qty": {"scanner_entry_max_qty": null},
		"micro_off": {"launch_flags": object.union(e2e.launch_flags, {micro: "false"})},
		"sizing_on_in_e2e": {"launch_flags": object.union(e2e.launch_flags, {leverage: "true"})},
		"automatic_without_sizing": {"stage": "AUTOMATIC_SIZING", "scanner_entry_max_qty": null},
		"wrong_summary": {"exit_checklist_passed": true},
		"missing_item": {"exit_checklist": array.slice(e2e.exit_checklist, 1, 4)},
		"reordered": {"exit_checklist": array.reverse(e2e.exit_checklist)},
		"passed_without_evidence": {"exit_checklist": checklist(true, [])},
		"bad_evidence_hash": {"exit_checklist": checklist(false, [{"kind": "artifact", "ref": "abc", "sha256": "wrong"}])},
		"short_ref": {"exit_checklist": checklist(false, [{"kind": "artifact", "ref": "x"}])},
	}
	manifest_error in violations(object.union(current, {"head_manifest": object.union(e2e, update)}))
}

test_missing_switch if {
	i := json.patch(current, [{"op": "remove", "path": sprintf("/head_manifest/launch_flags/%s", [dynamic])}])
	manifest_error in violations(i)
}

test_automatic_needs_completion_and_null_qty if {
	every update in [{"exit_checklist": checklist(false, []), "exit_checklist_passed": false}, {"scanner_entry_max_qty": 1}] {
		manifest_error in violations(object.union(exit_pr, {"head_manifest": object.union(automatic, update)}))
	}
}

test_policy_and_live_surface_separate[path][protected] if {
	some path in ["policy/live_surface.rego", "policy/new.jq", policy.workflow_path]
	some protected in [policy.unit_path, "justfile", policy.manifest_path]
	i := object.union(current, {"changed_paths": [path, protected], "live_up": concat("\n", ["# Foreground launch", current.live_up])})
	separation_error in violations(i)
}

test_policy_with_unrelated_justfile_edit_passes if {
	violations(object.union(current, {"changed_paths": ["justfile", "policy/live_surface.rego"]})) == set()
}

test_missing_comparison_fails_closed if {
	"policy input lacks the PR comparison data" in violations(object.remove(current, {"previous_unit"}))
}
