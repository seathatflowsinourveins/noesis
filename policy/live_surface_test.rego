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
evidence := [{"kind": "test", "ref": "tests/example.py"}]
base_error := "sizing requires all four evidenced checklist items to have passed on the base commit"
manifest_error := "head manifest schema, checklist, stage, quantity or launch_flags disagrees with the launch state"
evidence_error := "change checklist evidence and launch flags in separate pull requests"
separation_error := "change the policy separately from the unit, live-up recipe and stage manifest"
description_error := "stage, scanner_entry_max_qty and launch_flags may change only with the launch flags"

launchers(f) := {path: {"launch": concat(" ", ["supervisor", words, "--supervise-live"]), "fixed": []} |
	some path in ["unit", "live_up"]
	words := concat(" ", sort([sprintf("%s=%s", [k, v]) | some k, v in f]))
}

checklist(passed, refs) := [{"id": id, "requirement": "Evidence for this exit condition", "passed": passed, "evidence": refs} | some id in ["record", "shared_sizer", "sim_e2e", "protection"]]
e2e := {"schema_version": "tier0.live_e2e_stage.v1", "adr": "ADR-0045", "stage": "E2E", "scanner_entry_max_qty": 1, "launch_flags": object.filter(flags, {control, micro, dynamic, leverage}), "exit_checklist": checklist(false, []), "exit_checklist_passed": false}
ready := object.union(e2e, {"exit_checklist": checklist(true, evidence), "exit_checklist_passed": true})
sized := object.union(flags, {dynamic: "true", leverage: "true"})
automatic := object.union(ready, {"stage": "AUTOMATIC_SIZING", "scanner_entry_max_qty": null, "launch_flags": object.filter(sized, {control, micro, dynamic, leverage})})
current := {"base_unit": launchers(flags).unit, "base_live_up": launchers(flags).live_up, "unit": launchers(flags).unit, "live_up": launchers(flags).live_up, "base_manifest": e2e, "head_manifest": e2e, "previous_unit": launchers(flags).unit, "previous_live_up": launchers(flags).live_up, "previous_manifest": e2e, "changed_paths": []}
exit_pr := object.union(current, {"unit": launchers(sized).unit, "live_up": launchers(sized).live_up, "head_manifest": automatic, "base_manifest": ready, "previous_manifest": ready, "changed_paths": [policy.unit_path, "justfile", policy.manifest_path]})

violations(i) := result if result := policy.deny with input as i

test_current_e2e if {
	violations(current) == set()
}

test_e2e_eligible_to_exit if {
	violations(object.union(current, {"head_manifest": ready, "changed_paths": [policy.manifest_path]})) == set()
}

test_promotion_depends_on_base if {
	violations(exit_pr) == set()
	violations(object.union(exit_pr, {"base_manifest": e2e})) == {base_error}
}

# Use a ready base for both fixtures. Keep the launchers and the head's flags
# in sync so a disagreement with the stage is the only possible denial.
fixtures := {"E2E": object.union(current, {"base_manifest": ready}), "promoted": exit_pr}

test_stage_switches[fixture][mutation] if {
	some fixture, pr in fixtures
	some mutation, patch in {
		"dynamic sizing true, auto-leverage false": {dynamic: "true", leverage: "false"},
		"dynamic sizing false, auto-leverage true": {dynamic: "false", leverage: "true"},
		"micro false": {micro: "false"},
	}
	governed := object.union(pr.head_manifest.launch_flags, patch)
	launches := launchers(object.union(flags, governed))
	head := object.union(pr.head_manifest, {"launch_flags": governed})
	violations(object.union(pr, object.union(launches, {"head_manifest": head}))) == {manifest_error}
}

test_flags_for_the_other_stage[fixture] if {
	some fixture, pr in fixtures
	opposite := {"E2E": sized, "promoted": flags}[fixture]
	governed := object.filter(opposite, object.keys(e2e.launch_flags))
	launches := launchers(opposite)
	head := object.union(pr.head_manifest, {"launch_flags": governed})
	manifest_error in violations(object.union(pr, object.union(launches, {"head_manifest": head})))
}

test_missing_launch_flag[fixture][name] if {
	some fixture, pr in fixtures
	some name in object.keys(e2e.launch_flags)
	path := sprintf("/head_manifest/launch_flags/%s", [name])
	manifest_error in violations(json.patch(pr, [{"op": "remove", "path": path}]))
}

test_extra_launch_flag[fixture] if {
	some fixture, pr in fixtures
	patch := {"op": "add", "path": "/head_manifest/launch_flags/EXTRA", "value": "false"}
	manifest_error in violations(json.patch(pr, [patch]))
}

test_artifact_needs_sha256[fixture] if {
	some fixture, pr in fixtures
	refs := [{"kind": "artifact", "ref": "artifacts/replay.txt"}]
	head := object.union(pr.head_manifest, {"exit_checklist": checklist(true, refs), "exit_checklist_passed": true})
	manifest_error in violations(object.union(pr, {"head_manifest": head}))
}

test_artifact_digest_and_pointers if {
	refs := [
		{"kind": "artifact", "ref": "artifacts/replay.txt", "sha256": crypto.sha256("replay")},
		{"kind": "test", "ref": "tests/example.py"},
		{"kind": "commit", "ref": "abc"},
		{"kind": "mlflow_run", "ref": "example-run"},
	]
	base := object.union(ready, {"exit_checklist": checklist(true, refs)})
	violations(object.union(exit_pr, {"base_manifest": base})) == set()
}

test_restructured_launch[fixture][path][change] if {
	some fixture, pr in fixtures
	some path in ["unit", "live_up"]
	some change, text in {
		"wrong supervisor mode": replace(pr[path].launch, "--supervise-live", "--observe"),
		"operator comment inside launch": concat("\n", [pr[path].launch, "# operator note"]),
		"reordered words": concat(" ", array.reverse(split(pr[path].launch, " "))),
	}
	head := object.union(pr[path], {"launch": text})
	some msg in violations(object.union(pr, {path: head}))
	contains(msg, "launch text differs from the base")
}

test_every_base_hole_required[path][name] if {
	some path in ["base_unit", "base_live_up"]
	some name in object.keys(flags)
	text := replace(current[path].launch, name, "MISSING")
	base := object.union(current[path], {"launch": text})
	some msg in violations(object.union(current, {path: base}))
	contains(msg, "base launch must have exactly one typed assignment")
}

test_launch_paths_must_agree if {
	"unit and live-up flags differ" in violations(object.union(current, {"unit": launchers(object.union(flags, {cap: "0.1"})).unit}))
}

test_disallowed_switches[name] if {
	some name in {dynamic, leverage, micro}
	launches := launchers(object.union(flags, {name: "maybe"}))
	count(violations(object.union(current, launches))) > 0
}

test_live_execution_stays_off if {
	launches := launchers(object.union(flags, {control: "true"}))
	"LIVE_EXECUTION_ENABLED must be false" in violations(object.union(current, launches))
}

test_caps[name][value] if {
	some name, limit in {cap: 0.20, risk: 0.0050, portfolio: 0.60}
	some value in ["0", "-0.01", sprintf("%v", [limit + 0.0001]), "bogus"]
	launches := launchers(object.union(flags, {name: value}))
	count(violations(object.union(current, launches))) > 0
}

test_smaller_caps_pass if {
	launches := launchers(object.union(flags, {cap: ".01", risk: "0.0001", portfolio: "0.10"}))
	violations(object.union(current, launches)) == set()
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
		"artifact_missing_sha256": object.union(ready, {"exit_checklist": checklist(true, [{"kind": "artifact", "ref": "artifacts/replay.txt"}])}),
		"mixed_sizing_flags": json.patch(ready, [{"op": "replace", "path": sprintf("/launch_flags/%s", [dynamic]), "value": "true"}]),
		"micro_off_after_exit": json.patch(automatic, [{"op": "replace", "path": sprintf("/launch_flags/%s", [micro]), "value": "false"}]),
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

test_automatic_needs_completion_and_null_qty if {
	every update in [{"exit_checklist": checklist(false, []), "exit_checklist_passed": false}, {"scanner_entry_max_qty": 1}] {
		manifest_error in violations(object.union(exit_pr, {"head_manifest": object.union(automatic, update)}))
	}
}

test_policy_and_live_surface_separate[path][protected] if {
	some path in ["policy/live_surface.rego", "policy/new.jq", policy.workflow_path]
	some protected in [policy.unit_path, "justfile", policy.manifest_path]
	i := object.union(current, {"changed_paths": [path, protected], "live_up": object.union(current.live_up, {"fixed": ["changed header"]})})
	separation_error in violations(i)
}

test_policy_with_unrelated_justfile_edit_passes if {
	violations(object.union(current, {"changed_paths": ["justfile", "policy/live_surface.rego"]})) == set()
}

test_missing_comparison_fails_closed if {
	"policy input lacks the PR comparison data" in violations(object.remove(current, {"previous_unit"}))
}
