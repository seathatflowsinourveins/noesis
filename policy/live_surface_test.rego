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
interpreters := {"unit": `"$HOME/noesis/.venv/bin/python"`, "live_up": `"{{wsl_venv}}/bin/python"`}
runner := "-P -B -m tier0_sota.live.runner --supervise-live"
evidence := [{"kind": "test", "ref": "tests/example.py"}]
unit_error := "unit must have a well-formed supervisor launch with each of the seven live flags assigned once in the fnox env argument list"
recipe_error := "live-up must have a well-formed supervisor launch with each of the seven live flags assigned once in the fnox env argument list"
base_error := "sizing requires all four evidenced checklist items to have passed on the base commit"
manifest_error := "head manifest schema, checklist, stage, quantity or launch_flags disagrees with the launch state"
evidence_error := "change checklist evidence and launch flags in separate pull requests"
separation_error := "change the policy separately from the unit, live-up recipe and stage manifest"
description_error := "stage, scanner_entry_max_qty and launch_flags may change only with the launch flags"

launchers(f) := {path: concat(" ", [trim_space(prefix), words, interpreter, runner]) |
	some path, interpreter in interpreters
	words := concat(" ", sort([sprintf("%s=%s", [k, v]) | some k, v in f]))
}

checklist(passed, refs) := [{"id": id, "requirement": "Evidence for this exit condition", "passed": passed, "evidence": refs} | some id in ["record", "shared_sizer", "sim_e2e", "protection"]]
e2e := {"schema_version": "tier0.live_e2e_stage.v1", "adr": "ADR-0045", "stage": "E2E", "scanner_entry_max_qty": 1, "launch_flags": object.filter(flags, {control, micro, dynamic, leverage}), "exit_checklist": checklist(false, []), "exit_checklist_passed": false}
ready := object.union(e2e, {"exit_checklist": checklist(true, evidence), "exit_checklist_passed": true})
sized := object.union(flags, {dynamic: "true", leverage: "true"})
automatic := object.union(ready, {"stage": "AUTOMATIC_SIZING", "scanner_entry_max_qty": null, "launch_flags": object.filter(sized, {control, micro, dynamic, leverage})})
current := {"unit": launchers(flags).unit, "live_up": launchers(flags).live_up, "base_manifest": e2e, "head_manifest": e2e, "previous_unit": launchers(flags).unit, "previous_live_up": launchers(flags).live_up, "previous_manifest": e2e, "changed_paths": []}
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

test_operator_comment_mentions_assignment[path] if {
	some path in ["unit", "live_up"]
	text := concat("\n", ["    # Keep TIER0_LIVE_MICRO_1SHARE_ENABLED=true for fnox exec", current[path]])
	violations(object.union(current, {path: text})) == set()
}

surface_errors := {"unit": unit_error, "live_up": recipe_error}

test_different_executable[fixture][path][word] if {
	some fixture, pr in fixtures
	some path, err in surface_errors
	some word in ({`"/bin/echo"`, interpreters.unit, interpreters.live_up} - {interpreters[path]})
	text := replace(pr[path], interpreters[path], word)
	err in violations(object.union(pr, {path: text}))
}

# Keep the legal launch intact. Either the extra fnox invocation or its
# extra governed assignment must invalidate this surface, even after promotion.
decoy_commands := {
	"absolute fnox": "/usr/bin/fnox",
	"nice": "nice -n 5 fnox",
	"nohup": "nohup fnox",
	"exec -a": "exec -a name fnox",
	"command fnox": "command fnox",
	"sh -c": "sh -c 'fnox",
}

test_decoy_launch[fixture][path][wrapper][position] if {
	some fixture, pr in fixtures
	some path, err in surface_errors
	some wrapper, command in decoy_commands
	args := trim_prefix(pr[path], "exec fnox")
	enabled := replace(args, concat("", [dynamic, "=false"]), concat("", [dynamic, "=true"]))
	line := concat("", [command, enabled, object.get({"sh -c": "'"}, wrapper, "")])
	some position, lines in {"before": [line, pr[path]], "after": [pr[path], line]}
	policy.deny[err] with input as object.union(pr, {path: concat("\n", lines)})
}

test_hidden_assignment[fixture][path][form] if {
	some fixture, pr in fixtures
	some path, err in surface_errors
	some form, word in {
		"IFS": concat("", ["X=${IFS}", dynamic, "=true"]),
		"shell variable": "X=$extra",
	}

	# A shell variable can come from the caller. Its value must never become a
	# second env argument, regardless of whether its definition is visible.
	text := replace(pr[path], prefix, concat("", [prefix, word, " "]))
	err in violations(object.union(pr, {path: text}))
}

test_hidden_assignment_through_local_variable[fixture][path] if {
	some fixture, pr in fixtures
	some path, err in surface_errors
	definition := sprintf(`extra=${IFS}%s=true;`, [dynamic])
	text := replace(pr[path], prefix, concat("", [prefix, "X=$extra "]))
	err in violations(object.union(pr, {path: concat("\n", [definition, text])}))
}

test_systemd_escaped_space_assignment[fixture] if {
	some fixture, pr in fixtures
	word := sprintf(`X=\s%s=true`, [dynamic])
	text := replace(pr.unit, prefix, concat("", [prefix, word, " "]))
	unit_error in violations(object.union(pr, {"unit": text}))
}

test_env_before_fnox_cannot_split[fixture][path] if {
	some fixture, pr in fixtures
	some path, err in surface_errors
	text := replace(pr[path], "exec fnox", "exec env X=$extra fnox")
	err in violations(object.union(pr, {path: text}))
}

test_recipe_trailing_operator_comment[fixture] if {
	some fixture, pr in fixtures
	note := concat("", [" # operator note: ", dynamic, "=true and fnox exec"])
	text := concat("", [pr.live_up, note])
	violations(object.union(pr, {"live_up": text})) == set()
}

test_recipe_comment_boundaries[fixture] if {
	some fixture, pr in fixtures
	assignment := concat("", [dynamic, "=true"])

	# A quoted hash is an argument. A comment ending in a backslash cannot
	# absorb an active assignment on the next physical line.
	quoted := sprintf(`%s " # %s"`, [pr.live_up, assignment])
	following := sprintf("%s # operator note \\\nexport %s", [pr.live_up, assignment])
	every text in [quoted, following] {
		recipe_error in violations(object.union(pr, {"live_up": text}))
	}
}

test_assignment_after_launch[path] if {
	some path, err in {"unit": unit_error, "live_up": recipe_error}
	text := concat("\n", [current[path], "    export TIER0_LIVE_MICRO_1SHARE_ENABLED=true"])
	err in violations(object.union(current, {path: text}))
}

test_blank_line_in_recipe if {
	before := concat("\n\n", ["    set -eu", current.live_up])
	violations(object.union(current, {"live_up": before})) == set()
	after := concat("\n\n", [current.live_up, "    export TIER0_LIVE_MICRO_1SHARE_ENABLED=true"])
	recipe_error in violations(object.union(current, {"live_up": after}))
}

test_broken_quote_after_assignments[path][mutation] if {
	some path, err in {"unit": unit_error, "live_up": recipe_error}
	some mutation, text in {
		"executable missing closing quote": replace(current[path], "/bin/python\"", "/bin/python"),
		"unterminated argument after runner": concat("", [current[path], " \"unfinished"]),
		"unmatched single quote after runner": concat("", [current[path], "'"]),
	}
	err in violations(object.union(current, {path: text}))
}

test_balanced_runner_arguments if {
	text := replace(current.live_up, "-P -B", "-B -P")
	violations(object.union(current, {"live_up": concat("", [text, " \"two words\""])})) == set()
}

test_systemd_command_closing_quote if {
	command := concat("\n", ["ExecStart=:/usr/bin/env bash -lc 'set -eu; \\", current.unit])
	violations(object.union(current, {"unit": concat("", [command, "'"])})) == set()
	unit_error in violations(object.union(current, {"unit": command}))
}

test_one_assignment_after_single_prefix[path][case] if {
	some path, err in {"unit": unit_error, "live_up": recipe_error}
	target := concat("", [dynamic, "=false"])
	some case, text in {
		"quoted_value_duplicate": replace(current[path], target, concat(" ", [target, concat("", [dynamic, "=\"true\""])])),
		"quoted_word_duplicate": replace(current[path], target, concat(" ", [target, concat("", ["'", dynamic, "=true'"])])),
		"environment_directive": concat("\n", [concat("", ["Environment=", dynamic, "=true"]), current[path]]),
		"earlier_assignment": concat("\n", [target, current[path]]),
		"outside_only": concat("\n", [target, replace(current[path], target, "")]),
		"unlisted_after_prefix": replace(current[path], target, concat(" ", [target, "TIER0_LIVE_EXTRA=true"])),
		"unlisted_environment": concat("\n", ["Environment=TIER0_LIVE_EXTRA=false", current[path]]),
		"missing_flag": replace(current[path], target, ""),
		"after_runner": concat("", [replace(current[path], target, ""), " ", target]),
		"second_fnox": concat("\n", [current[path], "fnox  exec --profile live"]),
		"different_profile": replace(current[path], "--profile live", "--profile paper"),
		"non_assignment_argv": replace(current[path], target, concat(" ", ["/bin/env", target])),
		"missing_runner": replace(current[path], runner, ""),
		"wrong_runner_module": replace(current[path], "tier0_sota.live.runner", "other.module"),
	}
	err in violations(object.union(current, {path: text}))
}

test_quoted_literal_and_line_continuation if {
	text := replace(current.unit, concat("", [dynamic, "=false"]), concat("", ["\\\n  ", dynamic, "=\"false\""]))
	violations(object.union(current, {"unit": text})) == set()
}

test_launch_paths_must_agree if {
	"unit and live-up flags differ" in violations(object.union(current, {"unit": launchers(object.union(flags, {cap: "0.1"})).unit}))
}

test_disallowed_switches[name] if {
	some name in {dynamic, leverage, micro}
	launches := launchers(object.union(flags, {name: "maybe"}))
	sprintf("%s must be true or false", [name]) in violations(object.union(current, launches))
}

test_live_execution_stays_off if {
	launches := launchers(object.union(flags, {control: "true"}))
	"LIVE_EXECUTION_ENABLED must be false" in violations(object.union(current, launches))
}

test_caps[name][value] if {
	some name, limit in {cap: 0.20, risk: 0.0050, portfolio: 0.60}
	some value in ["0", "-0.01", sprintf("%v", [limit + 0.0001]), "bogus"]
	launches := launchers(object.union(flags, {name: value}))
	sprintf("%s must be positive and at most %v", [name, limit]) in violations(object.union(current, launches))
}

test_smaller_caps_pass if {
	launches := launchers(object.union(flags, {cap: ".01", risk: "1e-4", portfolio: "+0.10"}))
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
	i := object.union(current, {"changed_paths": [path, protected], "live_up": concat("\n", ["# Foreground launch", current.live_up])})
	separation_error in violations(i)
}

test_policy_with_unrelated_justfile_edit_passes if {
	violations(object.union(current, {"changed_paths": ["justfile", "policy/live_surface.rego"]})) == set()
}

test_missing_comparison_fails_closed if {
	"policy input lacks the PR comparison data" in violations(object.remove(current, {"previous_unit"}))
}
