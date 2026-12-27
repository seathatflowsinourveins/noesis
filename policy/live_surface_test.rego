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
restructured := "launch text differs from the base beyond the governed values; this gate cannot evaluate a restructured launcher"
unit_error := concat(": ", ["unit", restructured])
live_up_error := concat(": ", ["live_up", restructured])
top_level_error := "justfile: a line outside recipe bodies changed (settings, exports, variables and aliases reach live-up); review it"
sibling_error := "changed path is a live supervisor unit sibling or drop-in"
flags_error := "unit and live-up flags differ"
execution_error := "LIVE_EXECUTION_ENABLED must be false"
lacks_error := "policy input lacks the PR comparison data"
head_tv_evidence_error := "head manifest exit_checklist evidence must not cite TradingView display-only artifacts"
base_tv_evidence_error := "base manifest exit_checklist evidence must not cite TradingView display-only artifacts"

behind(path) := sprintf("%s: branch is behind main's launcher; update the branch", [path])

malformed(path) := sprintf("%s: base launch must have exactly one typed assignment for each governed value", [path])

cap_error(name, limit) := sprintf("%s must be positive and at most %v", [name, limit])

launch(f) := concat(" ", ["supervisor", concat(" ", sort([sprintf("%s=%s", [k, v]) | some k, v in f])), "--supervise-live"])

# The unit is a whole file. Its one Description= line carries the stage text.
unit_text(f) := concat("\n", ["[Unit]", "Description=E2E stage", "", "[Service]", concat("", ["ExecStart=", launch(f)]), ""])

launchers(f) := {"unit": {"launch": unit_text(f), "fixed": []}, "live_up": {"launch": launch(f), "fixed": []}}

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

	# The promoted head keeps its flags, so its new stage fields also lack a flag change.
	expected := {"E2E": {manifest_error}, "promoted": {manifest_error, description_error}}[fixture]
	violations(object.union(pr, object.union(launches, {"head_manifest": head}))) == expected
}

test_missing_launch_flag[fixture][name] if {
	some fixture, pr in fixtures
	some name in object.keys(e2e.launch_flags)
	path := sprintf("/head_manifest/launch_flags/%s", [name])
	violations(json.patch(pr, [{"op": "remove", "path": path}])) == {manifest_error}
}

test_extra_launch_flag[fixture] if {
	some fixture, pr in fixtures
	patch := {"op": "add", "path": "/head_manifest/launch_flags/EXTRA", "value": "false"}
	violations(json.patch(pr, [patch])) == {manifest_error}
}

test_artifact_needs_sha256[fixture] if {
	some fixture, pr in fixtures
	refs := [{"kind": "artifact", "ref": "artifacts/replay.txt"}]
	head := object.union(pr.head_manifest, {"exit_checklist": checklist(true, refs), "exit_checklist_passed": true})

	# The promoted head also changes its flags with this new evidence.
	expected := {"E2E": {manifest_error}, "promoted": {manifest_error, evidence_error}}[fixture]
	violations(object.union(pr, {"head_manifest": head})) == expected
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
	violations(object.union(pr, {path: head})) == {concat(": ", [path, restructured])}
}

# A base surface and the merge base share the malformed text; the head is well formed.
with_base(path, text) := object.union(current, {
	concat("_", ["base", path]): object.union(current[path], {"launch": text}),
	concat("_", ["previous", path]): object.union(current[path], {"launch": text}),
})

# J1: justfile lines outside recipe bodies travel in live_up.fixed and must equal the base.
# They have their own denial, separate from the live-up recipes (J2).
test_top_level_lines_compared if {
	head := object.union(current.live_up, {"fixed": ["export BASH_ENV := \"x\""]})
	violations(object.union(current, {"live_up": head, "changed_paths": ["justfile"]})) == {top_level_error}
}

test_top_level_and_live_up_lines_compared if {
	launch := replace(current.live_up.launch, "--supervise-live", "--observe")
	head := {"fixed": ["export BASH_ENV := \"x\""], "launch": launch}
	violations(object.union(current, {"live_up": head, "changed_paths": ["justfile"]})) == {top_level_error, live_up_error}
}

# A branch that did not touch the justfile is behind a top-level change on main.
test_stale_top_level_line if {
	moved := object.union(current.live_up, {"fixed": ["x := \"1\""]})
	violations(object.union(current, {"base_live_up": moved})) == {behind("live_up")}
	violations(object.union(current, {"base_live_up": moved, "live_up": moved})) == set()
}

test_every_base_hole_required[path][name] if {
	some path in ["unit", "live_up"]
	some name in object.keys(flags)
	violations(with_base(path, replace(current[path].launch, name, "MISSING"))) == {malformed(path)}
}

test_base_stage_line_required[case] if {
	some case, text in {
		"missing": replace(current.unit.launch, "Description=", "X-Description="),
		"repeated": replace(current.unit.launch, "[Service]", "Description=second\n[Service]"),
		"continues a line": replace(current.unit.launch, "[Unit]", "[Unit]\nX-Note=a \\"),
		# systemd skips a comment line inside a continuation.
		"continues through a comment": replace(current.unit.launch, "[Unit]", "[Unit]\nX-Note=a \\\n# note"),
	}
	violations(with_base("unit", text)) == {malformed("unit")}
}

test_stage_text_is_the_eighth_hole if {
	text := replace(current.unit.launch, "E2E stage", "automatic sizing stage: sized entries")
	violations(object.union(current, {"unit": object.union(current.unit, {"launch": text})})) == set()
}

test_stage_text_is_typed[case] if {
	some case, value in {
		"carriage return": "E2E\rExecStart=other",
		"NUL": "E2E\u0000",
		"tab": "E2E\tstage",
		"backslash": "E2E stage \\",
		"new line": "E2E\nExecStartPost=/bin/true",
	}
	text := replace(current.unit.launch, "Description=E2E stage", concat("", ["Description=", value]))
	violations(object.union(current, {"unit": object.union(current.unit, {"launch": text})})) == {unit_error}
}

test_stale_launcher[path] if {
	some path in ["unit", "live_up"]
	moved := object.union(current[path], {"launch": replace(current[path].launch, "--supervise-live", "--observe")})
	violations(object.union(current, {concat("_", ["base", path]): moved})) == {behind(path)}

	# An updated branch carries the base's launcher and is judged against it.
	violations(object.union(current, {concat("_", ["base", path]): moved, path: moved})) == set()
}

test_unit_siblings[path] if {
	some path in [
		concat("", [policy.unit_path, ".d/override.conf"]),
		"docker/systemd/tier0-live-supervisor-other.timer",
		"docker/systemd/tier0-live-supervisor.x\n::notice::spoofed\n## No violations.",
	]
	violations(object.union(current, {"changed_paths": [path]})) == {sibling_error}
}

test_other_unit_paths_pass if {
	violations(object.union(current, {"changed_paths": ["docker/systemd/other.service", policy.unit_path]})) == set()
}

test_launch_paths_must_agree if {
	violations(object.union(current, {"unit": launchers(object.union(flags, {cap: "0.1"})).unit})) == {flags_error}
}

# A value outside its type fails the template, so the comparison reports it.
test_disallowed_switches[name] if {
	some name in {dynamic, leverage, micro}
	launches := launchers(object.union(flags, {name: "maybe"}))
	violations(object.union(current, launches)) == {unit_error, live_up_error}
}

test_live_execution_stays_off if {
	launches := launchers(object.union(flags, {control: "true"}))
	violations(object.union(current, launches)) == {execution_error, manifest_error}
}

test_caps[name][value] if {
	some name, limit in {cap: 0.20, risk: 0.0050, portfolio: 0.60}
	some value, expected in {
		"0": {cap_error(name, limit)},
		sprintf("%v", [limit + 0.0001]): {cap_error(name, limit)},
		"-0.01": {unit_error, live_up_error},
		"bogus": {unit_error, live_up_error},
	}
	launches := launchers(object.union(flags, {name: value}))
	violations(object.union(current, launches)) == expected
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
	violations(object.union(exit_pr, {"base_manifest": base})) == {base_error}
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
	violations(object.union(exit_pr, {"previous_manifest": previous})) == {evidence_error}
}

test_description_only_change[field] if {
	some field, v in {"stage": "AUTOMATIC_SIZING", "scanner_entry_max_qty": 2, "launch_flags": object.union(e2e.launch_flags, {dynamic: "true"})}
	result := violations(object.union(current, {"changed_paths": [policy.manifest_path], "head_manifest": object.union(e2e, {field: v})}))
	result == {description_error, manifest_error}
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
	violations(object.union(current, {"head_manifest": object.union(e2e, update)})) == {manifest_error}
}

test_automatic_needs_completion_and_null_qty if {
	# Withdrawn evidence also changes the checklist together with the flags.
	incomplete := {"exit_checklist": checklist(false, []), "exit_checklist_passed": false}
	violations(object.union(exit_pr, {"head_manifest": object.union(automatic, incomplete)})) == {manifest_error, evidence_error}
	violations(object.union(exit_pr, {"head_manifest": object.union(automatic, {"scanner_entry_max_qty": 1})})) == {manifest_error}
}

test_policy_and_live_surface_separate[path][protected] if {
	some path in ["policy/live_surface.rego", "policy/new.jq", policy.workflow_path]
	some protected in [policy.unit_path, "justfile", policy.manifest_path]
	i := object.union(current, {"changed_paths": [path, protected], "live_up": object.union(current.live_up, {"fixed": ["changed header"]})})
	violations(i) == {separation_error, top_level_error}
}

test_policy_with_unrelated_justfile_edit_passes if {
	violations(object.union(current, {"changed_paths": ["justfile", "policy/live_surface.rego"]})) == set()
}

test_missing_comparison_fails_closed if {
	violations(object.remove(current, {"previous_unit"})) == {lacks_error}
}

tv_display_only_refs := [
	"alert_after_performance.parquet",
	"artifacts/alert_after_performance.parquet",
	"live_tv_alert_manifest.json",
	"live_meta_trend_manifest.json",
	"live_tv_alert_manifest.json.receipt.json",
	"live_meta_trend_manifest.json.receipt.json",
	"tv_alert_events.parquet",
	"tv_publication_receipts.parquet",
	"tv-publisher/state/snapshots/20261224T180000.000000Z/manifest.json",
	"tv_publisher/state/snapshots/20261224T180000.000000Z/manifest.json",
	"wsl_24x5_daemon_manifest.json",
	"artifacts/wsl_24x5_daemon_manifest.json",
	"wsl_24x5_alert_ledger.sqlite3",
	"wsl_24x5_alert_ledger_synthetic.sqlite3",
	"wsl_24x5_grader_checkpoints.sqlite3",
	"artifacts/wsl_24x5_grader_checkpoints.sqlite3",
	"tv_alert_ledger.sqlite3",
	"snapshots/20261226T000000.000000Z/tv_publications.parquet",
	"snapshots/20261226T000000.000000Z/tv_publication_symbols.parquet",
	"tv_alert_publication_events.parquet",
	"tv_alert_publication_counts.parquet",
	"tv_alert_dispatches.parquet",
	"tv_publish_state.json",
	"tv_health_snapshots.parquet",
	"offline_diagnostics.parquet",
	"staged_tv_presets.json",
	"tv_display_alerts.parquet",
	"manifests/tv_sota_pack/live_half_auto_tickets.json",
	"manifests\\tv_sota_pack\\tv_order_presets.json",
	"tv_half_auto_audit.duckdb",
	"tv_staged_presets.parquet",
	"tv_cloud_mcp_sync.json",
	"TV_PUBLISHER_LEDGER.DUCKDB",
	"src/tier0_sota/tv/publisher.py",
	"src/tier0_sota/live/sip_outcome_grader.py",
]

test_head_manifest_denies_tv_display_only_evidence[ref] if {
	some ref in tv_display_only_refs
	item0 := object.union(e2e.exit_checklist[0], {
		"passed": true,
		"evidence": [{"kind": "artifact", "ref": ref, "sha256": crypto.sha256("obs")}],
	})
	head := object.union(e2e, {"exit_checklist": array.concat([item0], array.slice(e2e.exit_checklist, 1, 4))})
	violations(object.union(current, {"head_manifest": head, "changed_paths": [policy.manifest_path]})) == {manifest_error, head_tv_evidence_error}
}

test_base_manifest_denies_tv_display_only_evidence_for_sizing[ref] if {
	some ref in tv_display_only_refs
	item0 := object.union(ready.exit_checklist[0], {
		"passed": true,
		"evidence": [{"kind": "artifact", "ref": ref, "sha256": crypto.sha256("obs")}],
	})
	bad_base := object.union(ready, {"exit_checklist": array.concat([item0], array.slice(ready.exit_checklist, 1, 4))})
	violations(object.union(exit_pr, {"base_manifest": bad_base})) == {base_error, base_tv_evidence_error}
}

test_head_manifest_f1_counterexample_alert_after_performance_denied if {
	obs_ref := [{"kind": "artifact", "ref": "alert_after_performance.parquet", "sha256": crypto.sha256("f1-counterexample")}]
	head := object.union(ready, {"exit_checklist": checklist(true, obs_ref)})
	violations(object.union(current, {"head_manifest": head, "changed_paths": [policy.manifest_path]})) == {manifest_error, head_tv_evidence_error}
}

test_non_display_control_artifact_allowed_on_head_and_base if {
	ctrl := [{"kind": "artifact", "ref": "artifacts/control.json", "sha256": crypto.sha256("ctrl")}]
	head := object.union(ready, {"exit_checklist": checklist(true, ctrl)})
	violations(object.union(current, {"head_manifest": head, "changed_paths": [policy.manifest_path]})) == set()
	base_ctrl := object.union(ready, {"exit_checklist": checklist(true, ctrl)})
	violations(object.union(exit_pr, {"base_manifest": base_ctrl, "previous_manifest": base_ctrl, "head_manifest": object.union(automatic, {"exit_checklist": checklist(true, ctrl)})})) == set()
}
