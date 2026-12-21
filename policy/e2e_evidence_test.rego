package e2e_evidence_test

import data.e2e_evidence
import rego.v1

valid_sha := "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"

base_opposite := {
	"schema_version": 1,
	"audit_mode": "opposite_family",
	"audit_verdict": "CONVERGED",
	"author_family": "google",
	"author_model": "gemini-4-neon-xhigh",
	"reviewer_family": "anthropic",
	"reviewer_model": "claude-opus-5-5-high",
	"audit_rounds": 1,
	"p0_count": 0,
	"p1_count": 0,
	"p2_count": 0,
	"forbidden_script_count": 0,
	"gitleaks_exit": 0,
	"opa_eval_fail_closed_exit": 0,
	"browser_check": "pass",
	"visual_review_machine_receipt": "passed",
	"visual_review_agent_perceptual": "passed",
	"file_sha256s": {"README.md": valid_sha},
}

base_google_quorum := object.union(base_opposite, {
	"audit_mode": "multi_google_quorum_waived",
	"reviewer_family": "google",
	"reviewer_model": "gemini-helium-xhigh",
	"audit_waiver": {
		"authorized_by": "owner",
		"scope": "multi_google_family_quorum",
	},
	"panel_models": [
		"gemini-4-neon-xhigh",
		"gemini-4-carbon-high",
		"gemini-4-hydrogen-xhigh",
		"gemini-helium-xhigh",
	],
})

test_opposite_family_allows if {
	e2e_evidence.allow with input as base_opposite
	count(e2e_evidence.deny) == 0 with input as base_opposite
}

test_bot_author_with_human_frontier_reviewer_allows if {
	x := object.union(base_opposite, {"author_family": "bot", "author_model": "dependabot-v2"})
	e2e_evidence.allow with input as x
}

test_google_quorum_waived_allows if {
	e2e_evidence.allow with input as base_google_quorum
	count(e2e_evidence.deny) == 0 with input as base_google_quorum
}

test_non_visual_allowlisted_with_paths_allows if {
	x := object.union(object.remove(base_opposite, ["file_sha256s"]), {
		"file_sha256s": {"adrs/ADR-0001.md": valid_sha},
		"visual_scope": "non_visual_allowlisted",
		"non_visual_allowlist_paths": ["adrs/"],
		"browser_check": "not-applicable",
		"visual_review_machine_receipt": "not-applicable",
		"visual_review_agent_perceptual": "not-applicable",
	})
	e2e_evidence.allow with input as x
}

test_non_visual_uncovered_or_visual_file_denied if {
	# Uncovered README.md despite adrs/ allowlist
	u := object.union(base_opposite, {
		"visual_scope": "non_visual_allowlisted",
		"non_visual_allowlist_paths": ["adrs/"],
		"browser_check": "not-applicable",
		"visual_review_machine_receipt": "not-applicable",
		"visual_review_agent_perceptual": "not-applicable",
	})
	not e2e_evidence.allow with input as u

	# Visual file extension under allowlisted directory
	v := object.union(object.remove(u, ["file_sha256s"]), {"file_sha256s": {"adrs/diagram.png": valid_sha}})
	not e2e_evidence.allow with input as v

	# Path traversal escape
	t := object.union(object.remove(u, ["file_sha256s"]), {"file_sha256s": {"adrs/../ui/page.html": valid_sha}})
	not e2e_evidence.allow with input as t
}

test_non_visual_without_paths_denied if {
	x := object.union(base_opposite, {
		"visual_scope": "non_visual_allowlisted",
		"browser_check": "not-applicable",
		"visual_review_machine_receipt": "not-applicable",
		"visual_review_agent_perceptual": "not-applicable",
	})
	not e2e_evidence.allow with input as x
	y := object.union(x, {"non_visual_allowlist_paths": [""]})
	not e2e_evidence.allow with input as y
	z := object.union(x, {"non_visual_allowlist_paths": [null]})
	not e2e_evidence.allow with input as z
}

test_bot_reviewer_denied if {
	x := object.union(base_opposite, {"reviewer_family": "bot"})
	not e2e_evidence.allow with input as x
	"bot_cannot_review" in e2e_evidence.deny with input as x
}

test_padded_bot_reviewer_denied if {
	x := object.union(base_opposite, {"reviewer_family": " BOT "})
	not e2e_evidence.allow with input as x
	"bot_cannot_review" in e2e_evidence.deny with input as x
}

test_same_family_without_waiver_denied if {
	x := object.union(base_opposite, {"reviewer_family": "google", "reviewer_model": "gemini-helium-xhigh"})
	not e2e_evidence.allow with input as x
}

test_same_model_denied_even_with_waiver if {
	x := object.union(base_google_quorum, {"reviewer_model": "gemini-4-neon-xhigh"})
	not e2e_evidence.allow with input as x
}

test_alias_double_counting_and_self_review_denied if {
	x := object.union(base_google_quorum, {
		"author_model": "gemini-4-neon",
		"reviewer_model": "gemini-4-neon-xhigh",
		"panel_models": [
			"gemini-4-neon",
			"gemini-4-neon-xhigh",
			"gemini-helium-xhigh",
		],
	})
	not e2e_evidence.allow with input as x
}

test_quorum_fewer_than_3_distinct_models_denied if {
	x := object.union(base_google_quorum, {"panel_models": ["gemini-4-neon-xhigh", "gemini-helium-xhigh"]})
	not e2e_evidence.allow with input as x
}

test_quorum_nonzero_p2_denied if {
	x := object.union(base_google_quorum, {"p2_count": 1})
	not e2e_evidence.allow with input as x
}

test_p1_nonzero_denied if {
	x := object.union(base_opposite, {"p1_count": 1})
	not e2e_evidence.allow with input as x
}

test_float_rounds_denied if {
	x := object.union(base_opposite, {"audit_rounds": 1.5})
	not e2e_evidence.allow with input as x
}

test_round_breaker_exceeded_denied if {
	x := object.union(base_opposite, {"audit_rounds": 3})
	not e2e_evidence.allow with input as x
	"audit_round_circuit_breaker_exceeded" in e2e_evidence.deny with input as x
}

test_pending_visual_receipt_denied if {
	x := object.union(base_opposite, {"visual_review_machine_receipt": "pending"})
	not e2e_evidence.allow with input as x
}

test_py_sh_and_trailing_whitespace_denied if {
	x := object.union(base_opposite, {"file_sha256s": {"evil.py": valid_sha}})
	not e2e_evidence.allow with input as x
	y := object.union(base_opposite, {"file_sha256s": {"evil.py ": valid_sha}})
	not e2e_evidence.allow with input as y
	z := object.union(base_opposite, {"file_sha256s": {"evil.sh ": valid_sha}})
	not e2e_evidence.allow with input as z
}

test_absent_fields_fail_closed if {
	not e2e_evidence.allow with input as {}
	not e2e_evidence.allow with input as object.remove(base_opposite, ["reviewer_family"])
	not e2e_evidence.allow with input as object.remove(base_opposite, ["visual_review_machine_receipt"])
	not e2e_evidence.allow with input as object.remove(base_opposite, ["file_sha256s"])
}
