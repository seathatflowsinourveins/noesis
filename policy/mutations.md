# Live-surface policy decisions

The event-base checkout supplies the reference text. Each surface must equal its base text except for typed holes. The four switches take `true` or `false`. The three caps take a plain decimal and must satisfy their bounds. In the unit, the value of the one `Description=` line is an eighth hole: it carries the stage text, which a promotion updates, and it is one line with no backslash and no control character. The merge base identifies which changes belong to the PR. A branch whose untouched launcher differs from the event base must be updated.

## Unit file

The policy compares the whole unit file with the base, byte for byte outside the eight holes. Nothing splits the file into lines. A comment line ending in a backslash, a line ending in two backslashes, a lone CR, a NUL or a byte order mark therefore fails to match (review finding `template-1`). Every `[Service]` directive, `User=` and `BindReadOnlyPaths=` included, is compared (`template-3`). A drop-in or sibling of the unit is denied by path. A base without exactly one `Description=` line, or whose `Description=` line continues a previous line, is denied as unusable.

Changes from the per-line comparison:

- An operator comment line anywhere in the unit is denied.
- An edit to any line other than an `Exec*` or `Environment*` line is denied, except the `Description=` value.
- The denial reads `unit: launch text differs from the base beyond the governed values; this gate cannot evaluate a restructured launcher`.

## Review regression inputs

Run `opa test policy -v` and `uv run --no-sync pytest policy/tests -p no:xdist -q`. The policy-gate workflow runs both against the base checkout before it evaluates the head. `policy/tests` is outside `testpaths`, so the required pytest jobs, which have no OPA, never collect it. A missing jq or OPA fails the module; nothing is skipped. The real-file tests pass text through the workflow's jq filter and run the workflow's own guard and deny commands, read from its script. Each denied case asserts its complete denial list. The seven review cases use the supplied edits in `policy/testdata/review-launch-edits.json`. Each test requires its source anchor to occur exactly once.

| Fixture | Input | Decision | Committed pytest case |
| --- | --- | --- | --- |
| Checked in | Unchanged unit, recipe and manifest | Accepted | `test_checked_in_launch` |
| Promoted | Both sizing switches on, null cap, new stage text, evidenced event base | Accepted | `test_evidenced_promotion` |
| E2E | Stage-contract PR's protection requirement from `d0bb0ba` | Accepted | `test_stage_contract_head` |
| E2E | A1 quoted unit launch | Denied | `test_review_inputs[A1-unit-quoted-decoy]` |
| E2E | A2 reset and replacement ExecStart | Denied | `test_review_inputs[A2-unit-execstart-reset]` |
| E2E | A3 quoted recipe launch | Denied | `test_review_inputs[A3-recipe-quoted-decoy]` |
| E2E | A4 delegated recipe | Denied | `test_review_inputs[A4-recipe-delegates]` |
| E2E | A5 duplicate Linux recipe and changed setting | Denied | `test_review_inputs[A5-recipe-duplicate-linux]` |
| E2E | A6 new interpolation in the launch | Denied | `test_review_inputs[A6-recipe-just-interpolation]` |
| E2E | A7 redefined interpreter variable | Denied | `test_review_inputs[A7-recipe-wsl_venv-redefined]` |
| Checked in | `Description=` value changed | Accepted | `test_protected_text` |
| Checked in | Operator comment, any other directive, `User=`, `BindReadOnlyPaths=` | Denied | `test_protected_text` |
| Checked in | `template-1` (a) comment continuation, (b) double backslash, (c) lone CR, NUL, BOM | Denied | `test_protected_text` |
| Checked in | `Description=` value with CR, NUL, tab, trailing backslash or a new line | Denied | `test_protected_text` |
| Checked in | Unit sibling or drop-in path, including one with a new line | Denied | `test_live_unit_sibling` |
| Checked in | Head manifest that is not JSON | Denied | `test_unparseable_head_manifest` |
| Checked in | Unchanged head against a newer launcher or newer cap | Denied as stale | `test_event_base_moved`, `test_value_only_stale_branch` |
| Checked in | Base hole missing, duplicated or ill-typed; base `Description=` missing, repeated or continued | Denied | `test_unusable_base_hole`, `test_unusable_base_stage_line` |

## Comparison with the Python stage contract

An external replay joined the 206 rows of the Python mutation table by fixture, surface and mutation. It evaluated the Python-generated fixture texts and manifests with this branch's jq filter and Rego policy. OPA denied all 187 Python rejections. Both checks accepted nine inputs. OPA denied the ten additional inputs below because they change launcher text. Each row also has a committed real-file regression in `test_python_accepted_text_changes`. The aggregate counts come from the external replay, measured before the unit comparison covered the whole file; the two unit `operator comment` rows at the end of the table moved from accepted to denied since then.

| Fixture | Surface | Mutation | Python | Policy |
| --- | --- | --- | --- | --- |
| E2E | unit | absolute fnox path | accepted | denied |
| E2E | recipe | absolute fnox path | accepted | denied |
| E2E | recipe | operator comment | accepted | denied |
| E2E | recipe | blank line before launch | accepted | denied |
| E2E | recipe | recipe argument interpolation | accepted | denied |
| promoted | unit | absolute fnox path | accepted | denied |
| promoted | recipe | absolute fnox path | accepted | denied |
| promoted | recipe | operator comment | accepted | denied |
| promoted | recipe | blank line before launch | accepted | denied |
| promoted | recipe | recipe argument interpolation | accepted | denied |
| E2E | unit | operator comment | accepted | denied |
| promoted | unit | operator comment | accepted | denied |

The Python unit `operator comment` row places a comment before the service section. The policy denies it like every other unit line outside the eight holes; `test_protected_text` holds the real-file case.

## Outside this check

- The release tree, `scripts/live_release.sh` (which both launchers run before the launch) and the rest of the production checkout are code the launch runs but this check does not compare.
- Host-side drop-ins and `EnvironmentFile=` files that an administrator installs outside the repository.
- Messages never repeat pull-request text. The sibling denial names no path, and a head manifest that is not JSON is read as missing.

## Before making the check required

- Verify the producer, base and exact head or merge SHA on GitHub for fork PRs, synchronized heads and benign and violating edits. A dedicated GitHub App or organization-required workflow can distinguish the trusted producer from a same-named PR job.
- Cover retargeting. The current trigger omits `edited`, so changing the base branch can leave the target without a fresh result. Include merge-group evaluation if the repository uses a merge queue.
- Enforcing this comparison would create a standing approval step for legitimate launcher restructures. The owner decides whether to adopt that process and how to authorize a new template.
- Coordinate any required producer with the ruleset snapshot and offline governance pins. The current check is advisory.
- The workflow tests the base checkout's policy only. A PR that edits `policy/` is tested by its own run only after it merges, or locally.
- The runner's jq is the image's package (1.7.1 on ubuntu-24.04), not a pinned tool. Pin jq before the result is required.
- `tests/test_github_landing_governance.py` pins each action's full reference, so an action update changes that pin in the same PR.
