# Live-surface policy decisions

The event-base checkout supplies the reference text. Each surface must retain the order, names and literal text around seven values. The four switches take `true` or `false`. The three caps take a plain decimal and must satisfy their bounds. The merge base identifies which changes belong to the PR. A branch whose untouched launcher differs from the event base must be updated.

## Review regression inputs

Run `opa test policy -v` and `uv run --no-sync pytest -q -p no:xdist tests/test_live_surface_policy.py tests/test_github_landing_governance.py`. The real-file tests pass text through the workflow’s jq filter and OPA. The seven review cases use the supplied edits in `policy/testdata/review-launch-edits.json`. Each test requires its source anchor to occur exactly once.

| Fixture | Input | Decision | Committed pytest case |
| --- | --- | --- | --- |
| Checked in | Unchanged unit, recipe and manifest | Accepted | `test_checked_in_launch` |
| Promoted | Both sizing switches on, null cap, evidenced event base | Accepted | `test_evidenced_promotion` |
| E2E | Stage-contract PR’s protection requirement from `d0bb0ba` | Accepted | `test_stage_contract_head` |
| E2E | A1 quoted unit launch | Denied | `test_review_inputs[A1-unit-quoted-decoy]` |
| E2E | A2 reset and replacement ExecStart | Denied | `test_review_inputs[A2-unit-execstart-reset]` |
| E2E | A3 quoted recipe launch | Denied | `test_review_inputs[A3-recipe-quoted-decoy]` |
| E2E | A4 delegated recipe | Denied | `test_review_inputs[A4-recipe-delegates]` |
| E2E | A5 duplicate Linux recipe and changed setting | Denied | `test_review_inputs[A5-recipe-duplicate-linux]` |
| E2E | A6 new interpolation in the launch | Denied | `test_review_inputs[A6-recipe-just-interpolation]` |
| E2E | A7 redefined interpreter variable | Denied | `test_review_inputs[A7-recipe-wsl_venv-redefined]` |
| Checked in | Description or comment outside a protected unit directive | Accepted | `test_protected_text` |
| Checked in | Comment inside the continued ExecStart or changed supervisor mode | Denied | `test_protected_text` |
| Checked in | Unit sibling or drop-in path | Denied | `test_live_unit_sibling` |
| Checked in | Unchanged head against a newer launcher or newer cap | Denied as stale | `test_event_base_moved`, `test_value_only_stale_branch` |
| Checked in | Base hole missing, duplicated or ill-typed | Denied | `test_unusable_base_hole` |

## Comparison with the Python stage contract

An external replay joined the 206 rows of the Python mutation table by fixture, surface and mutation. It evaluated the Python-generated fixture texts and manifests with this branch’s jq filter and Rego policy. OPA denied all 187 Python rejections. Both checks accepted nine inputs. OPA denied the ten additional inputs below because they change launcher text. Each row also has a committed real-file regression in `test_python_accepted_text_changes`. The aggregate counts come from the external replay.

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

The Python unit `operator comment` row places a comment before the service section. Both checks accept that input in both stages. A comment inside a continued command changes its protected text and OPA denies it.

## Before making the check required

- Verify the producer, base and exact head or merge SHA on GitHub for fork PRs, synchronized heads and benign and violating edits. A dedicated GitHub App or organization-required workflow can distinguish the trusted producer from a same-named PR job.
- Cover retargeting. The current trigger omits `edited`, so changing the base branch can leave the target without a fresh result. Include merge-group evaluation if the repository uses a merge queue.
- Enforcing this comparison would create a standing approval step for legitimate launcher restructures. The owner decides whether to adopt that process and how to authorize a new template.
- Coordinate any required producer with the ruleset snapshot and offline governance pins. The current check is advisory.
