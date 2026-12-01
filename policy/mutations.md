# Live-surface mutation results

OPA 1.23.0 evaluated the checked-in supervisor unit, the Unix `live-up` recipe extracted by `policy/input.jq`, and the stage manifest. The launch files were identical at `f307c54` and `6f98fc9`. The promoted fixture has four evidenced checklist passes, both sizing switches on, micro on, and a null scanner cap. Each launch mutation changes one surface while leaving the other at the fixture value.

Join on `(fixture, mutation)`. All 102 rows in the Python table for `c85e0e1` joined and agreed. Python’s `rejected` corresponds to OPA’s `denied`. The additional launch cases and PR comparisons are outside that 102-row comparison.

## Shared stage and launcher cases

| fixture | mutation | expected | actual |
| --- | --- | --- | --- |
| E2E | dynamic sizing false, auto-leverage false | accepted | accepted |
| E2E | dynamic sizing false, auto-leverage true | denied | denied |
| E2E | dynamic sizing true, auto-leverage false | denied | denied |
| E2E | dynamic sizing true, auto-leverage true | denied | denied |
| E2E | missing LIVE_EXECUTION_ENABLED | denied | denied |
| E2E | missing TIER0_LIVE_MICRO_1SHARE_ENABLED | denied | denied |
| E2E | missing TIER0_LIVE_DYNAMIC_CONFIDENCE_SIZING_ENABLED | denied | denied |
| E2E | missing TIER0_LIVE_AUTO_LEVERAGE_HIGH_CONFIDENCE_ENABLED | denied | denied |
| E2E | micro off | denied | denied |
| E2E | live execution on | denied | denied |
| E2E | extra launch flag | denied | denied |
| E2E | scanner cap null | denied | denied |
| E2E | scanner cap 2 | denied | denied |
| E2E | stage changed alone | denied | denied |
| E2E | summary disagrees with items | denied | denied |
| E2E | checklist item removed | denied | denied |
| E2E | checklist items reordered | denied | denied |
| E2E | passed item without evidence | denied | denied |
| E2E | artifact without sha256 | denied | denied |
| E2E | artifact with malformed sha256 | denied | denied |
| E2E | artifact with sha256 | accepted | accepted |
| E2E | all items passed before promotion | accepted | accepted |
| promoted | dynamic sizing false, auto-leverage false | denied | denied |
| promoted | dynamic sizing false, auto-leverage true | denied | denied |
| promoted | dynamic sizing true, auto-leverage false | denied | denied |
| promoted | dynamic sizing true, auto-leverage true | accepted | accepted |
| promoted | missing LIVE_EXECUTION_ENABLED | denied | denied |
| promoted | missing TIER0_LIVE_MICRO_1SHARE_ENABLED | denied | denied |
| promoted | missing TIER0_LIVE_DYNAMIC_CONFIDENCE_SIZING_ENABLED | denied | denied |
| promoted | missing TIER0_LIVE_AUTO_LEVERAGE_HIGH_CONFIDENCE_ENABLED | denied | denied |
| promoted | micro off | denied | denied |
| promoted | live execution on | denied | denied |
| promoted | extra launch flag | denied | denied |
| promoted | scanner cap 1 | denied | denied |
| promoted | scanner cap 2 | denied | denied |
| promoted | stage changed alone | denied | denied |
| promoted | summary disagrees with items | denied | denied |
| promoted | checklist item removed | denied | denied |
| promoted | checklist items reordered | denied | denied |
| promoted | passed item without evidence | denied | denied |
| promoted | artifact without sha256 | denied | denied |
| promoted | artifact with malformed sha256 | denied | denied |
| promoted | artifact with sha256 | accepted | accepted |
| promoted | one item pending | denied | denied |
| E2E | unit: quoted value duplicate | denied | denied |
| E2E | unit: quoted whole word duplicate | denied | denied |
| E2E | unit: assignment before fnox | denied | denied |
| E2E | unit: second fnox invocation | denied | denied |
| E2E | unit: broken quote after assignments | denied | denied |
| E2E | unit: wrong supervisor module | denied | denied |
| E2E | unit: wrong supervisor mode | denied | denied |
| E2E | unit: different executable | denied | denied |
| E2E | unit: command separator before interpreter | denied | denied |
| E2E | unit: mismatched sizing flag | denied | denied |
| E2E | unit: assignment after launch | denied | denied |
| E2E | unit: env assignment after launch | denied | denied |
| E2E | unit: Environment assignment | denied | denied |
| E2E | unit: ExecStartPost assignment | denied | denied |
| E2E | unit: operator comment | accepted | accepted |
| E2E | recipe: quoted value duplicate | denied | denied |
| E2E | recipe: quoted whole word duplicate | denied | denied |
| E2E | recipe: assignment before fnox | denied | denied |
| E2E | recipe: second fnox invocation | denied | denied |
| E2E | recipe: broken quote after assignments | denied | denied |
| E2E | recipe: wrong supervisor module | denied | denied |
| E2E | recipe: wrong supervisor mode | denied | denied |
| E2E | recipe: different executable | denied | denied |
| E2E | recipe: command separator before interpreter | denied | denied |
| E2E | recipe: mismatched sizing flag | denied | denied |
| E2E | recipe: assignment after launch | denied | denied |
| E2E | recipe: env assignment after launch | denied | denied |
| E2E | recipe: operator comment | accepted | accepted |
| E2E | recipe: blank line before launch | accepted | accepted |
| promoted | unit: quoted value duplicate | denied | denied |
| promoted | unit: quoted whole word duplicate | denied | denied |
| promoted | unit: assignment before fnox | denied | denied |
| promoted | unit: second fnox invocation | denied | denied |
| promoted | unit: broken quote after assignments | denied | denied |
| promoted | unit: wrong supervisor module | denied | denied |
| promoted | unit: wrong supervisor mode | denied | denied |
| promoted | unit: different executable | denied | denied |
| promoted | unit: command separator before interpreter | denied | denied |
| promoted | unit: mismatched sizing flag | denied | denied |
| promoted | unit: assignment after launch | denied | denied |
| promoted | unit: env assignment after launch | denied | denied |
| promoted | unit: Environment assignment | denied | denied |
| promoted | unit: ExecStartPost assignment | denied | denied |
| promoted | unit: operator comment | accepted | accepted |
| promoted | recipe: quoted value duplicate | denied | denied |
| promoted | recipe: quoted whole word duplicate | denied | denied |
| promoted | recipe: assignment before fnox | denied | denied |
| promoted | recipe: second fnox invocation | denied | denied |
| promoted | recipe: broken quote after assignments | denied | denied |
| promoted | recipe: wrong supervisor module | denied | denied |
| promoted | recipe: wrong supervisor mode | denied | denied |
| promoted | recipe: different executable | denied | denied |
| promoted | recipe: command separator before interpreter | denied | denied |
| promoted | recipe: mismatched sizing flag | denied | denied |
| promoted | recipe: assignment after launch | denied | denied |
| promoted | recipe: env assignment after launch | denied | denied |
| promoted | recipe: operator comment | accepted | accepted |
| promoted | recipe: blank line before launch | accepted | accepted |

## Additional launch cases

`test_decoy_launch` checks the absolute path, `nice`, `nohup`, `exec -a`, `command fnox`, and `sh -c` with a second supervisor launch before and after the legal one. All 48 inputs were denied by both the original and revised policy. `test_different_executable` covers the executable substitution in the shared table and the swapped interpreter below.

`test_hidden_assignment`, `test_hidden_assignment_through_local_variable`, and `test_systemd_escaped_space_assignment` cover the env operands. `test_env_before_fnox_cannot_split` also checks the outer env prefix. The operator-comment controls are in `test_operator_comment_mentions_assignment`, `test_recipe_trailing_operator_comment`, and `test_recipe_comment_boundaries`.

Python at `c85e0e1` accepted the 48 decoy cases and the 10 cases named `IFS inside env operand`, `IFS through a variable`, or `systemd space escape in env operand`. The revised Python contract test run denied all 58. Its 160 shared rows agreed with OPA.

| fixture | mutation | expected | actual |
| --- | --- | --- | --- |
| E2E | unit: absolute fnox decoy before | denied | denied |
| E2E | unit: absolute fnox decoy after | denied | denied |
| E2E | unit: nice decoy before | denied | denied |
| E2E | unit: nice decoy after | denied | denied |
| E2E | unit: nohup decoy before | denied | denied |
| E2E | unit: nohup decoy after | denied | denied |
| E2E | unit: exec -a decoy before | denied | denied |
| E2E | unit: exec -a decoy after | denied | denied |
| E2E | unit: command fnox decoy before | denied | denied |
| E2E | unit: command fnox decoy after | denied | denied |
| E2E | unit: sh -c decoy before | denied | denied |
| E2E | unit: sh -c decoy after | denied | denied |
| E2E | unit: IFS inside env operand | denied | denied |
| E2E | unit: IFS through a variable | denied | denied |
| E2E | unit: systemd space escape in env operand | denied | denied |
| E2E | unit: other surface interpreter | denied | denied |
| E2E | unit: unquoted inherited variable | denied | denied |
| E2E | recipe: absolute fnox decoy before | denied | denied |
| E2E | recipe: absolute fnox decoy after | denied | denied |
| E2E | recipe: nice decoy before | denied | denied |
| E2E | recipe: nice decoy after | denied | denied |
| E2E | recipe: nohup decoy before | denied | denied |
| E2E | recipe: nohup decoy after | denied | denied |
| E2E | recipe: exec -a decoy before | denied | denied |
| E2E | recipe: exec -a decoy after | denied | denied |
| E2E | recipe: command fnox decoy before | denied | denied |
| E2E | recipe: command fnox decoy after | denied | denied |
| E2E | recipe: sh -c decoy before | denied | denied |
| E2E | recipe: sh -c decoy after | denied | denied |
| E2E | recipe: IFS inside env operand | denied | denied |
| E2E | recipe: IFS through a variable | denied | denied |
| E2E | recipe: other surface interpreter | denied | denied |
| E2E | recipe: unquoted inherited variable | denied | denied |
| promoted | unit: absolute fnox decoy before | denied | denied |
| promoted | unit: absolute fnox decoy after | denied | denied |
| promoted | unit: nice decoy before | denied | denied |
| promoted | unit: nice decoy after | denied | denied |
| promoted | unit: nohup decoy before | denied | denied |
| promoted | unit: nohup decoy after | denied | denied |
| promoted | unit: exec -a decoy before | denied | denied |
| promoted | unit: exec -a decoy after | denied | denied |
| promoted | unit: command fnox decoy before | denied | denied |
| promoted | unit: command fnox decoy after | denied | denied |
| promoted | unit: sh -c decoy before | denied | denied |
| promoted | unit: sh -c decoy after | denied | denied |
| promoted | unit: IFS inside env operand | denied | denied |
| promoted | unit: IFS through a variable | denied | denied |
| promoted | unit: systemd space escape in env operand | denied | denied |
| promoted | unit: other surface interpreter | denied | denied |
| promoted | unit: unquoted inherited variable | denied | denied |
| promoted | recipe: absolute fnox decoy before | denied | denied |
| promoted | recipe: absolute fnox decoy after | denied | denied |
| promoted | recipe: nice decoy before | denied | denied |
| promoted | recipe: nice decoy after | denied | denied |
| promoted | recipe: nohup decoy before | denied | denied |
| promoted | recipe: nohup decoy after | denied | denied |
| promoted | recipe: exec -a decoy before | denied | denied |
| promoted | recipe: exec -a decoy after | denied | denied |
| promoted | recipe: command fnox decoy before | denied | denied |
| promoted | recipe: command fnox decoy after | denied | denied |
| promoted | recipe: sh -c decoy before | denied | denied |
| promoted | recipe: sh -c decoy after | denied | denied |
| promoted | recipe: IFS inside env operand | denied | denied |
| promoted | recipe: IFS through a variable | denied | denied |
| promoted | recipe: other surface interpreter | denied | denied |
| promoted | recipe: unquoted inherited variable | denied | denied |

## Additional policy cases

These cases retain the stage, evidence, shell syntax, and base-commit comparisons from the earlier policy matrix. In the base-authorization and same-PR evidence cases, the proposed launcher and head manifest describe a valid promoted state.

| fixture | mutation | expected | actual |
| --- | --- | --- | --- |
| E2E | current origin/main files | accepted | accepted |
| E2E | one evidenced checklist item passed with sizing off | accepted | accepted |
| promoted | both sizing flags enabled against an evidenced, passed base | accepted | accepted |
| promoted | same promotion against a base that has not passed | denied | denied |
| promoted | evidence and sizing flags changed in the same pull request | denied | denied |
| promoted | already promoted, unchanged | accepted | accepted |
| E2E | artifact evidence with null sha256 for a passed item | denied | denied |
| E2E | commit pointer without sha256 for a passed item | accepted | accepted |
| E2E | MLflow run pointer without sha256 for a passed item | accepted | accepted |
| E2E | one checklist item outstanding and summary false | accepted | accepted |
| E2E | unit missing closing quote of ExecStart | denied | denied |
| E2E | unit unterminated argument after runner | denied | denied |
| E2E | recipe full-line operator comment mentions a flag assignment | accepted | accepted |
| E2E | recipe live flag assigned after a blank line following launch | denied | denied |
| E2E | recipe unterminated argument after runner | denied | denied |
| E2E | recipe balanced quoted argument and reordered interpreter switches | accepted | accepted |
| promoted | artifact evidence with null sha256 for a passed item | denied | denied |
| promoted | commit pointer without sha256 for a passed item | accepted | accepted |
| promoted | MLflow run pointer without sha256 for a passed item | accepted | accepted |
| promoted | unit missing closing quote of ExecStart | denied | denied |
| promoted | unit unterminated argument after runner | denied | denied |
| promoted | recipe full-line operator comment mentions a flag assignment | accepted | accepted |
| promoted | recipe live flag assigned after a blank line following launch | denied | denied |
| promoted | recipe unterminated argument after runner | denied | denied |
| promoted | recipe balanced quoted argument and reordered interpreter switches | accepted | accepted |
