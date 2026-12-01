# Live-surface mutation results

OPA evaluated the unit, Unix recipe and manifest from `f307c54` through the workflow’s jq extractor. The promoted fixture keeps micro enabled and changes both sizing switches, the stage and the quantity together. Stage mutations use a base with four evidenced passes unless the row specifies a different base. Flag-value mutations update both launchers and the manifest together.

| fixture | mutation | expected | actual |
| --- | --- | --- | --- |
| E2E | current origin/main files | accepted | accepted |
| E2E | all four checklist items passed with sizing off | accepted | accepted |
| E2E | one evidenced checklist item passed with sizing off | accepted | accepted |
| promoted | both sizing flags enabled against an evidenced, passed base | accepted | accepted |
| promoted | same promotion against a base that has not passed | denied | denied |
| promoted | evidence and sizing flags changed in the same pull request | denied | denied |
| promoted | already promoted, unchanged | accepted | accepted |
| E2E | dynamic sizing true, auto-leverage false | denied | denied |
| E2E | dynamic sizing false, auto-leverage true | denied | denied |
| E2E | micro false | denied | denied |
| E2E | live execution true | denied | denied |
| E2E | both sizing flags true in the original stage | denied | denied |
| E2E | missing live execution key in launch_flags | denied | denied |
| E2E | missing micro key in launch_flags | denied | denied |
| E2E | missing dynamic sizing key in launch_flags | denied | denied |
| E2E | missing auto-leverage key in launch_flags | denied | denied |
| E2E | extra key in launch_flags | denied | denied |
| E2E | artifact evidence without sha256 for a passed item | denied | denied |
| E2E | artifact evidence with null sha256 for a passed item | denied | denied |
| E2E | artifact evidence with malformed sha256 for a passed item | denied | denied |
| E2E | artifact evidence with a valid sha256 for a passed item | accepted | accepted |
| E2E | commit pointer without sha256 for a passed item | accepted | accepted |
| E2E | MLflow run pointer without sha256 for a passed item | accepted | accepted |
| E2E | passed item without evidence | denied | denied |
| E2E | missing checklist item | denied | denied |
| E2E | summary false with four passed items | denied | denied |
| E2E | one checklist item outstanding and summary false | accepted | accepted |
| E2E | scanner_entry_max_qty equals 2 | denied | denied |
| E2E | unit full-line operator comment mentions a flag assignment | accepted | accepted |
| E2E | unit live flag assigned after launch | denied | denied |
| E2E | unit missing closing quote of ExecStart | denied | denied |
| E2E | unit unterminated argument after runner | denied | denied |
| E2E | unit executable missing closing quote | denied | denied |
| E2E | unit different runner module | denied | denied |
| E2E | recipe full-line operator comment mentions a flag assignment | accepted | accepted |
| E2E | recipe live flag assigned after launch | denied | denied |
| E2E | recipe blank line before launch | accepted | accepted |
| E2E | recipe live flag assigned after a blank line following launch | denied | denied |
| E2E | recipe unterminated argument after runner | denied | denied |
| E2E | recipe executable missing closing quote | denied | denied |
| E2E | recipe different runner module | denied | denied |
| E2E | recipe balanced quoted argument and reordered interpreter switches | accepted | accepted |
| promoted | dynamic sizing true, auto-leverage false | denied | denied |
| promoted | dynamic sizing false, auto-leverage true | denied | denied |
| promoted | micro false | denied | denied |
| promoted | live execution true | denied | denied |
| promoted | both sizing flags false in the original stage | denied | denied |
| promoted | missing live execution key in launch_flags | denied | denied |
| promoted | missing micro key in launch_flags | denied | denied |
| promoted | missing dynamic sizing key in launch_flags | denied | denied |
| promoted | missing auto-leverage key in launch_flags | denied | denied |
| promoted | extra key in launch_flags | denied | denied |
| promoted | artifact evidence without sha256 for a passed item | denied | denied |
| promoted | artifact evidence with null sha256 for a passed item | denied | denied |
| promoted | artifact evidence with malformed sha256 for a passed item | denied | denied |
| promoted | artifact evidence with a valid sha256 for a passed item | accepted | accepted |
| promoted | commit pointer without sha256 for a passed item | accepted | accepted |
| promoted | MLflow run pointer without sha256 for a passed item | accepted | accepted |
| promoted | passed item without evidence | denied | denied |
| promoted | missing checklist item | denied | denied |
| promoted | summary false with four passed items | denied | denied |
| promoted | one checklist item outstanding and summary false | denied | denied |
| promoted | scanner_entry_max_qty equals 1 | denied | denied |
| promoted | unit full-line operator comment mentions a flag assignment | accepted | accepted |
| promoted | unit live flag assigned after launch | denied | denied |
| promoted | unit missing closing quote of ExecStart | denied | denied |
| promoted | unit unterminated argument after runner | denied | denied |
| promoted | unit executable missing closing quote | denied | denied |
| promoted | unit different runner module | denied | denied |
| promoted | recipe full-line operator comment mentions a flag assignment | accepted | accepted |
| promoted | recipe live flag assigned after launch | denied | denied |
| promoted | recipe blank line before launch | accepted | accepted |
| promoted | recipe live flag assigned after a blank line following launch | denied | denied |
| promoted | recipe unterminated argument after runner | denied | denied |
| promoted | recipe executable missing closing quote | denied | denied |
| promoted | recipe different runner module | denied | denied |
| promoted | recipe balanced quoted argument and reordered interpreter switches | accepted | accepted |
