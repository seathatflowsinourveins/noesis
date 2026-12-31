# Moving the trade ledger from DuckDB to SQLite WAL

Status: proposal of 30 December 2026, updated on 31 December. It changes no running code. Line numbers refer to commit `86ce7430`. Files without a folder are in `src/tier0_sota/live/`. This page has the decision, the evidence and the steps. Three more pages follow, each with its own review: the rules for the new ledger, the list of every program that opens a ledger, and a runbook for stops, cut-over, way back and restore. This page describes a research system. It is not trading advice.

## The answer

**Each account keeps its own ledger file, but in SQLite with WAL mode. DuckDB stays the tool for analysis. Three small fixes come first (steps A, B and 2). They help with DuckDB too.**

DuckDB and SQLite are databases that live in one file and need no server. The *ledger* is the file in which one account keeps its orders, fills (executed orders), stops and daily loss state. *WAL* (write-ahead log) is a mode of SQLite: new rows first go to a second file, `-wal`, so other programs can go on reading. A *checkpoint* later copies them into the main file. A third file, `-shm`, holds the write lock.

There are two reasons for the move:

1. **Locks.** DuckDB lets one process write, or several processes only read ([concurrency page](https://duckdb.org/docs/2.0/connect/concurrency.html)). Two programs write to the paper ledgers all day: the *execution service*, which sends orders, and the *observer*, which copies fills from the broker about every minute. More than ten others read them. A program that finds the file in use tries six times, for about 1.3 seconds, and then fails (`paper_farm.py:1374-1412`). In SQLite with WAL, readers and a writer do not block each other, except for a moment after a crash or when the last connection closes ([section 9](https://www.sqlite.org/wal.html)). A second writer waits for its turn.
2. **A known fault that loses rows.** DuckDB 2.0.1, the version we use, reads the start of the file before it takes the lock ([issue 30939](https://github.com/duckdb/duckdb/issues/30939)). If another process stores a row in between, and the first one then writes too, that row disappears without an error. Step B ([pull request 731](https://github.com/seathatflowsinourveins/noesis/pull/731)) stops this loss without SQLite, so reason 1 decides.

**How urgent is it?** Not very, once A, B and 2 are done. In the logs of the paper execution service from 22 to 28 December, a ledger was refused 12 times. Each time it was a write that tries only once, because it comes after the order and protects nothing (`paper_farm.py:8384`). The logs show no failed write with the six tries. But one place only counts such a failure (`execution.py:28191`), so step A also logs every refusal. The log of the observer shows no refusal in about 10,000 runs. Under more load the difference is large. We tested this on the trading computer with invented rows. Two programs each tried to store a row every 200 ms, then every 50 ms, while three others read:

| Four runs of 6 seconds each | SQLite | DuckDB |
|---|---|---|
| Rows stored | 600 of 600 | 327 of 600 |
| Refused writes, refused reads | 0, 0 | 2, 5 |
| The slowest 1% of writes took at least | 15 to 25 ms | 0.9 to 1.4 seconds |

With the move we also repair two things that DuckDB could do as well. An order and its stop are stored one after the other today (`paper_farm.py:9372-9374`). In the new ledger one *transaction* stores both or neither: it is a group of changes that one command, `COMMIT`, stores together. And prices that are rounded binary numbers today (`DOUBLE`) become exact.

### What SQLite does not solve

**A position can be without protection for a while, with any database.** The *guard* is the part of our program that watches a position and closes it at its stop price. It waits for the ledger in two places:

- **At the entry.** The program stores its decision with the stop price and then sends the order (`paper_farm.py:9274`). When the broker has accepted it, the program writes the order row, and only then installs the guard. If that write fails, because of a lock or a full disk, the recovery step opens the same ledger again before it installs the guard (`execution.py:19246-19274`).
- **At the stop price.** The guard is saved first, and only then the exit order is sent (`execution.py:9290-9297`). If the ledger refuses the save, this price waits for about 1.4 seconds and sends no exit order. The next price does, or the next pass of the service, one to two seconds later. This second try no longer saves first, because in memory the guard already counts as triggered (`:9265`). If the program stops right after it, the ledger does not know that an exit has begun.

Usually a stop also rests at the broker, but Alpaca triggers it only in regular hours. Outside them the position is without protection until a later try succeeds. And that takes one try more, because the resting stop reserves the shares: the first try only cancels it, and the next one sends the exit order (`execution.py:9738-9766`).

The entry needs a small fix of its own (step A). *Keep the values for the guard in memory before the order is sent, because the broker can accept an order without its answer reaching us. Install the guard from them before the ledger is opened again. The failed write is repeated later, and no price waits for it.* This covers the entries that the running service sends. A confirm command sends its entry from a process of its own. It stores the decision first, and if that fails it sends nothing (`execution.py:29831-29858`). So the service can install the guard as soon as it can read the ledger again, but not earlier.

At the stop price the order of the two steps stays: first save, then send. On 31 December we tried it the other way round, in several versions. Every review found the same kind of gap: if the program stops between the two steps, it does not know after the restart that an exit order is already at the broker. SQLite makes the refused save rare instead, because then only another writer can hold it up. For the case that is left, step 4 needs two tests. In both the save fails and the program restarts. In the first, the next price has sent the exit: it must go on without a second order. In the second, outside regular hours, the next price has only cancelled the resting stop: the exit must still follow, even if the price has recovered.

### What happens until the move is finished

The fault in reason 2 affects us now. On 31 December the issue was open and marked as reproduced, and the [proposed fix](https://github.com/duckdb/duckdb/pull/31046) was not merged. DuckDB 2.0.2 is [planned for 13 January 2027](https://duckdb.org/release_calendar), but we found no statement that it contains the fix.

We repeated the loss with invented rows. With a pause of 3 seconds at the critical moment, version 2.0.1 lost a stored row without an error. Without the pause, 3,600 writes by six processes lost nothing. When one of two processes was stopped for a moment again and again, 3 of 16,677 rows were lost. So a loss is rare, but nobody would notice it.

| What is possible now | Result in our test | Advice |
|---|---|---|
| Open the ledger as `duckdb:<path>`. When the path names the type, DuckDB does not read the file before it has the lock | No row lost, with the pause and with the repeated stops (16,691 of 16,691 stored) | **Do this** (step B, [pull request 731](https://github.com/seathatflowsinourveins/noesis/pull/731)) |
| Every writing program takes the project's file lock (`exclusive_file_lock`, `merit.py:2744`) before it opens the ledger, and releases it after it has closed it | No row lost, even with the pause | Not needed with step B. The code opens a ledger again while it is already open, so a program could wait for its own lock. |
| Go back to DuckDB 1.5.6, which does not have the fault | No row lost, but 1.5.6 cannot read files written by 2.0.1 | No quick fix: every ledger would have to be converted |
| Wait for a DuckDB release with the fix | Cannot be tested yet | Install it when it is there, but do not wait for it |

## What would prove this plan wrong

The tests for these claims are called *contract tests* here. They are not merged yet: they follow this page in two pull requests, as `tests/test_sqlite_ledger_contract.py`. Then the automatic checks on GitHub (CI) run them on Linux too. Started by hand, they passed on a Mac with SQLite 3.53.1 and on the trading computer (Linux, `ext4`) with SQLite 3.54.1.

| Claim | It is wrong if … | Result so far |
|---|---|---|
| Readers and a writer do not block each other | a commit fails while another process reads | Holds. In the same test DuckDB refuses the writer. |
| Two writers lose no row | one of 200 rows from two processes is missing | Holds in 50 repeated runs |
| A killed writer loses no confirmed row and leaves no lock | a confirmed row is missing after the kill | Holds in 50 repeated runs |
| Confirmed rows survive a power cut | a confirmed row is missing after a power cut | **Not tested.** SQLite [says](https://www.sqlite.org/pragma.html#pragma_synchronous) that `synchronous=FULL` waits until the data is on the disk. But it must believe the disk, and [many disks answer too early](https://www.sqlite.org/howtocorrupt.html) (section 3.1). The test only checks that this setting is on. |
| Prices and times stay exact, to SQLite and back | one value differs after both conversions | Holds for invented rows. Real ledgers: step 6. |
| SQLite is fast enough | on the trading computer, the slowest 1% of commits takes more than 50 ms at twice the writes of the busiest minute of a normal day | Holds for invented rows (table above). Real ledgers: step 6. |
| One computer is enough | a second computer has to write | Holds today. Otherwise PostgreSQL is the better choice. |

Also not tested: a full disk, a Linux disk that WSL2 mounts [read-only after a power cut](https://learn.microsoft.com/en-us/windows/wsl/disk-space), real load, and reading from a container, where the SQLite version may be older.

| Option | Verdict | Main reason |
|---|---|---|
| **SQLite in WAL mode** | Take it | No server, part of Python, readers do not block. The project already uses it for grading alerts, as a temporary layer (`durable_alert_grader.py:348`, ADR-0051). |
| DuckDB with step B and later the fix | Good until the move, then only for analysis | No row is lost any more. But readers and a writer still keep each other out, and after about 1.3 seconds a program fails. |
| DuckDB with Quack, its server mode | No | Its [FAQ](https://duckdb.org/quack/faq) says it is not ready for production. Two open reports describe rows that are inserted twice ([374](https://github.com/duckdb/duckdb-quack/issues/374), [282](https://github.com/duckdb/duckdb-quack/issues/282)). |
| PostgreSQL | Second choice | Exact numbers, and many writers from several computers. But it needs a server, accounts and updates for a few megabytes. |

## The incident of 1 December

From 09:23 until the logs were read at 15:24 New York time, for at least six hours, the observer failed almost every minute. Two schedulers had started the same job, and one copy held `paper_farm_runner.duckdb` during its whole run ([record](../trading-performance/triage-20261201.md)). That file is only a lock. **So SQLite alone would not have prevented this outage.** It shows the DuckDB rule that also blocks the ledgers: one writing process keeps all others out. Pull request 220 shortened the lock. One gap is still open: the execution service can wait about 14 seconds for this lock while it holds the price lock (`execution.py:23846, 28175-28194`), and its guards do not react to prices in that time. Step 2 closes this gap.

On 31 December we tried two smaller repairs. Both failed their reviews, and step 2 must keep what they lost:

- **One try per pass, without a wait.** The request for a rebuild must stay until a rebuild has succeeded. And an exit that a new scan has called off must not come back from the old copy in the ledger.
- **Waiting without the price lock.** Prices then also start entries and additions, while the tasks of the main loop rest: an exit that has begun does not go on, an unfilled entry is not cancelled after its four seconds, and an exit that a new scan would call off can still be sent.

## Steps

Each step is one pull request of at most 400 changed lines; steps 4 and 7 need several. A step starts only when the proof of the step before it is there. A, B and 2 also help if we stay with DuckDB, so they do not wait for step 1. "Owner" means that the owner must approve the step.

The live programs run a *frozen release*, a fixed copy of the code, so a change reaches them only with a new release and a restart. The tracked service files start the paper programs from the project folder: there the observer takes new code within a minute, the execution service only after a restart. So all programs stop before the code changes, and they start together. **No guard runs meanwhile.** What has to be checked before such a stop, and until when the programs must run again, is not part of this page. It goes into the runbook, before the first of these restarts.

| Step | Change | Proof | Stop if |
|---|---|---|---|
| **A**, owner | After an entry, install the guard from memory before the ledger is opened again. Log every refused open of a ledger. | New tests with a locked and with an unwritable ledger, also when the broker's answer is lost: the guard is there, the row follows later, and the entry is not sent twice | the guard is missing once |
| **B**, owner | Open every ledger as `duckdb:<path>` ([pull request 731](https://github.com/seathatflowsinourveins/noesis/pull/731)) | Measured with the pause and with the repeated stops: no row is lost. A test checks that no ledger is read before it is locked. | a row is lost |
| 0 | This page, then the contract tests (two pull requests, still open), the rules and the list of programs. The part of the runbook about stops and restarts. | CI runs the tests on Linux, and they pass | a contract test fails there |
| 1, owner | Decide about the move, with the refusals that step A logs. Amend ADR-0020, the decision record that names the DuckDB ledgers as our books (line 143). Correct line 144 too: it does not say that Alpaca triggers a resting stop only in regular hours. | The amended record is merged | the owner declines |
| 2, owner | Replace the two DuckDB files that are only locks with the file lock | `test_run_cycle_releases_runner_duckdb_lock_before_scanner_scan`, changed to the new lock, passes. A second execution service is refused, also one with old code, whichever starts first. Prices are handled during the wait. | old and new code can run together |
| 3 | One opening function that follows the rules. Nothing uses it yet. `.gitignore` gets `*.sqlite3*`. | The contract tests import it, also in their child processes. It refuses folders on `tmpfs`, `9p` and `drvfs`. | a contract test fails |
| 4, owner | Writers use it only for an account whose setting is on. At first all settings are off. Shared list of errors, also for `scripts/paper_farm_loop_hidden.pyw:35-41`, which looks for DuckDB's words. `paper_farm_execution_status.json` shows refused writes, the slowest commit and the megabytes that wait for a checkpoint. | All tests pass with the setting off and on. A busy ledger delays a protective order no longer than today. After a refused save and a restart, an exit that has begun goes on without a second order, also when only the resting stop was cancelled. A paper fill whose values the ledger refuses is set aside, and the next one is stored. After a lock or a full disk the same fill is fetched again (`runner.py:4459-4465`). The live supervisor counts such a fault, tries again later and goes on watching prices, as today (`execution.py:28347-28358`). | anything changes while the setting is off |
| 5 | Backup and restore for both formats. Install the new script, because the timer runs a copy of it (`ops/systemd/tier0-ext4-restic-backup.service:15`). | A ledger restored from the backup has all rows | a nightly backup fails |
| 6 | The runbook for the cut-over, the way back and a restore. Convert copies of the ledgers and export them back. Measure the speed on the trading computer. | Same rows and the same active stops in both directions. The slowest 1% of commits stays below 50 ms at twice the writes of the busiest minute. | one value differs |
| 7, owner | Readers accept both formats, `merit.py` in its own pull request | Every report, and the decision on automatic live entries, is the same from both formats. The execution service sees a row that another process has stored and that is still only in `-wal`, without a new scan (`execution.py:23439-23443`, `:24894-24902`). A new check compares the orders, fills and stops of every account with the broker. Today's check compares only positions, where a lost purchase and a lost sale cancel out, and only for paper accounts (`runner.py:5514-5519`, `performance.py:798-849`). | a report differs |
| 8, owner | Make a new frozen release and restart every program | Every program was started after this release | one program runs older code |
| 9, owner | Cut over the two test ledgers, then one paper account, then the others | Five trading days in which the new check of step 7 finds no difference for any of these accounts | there is a reason to go back |
| 10, owner | Cut over the live ledger | Five trading days in which the same check finds no difference for the live account | as in step 9 |
| 11, owner | Remove the old DuckDB code: retry and copies. From then on there is no way back. Amend ADR-0002, 0003, 0009, 0013, 0017, 0019, 0021, 0025, 0026, 0027, 0029, 0040 and 0044. | All tests pass | a program still needs the old code |

- **Step 2:** on Linux the old and the new lock [do not see each other](https://man7.org/linux/man-pages/man2/flock.2.html). So all programs stop before the change and before a revert. Until step 8 is done, a new program also takes the old lock, for as long as it holds the new one. Then an old and a new program cannot run together, whichever starts first.
- **Before step 9:** the Windows starters of the paper programs use the Windows drive when no data folder is set (`scripts/run_live_paper_farm.ps1:13`, `scripts/tv_console.ps1:14`). WAL is unsafe there, so this must be corrected first. The same is true for the live supervisor: its tracked service file sets the data folder to the Windows drive (`docker/systemd/tier0-live-supervisor.service:29`), and `just live-up` falls back to that drive (`justfile:4182`). It reads the scanner's files and the paper ledgers from this folder too (`execution.py:23147-23149`, `merit.py:567-574`), so it must use the same Linux folder before the paper ledgers move. The owner must correct both places and, while the supervisor is stopped, move the `live` folder at the same time. Otherwise it starts with an old or an empty ledger. The Linux folder can already hold a live ledger of its own, because `just tv-confirm-live` stores its entries there by default (`justfile:373`). So first list both folders and compare them with the broker. If both have entries, or if their daily loss state or `live_promotion_state.json` differ, nothing moves until the owner has decided which one is right. A block that is set in either folder stays set. The nightly backup reads only the Linux folder, so it has no copy of a live ledger on the Windows drive. This pull request also changes `tests/test_grand_reset_kit.py:3750`. The advisory check `policy/live_surface.rego` will report it, which is expected.
