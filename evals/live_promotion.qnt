// Tier-3 per-leg promotion, demotion latch and capital ladder. Quint 0.34.0.
// Scenario tests replay fixed traces. Simulation samples bounded traces with the
// TypeScript backend. Pure predicates enumerate this model's finite prior and
// evidence domains. Production evidence, timing and concurrency are abstracted.
//
// Code references in src/tier0_sota/live/ at 1296f96f (after PR #174).
//   merit._prior_leg                 merit.py:1511-1557        (same @6f98fc9)
//   merit._live_window_triggers      merit.py:2026-2047
//   merit._tier3_fault_after         merit.py:2050-2057
//   merit._leg_state (eligibility)   merit.py:2097-2132        (eligible = merit.py:2121)
//   merit._next_leg_state            merit.py:2205-2304
//   merit.next_promotion_state       merit.py:2330-2424        (one live result per call: 2392-2397)
//   execution._read_optional_json_object   execution.py:7080-7087
//   execution.evaluate_live_tier3_leg_merit execution.py:7090-7137
//     write guard (raw status, whole state)  execution.py:7119-7131
//   runner.run_live_tier3_status     runner.py:2146-2212
//     re-init when the file is absent  runner.py:2171-2174, flag --init-merit-state runner.py:2223,
//     forwarded at runner.py:2286-2287, `just live-tier3 *args` justfile:3826-3827 at 1296f96f
//     non-writing calls (persist_demotion=False) runner.py:2179-2182
//   gate call sites                  execution.py:6684-6686 (pyramid), 10062-10064 (supervisor)
//
// Environment assumptions (the default random walk):
//   E1 The state file has two writers only: runner.py:2173 (PAPER for both legs, only when the
//      path does not exist) and execution.py:7131 (the whole computed state, when the RAW status
//      of the evaluated leg is "PROMOTED" and its computed status is DEMOTED). No person or job
//      edits the file. A hand-written file is modelled only in scenario tests (initDisk); the
//      repo's own test does it at tests/test_live_tiers.py:5589-5592.
//   E2 Outside the repo the file can be deleted (deleteFile) or damaged so that the reader
//      returns None (damageFile: bad JSON, non-dict, OSError, or a non-file at the path). An
//      operator can run `just live-tier3 --init-merit-state` at any time (reinit); it writes
//      only when the path does not exist.
//   E3 Writes are atomic and succeed; a written state reads back well formed (no clock going
//      backwards, so no stamp is in the future of a later call).
//   E4 One live-evidence result (missing / malformed / present) per call, shared by both legs
//      (merit.py:2392-2397, 2225; _parse_live needs both legs, merit.py:1986).
//   E5 The gate value of a call is eligible(computed state of the evaluated leg). INFERRED from
//      merit.py:2121 and the extra checks of live_entry_leg_merit (merit.py:2457-2475), which
//      hold for the state and record computed in the same call (review, conformance "eligible").
//   E6 The status tool (statusCall) computes both legs, writes nothing, grants nothing.
//   E7 Which leg a gate call evaluates is free (in the code: the leg of the candidate that
//      shows up, execution.py:10055-10064).
//
// Not modelled (one line each):
//   N1 How each evidence bit is computed from manifests, records and round trips; the bits are free (merit.py:1976-2023 _parse_live, merit.py:1770 compute_live_promotion_merit).
//   N2 Correlations between bits: faultAfterNow needs a tier-3 fault trip closed in (now, now+5min] (merit.py:1951, 2055); released is a function of cool-off, newer evidence and confirmed trips (merit.py:2148-2202).
//   N3 Record binding: merit is a free bit; the code needs the record recomputed against the very state read (bound, merit.py:2399-2403; recomputed at execution.py:7110-7112).
//   N4 Timestamps: promoted_at / demoted_at / capital_step_entered_at, future-stamp rejection of a prior (merit.py:1541-1544) and stamp ordering, which _prior_leg does not check.
//   N5 Reason codes: PRIOR_STATE_MISSING and PRIOR_STATE_MALFORMED are one `problem` flag (merit.py:1513-1514); raw statuses other than the three behave like a malformed leg with raw != PROMOTED.
//   N6 Exception paths: a non-dict leg entry raises AttributeError in the write guard (execution.py:7120-7122), the supervisor turns it into HOLD_ENTRY_CHECK_FAILED (execution.py:10066-10067), the pyramid site has no try (execution.py:6684-6686); a failing _atomic_write_json.
//   N7 The rest of the entry decision: Key B, entry_hold_reason, _extract_valid_capital_step (execution.py:6687-6692, 10065-10073).
//   N8 live_manifest_dir.is_dir() in the write guard (execution.py:7129) is taken as true whenever the file was read.
//   N9 The status tool runs two calls (one per leg) at one `now` (runner.py:2179-2182); modelled as one statusCall.
//   N10 Concurrency: the supervisor and a status-tool process read-modify-write the file without a lock.
//   N11 Counts and thresholds: the clean streak and the ladder minima (merit.py:2286-2293, 260-273) are the single bit streakReached.
//
// promotion_intended is a DESIGN READING of the merit.py module docstring (merit.py:12-15,
// "# persist it"). The execution adapter only persists a demotion. The eligible
// call from PAPER in tests/test_quint_spec_parity.py exercises this write guard.

module promotion_core {
  // true  = design reading: every computed state of a call that read a state file is written
  // false = as wired: written only when the evaluated leg's raw status is PROMOTED and it is
  //         computed DEMOTED. Both keep the `prior_state is not None` guard (execution.py:7119):
  //         a call that read no file writes nothing (a modelling choice for the intended module).
  const PERSIST_ALWAYS: bool

  type Status = PAPER | PROMOTED | DEMOTED
  type LiveEvidence = LiveMissing | LiveMalformed | LivePresent
  type Transition = TNone | TPromoted | TDemoted | TStepAdvanced
  type LegName = LONG | SHORT
  type FileState = Absent | Unreadable | Present
  type GrantKind = NoGrant | CleanGrant | BypassGrant | BypassAfterReinit

  type Evidence = {
    merit: bool,               // bound and leg_has_merit(...)                 merit.py:2220
    live: LiveEvidence,        // live_legs.get(leg) / live_problem            merit.py:2225, 2232-2233, 2257-2259
    windowTrigger: bool,       // _live_window_triggers(...) non-empty         merit.py:2026-2047
    faultAfterNow: bool,       // _tier3_fault_after(live, now)                merit.py:2236
    faultSincePromotion: bool, // _tier3_fault_after(live, promoted_at)        merit.py:2268
    stepAbove: bool,           // a tier-3 trip opened after step entry, sized by a later step  merit.py:2260-2265
    released: bool,            // _state_latch_release(...)["released"]        merit.py:2242-2246
    streakReached: bool,       // clean streak >= next step's minimum          merit.py:2286-2293
  }

  // What _prior_leg hands to _next_leg_state. A well-formed PROMOTED prior always has its
  // timestamps (merit.py:1545), so the "promoted_at is None" arm of merit.py:2228 is dead.
  type Prior = { problem: bool, status: Status, step: int }

  type Leg = { status: Status, step: int, held: bool, transition: Transition }

  pure val LADDER_LEN = 3 // len(CAPITAL_LADDER), merit.py:260-273

  // merit.py:2121  "live_entry_eligible": status == "PROMOTED" and not held
  pure def eligible(l: Leg): bool = l.status == PROMOTED and not(l.held)

  // merit.py:2231-2237: what holds a promotion on the evidence of this call
  pure def promotionHeld(e: Evidence): bool =
    not(e.merit) or e.live != LivePresent or e.windowTrigger or e.faultAfterNow

  // merit.py:2256-2269: what demotes a promoted leg
  pure def demotionTriggered(e: Evidence): bool = or {
    not(e.merit),
    e.live == LiveMalformed,
    e.live == LivePresent and (e.stepAbove or e.windowTrigger or e.faultSincePromotion),
  }

  // merit._next_leg_state (unchanged from v1; the review found every branch faithful)
  pure def nextLeg(p: Prior, e: Evidence): Leg =
    if (p.problem) {
      // merit.py:2216-2219
      { status: DEMOTED, step: 0, held: false, transition: TDemoted }
    } else if (p.status != PROMOTED) {
      // merit.py:2228-2253
      if (p.status == PAPER) {
        if (promotionHeld(e)) { status: PAPER, step: 0, held: true, transition: TNone }
        else { status: PROMOTED, step: 0, held: false, transition: TPromoted }
      } else {
        // DEMOTED: DEMOTION_LATCHED is added unless released (merit.py:2242-2246)
        if (promotionHeld(e) or not(e.released)) { status: DEMOTED, step: 0, held: true, transition: TNone }
        else { status: PROMOTED, step: 0, held: false, transition: TPromoted }
      }
    } else if (demotionTriggered(e)) {
      // merit.py:2270-2271 (step_index falls back to its default 0, merit.py:2103)
      { status: DEMOTED, step: 0, held: false, transition: TDemoted }
    } else if (e.live == LiveMissing) {
      // merit.py:2272-2283: keeps promotion and step, may not enter
      { status: PROMOTED, step: p.step, held: true, transition: TNone }
    } else if (p.step + 1 < LADDER_LEN and e.streakReached) {
      // merit.py:2289-2295
      { status: PROMOTED, step: p.step + 1, held: false, transition: TStepAdvanced }
    } else {
      { status: PROMOTED, step: p.step, held: false, transition: TNone }
    }

  // ---------- pure checks: every prior x every evidence of this model ----------

  pure val BOOLS = Set(true, false)
  pure val LIVES = Set(LiveMissing, LiveMalformed, LivePresent)

  pure val ALL_EVIDENCE: Set[Evidence] =
    tuples(BOOLS, LIVES, BOOLS, BOOLS, BOOLS, BOOLS, BOOLS, BOOLS).map(t => {
      merit: t._1, live: t._2, windowTrigger: t._3, faultAfterNow: t._4,
      faultSincePromotion: t._5, stepAbove: t._6, released: t._7, streakReached: t._8,
    })

  // Priors _prior_leg can return without a problem: a non-PROMOTED leg is at step 0 (merit.py:1547).
  pure val WELL_FORMED_PRIORS: Set[Prior] =
    Set({ problem: false, status: PAPER, step: 0 }, { problem: false, status: DEMOTED, step: 0 })
      .union(0.to(LADDER_LEN - 1).map(k => { problem: false, status: PROMOTED, step: k }))

  pure val PROBLEM_PRIOR: Prior = { problem: true, status: DEMOTED, step: 0 }
  pure val ALL_PRIORS: Set[Prior] = WELL_FORMED_PRIORS.union(Set(PROBLEM_PRIOR))

  pure def asPrior(l: Leg): Prior = { problem: false, status: l.status, step: l.step }

  // P1 merit.py:2383 "unknown history never promotes"
  pure val checkUnknownHistoryNeverPromotes: bool =
    ALL_EVIDENCE.forall(e => nextLeg(PROBLEM_PRIOR, e).status == DEMOTED)

  // P2 A latched demotion lifts only on a release and clean evidence of the same call.
  pure val checkDemotionIsLatched: bool =
    ALL_EVIDENCE.forall(e =>
      nextLeg({ problem: false, status: DEMOTED, step: 0 }, e).status == PROMOTED
        implies (e.released and not(promotionHeld(e))))

  // P3 merit.py:2029-2030 says a leg is never promoted in a call and demoted by the next one
  // on unchanged evidence (the docstring is about _live_window_triggers). Checked here for the
  // same evidence on both calls, under the assumption in the name: NO tier-3 round trip opened
  // after the promoting call's `now` with a capital step above 0 (stepAbove false).
  // The fault bit maps exactly: the promotion sets promoted_at = now (merit.py:2111-2112), so
  // the next call's _tier3_fault_after(live, promoted_at) (2268) is this call's
  // _tier3_fault_after(live, now) (2236) on the same trips.
  // Without the assumption the flap exists: merit.py:1951 admits a trip closed up to 5 min
  // after now, the PAPER / DEMOTED branch never reads capital_step, and 2260-2265 demotes on it
  // (promotion_pure::lateTier3TripFlapsTest, promotion_intended::lateTier3TripFlapsScenarioTest).
  pure val checkNoFlapWithoutLateTier3Trip: bool =
    WELL_FORMED_PRIORS.forall(p => ALL_EVIDENCE.forall(e => {
      val n = nextLeg(p, e)
      (n.transition == TPromoted and not(e.stepAbove)) implies
        nextLeg(asPrior(n), { ...e, faultSincePromotion: e.faultAfterNow }).status != DEMOTED
    }))

  // The flap with a late tier-3 trip: some promotion is followed by a demotion on the same
  // evidence. Used by a test (expected true), not as an invariant.
  pure val checkLateTier3TripFlaps: bool =
    WELL_FORMED_PRIORS.exists(p => ALL_EVIDENCE.exists(e => {
      val n = nextLeg(p, e)
      n.transition == TPromoted and
        nextLeg(asPrior(n), { ...e, faultSincePromotion: e.faultAfterNow }).status == DEMOTED
    }))

  // P4 (was ladderIsMonotone; the ladder is not monotone, a demotion resets it): the step stays
  // on the ladder, is 0 off PROMOTED and on every promotion, and rises by at most one per call,
  // only for a PROMOTED prior with a reached streak.
  pure val checkLadderMovesAtMostOneStepPerCall: bool =
    ALL_PRIORS.forall(p => ALL_EVIDENCE.forall(e => {
      val n = nextLeg(p, e)
      and {
        n.step >= 0 and n.step < LADDER_LEN,
        n.status != PROMOTED implies n.step == 0,
        n.transition == TPromoted implies n.step == 0,
        n.step > p.step implies and {
          n.step == p.step + 1, p.status == PROMOTED, e.streakReached, n.transition == TStepAdvanced,
        },
      }
    }))

  // P5 (was heldIsNeverEligible): an eligible leg has current merit and live evidence present
  // this call (merit.py:2121, 2231-2233, 2272-2283).
  pure val checkEligibleNeedsMeritAndLiveEvidence: bool =
    ALL_PRIORS.forall(p => ALL_EVIDENCE.forall(e =>
      eligible(nextLeg(p, e)) implies (e.merit and e.live == LivePresent)))

  // P6 (new) An eligible leg has no active live decay trigger: no window trigger, and the
  // tier-3 checks of its branch are clean (PROMOTED prior: step-above and fault since promotion,
  // merit.py:2260-2268; other priors: fault after now, merit.py:2236). Spelled out on the raw
  // bits on purpose, not through promotionHeld / demotionTriggered, so a mutation of those
  // helpers cannot also weaken this check.
  pure val checkEligibleHasNoActiveDecayTrigger: bool =
    ALL_PRIORS.forall(p => ALL_EVIDENCE.forall(e =>
      eligible(nextLeg(p, e)) implies and {
        not(e.windowTrigger),
        if (not(p.problem) and p.status == PROMOTED) not(e.stepAbove) and not(e.faultSincePromotion)
        else not(e.faultAfterNow),
      }))

  // ---------- the wiring: one state file, gate calls, status calls, the environment ----------

  // Per leg on disk: the RAW "status" string the write guard reads (execution.py:7120-7124),
  // whether _prior_leg rejects the entry, and the step index.
  type DiskLeg = { raw: Status, malformed: bool, step: int }
  type Disk = { file: FileState, long: DiskLeg, short: DiskLeg }

  var disk: Disk
  var mem: LegName -> Leg              // what the last call computed, both legs
  var lastCallReadState: bool          // the last call read a state file (true before any call)
  // Latch ghosts, per leg, reset each time the leg is granted entry:
  var granted: LegName -> bool         // a gate call evaluating this leg returned eligible
  var decayed: LegName -> bool         // after that grant, a gate call saw a demotion trigger
  var releasedSince: LegName -> bool   // after that, the latch was lifted (DEMOTED prior, released)
  var reinitSince: LegName -> bool     // after that grant, reinit actually wrote a PAPER file
  var lastGrant: GrantKind             // what the last gate call granted

  pure val LEGS = Set(LONG, SHORT)
  pure val PAPER_DISK_LEG: DiskLeg = { raw: PAPER, malformed: false, step: 0 }
  pure val PAPER_FILE: Disk = { file: Present, long: PAPER_DISK_LEG, short: PAPER_DISK_LEG }
  pure val INIT_LEG: Leg = { status: PAPER, step: 0, held: true, transition: TNone }

  pure def diskLeg(d: Disk, leg: LegName): DiskLeg = if (leg == LONG) d.long else d.short
  pure def toDisk(l: Leg): DiskLeg = { raw: l.status, malformed: false, step: l.step }

  // execution.py:7108 then merit.py:1511-1549
  pure def priorOf(d: Disk, leg: LegName): Prior =
    if (d.file != Present) PROBLEM_PRIOR                  // reader returned None: PRIOR_STATE_MISSING
    else if (diskLeg(d, leg).malformed) PROBLEM_PRIOR     // PRIOR_STATE_MALFORMED
    else { problem: false, status: diskLeg(d, leg).raw, step: diskLeg(d, leg).step }

  // next_promotion_state: both legs, one live result for the call (merit.py:2392-2424)
  pure def computeBoth(d: Disk, live: LiveEvidence, eLong: Evidence, eShort: Evidence): LegName -> Leg =
    LEGS.mapBy(l => nextLeg(priorOf(d, l), { ...(if (l == LONG) eLong else eShort), live: live }))

  action initDisk(d: Disk): bool = all {
    disk' = d,
    mem' = LEGS.mapBy(l => INIT_LEG),
    lastCallReadState' = true,
    granted' = LEGS.mapBy(l => false),
    decayed' = LEGS.mapBy(l => false),
    releasedSince' = LEGS.mapBy(l => false),
    reinitSince' = LEGS.mapBy(l => false),
    lastGrant' = NoGrant,
  }
  action initWith(f: FileState): bool = initDisk({ ...PAPER_FILE, file: f })

  // The walk starts from the PAPER file runner.py:2173 writes (absent start: scenario tests).
  action init = initWith(Present)

  // One call of evaluate_live_tier3_leg_merit(leg) from a gate call site.
  action gateCall(leg: LegName, live: LiveEvidence, eLong: Evidence, eShort: Evidence): bool = {
    val ev = LEGS.mapBy(l => { ...(if (l == LONG) eLong else eShort), live: live })
    val pri = LEGS.mapBy(l => priorOf(disk, l))
    val c = computeBoth(disk, live, eLong, eShort)
    // execution.py:7119: prior_state is not None
    val readState = disk.file == Present
    // execution.py:7120-7130: raw status of the evaluated leg, computed status of that leg
    val wiredWrite = and {
      readState,
      diskLeg(disk, leg).raw == PROMOTED,
      c.get(leg).status == DEMOTED,
    }
    val write = if (PERSIST_ALWAYS) readState else wiredWrite
    val grantNow = eligible(c.get(leg))
    // The latch was lifted for l in this call: DEMOTED prior, released, and promoted.
    val liftNow = LEGS.mapBy(l => and {
      not(pri.get(l).problem), pri.get(l).status == DEMOTED, ev.get(l).released,
      c.get(l).status == PROMOTED,
    })
    // Every demotion trigger of merit.py:2256-2269 counts as decay, spelled out on the bits.
    val decayNow = LEGS.mapBy(l => granted.get(l) and or {
      not(ev.get(l).merit),
      ev.get(l).live == LiveMalformed,
      ev.get(l).live == LivePresent and (ev.get(l).stepAbove or ev.get(l).windowTrigger or ev.get(l).faultSincePromotion),
    })
    all {
      // execution.py:7131: the WHOLE computed state
      disk' = if (write) { file: Present, long: toDisk(c.get(LONG)), short: toDisk(c.get(SHORT)) } else disk,
      mem' = c,
      lastCallReadState' = readState,
      granted' = LEGS.mapBy(l => granted.get(l) or (l == leg and grantNow)),
      decayed' = LEGS.mapBy(l => if (l == leg and grantNow) false else (decayed.get(l) or decayNow.get(l))),
      releasedSince' = LEGS.mapBy(l => if (l == leg and grantNow) false else (releasedSince.get(l) or liftNow.get(l))),
      reinitSince' = LEGS.mapBy(l => if (l == leg and grantNow) false else reinitSince.get(l)),
      lastGrant' =
        if (not(grantNow)) NoGrant
        // a trigger seen before this call, or in it (granted with the trigger active)
        else if ((decayed.get(leg) or decayNow.get(leg)) and not(releasedSince.get(leg) or liftNow.get(leg)))
          (if (reinitSince.get(leg)) BypassAfterReinit else BypassGrant)
        else CleanGrant,
    }
  }

  action keepGhosts: bool = all {
    granted' = granted, decayed' = decayed, releasedSince' = releasedSince,
    reinitSince' = reinitSince, lastGrant' = lastGrant,
  }

  // The status tool: same computation, persist_demotion=False, nothing granted (runner.py:2179-2182).
  action statusCall(live: LiveEvidence, eLong: Evidence, eShort: Evidence): bool = all {
    disk' = disk,
    mem' = computeBoth(disk, live, eLong, eShort),
    lastCallReadState' = disk.file == Present,
    keepGhosts,
  }

  // E2: the file is deleted.
  action deleteFile: bool = all {
    disk' = { ...disk, file: Absent },
    mem' = mem, lastCallReadState' = lastCallReadState, keepGhosts,
  }
  // E2: the file is still there but the reader returns None (execution.py:7080-7087).
  action damageFile: bool = all {
    disk' = if (disk.file == Present) { ...disk, file: Unreadable } else disk,
    mem' = mem, lastCallReadState' = lastCallReadState, keepGhosts,
  }
  // E2: an operator runs `just live-tier3 --init-merit-state`. runner.py:2171 writes PAPER for
  // both legs only when the path does not exist; otherwise it is a no-op. (The status calls the
  // same run makes afterwards are separate statusCall steps.)
  action reinit: bool = all {
    disk' = if (disk.file == Absent) PAPER_FILE else disk,
    reinitSince' = LEGS.mapBy(l => reinitSince.get(l) or disk.file == Absent),
    mem' = mem, lastCallReadState' = lastCallReadState,
    granted' = granted, decayed' = decayed, releasedSince' = releasedSince, lastGrant' = lastGrant,
  }

  // Named evidence. `live` inside an Evidence is ignored by gateCall / statusCall, which take the
  // call's one live result.
  pure val CLEAN: Evidence = {
    merit: true, live: LivePresent, windowTrigger: false, faultAfterNow: false,
    faultSincePromotion: false, stepAbove: false, released: false, streakReached: false,
  }
  pure val NO_MERIT: Evidence = { ...CLEAN, merit: false }
  pure val STREAK: Evidence = { ...CLEAN, streakReached: true }
  pure val RELEASED: Evidence = { ...CLEAN, released: true }
  pure val WINDOW: Evidence = { ...CLEAN, windowTrigger: true }
  pure val CLOSED_FAULT: Evidence = { ...CLEAN, faultSincePromotion: true } // closed before now
  pure val LATE_TRIP: Evidence = { ...CLEAN, stepAbove: true }

  // Random walk. Uniform evidence is clean one time in 24, so two draws out of three are
  // steered to clean with random streak / released bits. Each step is weighted so that the
  // environment is rare: damage 1%, delete 4%, reinit 4% (a no-op unless the file is absent),
  // status call 10%, gate call 81%. After damageFile no call writes (None read) and reinit
  // does not fire (the path exists) until the file is deleted, hence its low weight.
  pure def steer(mode: int, raw: Evidence): Evidence =
    if (mode == 0) raw
    else { ...CLEAN, streakReached: raw.streakReached, released: raw.released }

  pure def liveOf(k: int): LiveEvidence =
    if (k == 0) LiveMissing else if (k == 1) LiveMalformed else LivePresent

  action callStep(isGate: bool): bool = {
    nondet leg = oneOf(LEGS)
    nondet liveK = oneOf(0.to(5))
    nondet rawLong = oneOf(ALL_EVIDENCE)
    nondet rawShort = oneOf(ALL_EVIDENCE)
    nondet modeLong = oneOf(0.to(2))
    nondet modeShort = oneOf(0.to(2))
    if (isGate) gateCall(leg, liveOf(liveK), steer(modeLong, rawLong), steer(modeShort, rawShort))
    else statusCall(liveOf(liveK), steer(modeLong, rawLong), steer(modeShort, rawShort))
  }

  action step = {
    nondet k = oneOf(0.to(99))
    if (k == 0) damageFile
    else if (k <= 4) deleteFile
    else if (k <= 8) reinit
    else if (k <= 18) callStep(false)
    else callStep(true)
  }

  // ---------- properties of the wiring ----------

  // W1 A call that read no state file leaves no leg eligible. Killed by a mutant that reads an
  // absent / unreadable file as PAPER.
  val missingStateNeverEligible =
    not(lastCallReadState) implies LEGS.forall(l => not(eligible(mem.get(l))))

  // W2 The latch, stated so that it is true: a leg granted entry and then hit by a demotion
  // trigger in a gate call is not granted entry again before the latch is lifted, on every
  // trace with no re-init after that grant. A grant after delete + re-init is BypassAfterReinit
  // (the finding; see reinitResetsLatchTest).
  val grantRespectsLatchUnlessReinit = lastGrant != BypassGrant

  // W3 / W4 The file never holds a PROMOTED and no computed step leaves 0. Both hold by
  // induction from E1: init and reinit write PAPER, and the only other write needs a raw
  // PROMOTED already on disk. Killed by a mutant whose write guard is "always".
  val noPromotedOnDisk =
    not(disk.file == Present and (disk.long.raw == PROMOTED or disk.short.raw == PROMOTED))
  val memStepStaysZero = LEGS.forall(l => mem.get(l).step == 0)

  val diskPromoted = not(noPromotedOnDisk)
  val ladderAdvanced = not(memStepStaysZero)
}

// Gate module 1: the pure checks of nextLeg. They do not depend on the wiring.
module promotion_pure {
  import promotion_core(PERSIST_ALWAYS = false).*

  invariant unknownHistoryNeverPromotes = checkUnknownHistoryNeverPromotes
  invariant demotionIsLatched = checkDemotionIsLatched
  invariant noFlapWithoutLateTier3Trip = checkNoFlapWithoutLateTier3Trip
  invariant ladderMovesAtMostOneStepPerCall = checkLadderMovesAtMostOneStepPerCall
  invariant eligibleNeedsMeritAndLiveEvidence = checkEligibleNeedsMeritAndLiveEvidence
  invariant eligibleHasNoActiveDecayTrigger = checkEligibleHasNoActiveDecayTrigger

  run unknownHistoryNeverPromotesTest = init.expect(checkUnknownHistoryNeverPromotes)
  run demotionIsLatchedTest = init.expect(checkDemotionIsLatched)
  run noFlapWithoutLateTier3TripTest = init.expect(checkNoFlapWithoutLateTier3Trip)
  run ladderMovesAtMostOneStepPerCallTest = init.expect(checkLadderMovesAtMostOneStepPerCall)
  run eligibleNeedsMeritAndLiveEvidenceTest = init.expect(checkEligibleNeedsMeritAndLiveEvidence)
  run eligibleHasNoActiveDecayTriggerTest = init.expect(checkEligibleHasNoActiveDecayTrigger)
  // Without the "no late tier-3 trip" assumption the no-flap claim is false.
  run lateTier3TripFlapsTest = init.expect(checkLateTier3TripFlaps)
}

// Design-reading module, NOT a gate module: merit.py:12-15 as documented (no implementation
// at any ref). Nothing here guards the code; keep it out of CI.
module promotion_intended {
  import promotion_core(PERSIST_ALWAYS = true).*

  invariant missingStateIsNeverEligible = missingStateNeverEligible
  invariant latchHoldsWithoutReinit = grantRespectsLatchUnlessReinit
  // Information only: an unreached observation is a warning and exit 0.
  observation promotionPersisted = diskPromoted
  observation ladderCanAdvance = ladderAdvanced
  observation reinitResetsLatch = lastGrant == BypassAfterReinit

  // Eligible, merit lost, clean again: latched until a release.
  run latchHoldsTest =
    initWith(Present)
      .then(gateCall(LONG, LivePresent, CLEAN, NO_MERIT))
      .expect(eligible(mem.get(LONG)) and disk.long.raw == PROMOTED and lastGrant == CleanGrant)
      .then(gateCall(LONG, LivePresent, NO_MERIT, NO_MERIT))
      .expect(mem.get(LONG).status == DEMOTED and disk.long.raw == DEMOTED)
      .then(gateCall(LONG, LivePresent, CLEAN, NO_MERIT))
      .expect(mem.get(LONG).status == DEMOTED and not(eligible(mem.get(LONG))))
      .then(gateCall(LONG, LivePresent, RELEASED, NO_MERIT))
      .expect(eligible(mem.get(LONG)) and mem.get(LONG).step == 0 and lastGrant == CleanGrant)

  // An active window trigger demotes a promoted leg and it is not eligible in that call.
  run windowTriggerDemotesTest =
    initWith(Present)
      .then(gateCall(LONG, LivePresent, CLEAN, NO_MERIT))
      .then(gateCall(LONG, LivePresent, WINDOW, NO_MERIT))
      .expect(mem.get(LONG).status == DEMOTED and disk.long.raw == DEMOTED and lastGrant == NoGrant)

  // The ladder climbs one step per reached streak and stops at the top.
  run ladderAdvancesTest =
    initWith(Present)
      .then(gateCall(LONG, LivePresent, CLEAN, NO_MERIT))
      .then(gateCall(LONG, LivePresent, STREAK, NO_MERIT))
      .expect(mem.get(LONG).step == 1)
      .then(gateCall(LONG, LivePresent, STREAK, NO_MERIT))
      .expect(mem.get(LONG).step == 2)
      .then(gateCall(LONG, LivePresent, STREAK, NO_MERIT))
      .expect(mem.get(LONG).step == 2 and eligible(mem.get(LONG)))

  // No live evidence this call (one result for both legs): promotion and step kept, no entry.
  run noLiveEvidenceHoldsTest =
    initWith(Present)
      .then(gateCall(LONG, LivePresent, CLEAN, NO_MERIT))
      .then(gateCall(LONG, LiveMissing, CLEAN, CLEAN))
      .expect(mem.get(LONG).status == PROMOTED and not(eligible(mem.get(LONG))))

  // No state file: unknown history demotes in memory, never grants entry, nothing is written.
  run missingFileDemotesTest =
    initWith(Absent)
      .then(gateCall(LONG, LivePresent, CLEAN, CLEAN))
      .expect(LEGS.forall(l => mem.get(l).status == DEMOTED and not(eligible(mem.get(l))))
              and disk.file == Absent)

  // FINDING F1 (design reading): delete + `--init-merit-state` resets a demotion latch.
  run reinitResetsLatchTest =
    initWith(Present)
      .then(gateCall(LONG, LivePresent, CLEAN, NO_MERIT))
      .then(gateCall(LONG, LivePresent, NO_MERIT, NO_MERIT))
      .expect(disk.long.raw == DEMOTED)
      .then(deleteFile)
      .then(reinit)
      .expect(disk == PAPER_FILE)
      .then(gateCall(LONG, LivePresent, CLEAN, NO_MERIT))
      .expect(eligible(mem.get(LONG)) and lastGrant == BypassAfterReinit)

  // The ghosts are reset per grant: a second decay, after a release, is watched again.
  run secondDecayIsWatchedTest =
    initWith(Present)
      .then(gateCall(LONG, LivePresent, CLEAN, NO_MERIT))
      .then(gateCall(LONG, LivePresent, NO_MERIT, NO_MERIT))
      .then(gateCall(LONG, LivePresent, RELEASED, NO_MERIT))
      .expect(lastGrant == CleanGrant)
      .then(gateCall(LONG, LivePresent, NO_MERIT, NO_MERIT))
      .then(deleteFile)
      .then(reinit)
      .then(gateCall(LONG, LivePresent, CLEAN, NO_MERIT))
      .expect(lastGrant == BypassAfterReinit)

  // FINDING F2: a tier-3 trip opened after `now` with a later capital step (merit.py:1951 admits
  // one closed up to 5 min ahead) promotes from PAPER, then demotes on the same evidence.
  run lateTier3TripFlapsScenarioTest =
    initWith(Present)
      .then(gateCall(LONG, LivePresent, LATE_TRIP, NO_MERIT))
      .expect(eligible(mem.get(LONG)) and disk.long.raw == PROMOTED)
      .then(gateCall(LONG, LivePresent, LATE_TRIP, NO_MERIT))
      .expect(mem.get(LONG).status == DEMOTED and disk.long.raw == DEMOTED)

  // A decay seen only by the status tool is not persisted (it is READ_ONLY by design,
  // runner.py:2153, 2181): the next gate call on clean evidence grants entry.
  run statusCallDoesNotLatchTest =
    initWith(Present)
      .then(gateCall(LONG, LivePresent, CLEAN, NO_MERIT))
      .then(statusCall(LivePresent, NO_MERIT, NO_MERIT))
      .expect(mem.get(LONG).status == DEMOTED and disk.long.raw == PROMOTED)
      .then(gateCall(LONG, LivePresent, CLEAN, NO_MERIT))
      .expect(lastGrant == CleanGrant)
}

// At execution.py:7119-7131 a raw PROMOTED -> computed DEMOTED transition of
// the evaluated leg writes the whole state. tests/test_quint_spec_parity.py
// checks what remains on disk after an eligible call from PAPER.
module promotion_as_wired {
  import promotion_core(PERSIST_ALWAYS = false).*

  invariant missingStateIsNeverEligible = missingStateNeverEligible
  invariant promotionNeverPersistedByRepoWriters = noPromotedOnDisk
  invariant ladderStaysAtStepZeroByRepoWriters = memStepStaysZero
  // Information only.
  observation latchCanBeBypassed = lastGrant == BypassGrant

  // CLAIM C: eligible, merit lost (reads PAPER, not DEMOTED), eligible again with no release.
  run latchIsBypassedOnMainTest =
    initWith(Present)
      .then(gateCall(LONG, LivePresent, CLEAN, NO_MERIT))
      .expect(eligible(mem.get(LONG)) and disk.long.raw == PAPER and lastGrant == CleanGrant)
      .then(gateCall(LONG, LivePresent, NO_MERIT, NO_MERIT))
      .expect(mem.get(LONG).status == PAPER and disk == PAPER_FILE)
      .then(gateCall(LONG, LivePresent, CLEAN, NO_MERIT))
      .expect(eligible(mem.get(LONG)) and lastGrant == BypassGrant)

  // CLAIM C is wider: with a PAPER prior a tier-3 fault that closed after the in-memory
  // promotion but before now is never read (merit.py:2236 vs 2268); entry is granted again.
  run closedFaultIsNotReadOnMainTest =
    initWith(Present)
      .then(gateCall(LONG, LivePresent, CLEAN, NO_MERIT))
      .then(gateCall(LONG, LivePresent, CLOSED_FAULT, NO_MERIT))
      .expect(eligible(mem.get(LONG)) and lastGrant == BypassGrant)

  // CLAIM B: each call re-promotes from the PAPER on disk; the PAPER branch never reads the
  // streak, so the step stays 0 and the file never changes.
  run ladderIsStuckOnMainTest =
    initWith(Present)
      .then(gateCall(LONG, LivePresent, CLEAN, NO_MERIT))
      .then(gateCall(LONG, LivePresent, STREAK, NO_MERIT))
      .then(gateCall(LONG, LivePresent, STREAK, NO_MERIT))
      .expect(mem.get(LONG).step == 0 and mem.get(LONG).transition == TPromoted and disk == PAPER_FILE)

  // E1 broken on purpose (tests/test_live_tiers.py:5589-5592 writes a PROMOTED by hand).
  // CLAIM D: the whole-state write carries the OTHER leg's computed PROMOTED to disk.
  run handWrittenPromotedReachesOtherLegTest =
    initDisk({ ...PAPER_FILE, long: { raw: PROMOTED, malformed: false, step: 0 } })
      .then(gateCall(LONG, LivePresent, NO_MERIT, CLEAN))
      .expect(disk.long.raw == DEMOTED and disk.short.raw == PROMOTED and diskPromoted)

  // From a hand-written PROMOTED the computed step does leave 0, and it is never written.
  run memLadderAdvancesFromHandWrittenTest =
    initDisk({ ...PAPER_FILE, long: { raw: PROMOTED, malformed: false, step: 0 } })
      .then(gateCall(LONG, LivePresent, STREAK, NO_MERIT))
      .expect(mem.get(LONG).step == 1 and disk.long.step == 0 and ladderAdvanced)
      .then(gateCall(LONG, LivePresent, STREAK, NO_MERIT))
      .expect(mem.get(LONG).step == 1 and disk.long.step == 0)

  // The guard keys on the RAW status: a malformed entry that says PROMOTED demotes in memory
  // (PRIOR_STATE_MALFORMED) and triggers the whole-state write.
  run malformedRawPromotedTriggersWriteTest =
    initDisk({ ...PAPER_FILE, long: { raw: PROMOTED, malformed: true, step: 0 } })
      .then(gateCall(LONG, LivePresent, CLEAN, CLEAN))
      .expect(disk.long == { raw: DEMOTED, malformed: false, step: 0 } and disk.short.raw == PROMOTED)

  // The converse: a demotion of the leg NOT evaluated is computed and dropped.
  run otherLegDemotionIsDroppedTest =
    initDisk({ file: Present, long: { raw: PROMOTED, malformed: false, step: 0 },
               short: { raw: PROMOTED, malformed: false, step: 0 } })
      .then(gateCall(LONG, LivePresent, CLEAN, NO_MERIT))
      .expect(mem.get(SHORT).status == DEMOTED and disk.short.raw == PROMOTED)

  // The status tool never writes, even for a PROMOTED -> DEMOTED.
  run statusCallNeverWritesTest =
    initDisk({ ...PAPER_FILE, long: { raw: PROMOTED, malformed: false, step: 0 } })
      .then(statusCall(LivePresent, NO_MERIT, NO_MERIT))
      .expect(mem.get(LONG).status == DEMOTED and disk.long.raw == PROMOTED)

  // FINDING F1 as wired: the repo test's sequence (hand-written PROMOTED, decay, DEMOTED
  // persisted), then delete + `--init-merit-state`: back to PAPER, entry granted, no release.
  // lastGrant is not asserted: the PROMOTED was hand-written, never granted, so the ghosts
  // have no grant to measure from; the evidence is the PAPER file plus eligibility.
  run reinitResetsLatchOnMainTest =
    initDisk({ ...PAPER_FILE, long: { raw: PROMOTED, malformed: false, step: 0 } })
      .then(gateCall(LONG, LivePresent, NO_MERIT, NO_MERIT))
      .expect(disk.long.raw == DEMOTED)
      .then(deleteFile)
      .then(reinit)
      .then(gateCall(LONG, LivePresent, CLEAN, NO_MERIT))
      .expect(eligible(mem.get(LONG)) and disk == PAPER_FILE)

  // An unreadable file still exists, so re-init does not fire and every call demotes both legs.
  run unreadableFileBlocksReinitTest =
    initWith(Present)
      .then(damageFile)
      .then(reinit)
      .expect(disk.file == Unreadable)
      .then(gateCall(LONG, LivePresent, CLEAN, CLEAN))
      .expect(LEGS.forall(l => mem.get(l).status == DEMOTED and not(eligible(mem.get(l))))
              and disk.file == Unreadable)
}
