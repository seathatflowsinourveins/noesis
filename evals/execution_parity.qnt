// Unified Auto-Protected Lossless + Auto Re-Entry / Climax Reverse Execution Parity
// State Machine (ADR-0007, ADR-0044/#640, ADR-0045, ADR-0047, ADR-0063). Quint 0.35.0.
//
// Offline TypeScript simulator only (`quint test --backend typescript`,
// `quint run --backend typescript --seed 0x2a`, `just spec`). Never invokes Apalache `quint verify`.
//
// Models executable Python invariants:
//   - Session-dependent initial risk & R-multiple progressive lock floors matching
//     `src/tier0_sota/engine.py:482-517,940-945,1032-1056` (`compute_progressive_trailing_stop`):
//       RTH: 150 bps (tight) / 200 bps (baseline/wide)
//       PRE_MARKET / AFTER_HOURS: 125 bps (tight) / 150 bps (baseline/wide)
//       OVERNIGHT: 100 bps (all schedules)
//       Tier 1 BE+fee (+10 bps at 4 bps/side), Tier 2 +0.45R (`initialRiskBps * 45 / 100`),
//       Tier 3 +1.35R (`initialRiskBps * 135 / 100`), Tier 4 +2.35R (`initialRiskBps * 235 / 100`).
//   - Flatten-first climax reverse (`execution.py:20880-20986`): never simultaneous opposing legs,
//     enforces `OPPOSITE_SIDE_REVERSE_COOLDOWN_SECS = 60` (> 0) AND `PENDING_REVERSE_TTL_SECS = 300`
//     (rejects expired reverses at `now - revEnqueuedAt > 300`).
//   - Parameterized lane-projected same-side re-entry cooldowns (`paper_farm.py:740-788`,
//     `execution.py:1049-1095`): Baseline 60s, PA1 30/10/5s, PA2 45/20/8s, PA3 25/10/5s,
//     LIVE 1-share 60/15/8s (loss / winner / fast-sell).
//   - #651 10s partial-sale protective-exit wait cap with `invNoProtectiveDeadlock` verified
//     directly against the enabledness of `triggerProtectiveExit` (independent of any probe).
//   - #652/#654 lost-entry 4-404 / 60s closure and 24h (86400s) LIVE block expiration.
//   - #636 mode-split UNKNOWN SSR, #640 restart reconciliation, #649 inverse-fund crash alignment,
//     and mode-projected parity I6 over the shared risk/lossless kernel.

module execution_parity_core {
  const PARTIAL_CAP_SECS: int   // 10 in production (#651); 9999 in deadlock fault model

  type Mode = SIM | PAPER | LIVE
  type PosSide = Flat | Long | Short
  type SessionKind = SessRth | SessPreMarket | SessAfterHours | SessOvernight
  type TrailSchedule = SchedTight | SchedBaseline | SchedWide
  type LaneProfile = LaneBaseline | LanePA1 | LanePA2 | LanePA3 | LaneLive1Share
  type ExitOutcome = ExitLoss | ExitWinner | ExitFastSell
  type SsrStatus = SsrClear | SsrActive | SsrUnknown
  type Regime = RegKnownBull | RegKnownCrash | RegUnknown
  type RevPhase = RevNone | RevFlatReady | RevSpent
  type PartialState = PartialNone | PartialUncertain

  pure val RAPID_REENTRY_COOLDOWN_SECS = 60          // execution.py:766 baseline same-side
  pure val OPPOSITE_SIDE_REVERSE_COOLDOWN_SECS = 60  // execution.py:782, 20948 opposite-side
  pure val PENDING_REVERSE_TTL_SECS = 300            // execution.py:765, 20886-20887 expiry
  pure val PARTIAL_DEADLINE_SECS = 10                // #651 10s protective-exit wait cap
  pure val LOST_ENTRY_404_THRESHOLD = 4              // #652/#654 4 clear 404s
  pure val LOST_ENTRY_TIMEOUT_SECS = 60              // #652/#654 60s lost-entry closure
  pure val LIVE_BLOCK_24H_SECS = 86400               // #652/#654 24h LIVE block duration
  pure val MAX_LOCK_TIER = 4                         // ADR-0007 4-tier progressive profit lock
  pure val MAX_INITIAL_LOSS_BPS = 200                // risk.py Rule-612 <= 2.00% cap
  pure val LIVE_E2E_MAX_QTY = 1                      // ADR-0045 Stage E2E 1-share cap

  // Session-dependent initial stop risk (bps) matching engine.py POOLED_TRAILING_SCHEDULES.
  pure def sessionInitialRiskBps(sess: SessionKind, sched: TrailSchedule): int =
    if (sess == SessRth) {
      if (sched == SchedTight) 150 else 200
    } else if (sess == SessPreMarket or sess == SessAfterHours) {
      if (sched == SchedTight) 125 else 150
    } else {
      100
    }

  // R-multiple progressive lock floor (bps relative to entry) matching engine.py:1032-1056.
  pure def tierFloorBps(tier: int, initialRiskBps: int): int =
    if (tier <= 0) -initialRiskBps
    else if (tier == 1) 10                                  // BE + fee (2 * 4 bps + 2 bps)
    else if (tier == 2) (initialRiskBps * 45) / 100         // +0.45R at +1.0R (90 bps @ 200)
    else if (tier == 3) (initialRiskBps * 135) / 100        // +1.35R at +2.0R (270 bps @ 200)
    else (initialRiskBps * 235) / 100                       // +2.35R at +3.0R (470 bps @ 200)

  // Lane-projected same-side re-entry cooldown (seconds) matching paper_farm.py:740-788 and
  // execution.py:1049-1095 (_lane_reentry_cooldown_secs).
  pure def laneReentryCooldownSecs(lane: LaneProfile, outcome: ExitOutcome): int =
    if (lane == LaneBaseline) RAPID_REENTRY_COOLDOWN_SECS
    else if (lane == LanePA1) {
      if (outcome == ExitFastSell) 5 else if (outcome == ExitWinner) 10 else 30
    } else if (lane == LanePA2) {
      if (outcome == ExitFastSell) 8 else if (outcome == ExitWinner) 20 else 45
    } else if (lane == LanePA3) {
      if (outcome == ExitFastSell) 5 else if (outcome == ExitWinner) 10 else 25
    } else {
      // LaneLive1Share: LIVE micro 1-share winner=15s, fast-sell=8s, loss=60s
      if (outcome == ExitFastSell) 8 else if (outcome == ExitWinner) 15 else 60
    }

  // #636 mode-split SSR short-increase admission (longs and protective exits never gated).
  pure def ssrAllowsShortIncrease(m: Mode, s: SsrStatus, passiveAboveNbb: bool): bool =
    if (s == SsrClear) true
    else if (s == SsrActive) passiveAboveNbb
    else if (m == LIVE) false
    else passiveAboveNbb

  // #649 causal regime alignment: crash (-1) aligns with LONG in an inverse fund (SOXS/SQQQ/NVDS).
  pure def regimeAllowsEntry(side: PosSide, r: Regime, inverseFund: bool): bool =
    if (side == Long) {
      if (r == RegKnownBull) not(inverseFund)
      else if (r == RegKnownCrash) inverseFund
      else false
    } else if (side == Short) {
      r == RegKnownCrash and not(inverseFund)
    } else {
      false
    }

  // ADR-0045 mode-stage quantity projection over shared kernel quantity.
  pure def projectModeQty(m: Mode, kernelQty: int): int =
    if (kernelQty <= 0) 0
    else if (m == LIVE and kernelQty > LIVE_E2E_MAX_QTY) LIVE_E2E_MAX_QTY
    else kernelQty

  // #640 (ADR-0044:107) restart reverse policy: PAPER restores eligible reverse; LIVE retires
  // unclaimed reverse while preserving claimed legs in the entry journal.
  pure def restartReversePhase(m: Mode, phase: RevPhase, claimed: bool): RevPhase =
    if (m == LIVE) {
      if (phase == RevFlatReady and not(claimed)) RevNone else phase
    } else {
      phase
    }

  // ---------- Pure Mode-Projected Parity (I6) & Negative Counterexample Checks ----------

  pure val MODES: Set[Mode] = Set(SIM, PAPER, LIVE)
  pure val SESSIONS: Set[SessionKind] = Set(SessRth, SessPreMarket, SessAfterHours, SessOvernight)
  pure val SCHEDULES: Set[TrailSchedule] = Set(SchedTight, SchedBaseline, SchedWide)
  pure val LANES: Set[LaneProfile] = Set(LaneBaseline, LanePA1, LanePA2, LanePA3, LaneLive1Share)
  pure val OUTCOMES: Set[ExitOutcome] = Set(ExitLoss, ExitWinner, ExitFastSell)
  pure val SSR_STATES: Set[SsrStatus] = Set(SsrClear, SsrActive, SsrUnknown)
  pure val TIERS: Set[int] = 0.to(MAX_LOCK_TIER)
  pure val BOOLS: Set[bool] = Set(true, false)

  // Mode-projected parity I6: shared R-lock floors across all session/schedule profiles,
  // deterministic CLEAR/ACTIVE SSR rules, and lane cooldown monotonicity hold across modes,
  // while LIVE-vs-PAPER deltas stay confined to documented projections (ADR-0045, #636, #640).
  pure val checkModeProjectedKernelParity: bool = and {
    SESSIONS.forall(sess => SCHEDULES.forall(sched => {
      val risk = sessionInitialRiskBps(sess, sched)
      and {
        risk > 0,
        risk <= MAX_INITIAL_LOSS_BPS,
        TIERS.forall(t =>
          t < MAX_LOCK_TIER implies tierFloorBps(t, risk) < tierFloorBps(t + 1, risk)
        ),
        TIERS.forall(t => tierFloorBps(t, risk) >= -MAX_INITIAL_LOSS_BPS),
      }
    })),
    tierFloorBps(2, 200) == 90,
    tierFloorBps(3, 200) == 270,
    tierFloorBps(4, 200) == 470,
    tierFloorBps(2, 100) == 45,
    tierFloorBps(3, 100) == 135,
    tierFloorBps(4, 100) == 235,
    LANES.forall(ln => and {
      laneReentryCooldownSecs(ln, ExitFastSell) <= laneReentryCooldownSecs(ln, ExitWinner),
      laneReentryCooldownSecs(ln, ExitWinner) <= laneReentryCooldownSecs(ln, ExitLoss),
      laneReentryCooldownSecs(ln, ExitFastSell) > 0,
    }),
    BOOLS.forall(passive => and {
      ssrAllowsShortIncrease(SIM, SsrClear, passive) == ssrAllowsShortIncrease(PAPER, SsrClear, passive),
      ssrAllowsShortIncrease(PAPER, SsrClear, passive) == ssrAllowsShortIncrease(LIVE, SsrClear, passive),
      ssrAllowsShortIncrease(SIM, SsrActive, passive) == ssrAllowsShortIncrease(PAPER, SsrActive, passive),
      ssrAllowsShortIncrease(PAPER, SsrActive, passive) == ssrAllowsShortIncrease(LIVE, SsrActive, passive),
      ssrAllowsShortIncrease(SIM, SsrUnknown, passive) == ssrAllowsShortIncrease(PAPER, SsrUnknown, passive),
      not(ssrAllowsShortIncrease(LIVE, SsrUnknown, passive)),
    }),
    projectModeQty(SIM, 10) == projectModeQty(PAPER, 10),
    projectModeQty(LIVE, 10) == LIVE_E2E_MAX_QTY,
    restartReversePhase(PAPER, RevFlatReady, false) == RevFlatReady,
    restartReversePhase(LIVE, RevFlatReady, false) == RevNone,
    restartReversePhase(LIVE, RevSpent, true) == RevSpent,
  }

  // Negative counterexample witness (Review 07 P1-6): literal D_SIM == D_PAPER == D_LIVE is false
  // under noesis's intentional fail-closed asymmetries (ADR-0045 1-share cap, #636 UNKNOWN SSR,
  // #640 unclaimed LIVE reverse retirement).
  pure val checkLiteralI6CounterexampleWitness: bool = and {
    projectModeQty(PAPER, 10) != projectModeQty(LIVE, 10),
    ssrAllowsShortIncrease(PAPER, SsrUnknown, true) != ssrAllowsShortIncrease(LIVE, SsrUnknown, true),
    restartReversePhase(PAPER, RevFlatReady, false) != restartReversePhase(LIVE, RevFlatReady, false),
  }

  // ---------- Stateful Execution Parity Transition System ----------

  var mode: Mode
  var lane: LaneProfile
  var now: int
  var epoch: int
  var watermark: int
  var posSide: PosSide
  var posQty: int
  var protectedQty: int
  var posSession: SessionKind
  var posSchedule: TrailSchedule
  var initialRiskBps: int
  var opposingOpen: bool
  var lockTier: int
  var stopFloorBps: int
  var revPhase: RevPhase
  var revClaimed: bool
  var revEpoch: int
  var revTargetSide: PosSide
  var revEnqueuedAt: int
  var hasPriorClose: bool
  var lastFlatAt: int
  var lastClosedSide: PosSide
  var lastExitOutcome: ExitOutcome
  var partialState: PartialState
  var partialStartedAt: int
  var protectiveDue: bool
  var lostEntryActive: bool
  var lostEntryStartedAt: int
  var lostEntry404Count: int
  var liveBlockUntil: int

  val unprotectedShares = if (posQty > protectedQty) posQty - protectedQty else 0
  val liveBlockedNow = mode == LIVE and liveBlockUntil > 0 and now < liveBlockUntil

  // Exact enabledness predicate for `triggerProtectiveExit`, evaluated directly from state so
  // `invNoProtectiveDeadlock` is verified independently of any helper or probe action (P2-2).
  val triggerProtectiveExitEnabled = and {
    posSide != Flat,
    posQty > 0,
    protectiveDue,
    partialState == PartialNone or (now - partialStartedAt >= PARTIAL_CAP_SECS),
  }

  pure def sameSideCooldownSatisfied(
    priorClose: bool,
    closedSide: PosSide,
    nextSide: PosSide,
    flatAt: int,
    curNow: int,
    cooldownSecs: int
  ): bool =
    not(priorClose) or closedSide != nextSide or (curNow - flatAt >= cooldownSecs)

  pure def oppositeReverseClockReady(
    flatAt: int,
    enqueuedAt: int,
    curNow: int
  ): bool = and {
    curNow - flatAt >= OPPOSITE_SIDE_REVERSE_COOLDOWN_SECS,
    curNow - enqueuedAt >= 0,
    curNow - enqueuedAt <= PENDING_REVERSE_TTL_SECS,
  }

  action initConfig(m: Mode, ln: LaneProfile): bool = all {
    mode' = m,
    lane' = ln,
    now' = 0,
    epoch' = 1,
    watermark' = 0,
    posSide' = Flat,
    posQty' = 0,
    protectedQty' = 0,
    posSession' = SessRth,
    posSchedule' = SchedBaseline,
    initialRiskBps' = sessionInitialRiskBps(SessRth, SchedBaseline),
    opposingOpen' = false,
    lockTier' = 0,
    stopFloorBps' = tierFloorBps(0, sessionInitialRiskBps(SessRth, SchedBaseline)),
    revPhase' = RevNone,
    revClaimed' = false,
    revEpoch' = 0,
    revTargetSide' = Flat,
    revEnqueuedAt' = 0,
    hasPriorClose' = false,
    lastFlatAt' = 0,
    lastClosedSide' = Flat,
    lastExitOutcome' = ExitLoss,
    partialState' = PartialNone,
    partialStartedAt' = 0,
    protectiveDue' = false,
    lostEntryActive' = false,
    lostEntryStartedAt' = 0,
    lostEntry404Count' = 0,
    liveBlockUntil' = 0,
  }

  action initMode(m: Mode): bool =
    initConfig(m, if (m == LIVE) LaneLive1Share else LaneBaseline)

  action init = {
    nondet m = oneOf(MODES)
    nondet ln = oneOf(if (m == LIVE) Set(LaneLive1Share, LaneBaseline) else Set(LaneBaseline, LanePA1, LanePA2, LanePA3))
    initConfig(m, ln)
  }

  action advanceTime(dt: int): bool = all {
    dt >= 1,
    dt <= LIVE_BLOCK_24H_SECS,
    now' = now + dt,
    mode' = mode, lane' = lane, epoch' = epoch, watermark' = watermark,
    posSide' = posSide, posQty' = posQty, protectedQty' = protectedQty,
    posSession' = posSession, posSchedule' = posSchedule, initialRiskBps' = initialRiskBps,
    opposingOpen' = opposingOpen, lockTier' = lockTier, stopFloorBps' = stopFloorBps,
    revPhase' = revPhase, revClaimed' = revClaimed, revEpoch' = revEpoch,
    revTargetSide' = revTargetSide, revEnqueuedAt' = revEnqueuedAt,
    hasPriorClose' = hasPriorClose, lastFlatAt' = lastFlatAt,
    lastClosedSide' = lastClosedSide, lastExitOutcome' = lastExitOutcome,
    partialState' = partialState, partialStartedAt' = partialStartedAt,
    protectiveDue' = protectiveDue, lostEntryActive' = lostEntryActive,
    lostEntryStartedAt' = lostEntryStartedAt, lostEntry404Count' = lostEntry404Count,
    liveBlockUntil' = liveBlockUntil,
  }

  action observeScan(g: int): bool = all {
    g > watermark,
    watermark' = g,
    mode' = mode, lane' = lane, now' = now, epoch' = epoch,
    posSide' = posSide, posQty' = posQty, protectedQty' = protectedQty,
    posSession' = posSession, posSchedule' = posSchedule, initialRiskBps' = initialRiskBps,
    opposingOpen' = opposingOpen, lockTier' = lockTier, stopFloorBps' = stopFloorBps,
    revPhase' = revPhase, revClaimed' = revClaimed, revEpoch' = revEpoch,
    revTargetSide' = revTargetSide, revEnqueuedAt' = revEnqueuedAt,
    hasPriorClose' = hasPriorClose, lastFlatAt' = lastFlatAt,
    lastClosedSide' = lastClosedSide, lastExitOutcome' = lastExitOutcome,
    partialState' = partialState, partialStartedAt' = partialStartedAt,
    protectiveDue' = protectiveDue, lostEntryActive' = lostEntryActive,
    lostEntryStartedAt' = lostEntryStartedAt, lostEntry404Count' = lostEntry404Count,
    liveBlockUntil' = liveBlockUntil,
  }

  action openPosition(
    side: PosSide,
    rawQty: int,
    sess: SessionKind,
    sched: TrailSchedule,
    ssrSt: SsrStatus,
    passiveOk: bool,
    reg: Regime,
    inverseFund: bool
  ): bool = {
    val qty = projectModeQty(mode, rawQty)
    val risk = sessionInitialRiskBps(sess, sched)
    val cd = laneReentryCooldownSecs(lane, lastExitOutcome)
    all {
      posSide == Flat,
      posQty == 0,
      side != Flat,
      qty >= 1,
      not(liveBlockedNow),
      not(lostEntryActive),
      not(protectiveDue),
      revPhase != RevFlatReady,
      sameSideCooldownSatisfied(hasPriorClose, lastClosedSide, side, lastFlatAt, now, cd),
      (side == Short) implies ssrAllowsShortIncrease(mode, ssrSt, passiveOk),
      regimeAllowsEntry(side, reg, inverseFund),
      posSide' = side,
      posQty' = qty,
      protectedQty' = qty,
      posSession' = sess,
      posSchedule' = sched,
      initialRiskBps' = risk,
      opposingOpen' = false,
      lockTier' = 0,
      stopFloorBps' = tierFloorBps(0, risk),
      revPhase' = RevNone,
      revClaimed' = false,
      revTargetSide' = Flat,
      revEnqueuedAt' = 0,
      mode' = mode, lane' = lane, now' = now, epoch' = epoch, watermark' = watermark,
      revEpoch' = revEpoch, hasPriorClose' = hasPriorClose,
      lastFlatAt' = lastFlatAt, lastClosedSide' = lastClosedSide,
      lastExitOutcome' = lastExitOutcome, partialState' = PartialNone,
      partialStartedAt' = 0, protectiveDue' = false,
      lostEntryActive' = false, lostEntryStartedAt' = 0, lostEntry404Count' = 0,
      liveBlockUntil' = liveBlockUntil,
    }
  }

  // ADR-0007 monotone 4-tier progressive lossless trailing ratchet (zero uncovered gap).
  action ratchetTrailingTier(nextTier: int): bool = all {
    posSide != Flat,
    posQty > 0,
    unprotectedShares == 0,
    nextTier > lockTier,
    nextTier <= MAX_LOCK_TIER,
    lockTier' = nextTier,
    stopFloorBps' = tierFloorBps(nextTier, initialRiskBps),
    protectedQty' = posQty,
    mode' = mode, lane' = lane, now' = now, epoch' = epoch, watermark' = watermark,
    posSide' = posSide, posQty' = posQty, posSession' = posSession,
    posSchedule' = posSchedule, initialRiskBps' = initialRiskBps,
    opposingOpen' = opposingOpen, revPhase' = revPhase, revClaimed' = revClaimed,
    revEpoch' = revEpoch, revTargetSide' = revTargetSide, revEnqueuedAt' = revEnqueuedAt,
    hasPriorClose' = hasPriorClose, lastFlatAt' = lastFlatAt,
    lastClosedSide' = lastClosedSide, lastExitOutcome' = lastExitOutcome,
    partialState' = partialState, partialStartedAt' = partialStartedAt,
    protectiveDue' = protectiveDue, lostEntryActive' = lostEntryActive,
    lostEntryStartedAt' = lostEntryStartedAt, lostEntry404Count' = lostEntry404Count,
    liveBlockUntil' = liveBlockUntil,
  }

  // ADR-0007 flatten-first climax reverse: flatten existing leg completely before queueing opposite.
  action initiateClimaxFlatten: bool = {
    val opp = if (posSide == Long) Short else Long
    all {
      posSide != Flat,
      posQty > 0,
      unprotectedShares == 0,
      partialState == PartialNone,
      not(protectiveDue),
      revPhase == RevNone,
      posSide' = Flat,
      posQty' = 0,
      protectedQty' = 0,
      opposingOpen' = false,
      lockTier' = 0,
      stopFloorBps' = tierFloorBps(0, initialRiskBps),
      revPhase' = RevFlatReady,
      revClaimed' = false,
      revEpoch' = epoch,
      revTargetSide' = opp,
      revEnqueuedAt' = now,
      hasPriorClose' = true,
      lastFlatAt' = now,
      lastClosedSide' = posSide,
      lastExitOutcome' = if (lockTier >= 1) ExitWinner else ExitLoss,
      mode' = mode, lane' = lane, now' = now, epoch' = epoch, watermark' = watermark,
      posSession' = posSession, posSchedule' = posSchedule, initialRiskBps' = initialRiskBps,
      partialState' = PartialNone, partialStartedAt' = 0, protectiveDue' = false,
      lostEntryActive' = lostEntryActive, lostEntryStartedAt' = lostEntryStartedAt,
      lostEntry404Count' = lostEntry404Count, liveBlockUntil' = liveBlockUntil,
    }
  }

  // Execute opposite leg strictly after broker-confirmed flat, enforcing opposite-side cooldown
  // (60s) AND 300s pending-reverse expiry (execution.py:20880-20986).
  action executePendingReverse(
    rawQty: int,
    sess: SessionKind,
    sched: TrailSchedule,
    ssrSt: SsrStatus,
    passiveOk: bool
  ): bool = {
    val qty = projectModeQty(mode, rawQty)
    val risk = sessionInitialRiskBps(sess, sched)
    all {
      posSide == Flat,
      posQty == 0,
      revPhase == RevFlatReady,
      revTargetSide != Flat,
      qty >= 1,
      not(liveBlockedNow),
      not(lostEntryActive),
      not(protectiveDue),
      oppositeReverseClockReady(lastFlatAt, revEnqueuedAt, now),
      (mode == LIVE) implies (revEpoch == epoch),
      (revTargetSide == Short) implies ssrAllowsShortIncrease(mode, ssrSt, passiveOk),
      posSide' = revTargetSide,
      posQty' = qty,
      protectedQty' = qty,
      posSession' = sess,
      posSchedule' = sched,
      initialRiskBps' = risk,
      opposingOpen' = false,
      lockTier' = 0,
      stopFloorBps' = tierFloorBps(0, risk),
      revPhase' = RevSpent,
      revClaimed' = true,
      mode' = mode, lane' = lane, now' = now, epoch' = epoch, watermark' = watermark,
      revEpoch' = revEpoch, revTargetSide' = revTargetSide, revEnqueuedAt' = revEnqueuedAt,
      hasPriorClose' = hasPriorClose, lastFlatAt' = lastFlatAt,
      lastClosedSide' = lastClosedSide, lastExitOutcome' = lastExitOutcome,
      partialState' = PartialNone, partialStartedAt' = 0, protectiveDue' = false,
      lostEntryActive' = lostEntryActive, lostEntryStartedAt' = lostEntryStartedAt,
      lostEntry404Count' = lostEntry404Count, liveBlockUntil' = liveBlockUntil,
    }
  }

  // Expire a pending reverse once age > PENDING_REVERSE_TTL_SECS (300s).
  action expirePendingReverse: bool = all {
    revPhase == RevFlatReady,
    now - revEnqueuedAt > PENDING_REVERSE_TTL_SECS,
    revPhase' = RevNone,
    revTargetSide' = Flat,
    revEnqueuedAt' = 0,
    mode' = mode, lane' = lane, now' = now, epoch' = epoch, watermark' = watermark,
    posSide' = posSide, posQty' = posQty, protectedQty' = protectedQty,
    posSession' = posSession, posSchedule' = posSchedule, initialRiskBps' = initialRiskBps,
    opposingOpen' = opposingOpen, lockTier' = lockTier, stopFloorBps' = stopFloorBps,
    revClaimed' = revClaimed, revEpoch' = revEpoch,
    hasPriorClose' = hasPriorClose, lastFlatAt' = lastFlatAt,
    lastClosedSide' = lastClosedSide, lastExitOutcome' = lastExitOutcome,
    partialState' = partialState, partialStartedAt' = partialStartedAt,
    protectiveDue' = protectiveDue, lostEntryActive' = lostEntryActive,
    lostEntryStartedAt' = lostEntryStartedAt, lostEntry404Count' = lostEntry404Count,
    liveBlockUntil' = liveBlockUntil,
  }

  // #651 uncertain partial EOD trim triggers protective stop demand while partial ack is pending.
  action startPartialSaleUncertain: bool = all {
    posSide != Flat,
    posQty > 0,
    partialState == PartialNone,
    partialState' = PartialUncertain,
    partialStartedAt' = now,
    protectiveDue' = true,
    mode' = mode, lane' = lane, now' = now, epoch' = epoch, watermark' = watermark,
    posSide' = posSide, posQty' = posQty, protectedQty' = protectedQty,
    posSession' = posSession, posSchedule' = posSchedule, initialRiskBps' = initialRiskBps,
    opposingOpen' = opposingOpen, lockTier' = lockTier, stopFloorBps' = stopFloorBps,
    revPhase' = RevNone, revClaimed' = revClaimed, revEpoch' = revEpoch,
    revTargetSide' = Flat, revEnqueuedAt' = 0, hasPriorClose' = hasPriorClose,
    lastFlatAt' = lastFlatAt, lastClosedSide' = lastClosedSide,
    lastExitOutcome' = lastExitOutcome, lostEntryActive' = lostEntryActive,
    lostEntryStartedAt' = lostEntryStartedAt, lostEntry404Count' = lostEntry404Count,
    liveBlockUntil' = liveBlockUntil,
  }

  // Independent protective liquidation gated directly by `triggerProtectiveExitEnabled`.
  action triggerProtectiveExit: bool = all {
    triggerProtectiveExitEnabled,
    posSide' = Flat,
    posQty' = 0,
    protectedQty' = 0,
    opposingOpen' = false,
    lockTier' = 0,
    stopFloorBps' = tierFloorBps(0, initialRiskBps),
    revPhase' = RevNone,
    revClaimed' = false,
    revTargetSide' = Flat,
    revEnqueuedAt' = 0,
    hasPriorClose' = true,
    lastFlatAt' = now,
    lastClosedSide' = posSide,
    lastExitOutcome' = if (lockTier >= 1) ExitWinner else ExitLoss,
    partialState' = PartialNone,
    partialStartedAt' = 0,
    protectiveDue' = false,
    mode' = mode, lane' = lane, now' = now, epoch' = epoch, watermark' = watermark,
    posSession' = posSession, posSchedule' = posSchedule, initialRiskBps' = initialRiskBps,
    revEpoch' = revEpoch, lostEntryActive' = lostEntryActive,
    lostEntryStartedAt' = lostEntryStartedAt, lostEntry404Count' = lostEntry404Count,
    liveBlockUntil' = liveBlockUntil,
  }

  // Normal protective stop / profit-lock / fast-sell close to flat.
  action closePositionNormal(outcome: ExitOutcome): bool = all {
    posSide != Flat,
    posQty > 0,
    partialState == PartialNone,
    posSide' = Flat,
    posQty' = 0,
    protectedQty' = 0,
    opposingOpen' = false,
    lockTier' = 0,
    stopFloorBps' = tierFloorBps(0, initialRiskBps),
    revPhase' = RevNone,
    revClaimed' = false,
    revTargetSide' = Flat,
    revEnqueuedAt' = 0,
    hasPriorClose' = true,
    lastFlatAt' = now,
    lastClosedSide' = posSide,
    lastExitOutcome' = outcome,
    protectiveDue' = false,
    mode' = mode, lane' = lane, now' = now, epoch' = epoch, watermark' = watermark,
    posSession' = posSession, posSchedule' = posSchedule, initialRiskBps' = initialRiskBps,
    revEpoch' = revEpoch, partialState' = PartialNone, partialStartedAt' = 0,
    lostEntryActive' = lostEntryActive, lostEntryStartedAt' = lostEntryStartedAt,
    lostEntry404Count' = lostEntry404Count, liveBlockUntil' = liveBlockUntil,
  }

  // #640 (ADR-0044:107) process restart reconciliation.
  action restartProcess: bool = {
    val nextRev = restartReversePhase(mode, revPhase, revClaimed)
    all {
      epoch' = epoch + 1,
      revPhase' = nextRev,
      revTargetSide' = if (nextRev == RevNone) Flat else revTargetSide,
      revEnqueuedAt' = if (nextRev == RevNone) 0 else revEnqueuedAt,
      mode' = mode, lane' = lane, now' = now, watermark' = watermark,
      posSide' = posSide, posQty' = posQty, protectedQty' = protectedQty,
      posSession' = posSession, posSchedule' = posSchedule, initialRiskBps' = initialRiskBps,
      opposingOpen' = opposingOpen, lockTier' = lockTier, stopFloorBps' = stopFloorBps,
      revClaimed' = revClaimed, revEpoch' = revEpoch,
      hasPriorClose' = hasPriorClose, lastFlatAt' = lastFlatAt,
      lastClosedSide' = lastClosedSide, lastExitOutcome' = lastExitOutcome,
      partialState' = partialState, partialStartedAt' = partialStartedAt,
      protectiveDue' = protectiveDue, lostEntryActive' = lostEntryActive,
      lostEntryStartedAt' = lostEntryStartedAt, lostEntry404Count' = lostEntry404Count,
      liveBlockUntil' = liveBlockUntil,
    }
  }

  // #652/#654 lost-entry 4-404 / 60s probe & closure with 24h (86400s) LIVE name block (P2-3).
  action beginLostEntryProbe: bool = all {
    posSide == Flat,
    posQty == 0,
    not(lostEntryActive),
    not(liveBlockedNow),
    lostEntryActive' = true,
    lostEntryStartedAt' = now,
    lostEntry404Count' = 0,
    mode' = mode, lane' = lane, now' = now, epoch' = epoch, watermark' = watermark,
    posSide' = posSide, posQty' = posQty, protectedQty' = protectedQty,
    posSession' = posSession, posSchedule' = posSchedule, initialRiskBps' = initialRiskBps,
    opposingOpen' = opposingOpen, lockTier' = lockTier, stopFloorBps' = stopFloorBps,
    revPhase' = revPhase, revClaimed' = revClaimed, revEpoch' = revEpoch,
    revTargetSide' = revTargetSide, revEnqueuedAt' = revEnqueuedAt,
    hasPriorClose' = hasPriorClose, lastFlatAt' = lastFlatAt,
    lastClosedSide' = lastClosedSide, lastExitOutcome' = lastExitOutcome,
    partialState' = partialState, partialStartedAt' = partialStartedAt,
    protectiveDue' = protectiveDue, liveBlockUntil' = liveBlockUntil,
  }

  action observeLostEntry404: bool = all {
    lostEntryActive,
    lostEntry404Count < LOST_ENTRY_404_THRESHOLD,
    lostEntry404Count' = lostEntry404Count + 1,
    mode' = mode, lane' = lane, now' = now, epoch' = epoch, watermark' = watermark,
    posSide' = posSide, posQty' = posQty, protectedQty' = protectedQty,
    posSession' = posSession, posSchedule' = posSchedule, initialRiskBps' = initialRiskBps,
    opposingOpen' = opposingOpen, lockTier' = lockTier, stopFloorBps' = stopFloorBps,
    revPhase' = revPhase, revClaimed' = revClaimed, revEpoch' = revEpoch,
    revTargetSide' = revTargetSide, revEnqueuedAt' = revEnqueuedAt,
    hasPriorClose' = hasPriorClose, lastFlatAt' = lastFlatAt,
    lastClosedSide' = lastClosedSide, lastExitOutcome' = lastExitOutcome,
    partialState' = partialState, partialStartedAt' = partialStartedAt,
    protectiveDue' = protectiveDue, lostEntryActive' = lostEntryActive,
    lostEntryStartedAt' = lostEntryStartedAt, liveBlockUntil' = liveBlockUntil,
  }

  action closeLostEntry: bool = all {
    lostEntryActive,
    lostEntry404Count >= LOST_ENTRY_404_THRESHOLD or (now - lostEntryStartedAt >= LOST_ENTRY_TIMEOUT_SECS),
    lostEntryActive' = false,
    lostEntryStartedAt' = 0,
    lostEntry404Count' = 0,
    liveBlockUntil' = if (mode == LIVE) now + LIVE_BLOCK_24H_SECS else liveBlockUntil,
    mode' = mode, lane' = lane, now' = now, epoch' = epoch, watermark' = watermark,
    posSide' = posSide, posQty' = posQty, protectedQty' = protectedQty,
    posSession' = posSession, posSchedule' = posSchedule, initialRiskBps' = initialRiskBps,
    opposingOpen' = opposingOpen, lockTier' = lockTier, stopFloorBps' = stopFloorBps,
    revPhase' = revPhase, revClaimed' = revClaimed, revEpoch' = revEpoch,
    revTargetSide' = revTargetSide, revEnqueuedAt' = revEnqueuedAt,
    hasPriorClose' = hasPriorClose, lastFlatAt' = lastFlatAt,
    lastClosedSide' = lastClosedSide, lastExitOutcome' = lastExitOutcome,
    partialState' = partialState, partialStartedAt' = partialStartedAt,
    protectiveDue' = protectiveDue,
  }

  action step = any {
    { nondet dt = oneOf(Set(1, 5, 10, 30, 60, 301)) advanceTime(dt) },
    { observeScan(watermark + 1) },
    {
      nondet side = oneOf(Set(Long, Short))
      nondet qty = oneOf(Set(1, 5, 10))
      nondet sess = oneOf(SESSIONS)
      nondet sched = oneOf(SCHEDULES)
      nondet ssrSt = oneOf(SSR_STATES)
      nondet passiveOk = oneOf(BOOLS)
      nondet reg = oneOf(Set(RegKnownBull, RegKnownCrash, RegUnknown))
      nondet inv = oneOf(BOOLS)
      openPosition(side, qty, sess, sched, ssrSt, passiveOk, reg, inv)
    },
    { nondet nxt = oneOf(1.to(MAX_LOCK_TIER)) ratchetTrailingTier(nxt) },
    initiateClimaxFlatten,
    {
      nondet qty = oneOf(Set(1, 5))
      nondet sess = oneOf(SESSIONS)
      nondet sched = oneOf(SCHEDULES)
      nondet ssrSt = oneOf(SSR_STATES)
      nondet passiveOk = oneOf(BOOLS)
      executePendingReverse(qty, sess, sched, ssrSt, passiveOk)
    },
    expirePendingReverse,
    startPartialSaleUncertain,
    triggerProtectiveExit,
    { nondet oc = oneOf(OUTCOMES) closePositionNormal(oc) },
    restartProcess,
    beginLostEntryProbe,
    observeLostEntry404,
    closeLostEntry,
  }

  // ---------- Core Safety Invariants ----------

  val invZeroUnprotectedShares = posQty == 0 or protectedQty == posQty
  val invNeverSimultaneousOpposingLegs = and {
    not(opposingOpen),
    posSide == Flat implies posQty == 0,
    posSide != Flat implies posQty > 0,
  }
  val invMonotoneTrailingFloor = (posQty > 0) implies and {
    lockTier >= 0,
    lockTier <= MAX_LOCK_TIER,
    initialRiskBps == sessionInitialRiskBps(posSession, posSchedule),
    initialRiskBps > 0 and initialRiskBps <= MAX_INITIAL_LOSS_BPS,
    stopFloorBps == tierFloorBps(lockTier, initialRiskBps),
    stopFloorBps >= -MAX_INITIAL_LOSS_BPS,
  }
  val invLiveStageE2eOneShareCap = (mode == LIVE) implies (posQty <= LIVE_E2E_MAX_QTY)
  val invFlattenBeforeReverseOpen = (revPhase == RevFlatReady) implies (posSide == Flat and posQty == 0)
  // Independent of any exit helper/probe: once the 10s #651 deadline arrives, the actual
  // `triggerProtectiveExit` transition MUST be enabled (P2-2).
  val invNoProtectiveDeadlock =
    (posSide != Flat and posQty > 0 and protectiveDue and partialState == PartialUncertain
      and now - partialStartedAt >= PARTIAL_DEADLINE_SECS)
    implies triggerProtectiveExitEnabled
  val invWatermarkAndEpochMonotone = watermark >= 0 and epoch >= 1
}

// Primary CI gate module (matches filename `execution_parity.qnt` so `quint test --backend typescript`
// and `quint run --backend typescript --seed 0x2a` work both with and without `--main`).
module execution_parity {
  import execution_parity_core(PARTIAL_CAP_SECS = 10).*

  invariant zeroUnprotectedShares = invZeroUnprotectedShares
  invariant neverSimultaneousOpposingLegs = invNeverSimultaneousOpposingLegs
  invariant monotoneTrailingFloor = invMonotoneTrailingFloor
  invariant liveStageE2eOneShareCap = invLiveStageE2eOneShareCap
  invariant flattenBeforeReverseOpen = invFlattenBeforeReverseOpen
  invariant noProtectiveDeadlock = invNoProtectiveDeadlock
  invariant watermarkAndEpochMonotone = invWatermarkAndEpochMonotone
  invariant modeProjectedKernelParity = checkModeProjectedKernelParity

  // Passing test 1 (P1-5): RTH baseline (200 bps) & OVERNIGHT (100 bps) R-multiple lock floors.
  run progressive4TierLosslessTrailTest =
    initMode(PAPER)
      .then(openPosition(Long, 10, SessRth, SchedBaseline, SsrClear, true, RegKnownBull, false))
      .expect(posSide == Long and initialRiskBps == 200 and stopFloorBps == -200 and unprotectedShares == 0)
      .then(ratchetTrailingTier(1))
      .expect(lockTier == 1 and stopFloorBps == 10 and unprotectedShares == 0)
      .then(ratchetTrailingTier(2))
      .expect(lockTier == 2 and stopFloorBps == 90 and unprotectedShares == 0)
      .then(ratchetTrailingTier(3))
      .expect(lockTier == 3 and stopFloorBps == 270 and unprotectedShares == 0)
      .then(ratchetTrailingTier(4))
      .expect(lockTier == 4 and stopFloorBps == 470 and unprotectedShares == 0)
      .then(closePositionNormal(ExitWinner))
      .then(advanceTime(60))
      .then(openPosition(Long, 10, SessOvernight, SchedBaseline, SsrClear, true, RegKnownBull, false))
      .expect(initialRiskBps == 100 and stopFloorBps == -100)
      .then(ratchetTrailingTier(2))
      .expect(stopFloorBps == 45)
      .then(ratchetTrailingTier(4))
      .expect(stopFloorBps == 235)

  // Passing test 2 (P1-6): Flatten-first climax reverse honoring 60s opposite-side cooldown & <=300s TTL.
  run flattenFirstClimaxReverseNeverSimultaneousTest =
    initMode(PAPER)
      .then(openPosition(Long, 10, SessRth, SchedBaseline, SsrClear, true, RegKnownBull, false))
      .then(ratchetTrailingTier(4))
      .then(initiateClimaxFlatten)
      .expect(posSide == Flat and posQty == 0 and revPhase == RevFlatReady and revTargetSide == Short)
      .then(advanceTime(60))
      .then(executePendingReverse(10, SessRth, SchedBaseline, SsrActive, true))
      .expect(posSide == Short and posQty == 10 and protectedQty == 10 and revPhase == RevSpent and not(opposingOpen))

  // Passing test 3 (P1-6): Baseline 60s + PA1/PA2/PA3/LIVE lane-projected same-side cooldowns.
  run laneProjectedAutoReentryCooldownTest =
    initConfig(PAPER, LanePA1)
      .then(openPosition(Long, 5, SessRth, SchedTight, SsrClear, true, RegKnownBull, false))
      .then(advanceTime(10))
      .then(closePositionNormal(ExitFastSell))
      .then(advanceTime(5))
      .then(openPosition(Long, 5, SessRth, SchedTight, SsrClear, true, RegKnownBull, false))
      .expect(posSide == Long and initialRiskBps == 150 and protectedQty == 5)
      .then(closePositionNormal(ExitLoss))
      .then(advanceTime(30))
      .then(openPosition(Long, 5, SessPreMarket, SchedTight, SsrClear, true, RegKnownBull, false))
      .expect(posSide == Long and initialRiskBps == 125 and protectedQty == 5)

  // Passing test 4 (P2-2): #651 10s partial-sale protective-exit cap enables exit independently.
  run partialSale10sCapAvoidsDeadlockTest =
    initMode(LIVE)
      .then(openPosition(Long, 10, SessRth, SchedBaseline, SsrClear, true, RegKnownBull, false))
      .expect(posQty == 1 and protectedQty == 1)
      .then(startPartialSaleUncertain)
      .expect(partialState == PartialUncertain and protectiveDue and not(triggerProtectiveExitEnabled))
      .then(advanceTime(10))
      .expect(triggerProtectiveExitEnabled and invNoProtectiveDeadlock)
      .then(triggerProtectiveExit)
      .expect(posSide == Flat and posQty == 0 and not(protectiveDue))

  // Passing test 5: #636 mode-split UNKNOWN SSR (PAPER passive uptick allowed; LIVE denied).
  run ssrUnknownModeSplitTest =
    initMode(PAPER)
      .then(openPosition(Short, 10, SessRth, SchedBaseline, SsrUnknown, true, RegKnownCrash, false))
      .expect(posSide == Short and posQty == 10 and not(ssrAllowsShortIncrease(LIVE, SsrUnknown, true)))

  // Passing test 6: #640 restart reconciliation (PAPER restores vs LIVE retires unclaimed).
  run restartReconciliationModeSplitTest =
    initMode(LIVE)
      .then(openPosition(Long, 5, SessRth, SchedBaseline, SsrClear, true, RegKnownBull, false))
      .expect(posQty == 1)
      .then(initiateClimaxFlatten)
      .expect(revPhase == RevFlatReady and not(revClaimed))
      .then(restartProcess)
      .expect(
        epoch == 2
        and revPhase == RevNone
        and restartReversePhase(PAPER, RevFlatReady, false) == RevFlatReady
      )

  // Passing test 7: #649 inverse-fund crash alignment (crash aligns with LONG inverse ETF).
  run inverseFundCrashAlignmentTest =
    initMode(PAPER)
      .then(openPosition(Long, 10, SessRth, SchedBaseline, SsrClear, true, RegKnownCrash, true))
      .expect(posSide == Long and posQty == 10 and protectedQty == 10)

  // Passing test 8 (P2-3): #652/#654 4-404 lost-entry closure sets 24h (86400s) LIVE block & expires.
  run lostEntry404And24hExpiryTest =
    initMode(LIVE)
      .then(beginLostEntryProbe)
      .then(observeLostEntry404)
      .then(observeLostEntry404)
      .then(observeLostEntry404)
      .then(observeLostEntry404)
      .then(closeLostEntry)
      .expect(liveBlockedNow and liveBlockUntil == 86400)
      .then(advanceTime(86399))
      .expect(liveBlockedNow)
      .then(advanceTime(1))
      .expect(not(liveBlockedNow))
      .then(openPosition(Long, 1, SessRth, SchedBaseline, SsrClear, true, RegKnownBull, false))
      .expect(posSide == Long and posQty == 1)

  // Passing test 9: 60s timeout path also closes lost entry without needing 4x 404.
  run lostEntry60sTimeoutClosureTest =
    initMode(LIVE)
      .then(beginLostEntryProbe)
      .then(advanceTime(60))
      .then(closeLostEntry)
      .expect(liveBlockedNow and liveBlockUntil == 86460)

  // Passing test 10: Literal I6 counterexample witness (Review 07 P1-6).
  run negativeCounterexampleLiteralI6Test =
    initMode(PAPER).expect(checkLiteralI6CounterexampleWitness)

  // ---------- P2-1 & P2-3 Negative Transition Tests (Actual Guards Refusing Transitions) ----------

  // P2-1a: Active SSR short denied when not strictly passive above NBB.
  run negActiveSsrShortDeniedTest =
    initMode(PAPER)
      .then(openPosition(Short, 10, SessRth, SchedBaseline, SsrActive, false, RegKnownCrash, false))
      .fail()

  // P2-1b: UNKNOWN SSR short denied on LIVE even with passive uptick above NBB (#636).
  run negUnknownLiveShortDeniedTest =
    initMode(LIVE)
      .then(openPosition(Short, 1, SessRth, SchedBaseline, SsrUnknown, true, RegKnownCrash, false))
      .fail()

  // P2-1c: Pending reverse short denied under active SSR without passive uptick.
  run negPendingReverseActiveSsrDeniedTest =
    initMode(PAPER)
      .then(openPosition(Long, 10, SessRth, SchedBaseline, SsrClear, true, RegKnownBull, false))
      .then(initiateClimaxFlatten)
      .then(advanceTime(60))
      .then(executePendingReverse(10, SessRth, SchedBaseline, SsrActive, false))
      .fail()

  // P2-1d: Pending reverse short denied on LIVE under UNKNOWN SSR.
  run negPendingReverseLiveUnknownSsrDeniedTest =
    initMode(LIVE)
      .then(openPosition(Long, 1, SessRth, SchedBaseline, SsrClear, true, RegKnownBull, false))
      .then(initiateClimaxFlatten)
      .then(advanceTime(60))
      .then(executePendingReverse(1, SessRth, SchedBaseline, SsrUnknown, true))
      .fail()

  // P2-1e: Premature same-side re-entry denied at dt = 59s (< 60s baseline cooldown).
  run negPrematureSameSideReentryDeniedTest =
    initMode(SIM)
      .then(openPosition(Long, 5, SessRth, SchedBaseline, SsrClear, true, RegKnownBull, false))
      .then(closePositionNormal(ExitLoss))
      .then(advanceTime(59))
      .then(openPosition(Long, 5, SessRth, SchedBaseline, SsrClear, true, RegKnownBull, false))
      .fail()

  // P2-1f: Premature opposite-side reverse denied at dt = 59s (< 60s opposite-side cooldown).
  run negPrematureOppositeReverseDeniedTest =
    initMode(PAPER)
      .then(openPosition(Long, 10, SessRth, SchedBaseline, SsrClear, true, RegKnownBull, false))
      .then(initiateClimaxFlatten)
      .then(advanceTime(59))
      .then(executePendingReverse(10, SessRth, SchedBaseline, SsrClear, true))
      .fail()

  // P2-1g: Expired pending reverse denied at dt = 301s (> 300s PENDING_REVERSE_TTL_SECS).
  run negExpiredPendingReverseDeniedTest =
    initMode(PAPER)
      .then(openPosition(Long, 10, SessRth, SchedBaseline, SsrClear, true, RegKnownBull, false))
      .then(initiateClimaxFlatten)
      .then(advanceTime(301))
      .then(executePendingReverse(10, SessRth, SchedBaseline, SsrClear, true))
      .fail()

  // P2-3 negative 1: Premature lost-entry closure denied (<4 404s AND <60s elapsed).
  run negPrematureLostEntryCloseDeniedTest =
    initMode(LIVE)
      .then(beginLostEntryProbe)
      .then(observeLostEntry404)
      .then(observeLostEntry404)
      .then(observeLostEntry404)
      .then(advanceTime(59))
      .then(closeLostEntry)
      .fail()

  // P2-3 negative 2: LIVE entry denied while 24h lost-entry block is active.
  run negLive24hBlockedEntryDeniedTest =
    initMode(LIVE)
      .then(beginLostEntryProbe)
      .then(advanceTime(60))
      .then(closeLostEntry)
      .then(advanceTime(3600))
      .then(openPosition(Long, 1, SessRth, SchedBaseline, SsrClear, true, RegKnownBull, false))
      .fail()
}

// Explicit fault-injection counterexample module (P2-2): removing #651's 10s partial-sale cap
// (PARTIAL_CAP_SECS = 9999) leaves `triggerProtectiveExit` DISABLED at t = 10s and directly
// violates `noProtectiveDeadlock`.
module execution_parity_fault_deadlock {
  import execution_parity_core(PARTIAL_CAP_SECS = 9999).*

  invariant noProtectiveDeadlock = invNoProtectiveDeadlock

  run unboundedPartialWaitViolatesInvariantTest =
    initMode(PAPER)
      .then(openPosition(Long, 10, SessRth, SchedBaseline, SsrClear, true, RegKnownBull, false))
      .then(startPartialSaleUncertain)
      .then(advanceTime(10))
      .expect(not(triggerProtectiveExitEnabled) and not(invNoProtectiveDeadlock))

  run unboundedPartialWaitDisablesExitTransitionTest =
    initMode(PAPER)
      .then(openPosition(Long, 10, SessRth, SchedBaseline, SsrClear, true, RegKnownBull, false))
      .then(startPartialSaleUncertain)
      .then(advanceTime(10))
      .then(triggerProtectiveExit)
      .fail()
}
