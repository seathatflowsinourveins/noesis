// Unified Auto-Protected Lossless + Auto Re-Entry / Climax Reverse Execution Parity
// State Machine (ADR-0007, ADR-0044/#640, ADR-0045, ADR-0047, ADR-0063). Quint 0.35.0.
//
// Offline TypeScript simulator only (`quint test --backend typescript`,
// `quint run --backend typescript --seed 0x2a`, `just spec`). Never invokes Apalache `quint verify`.
//
// Models executable Python invariants:
//   - Actual per-leg stop risk (`1 <= legRiskBps <= sessionCapBps`) and favorable excursion
//     (`favGainBps`) gating R-multiple progressive lock floors matching
//     `src/tier0_sota/engine.py:482-517,980-1056` (`compute_progressive_trailing_stop`):
//       Session caps: RTH 150/200 bps, PRE_MARKET/AFTER_HOURS 125/150 bps, OVERNIGHT 100 bps.
//       BE trigger: RTH 25/40/60, PRE/AH 30/45/55, OVERNIGHT 25/30/40 bps.
//       Tier 1 BE+fee (+10 bps @ favGainBps >= beTrigger),
//       Tier 2 +0.45R (`max(10, legRiskBps*45/100)` @ favGainBps >= max(beTrigger, 1*legRiskBps)),
//       Tier 3 +1.35R (`max(t2, legRiskBps*135/100)` @ favGainBps >= max(beTrigger, 2*legRiskBps)),
//       Tier 4 +2.35R (`max(t3, legRiskBps*235/100)` @ favGainBps >= max(beTrigger, 3*legRiskBps)).
//   - Flatten-first climax reverse (`execution.py:20880-20986`): never simultaneous opposing legs,
//     enforces `OPPOSITE_SIDE_REVERSE_COOLDOWN_SECS = 60` AND `PENDING_REVERSE_TTL_SECS = 300`,
//     and resets `revPhase = RevNone` once consumed so a reversed leg can initiate a subsequent
//     climax flatten.
//   - Independent per-side lane-projected cooldowns (`longCooldownUntil`, `shortCooldownUntil`)
//     matching `paper_farm.py:740-788` & `execution.py:26347-26417`: an intervening opposite-side
//     close never erases an active same-side cooldown.
//   - #651 10s partial-sale protective-exit wait cap with `invNoProtectiveDeadlock` verified
//     directly against the enabledness of `triggerProtectiveExit` (independent of any probe).
//   - #652/#654 spaced 404 lookup schedule (0, 10, 30, 60s), distinct 60s timeout closure branch,
//     24h (86400s) LIVE block measured from original send time (`lostEntrySentAt + 86400`), and
//     evidence-gated reconciliation lookup release (`releaseLiveBlockWithLookup`).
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
  type RevPhase = RevNone | RevFlatReady
  type PartialState = PartialNone | PartialUncertain

  pure val RAPID_REENTRY_COOLDOWN_SECS = 60          // execution.py:766 baseline same-side
  pure val OPPOSITE_SIDE_REVERSE_COOLDOWN_SECS = 60  // execution.py:782, 20948 opposite-side
  pure val PENDING_REVERSE_TTL_SECS = 300            // execution.py:765, 20886-20887 expiry
  pure val PARTIAL_DEADLINE_SECS = 10                // #651 10s protective-exit wait cap
  pure val LOST_ENTRY_404_THRESHOLD = 4              // #652/#654 4 spaced clear 404s
  pure val LOST_ENTRY_TIMEOUT_SECS = 60              // #652/#654 60s lost-entry timeout branch
  pure val LIVE_BLOCK_24H_SECS = 86400               // #652/#654 24h LIVE block from send time
  pure val MAX_LOCK_TIER = 4                         // ADR-0007 4-tier progressive profit lock
  pure val MAX_INITIAL_LOSS_BPS = 200                // risk.py Rule-612 <= 2.00% cap
  pure val LIVE_E2E_MAX_QTY = 1                      // ADR-0045 Stage E2E 1-share cap

  pure def maxInt(a: int, b: int): int = if (a >= b) a else b

  // Session-dependent initial stop risk cap (bps) matching engine.py POOLED_TRAILING_SCHEDULES.
  pure def sessionInitialRiskBps(sess: SessionKind, sched: TrailSchedule): int =
    if (sess == SessRth) {
      if (sched == SchedTight) 150 else 200
    } else if (sess == SessPreMarket or sess == SessAfterHours) {
      if (sched == SchedTight) 125 else 150
    } else {
      100
    }

  // Session-dependent breakeven trigger (bps) matching engine.py:485-517.
  pure def sessionBeTriggerBps(sess: SessionKind, sched: TrailSchedule): int =
    if (sess == SessRth) {
      if (sched == SchedTight) 25 else if (sched == SchedBaseline) 40 else 60
    } else if (sess == SessPreMarket or sess == SessAfterHours) {
      if (sched == SchedTight) 30 else if (sched == SchedBaseline) 45 else 55
    } else {
      if (sched == SchedTight) 25 else if (sched == SchedBaseline) 30 else 40
    }

  // Required favorable excursion (bps) to unlock `tier` for actual per-leg risk `legRisk`.
  pure def tierRequiredFavBps(
    tier: int,
    sess: SessionKind,
    sched: TrailSchedule,
    legRisk: int
  ): int = {
    val beTrig = sessionBeTriggerBps(sess, sched)
    if (tier <= 0) 0
    else if (tier == 1) beTrig
    else if (tier == 2) maxInt(beTrig, legRisk)
    else if (tier == 3) maxInt(beTrig, 2 * legRisk)
    else maxInt(beTrig, 3 * legRisk)
  }

  // Monotone R-multiple progressive lock floor (bps relative to entry) from actual `legRisk`.
  pure def tierFloorBps(tier: int, legRisk: int): int = {
    val t1 = 10
    val t2 = maxInt(t1, (legRisk * 45) / 100)
    val t3 = maxInt(t2, (legRisk * 135) / 100)
    val t4 = maxInt(t3, (legRisk * 235) / 100)
    if (tier <= 0) -legRisk
    else if (tier == 1) t1
    else if (tier == 2) t2
    else if (tier == 3) t3
    else t4
  }

  // #654 spaced 404 lookup schedule offsets (seconds since original send time).
  pure def lostEntryLookupOffsetSecs(k: int): int =
    if (k <= 0) 0
    else if (k == 1) 10
    else if (k == 2) 30
    else 60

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
  pure val SAMPLE_LEG_RISKS: Set[int] = Set(25, 50, 100, 125, 150, 200)
  pure val BOOLS: Set[bool] = Set(true, false)

  // Mode-projected parity I6: shared R-lock floors across all session/schedule profiles and
  // tighter-than-cap leg risks, deterministic CLEAR/ACTIVE SSR rules, and lane cooldown
  // monotonicity hold across modes while LIVE-vs-PAPER deltas stay confined to documented
  // projections (ADR-0045, #636, #640).
  pure val checkModeProjectedKernelParity: bool = and {
    SESSIONS.forall(sess => SCHEDULES.forall(sched => {
      val cap = sessionInitialRiskBps(sess, sched)
      val be = sessionBeTriggerBps(sess, sched)
      and {
        cap > 0,
        cap <= MAX_INITIAL_LOSS_BPS,
        be > 10,
        SAMPLE_LEG_RISKS.forall(lr => (lr <= cap) implies and {
          TIERS.forall(t =>
            t < MAX_LOCK_TIER implies tierFloorBps(t, lr) < tierFloorBps(t + 1, lr)
          ),
          TIERS.forall(t => tierFloorBps(t, lr) >= -cap),
          TIERS.forall(t =>
            t >= 1 implies tierFloorBps(t, lr) < tierRequiredFavBps(t, sess, sched, lr)
          ),
        }),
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
    restartReversePhase(LIVE, RevNone, true) == RevNone,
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
  var sessionCapBps: int
  var legRiskBps: int
  var favGainBps: int
  var opposingOpen: bool
  var lockTier: int
  var stopFloorBps: int
  var revPhase: RevPhase
  var revClaimed: bool
  var openedViaReverse: bool
  var revEpoch: int
  var revTargetSide: PosSide
  var revEnqueuedAt: int
  var lastFlatAt: int
  var longCooldownUntil: int
  var shortCooldownUntil: int
  var partialState: PartialState
  var partialStartedAt: int
  var protectiveDue: bool
  var lostEntryActive: bool
  var lostEntrySentAt: int
  var lostEntry404Count: int
  var liveBlockActive: bool
  var liveBlockUntil: int

  val unprotectedShares = if (posQty > protectedQty) posQty - protectedQty else 0
  // #654: 24h LIVE block stays active even after `now >= liveBlockUntil` until an explicit
  // qualifying reconciliation lookup succeeds (`releaseLiveBlockWithLookup(true)`).
  val liveBlockedNow = mode == LIVE and liveBlockActive

  // Exact enabledness predicate for `triggerProtectiveExit`, evaluated directly from state so
  // `invNoProtectiveDeadlock` is verified independently of any helper or probe action (P2-2).
  val triggerProtectiveExitEnabled = and {
    posSide != Flat,
    posQty > 0,
    protectiveDue,
    partialState == PartialNone or (now - partialStartedAt >= PARTIAL_CAP_SECS),
  }

  pure def sideCooldownSatisfied(
    nextSide: PosSide,
    curNow: int,
    longCdUntil: int,
    shortCdUntil: int
  ): bool =
    if (nextSide == Long) curNow >= longCdUntil
    else if (nextSide == Short) curNow >= shortCdUntil
    else false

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
    sessionCapBps' = sessionInitialRiskBps(SessRth, SchedBaseline),
    legRiskBps' = sessionInitialRiskBps(SessRth, SchedBaseline),
    favGainBps' = 0,
    opposingOpen' = false,
    lockTier' = 0,
    stopFloorBps' = tierFloorBps(0, sessionInitialRiskBps(SessRth, SchedBaseline)),
    revPhase' = RevNone,
    revClaimed' = false,
    openedViaReverse' = false,
    revEpoch' = 0,
    revTargetSide' = Flat,
    revEnqueuedAt' = 0,
    lastFlatAt' = 0,
    longCooldownUntil' = 0,
    shortCooldownUntil' = 0,
    partialState' = PartialNone,
    partialStartedAt' = 0,
    protectiveDue' = false,
    lostEntryActive' = false,
    lostEntrySentAt' = 0,
    lostEntry404Count' = 0,
    liveBlockActive' = false,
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
    posSession' = posSession, posSchedule' = posSchedule,
    sessionCapBps' = sessionCapBps, legRiskBps' = legRiskBps, favGainBps' = favGainBps,
    opposingOpen' = opposingOpen, lockTier' = lockTier, stopFloorBps' = stopFloorBps,
    revPhase' = revPhase, revClaimed' = revClaimed, openedViaReverse' = openedViaReverse,
    revEpoch' = revEpoch, revTargetSide' = revTargetSide, revEnqueuedAt' = revEnqueuedAt,
    lastFlatAt' = lastFlatAt, longCooldownUntil' = longCooldownUntil,
    shortCooldownUntil' = shortCooldownUntil, partialState' = partialState,
    partialStartedAt' = partialStartedAt, protectiveDue' = protectiveDue,
    lostEntryActive' = lostEntryActive, lostEntrySentAt' = lostEntrySentAt,
    lostEntry404Count' = lostEntry404Count, liveBlockActive' = liveBlockActive,
    liveBlockUntil' = liveBlockUntil,
  }

  action observeScan(g: int): bool = all {
    g > watermark,
    watermark' = g,
    mode' = mode, lane' = lane, now' = now, epoch' = epoch,
    posSide' = posSide, posQty' = posQty, protectedQty' = protectedQty,
    posSession' = posSession, posSchedule' = posSchedule,
    sessionCapBps' = sessionCapBps, legRiskBps' = legRiskBps, favGainBps' = favGainBps,
    opposingOpen' = opposingOpen, lockTier' = lockTier, stopFloorBps' = stopFloorBps,
    revPhase' = revPhase, revClaimed' = revClaimed, openedViaReverse' = openedViaReverse,
    revEpoch' = revEpoch, revTargetSide' = revTargetSide, revEnqueuedAt' = revEnqueuedAt,
    lastFlatAt' = lastFlatAt, longCooldownUntil' = longCooldownUntil,
    shortCooldownUntil' = shortCooldownUntil, partialState' = partialState,
    partialStartedAt' = partialStartedAt, protectiveDue' = protectiveDue,
    lostEntryActive' = lostEntryActive, lostEntrySentAt' = lostEntrySentAt,
    lostEntry404Count' = lostEntry404Count, liveBlockActive' = liveBlockActive,
    liveBlockUntil' = liveBlockUntil,
  }

  // Open a protected leg with actual per-leg initial risk `1 <= legRisk <= sessionCapBps`.
  action openPosition(
    side: PosSide,
    rawQty: int,
    sess: SessionKind,
    sched: TrailSchedule,
    legRisk: int,
    ssrSt: SsrStatus,
    passiveOk: bool,
    reg: Regime,
    inverseFund: bool
  ): bool = {
    val qty = projectModeQty(mode, rawQty)
    val cap = sessionInitialRiskBps(sess, sched)
    all {
      posSide == Flat,
      posQty == 0,
      side != Flat,
      qty >= 1,
      legRisk >= 1,
      legRisk <= cap,
      not(liveBlockedNow),
      not(lostEntryActive),
      not(protectiveDue),
      revPhase != RevFlatReady,
      sideCooldownSatisfied(side, now, longCooldownUntil, shortCooldownUntil),
      (side == Short) implies ssrAllowsShortIncrease(mode, ssrSt, passiveOk),
      regimeAllowsEntry(side, reg, inverseFund),
      posSide' = side,
      posQty' = qty,
      protectedQty' = qty,
      posSession' = sess,
      posSchedule' = sched,
      sessionCapBps' = cap,
      legRiskBps' = legRisk,
      favGainBps' = 0,
      opposingOpen' = false,
      lockTier' = 0,
      stopFloorBps' = tierFloorBps(0, legRisk),
      revPhase' = RevNone,
      revClaimed' = false,
      openedViaReverse' = false,
      revTargetSide' = Flat,
      revEnqueuedAt' = 0,
      mode' = mode, lane' = lane, now' = now, epoch' = epoch, watermark' = watermark,
      revEpoch' = revEpoch, lastFlatAt' = lastFlatAt,
      longCooldownUntil' = longCooldownUntil, shortCooldownUntil' = shortCooldownUntil,
      partialState' = PartialNone, partialStartedAt' = 0, protectiveDue' = false,
      lostEntryActive' = false, lostEntrySentAt' = 0, lostEntry404Count' = 0,
      liveBlockActive' = liveBlockActive, liveBlockUntil' = liveBlockUntil,
    }
  }

  // Record a new favorable excursion peak (`favGainBps`) while open.
  action advanceFavorableExcursion(nextFavBps: int): bool = all {
    posSide != Flat,
    posQty > 0,
    nextFavBps > favGainBps,
    nextFavBps <= 10000,
    favGainBps' = nextFavBps,
    mode' = mode, lane' = lane, now' = now, epoch' = epoch, watermark' = watermark,
    posSide' = posSide, posQty' = posQty, protectedQty' = protectedQty,
    posSession' = posSession, posSchedule' = posSchedule,
    sessionCapBps' = sessionCapBps, legRiskBps' = legRiskBps,
    opposingOpen' = opposingOpen, lockTier' = lockTier, stopFloorBps' = stopFloorBps,
    revPhase' = revPhase, revClaimed' = revClaimed, openedViaReverse' = openedViaReverse,
    revEpoch' = revEpoch, revTargetSide' = revTargetSide, revEnqueuedAt' = revEnqueuedAt,
    lastFlatAt' = lastFlatAt, longCooldownUntil' = longCooldownUntil,
    shortCooldownUntil' = shortCooldownUntil, partialState' = partialState,
    partialStartedAt' = partialStartedAt, protectiveDue' = protectiveDue,
    lostEntryActive' = lostEntryActive, lostEntrySentAt' = lostEntrySentAt,
    lostEntry404Count' = lostEntry404Count, liveBlockActive' = liveBlockActive,
    liveBlockUntil' = liveBlockUntil,
  }

  // ADR-0007 monotone 4-tier progressive lossless trailing ratchet gated by executable R-multiple
  // thresholds `favGainBps >= tierRequiredFavBps(nextTier, posSession, posSchedule, legRiskBps)`.
  action ratchetTrailingTier(nextTier: int): bool = all {
    posSide != Flat,
    posQty > 0,
    unprotectedShares == 0,
    nextTier > lockTier,
    nextTier <= MAX_LOCK_TIER,
    favGainBps >= tierRequiredFavBps(nextTier, posSession, posSchedule, legRiskBps),
    lockTier' = nextTier,
    stopFloorBps' = tierFloorBps(nextTier, legRiskBps),
    protectedQty' = posQty,
    mode' = mode, lane' = lane, now' = now, epoch' = epoch, watermark' = watermark,
    posSide' = posSide, posQty' = posQty, posSession' = posSession,
    posSchedule' = posSchedule, sessionCapBps' = sessionCapBps, legRiskBps' = legRiskBps,
    favGainBps' = favGainBps, opposingOpen' = opposingOpen,
    revPhase' = revPhase, revClaimed' = revClaimed, openedViaReverse' = openedViaReverse,
    revEpoch' = revEpoch, revTargetSide' = revTargetSide, revEnqueuedAt' = revEnqueuedAt,
    lastFlatAt' = lastFlatAt, longCooldownUntil' = longCooldownUntil,
    shortCooldownUntil' = shortCooldownUntil, partialState' = partialState,
    partialStartedAt' = partialStartedAt, protectiveDue' = protectiveDue,
    lostEntryActive' = lostEntryActive, lostEntrySentAt' = lostEntrySentAt,
    lostEntry404Count' = lostEntry404Count, liveBlockActive' = liveBlockActive,
    liveBlockUntil' = liveBlockUntil,
  }

  // ADR-0007 flatten-first climax reverse: flatten existing leg completely before queueing opposite.
  // Reversed legs (openedViaReverse == true) have revPhase == RevNone and can also climax-flatten.
  action initiateClimaxFlatten: bool = {
    val opp = if (posSide == Long) Short else Long
    val outcome = if (lockTier >= 1) ExitWinner else ExitLoss
    val cd = laneReentryCooldownSecs(lane, outcome)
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
      favGainBps' = 0,
      opposingOpen' = false,
      lockTier' = 0,
      stopFloorBps' = tierFloorBps(0, legRiskBps),
      revPhase' = RevFlatReady,
      revClaimed' = false,
      openedViaReverse' = false,
      revEpoch' = epoch,
      revTargetSide' = opp,
      revEnqueuedAt' = now,
      lastFlatAt' = now,
      longCooldownUntil' = if (posSide == Long) maxInt(longCooldownUntil, now + cd) else longCooldownUntil,
      shortCooldownUntil' = if (posSide == Short) maxInt(shortCooldownUntil, now + cd) else shortCooldownUntil,
      mode' = mode, lane' = lane, now' = now, epoch' = epoch, watermark' = watermark,
      posSession' = posSession, posSchedule' = posSchedule,
      sessionCapBps' = sessionCapBps, legRiskBps' = legRiskBps,
      partialState' = PartialNone, partialStartedAt' = 0, protectiveDue' = false,
      lostEntryActive' = lostEntryActive, lostEntrySentAt' = lostEntrySentAt,
      lostEntry404Count' = lostEntry404Count, liveBlockActive' = liveBlockActive,
      liveBlockUntil' = liveBlockUntil,
    }
  }

  // Execute opposite leg strictly after broker-confirmed flat, enforcing opposite-side cooldown
  // (60s) AND 300s pending-reverse expiry (execution.py:20880-20986). Resets `revPhase = RevNone`
  // while marking `openedViaReverse = true` so the reversed leg can initiate a later climax reverse.
  action executePendingReverse(
    rawQty: int,
    sess: SessionKind,
    sched: TrailSchedule,
    legRisk: int,
    ssrSt: SsrStatus,
    passiveOk: bool
  ): bool = {
    val qty = projectModeQty(mode, rawQty)
    val cap = sessionInitialRiskBps(sess, sched)
    all {
      posSide == Flat,
      posQty == 0,
      revPhase == RevFlatReady,
      revTargetSide != Flat,
      qty >= 1,
      legRisk >= 1,
      legRisk <= cap,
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
      sessionCapBps' = cap,
      legRiskBps' = legRisk,
      favGainBps' = 0,
      opposingOpen' = false,
      lockTier' = 0,
      stopFloorBps' = tierFloorBps(0, legRisk),
      revPhase' = RevNone,
      revClaimed' = true,
      openedViaReverse' = true,
      revTargetSide' = Flat,
      revEnqueuedAt' = 0,
      mode' = mode, lane' = lane, now' = now, epoch' = epoch, watermark' = watermark,
      revEpoch' = revEpoch, lastFlatAt' = lastFlatAt,
      longCooldownUntil' = longCooldownUntil, shortCooldownUntil' = shortCooldownUntil,
      partialState' = PartialNone, partialStartedAt' = 0, protectiveDue' = false,
      lostEntryActive' = lostEntryActive, lostEntrySentAt' = lostEntrySentAt,
      lostEntry404Count' = lostEntry404Count, liveBlockActive' = liveBlockActive,
      liveBlockUntil' = liveBlockUntil,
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
    posSession' = posSession, posSchedule' = posSchedule,
    sessionCapBps' = sessionCapBps, legRiskBps' = legRiskBps, favGainBps' = favGainBps,
    opposingOpen' = opposingOpen, lockTier' = lockTier, stopFloorBps' = stopFloorBps,
    revClaimed' = revClaimed, openedViaReverse' = openedViaReverse, revEpoch' = revEpoch,
    lastFlatAt' = lastFlatAt, longCooldownUntil' = longCooldownUntil,
    shortCooldownUntil' = shortCooldownUntil, partialState' = partialState,
    partialStartedAt' = partialStartedAt, protectiveDue' = protectiveDue,
    lostEntryActive' = lostEntryActive, lostEntrySentAt' = lostEntrySentAt,
    lostEntry404Count' = lostEntry404Count, liveBlockActive' = liveBlockActive,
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
    posSession' = posSession, posSchedule' = posSchedule,
    sessionCapBps' = sessionCapBps, legRiskBps' = legRiskBps, favGainBps' = favGainBps,
    opposingOpen' = opposingOpen, lockTier' = lockTier, stopFloorBps' = stopFloorBps,
    revPhase' = RevNone, revClaimed' = revClaimed, openedViaReverse' = openedViaReverse,
    revEpoch' = revEpoch, revTargetSide' = Flat, revEnqueuedAt' = 0,
    lastFlatAt' = lastFlatAt, longCooldownUntil' = longCooldownUntil,
    shortCooldownUntil' = shortCooldownUntil, lostEntryActive' = lostEntryActive,
    lostEntrySentAt' = lostEntrySentAt, lostEntry404Count' = lostEntry404Count,
    liveBlockActive' = liveBlockActive, liveBlockUntil' = liveBlockUntil,
  }

  // Independent protective liquidation gated directly by `triggerProtectiveExitEnabled`.
  action triggerProtectiveExit: bool = {
    val outcome = if (lockTier >= 1) ExitWinner else ExitLoss
    val cd = laneReentryCooldownSecs(lane, outcome)
    all {
      triggerProtectiveExitEnabled,
      posSide' = Flat,
      posQty' = 0,
      protectedQty' = 0,
      favGainBps' = 0,
      opposingOpen' = false,
      lockTier' = 0,
      stopFloorBps' = tierFloorBps(0, legRiskBps),
      revPhase' = RevNone,
      revClaimed' = false,
      openedViaReverse' = false,
      revTargetSide' = Flat,
      revEnqueuedAt' = 0,
      lastFlatAt' = now,
      longCooldownUntil' = if (posSide == Long) maxInt(longCooldownUntil, now + cd) else longCooldownUntil,
      shortCooldownUntil' = if (posSide == Short) maxInt(shortCooldownUntil, now + cd) else shortCooldownUntil,
      partialState' = PartialNone,
      partialStartedAt' = 0,
      protectiveDue' = false,
      mode' = mode, lane' = lane, now' = now, epoch' = epoch, watermark' = watermark,
      posSession' = posSession, posSchedule' = posSchedule,
      sessionCapBps' = sessionCapBps, legRiskBps' = legRiskBps,
      revEpoch' = revEpoch, lostEntryActive' = lostEntryActive,
      lostEntrySentAt' = lostEntrySentAt, lostEntry404Count' = lostEntry404Count,
      liveBlockActive' = liveBlockActive, liveBlockUntil' = liveBlockUntil,
    }
  }

  // Normal protective stop / profit-lock / fast-sell close to flat (updates only closed side's cd).
  action closePositionNormal(outcome: ExitOutcome): bool = {
    val cd = laneReentryCooldownSecs(lane, outcome)
    all {
      posSide != Flat,
      posQty > 0,
      partialState == PartialNone,
      posSide' = Flat,
      posQty' = 0,
      protectedQty' = 0,
      favGainBps' = 0,
      opposingOpen' = false,
      lockTier' = 0,
      stopFloorBps' = tierFloorBps(0, legRiskBps),
      revPhase' = RevNone,
      revClaimed' = false,
      openedViaReverse' = false,
      revTargetSide' = Flat,
      revEnqueuedAt' = 0,
      lastFlatAt' = now,
      longCooldownUntil' = if (posSide == Long) maxInt(longCooldownUntil, now + cd) else longCooldownUntil,
      shortCooldownUntil' = if (posSide == Short) maxInt(shortCooldownUntil, now + cd) else shortCooldownUntil,
      protectiveDue' = false,
      mode' = mode, lane' = lane, now' = now, epoch' = epoch, watermark' = watermark,
      posSession' = posSession, posSchedule' = posSchedule,
      sessionCapBps' = sessionCapBps, legRiskBps' = legRiskBps,
      revEpoch' = revEpoch, partialState' = PartialNone, partialStartedAt' = 0,
      lostEntryActive' = lostEntryActive, lostEntrySentAt' = lostEntrySentAt,
      lostEntry404Count' = lostEntry404Count, liveBlockActive' = liveBlockActive,
      liveBlockUntil' = liveBlockUntil,
    }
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
      posSession' = posSession, posSchedule' = posSchedule,
      sessionCapBps' = sessionCapBps, legRiskBps' = legRiskBps, favGainBps' = favGainBps,
      opposingOpen' = opposingOpen, lockTier' = lockTier, stopFloorBps' = stopFloorBps,
      revClaimed' = revClaimed, openedViaReverse' = openedViaReverse, revEpoch' = revEpoch,
      lastFlatAt' = lastFlatAt, longCooldownUntil' = longCooldownUntil,
      shortCooldownUntil' = shortCooldownUntil, partialState' = partialState,
      partialStartedAt' = partialStartedAt, protectiveDue' = protectiveDue,
      lostEntryActive' = lostEntryActive, lostEntrySentAt' = lostEntrySentAt,
      lostEntry404Count' = lostEntry404Count, liveBlockActive' = liveBlockActive,
      liveBlockUntil' = liveBlockUntil,
    }
  }

  // #652/#654 lost-entry probe: records original send timestamp `lostEntrySentAt`.
  action beginLostEntryProbe: bool = all {
    posSide == Flat,
    posQty == 0,
    not(lostEntryActive),
    not(liveBlockedNow),
    lostEntryActive' = true,
    lostEntrySentAt' = now,
    lostEntry404Count' = 0,
    mode' = mode, lane' = lane, now' = now, epoch' = epoch, watermark' = watermark,
    posSide' = posSide, posQty' = posQty, protectedQty' = protectedQty,
    posSession' = posSession, posSchedule' = posSchedule,
    sessionCapBps' = sessionCapBps, legRiskBps' = legRiskBps, favGainBps' = favGainBps,
    opposingOpen' = opposingOpen, lockTier' = lockTier, stopFloorBps' = stopFloorBps,
    revPhase' = revPhase, revClaimed' = revClaimed, openedViaReverse' = openedViaReverse,
    revEpoch' = revEpoch, revTargetSide' = revTargetSide, revEnqueuedAt' = revEnqueuedAt,
    lastFlatAt' = lastFlatAt, longCooldownUntil' = longCooldownUntil,
    shortCooldownUntil' = shortCooldownUntil, partialState' = partialState,
    partialStartedAt' = partialStartedAt, protectiveDue' = protectiveDue,
    liveBlockActive' = liveBlockActive, liveBlockUntil' = liveBlockUntil,
  }

  // #654 spaced 404 lookup schedule: offsets 0s, 10s, 30s, 60s from original send time.
  action observeLostEntry404: bool = all {
    lostEntryActive,
    lostEntry404Count < LOST_ENTRY_404_THRESHOLD,
    now - lostEntrySentAt >= lostEntryLookupOffsetSecs(lostEntry404Count),
    lostEntry404Count' = lostEntry404Count + 1,
    mode' = mode, lane' = lane, now' = now, epoch' = epoch, watermark' = watermark,
    posSide' = posSide, posQty' = posQty, protectedQty' = protectedQty,
    posSession' = posSession, posSchedule' = posSchedule,
    sessionCapBps' = sessionCapBps, legRiskBps' = legRiskBps, favGainBps' = favGainBps,
    opposingOpen' = opposingOpen, lockTier' = lockTier, stopFloorBps' = stopFloorBps,
    revPhase' = revPhase, revClaimed' = revClaimed, openedViaReverse' = openedViaReverse,
    revEpoch' = revEpoch, revTargetSide' = revTargetSide, revEnqueuedAt' = revEnqueuedAt,
    lastFlatAt' = lastFlatAt, longCooldownUntil' = longCooldownUntil,
    shortCooldownUntil' = shortCooldownUntil, partialState' = partialState,
    partialStartedAt' = partialStartedAt, protectiveDue' = protectiveDue,
    lostEntryActive' = lostEntryActive, lostEntrySentAt' = lostEntrySentAt,
    liveBlockActive' = liveBlockActive, liveBlockUntil' = liveBlockUntil,
  }

  // #654 Branch A: closure after 4 spaced clear 404s; LIVE 24h block starts at `lostEntrySentAt`.
  action closeLostEntryBy404: bool = all {
    lostEntryActive,
    lostEntry404Count >= LOST_ENTRY_404_THRESHOLD,
    lostEntryActive' = false,
    lostEntrySentAt' = 0,
    lostEntry404Count' = 0,
    liveBlockActive' = if (mode == LIVE) true else liveBlockActive,
    liveBlockUntil' = if (mode == LIVE) lostEntrySentAt + LIVE_BLOCK_24H_SECS else liveBlockUntil,
    mode' = mode, lane' = lane, now' = now, epoch' = epoch, watermark' = watermark,
    posSide' = posSide, posQty' = posQty, protectedQty' = protectedQty,
    posSession' = posSession, posSchedule' = posSchedule,
    sessionCapBps' = sessionCapBps, legRiskBps' = legRiskBps, favGainBps' = favGainBps,
    opposingOpen' = opposingOpen, lockTier' = lockTier, stopFloorBps' = stopFloorBps,
    revPhase' = revPhase, revClaimed' = revClaimed, openedViaReverse' = openedViaReverse,
    revEpoch' = revEpoch, revTargetSide' = revTargetSide, revEnqueuedAt' = revEnqueuedAt,
    lastFlatAt' = lastFlatAt, longCooldownUntil' = longCooldownUntil,
    shortCooldownUntil' = shortCooldownUntil, partialState' = partialState,
    partialStartedAt' = partialStartedAt, protectiveDue' = protectiveDue,
  }

  // #654 Branch B: timeout closure at >= 60s when 4 clear 404s never arrived; same send-time 24h block.
  action closeLostEntryByTimeout: bool = all {
    lostEntryActive,
    lostEntry404Count < LOST_ENTRY_404_THRESHOLD,
    now - lostEntrySentAt >= LOST_ENTRY_TIMEOUT_SECS,
    lostEntryActive' = false,
    lostEntrySentAt' = 0,
    lostEntry404Count' = 0,
    liveBlockActive' = if (mode == LIVE) true else liveBlockActive,
    liveBlockUntil' = if (mode == LIVE) lostEntrySentAt + LIVE_BLOCK_24H_SECS else liveBlockUntil,
    mode' = mode, lane' = lane, now' = now, epoch' = epoch, watermark' = watermark,
    posSide' = posSide, posQty' = posQty, protectedQty' = protectedQty,
    posSession' = posSession, posSchedule' = posSchedule,
    sessionCapBps' = sessionCapBps, legRiskBps' = legRiskBps, favGainBps' = favGainBps,
    opposingOpen' = opposingOpen, lockTier' = lockTier, stopFloorBps' = stopFloorBps,
    revPhase' = revPhase, revClaimed' = revClaimed, openedViaReverse' = openedViaReverse,
    revEpoch' = revEpoch, revTargetSide' = revTargetSide, revEnqueuedAt' = revEnqueuedAt,
    lastFlatAt' = lastFlatAt, longCooldownUntil' = longCooldownUntil,
    shortCooldownUntil' = shortCooldownUntil, partialState' = partialState,
    partialStartedAt' = partialStartedAt, protectiveDue' = protectiveDue,
  }

  // #654 Evidence-gated release of LIVE 24h block: requires BOTH `now >= liveBlockUntil` AND a
  // qualifying broker reconciliation lookup (`lookupOk == true`). Failed lookup keeps block active.
  action releaseLiveBlockWithLookup(lookupOk: bool): bool = all {
    mode == LIVE,
    liveBlockActive,
    now >= liveBlockUntil,
    liveBlockActive' = not(lookupOk),
    liveBlockUntil' = if (lookupOk) 0 else liveBlockUntil,
    mode' = mode, lane' = lane, now' = now, epoch' = epoch, watermark' = watermark,
    posSide' = posSide, posQty' = posQty, protectedQty' = protectedQty,
    posSession' = posSession, posSchedule' = posSchedule,
    sessionCapBps' = sessionCapBps, legRiskBps' = legRiskBps, favGainBps' = favGainBps,
    opposingOpen' = opposingOpen, lockTier' = lockTier, stopFloorBps' = stopFloorBps,
    revPhase' = revPhase, revClaimed' = revClaimed, openedViaReverse' = openedViaReverse,
    revEpoch' = revEpoch, revTargetSide' = revTargetSide, revEnqueuedAt' = revEnqueuedAt,
    lastFlatAt' = lastFlatAt, longCooldownUntil' = longCooldownUntil,
    shortCooldownUntil' = shortCooldownUntil, partialState' = partialState,
    partialStartedAt' = partialStartedAt, protectiveDue' = protectiveDue,
    lostEntryActive' = lostEntryActive, lostEntrySentAt' = lostEntrySentAt,
    lostEntry404Count' = lostEntry404Count,
  }

  action step = any {
    { nondet dt = oneOf(Set(1, 5, 10, 20, 30, 60, 301, 86400)) advanceTime(dt) },
    { observeScan(watermark + 1) },
    all {
      posSide == Flat,
      posQty == 0,
      not(liveBlockedNow),
      not(lostEntryActive),
      not(protectiveDue),
      revPhase != RevFlatReady,
      {
        nondet side = oneOf(Set(Long, Short))
        nondet qty = oneOf(Set(1, 10))
        nondet sess = oneOf(SESSIONS)
        nondet sched = oneOf(SCHEDULES)
        nondet lr = oneOf(Set(50, 100, sessionInitialRiskBps(sess, sched)))
        nondet ssrSt = oneOf(SSR_STATES)
        nondet passiveOk = oneOf(BOOLS)
        nondet reg = oneOf(Set(RegKnownBull, RegKnownCrash, RegUnknown))
        nondet inv = oneOf(BOOLS)
        openPosition(side, qty, sess, sched, lr, ssrSt, passiveOk, reg, inv)
      },
    },
    all {
      posSide != Flat,
      { nondet fav = oneOf(Set(40, 100, 200, 300, 400, 600)) advanceFavorableExcursion(fav) },
    },
    all {
      posSide != Flat,
      lockTier < MAX_LOCK_TIER,
      { nondet nxt = oneOf(1.to(MAX_LOCK_TIER)) ratchetTrailingTier(nxt) },
    },
    initiateClimaxFlatten,
    all {
      posSide == Flat,
      revPhase == RevFlatReady,
      not(liveBlockedNow),
      not(lostEntryActive),
      not(protectiveDue),
      {
        nondet qty = oneOf(Set(1, 5))
        nondet sess = oneOf(SESSIONS)
        nondet sched = oneOf(SCHEDULES)
        nondet lr = oneOf(Set(50, 100, sessionInitialRiskBps(sess, sched)))
        nondet ssrSt = oneOf(SSR_STATES)
        nondet passiveOk = oneOf(BOOLS)
        executePendingReverse(qty, sess, sched, lr, ssrSt, passiveOk)
      },
    },
    expirePendingReverse,
    startPartialSaleUncertain,
    triggerProtectiveExit,
    all {
      posSide != Flat,
      partialState == PartialNone,
      { nondet oc = oneOf(OUTCOMES) closePositionNormal(oc) },
    },
    restartProcess,
    beginLostEntryProbe,
    observeLostEntry404,
    closeLostEntryBy404,
    closeLostEntryByTimeout,
    all {
      mode == LIVE,
      liveBlockActive,
      now >= liveBlockUntil,
      { nondet ok = oneOf(BOOLS) releaseLiveBlockWithLookup(ok) },
    },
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
    sessionCapBps == sessionInitialRiskBps(posSession, posSchedule),
    legRiskBps >= 1 and legRiskBps <= sessionCapBps,
    stopFloorBps == tierFloorBps(lockTier, legRiskBps),
    stopFloorBps >= -sessionCapBps,
    (lockTier >= 1) implies and {
      favGainBps >= tierRequiredFavBps(lockTier, posSession, posSchedule, legRiskBps),
      stopFloorBps < favGainBps,
    },
  }
  val invLiveStageE2eOneShareCap = (mode == LIVE) implies (posQty <= LIVE_E2E_MAX_QTY)
  val invFlattenBeforeReverseOpen = (revPhase == RevFlatReady) implies (posSide == Flat and posQty == 0)
  // Independent of any exit helper/probe: once the 10s #651 deadline arrives, the actual
  // `triggerProtectiveExit` transition MUST be enabled.
  val invNoProtectiveDeadlock =
    (posSide != Flat and posQty > 0 and protectiveDue and partialState == PartialUncertain
      and now - partialStartedAt >= PARTIAL_DEADLINE_SECS)
    implies triggerProtectiveExitEnabled
  val invWatermarkAndEpochMonotone = watermark >= 0 and epoch >= 1
  // Fast O(1) per-state mode-projected kernel parity invariant (evaluated on every simulation step;
  // full SESSIONS x SCHEDULES x SAMPLE_LEG_RISKS x TIERS matrix is checked exhaustively in
  // `checkModeProjectedKernelParity` via `modeProjectedKernelParityAllProfilesTest`).
  val invModeProjectedKernelParityStep = and {
    tierFloorBps(2, 200) == 90,
    tierFloorBps(3, 200) == 270,
    tierFloorBps(4, 200) == 470,
    tierFloorBps(2, 100) == 45,
    tierFloorBps(3, 100) == 135,
    tierFloorBps(4, 100) == 235,
    not(ssrAllowsShortIncrease(LIVE, SsrUnknown, true)),
    ssrAllowsShortIncrease(PAPER, SsrUnknown, true),
    projectModeQty(SIM, 10) == projectModeQty(PAPER, 10),
    projectModeQty(LIVE, 10) == LIVE_E2E_MAX_QTY,
    restartReversePhase(PAPER, RevFlatReady, false) == RevFlatReady,
    restartReversePhase(LIVE, RevFlatReady, false) == RevNone,
  }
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
  invariant modeProjectedKernelParity = invModeProjectedKernelParityStep

  // Exhaustive pure-kernel parity matrix check across all SESSIONS x SCHEDULES x LEG_RISKS x TIERS.
  run modeProjectedKernelParityAllProfilesTest =
    initMode(PAPER).expect(checkModeProjectedKernelParity)

  // Passing test 1 (P1-4): Tighter-than-cap RTH stop (legRiskBps=100 inside 200 cap -> Tier 4 = 235,
  // NOT 470) AND full-cap RTH stop (legRiskBps=200 -> Tier 4 = 470 at +3R = 600 bps).
  run progressive4TierLosslessTrailTightAndFullCapTest =
    initMode(PAPER)
      .then(openPosition(Long, 10, SessRth, SchedBaseline, 100, SsrClear, true, RegKnownBull, false))
      .expect(posSide == Long and sessionCapBps == 200 and legRiskBps == 100 and stopFloorBps == -100)
      .then(advanceFavorableExcursion(40))
      .then(ratchetTrailingTier(1))
      .expect(lockTier == 1 and stopFloorBps == 10 and unprotectedShares == 0)
      .then(advanceFavorableExcursion(100))
      .then(ratchetTrailingTier(2))
      .expect(lockTier == 2 and stopFloorBps == 45 and unprotectedShares == 0)
      .then(advanceFavorableExcursion(200))
      .then(ratchetTrailingTier(3))
      .expect(lockTier == 3 and stopFloorBps == 135 and unprotectedShares == 0)
      .then(advanceFavorableExcursion(300))
      .then(ratchetTrailingTier(4))
      .expect(lockTier == 4 and stopFloorBps == 235 and stopFloorBps != 470 and unprotectedShares == 0)
      .then(closePositionNormal(ExitWinner))
      .then(advanceTime(60))
      .then(openPosition(Long, 10, SessRth, SchedBaseline, 200, SsrClear, true, RegKnownBull, false))
      .expect(sessionCapBps == 200 and legRiskBps == 200 and stopFloorBps == -200)
      .then(advanceFavorableExcursion(200))
      .then(ratchetTrailingTier(2))
      .expect(stopFloorBps == 90)
      .then(advanceFavorableExcursion(400))
      .then(ratchetTrailingTier(3))
      .expect(stopFloorBps == 270)
      .then(advanceFavorableExcursion(600))
      .then(ratchetTrailingTier(4))
      .expect(stopFloorBps == 470)

  // Passing test 2 (P2-2): Flatten-first climax reverse AND subsequent climax flatten from the
  // reversed leg (verifying revPhase resets to RevNone on executePendingReverse).
  run reversedLegCanInitiateSubsequentClimaxFlattenTest =
    initMode(PAPER)
      .then(openPosition(Long, 10, SessRth, SchedBaseline, 200, SsrClear, true, RegKnownBull, false))
      .then(advanceFavorableExcursion(600))
      .then(ratchetTrailingTier(4))
      .then(initiateClimaxFlatten)
      .expect(posSide == Flat and posQty == 0 and revPhase == RevFlatReady and revTargetSide == Short)
      .then(advanceTime(60))
      .then(executePendingReverse(10, SessRth, SchedBaseline, 150, SsrActive, true))
      .expect(
        posSide == Short and posQty == 10 and protectedQty == 10
        and revPhase == RevNone and openedViaReverse and not(opposingOpen)
      )
      .then(initiateClimaxFlatten)
      .expect(posSide == Flat and posQty == 0 and revPhase == RevFlatReady and revTargetSide == Long)
      .then(advanceTime(60))
      .then(executePendingReverse(10, SessRth, SchedBaseline, 150, SsrClear, true))
      .expect(posSide == Long and posQty == 10 and revPhase == RevNone and openedViaReverse)

  // Passing test 3 (P1-5): Lane-projected independent per-side cooldowns (PA1 fast-sell/loss +
  // alternating-side recovery once original LONG loss cooldown actually reaches 30s).
  run laneProjectedIndependentPerSideCooldownTest =
    initConfig(PAPER, LanePA1)
      .then(openPosition(Long, 5, SessRth, SchedTight, 150, SsrClear, true, RegKnownBull, false))
      .then(closePositionNormal(ExitLoss))
      .expect(longCooldownUntil == 30 and shortCooldownUntil == 0)
      .then(openPosition(Short, 5, SessRth, SchedTight, 150, SsrClear, true, RegKnownCrash, false))
      .then(advanceTime(1))
      .then(closePositionNormal(ExitLoss))
      .expect(longCooldownUntil == 30 and shortCooldownUntil == 31)
      .then(advanceTime(29))
      .then(openPosition(Long, 5, SessPreMarket, SchedTight, 125, SsrClear, true, RegKnownBull, false))
      .expect(posSide == Long and legRiskBps == 125 and protectedQty == 5)

  // Passing test 4: #651 10s partial-sale protective-exit cap enables exit independently.
  run partialSale10sCapAvoidsDeadlockTest =
    initMode(LIVE)
      .then(openPosition(Long, 10, SessRth, SchedBaseline, 200, SsrClear, true, RegKnownBull, false))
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
      .then(openPosition(Short, 10, SessRth, SchedBaseline, 200, SsrUnknown, true, RegKnownCrash, false))
      .expect(posSide == Short and posQty == 10 and not(ssrAllowsShortIncrease(LIVE, SsrUnknown, true)))

  // Passing test 6: #640 restart reconciliation (PAPER restores vs LIVE retires unclaimed).
  run restartReconciliationModeSplitTest =
    initMode(LIVE)
      .then(openPosition(Long, 5, SessRth, SchedBaseline, 200, SsrClear, true, RegKnownBull, false))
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
      .then(openPosition(Long, 10, SessRth, SchedBaseline, 200, SsrClear, true, RegKnownCrash, true))
      .expect(posSide == Long and posQty == 10 and protectedQty == 10)

  // Passing test 8 (P1-6): #654 spaced 0/10/30/60s 404 probes -> 24h LIVE block from send time
  // (liveBlockUntil == 86400, NOT 86460) -> failed lookup keeps block -> ok lookup releases.
  run lostEntrySpaced404AndEvidenceReleaseTest =
    initMode(LIVE)
      .then(beginLostEntryProbe)
      .then(observeLostEntry404)
      .then(advanceTime(10))
      .then(observeLostEntry404)
      .then(advanceTime(20))
      .then(observeLostEntry404)
      .then(advanceTime(30))
      .then(observeLostEntry404)
      .then(closeLostEntryBy404)
      .expect(liveBlockedNow and liveBlockUntil == 86400)
      .then(advanceTime(86340))
      .expect(now == 86400 and liveBlockedNow)
      .then(releaseLiveBlockWithLookup(false))
      .expect(liveBlockedNow)
      .then(releaseLiveBlockWithLookup(true))
      .expect(not(liveBlockedNow))
      .then(openPosition(Long, 1, SessRth, SchedBaseline, 200, SsrClear, true, RegKnownBull, false))
      .expect(posSide == Long and posQty == 1)

  // Passing test 9 (P1-6): Distinct 60s timeout closure branch measures 24h block from send time.
  run lostEntry60sTimeoutClosureTest =
    initMode(LIVE)
      .then(beginLostEntryProbe)
      .then(advanceTime(60))
      .then(closeLostEntryByTimeout)
      .expect(liveBlockedNow and liveBlockUntil == 86400)

  // Passing test 10: Literal I6 counterexample witness (Review 07 P1-6).
  run negativeCounterexampleLiteralI6Test =
    initMode(PAPER).expect(checkLiteralI6CounterexampleWitness)

  // ---------- Negative Transition Tests (Actual Guards Refusing Transitions via .fail()) ----------

  // P1-4 negative 1: Premature Tier 2 ratchet denied when favGainBps (99) < 1R (100).
  run negPrematureTier2BelowOneRDeniedTest =
    initMode(PAPER)
      .then(openPosition(Long, 10, SessRth, SchedBaseline, 100, SsrClear, true, RegKnownBull, false))
      .then(advanceFavorableExcursion(99))
      .then(ratchetTrailingTier(2))
      .fail()

  // P1-4 negative 2: Premature Tier 4 ratchet denied when favGainBps (299) < 3R (300).
  run negPrematureTier4BelowThreeRDeniedTest =
    initMode(PAPER)
      .then(openPosition(Long, 10, SessRth, SchedBaseline, 100, SsrClear, true, RegKnownBull, false))
      .then(advanceFavorableExcursion(299))
      .then(ratchetTrailingTier(4))
      .fail()

  // P1-5 negative: Alternating-side PA1 trace (LONG loss @ t=0 -> SHORT loss @ t=1 -> LONG @ t=2)
  // MUST fail because intervening SHORT close never erases LONG's 30s cooldown.
  run negAlternatingSideDoesNotEraseSameSideCooldownTest =
    initConfig(PAPER, LanePA1)
      .then(openPosition(Long, 5, SessRth, SchedTight, 150, SsrClear, true, RegKnownBull, false))
      .then(closePositionNormal(ExitLoss))
      .then(openPosition(Short, 5, SessRth, SchedTight, 150, SsrClear, true, RegKnownCrash, false))
      .then(advanceTime(1))
      .then(closePositionNormal(ExitLoss))
      .then(advanceTime(1))
      .then(openPosition(Long, 5, SessRth, SchedTight, 150, SsrClear, true, RegKnownBull, false))
      .fail()

  // P1-6 negative 1: Immediate 2nd 404 lookup at t=0 (< 10s spacing) denied (#654 schedule).
  run negImmediate404sAtT0DeniedTest =
    initMode(LIVE)
      .then(beginLostEntryProbe)
      .then(observeLostEntry404)
      .then(observeLostEntry404)
      .fail()

  // P1-6 negative 2: Opening LONG at t=86400 without qualifying reconciliation lookup denied.
  run negLiveBlockOpenWithoutLookupAt24hDeniedTest =
    initMode(LIVE)
      .then(beginLostEntryProbe)
      .then(advanceTime(60))
      .then(closeLostEntryByTimeout)
      .then(advanceTime(86340))
      .then(openPosition(Long, 1, SessRth, SchedBaseline, 200, SsrClear, true, RegKnownBull, false))
      .fail()

  // P1-6 negative 3: Opening LONG at t=86400 after failed reconciliation lookup denied.
  run negLiveBlockOpenAfterFailedLookupDeniedTest =
    initMode(LIVE)
      .then(beginLostEntryProbe)
      .then(advanceTime(60))
      .then(closeLostEntryByTimeout)
      .then(advanceTime(86340))
      .then(releaseLiveBlockWithLookup(false))
      .then(openPosition(Long, 1, SessRth, SchedBaseline, 200, SsrClear, true, RegKnownBull, false))
      .fail()

  // P1-6 negative 4: Releasing LIVE 24h block at t=86399 (< 86400) denied even with lookupOk=true.
  run negLiveBlockPrematureReleaseBefore24hDeniedTest =
    initMode(LIVE)
      .then(beginLostEntryProbe)
      .then(advanceTime(60))
      .then(closeLostEntryByTimeout)
      .then(advanceTime(86339))
      .then(releaseLiveBlockWithLookup(true))
      .fail()

  // P2-1a: Active SSR short denied when not strictly passive above NBB.
  run negActiveSsrShortDeniedTest =
    initMode(PAPER)
      .then(openPosition(Short, 10, SessRth, SchedBaseline, 200, SsrActive, false, RegKnownCrash, false))
      .fail()

  // P2-1b: UNKNOWN SSR short denied on LIVE even with passive uptick above NBB (#636).
  run negUnknownLiveShortDeniedTest =
    initMode(LIVE)
      .then(openPosition(Short, 1, SessRth, SchedBaseline, 200, SsrUnknown, true, RegKnownCrash, false))
      .fail()

  // P2-1c: Pending reverse short denied under active SSR without passive uptick.
  run negPendingReverseActiveSsrDeniedTest =
    initMode(PAPER)
      .then(openPosition(Long, 10, SessRth, SchedBaseline, 200, SsrClear, true, RegKnownBull, false))
      .then(initiateClimaxFlatten)
      .then(advanceTime(60))
      .then(executePendingReverse(10, SessRth, SchedBaseline, 200, SsrActive, false))
      .fail()

  // P2-1d: Pending reverse short denied on LIVE under UNKNOWN SSR.
  run negPendingReverseLiveUnknownSsrDeniedTest =
    initMode(LIVE)
      .then(openPosition(Long, 1, SessRth, SchedBaseline, 200, SsrClear, true, RegKnownBull, false))
      .then(initiateClimaxFlatten)
      .then(advanceTime(60))
      .then(executePendingReverse(1, SessRth, SchedBaseline, 200, SsrUnknown, true))
      .fail()

  // P2-1e: Premature same-side re-entry denied at dt = 59s (< 60s baseline cooldown).
  run negPrematureSameSideReentryDeniedTest =
    initMode(SIM)
      .then(openPosition(Long, 5, SessRth, SchedBaseline, 200, SsrClear, true, RegKnownBull, false))
      .then(closePositionNormal(ExitLoss))
      .then(advanceTime(59))
      .then(openPosition(Long, 5, SessRth, SchedBaseline, 200, SsrClear, true, RegKnownBull, false))
      .fail()

  // P2-1f: Premature opposite-side reverse denied at dt = 59s (< 60s opposite-side cooldown).
  run negPrematureOppositeReverseDeniedTest =
    initMode(PAPER)
      .then(openPosition(Long, 10, SessRth, SchedBaseline, 200, SsrClear, true, RegKnownBull, false))
      .then(initiateClimaxFlatten)
      .then(advanceTime(59))
      .then(executePendingReverse(10, SessRth, SchedBaseline, 200, SsrClear, true))
      .fail()

  // P2-1g: Expired pending reverse denied at dt = 301s (> 300s PENDING_REVERSE_TTL_SECS).
  run negExpiredPendingReverseDeniedTest =
    initMode(PAPER)
      .then(openPosition(Long, 10, SessRth, SchedBaseline, 200, SsrClear, true, RegKnownBull, false))
      .then(initiateClimaxFlatten)
      .then(advanceTime(301))
      .then(executePendingReverse(10, SessRth, SchedBaseline, 200, SsrClear, true))
      .fail()

  // P2-3 negative: Premature timeout lost-entry closure denied at t=59s (< 60s).
  run negPrematureLostEntryCloseDeniedTest =
    initMode(LIVE)
      .then(beginLostEntryProbe)
      .then(observeLostEntry404)
      .then(advanceTime(10))
      .then(observeLostEntry404)
      .then(advanceTime(20))
      .then(observeLostEntry404)
      .then(advanceTime(29))
      .then(closeLostEntryByTimeout)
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
      .then(openPosition(Long, 10, SessRth, SchedBaseline, 200, SsrClear, true, RegKnownBull, false))
      .then(startPartialSaleUncertain)
      .then(advanceTime(10))
      .expect(not(triggerProtectiveExitEnabled) and not(invNoProtectiveDeadlock))

  run unboundedPartialWaitDisablesExitTransitionTest =
    initMode(PAPER)
      .then(openPosition(Long, 10, SessRth, SchedBaseline, 200, SsrClear, true, RegKnownBull, false))
      .then(startPartialSaleUncertain)
      .then(advanceTime(10))
      .then(triggerProtectiveExit)
      .fail()
}
