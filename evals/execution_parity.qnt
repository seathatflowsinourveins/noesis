// Unified Auto-Protected Lossless + Auto Re-Entry / Climax Reverse Execution Parity
// State Machine (ADR-0007, ADR-0044/#640, ADR-0045, ADR-0047, ADR-0063). Quint 0.35.0.
//
// Offline TypeScript simulator only (`quint test`, `quint run --backend typescript --seed 0x2a`,
// `just spec`). Never invokes unprovisioned Apalache `quint verify`.
//
// Models:
//   - ADR-0007 4-tier progressive lossless trailing (Rule-612 <= 2.00% initial stop cap,
//     Tier 1 BE+fee, Tier 2 +0.45R @ +1R, Tier 3 +1.35R @ +2R, Tier 4 +2.35R @ +3R / climax),
//     flatten-first climax reverse (never simultaneous opposing legs), 60s same-side auto
//     re-entry cooldown, and continuous zero unprotected shares (protectedQty == posQty).
//   - #651 10s partial-sale protective-exit wait cap avoiding stop deadlocks on UNCERTAIN trims.
//   - #636 mode-split UNKNOWN SSR policy (LIVE refuses; PAPER/SIM admits passive limit strictly
//     above fresh NBB on Rule-612 grid).
//   - #640 / ADR-0044 restart reconciliation (PAPER restores eligible reverses; LIVE retains
//     protection, retires unclaimed reverses, leaves claimed legs to entry journal).
//   - #649 inverse-fund crash alignment (crash regime aligns with LONG in inverse ETFs).
//   - Mode-projected parity I6 over the shared risk/lossless/reverse/re-entry kernel alongside
//     explicit negative counterexample witnesses for unbounded partial waits and literal I6.

module execution_parity_core {
  const PARTIAL_CAP_SECS: int   // 10 in production (#651); 9999 in deadlock fault model

  type Mode = SIM | PAPER | LIVE
  type PosSide = Flat | Long | Short
  type SsrStatus = SsrClear | SsrActive | SsrUnknown
  type Regime = RegKnownBull | RegKnownCrash | RegUnknown
  type RevPhase = RevNone | RevFlatReady | RevSpent
  type PartialState = PartialNone | PartialUncertain

  pure val REENTRY_COOLDOWN_SECS = 60  // ADR-0007 60s auto re-entry cooldown
  pure val PARTIAL_DEADLINE_SECS = 10  // #651 10s protective-exit wait cap
  pure val MAX_LOCK_TIER = 4           // ADR-0007 4-tier progressive profit lock
  pure val MAX_INITIAL_LOSS_BPS = 200  // risk.py Rule-612 <= 2.00% cap
  pure val LIVE_E2E_MAX_QTY = 1        // ADR-0045 Stage E2E 1-share cap

  // ADR-0007 progressive lossless stop floor in bps relative to entry (monotone in tier 0..4).
  pure def tierFloorBps(tier: int): int =
    if (tier <= 0) -MAX_INITIAL_LOSS_BPS
    else if (tier == 1) 10     // BE + fee
    else if (tier == 2) 45     // +0.45R at +1.0R
    else if (tier == 3) 135    // +1.35R at +2.0R
    else 235                   // +2.35R at +3.0R / climax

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

  // #651 partial-sale protective-exit wait cap: never deadlock stops on UNCERTAIN partial trims.
  pure def partialAllowsProtectiveExit(st: PartialState, elapsedSecs: int, capSecs: int): bool =
    st == PartialNone or elapsedSecs >= capSecs

  // ---------- Pure Mode-Projected Parity (I6) & Negative Counterexample Checks ----------

  pure val MODES: Set[Mode] = Set(SIM, PAPER, LIVE)
  pure val SSR_STATES: Set[SsrStatus] = Set(SsrClear, SsrActive, SsrUnknown)
  pure val TIERS: Set[int] = 0.to(MAX_LOCK_TIER)
  pure val BOOLS: Set[bool] = Set(true, false)

  // Mode-projected parity I6: shared lossless trailing tiers, risk floor monotonicity, and
  // deterministic CLEAR/ACTIVE SSR rules match identically across SIM, PAPER, and LIVE, while
  // LIVE-vs-PAPER deltas are strictly confined to documented mode projections (ADR-0045, #636, #640).
  pure val checkModeProjectedKernelParity: bool = and {
    TIERS.forall(t =>
      t < MAX_LOCK_TIER implies tierFloorBps(t) < tierFloorBps(t + 1)
    ),
    TIERS.forall(t => tierFloorBps(t) >= -MAX_INITIAL_LOSS_BPS),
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

  // Negative counterexample witness (Review 07 P1-3 / #651): removing the 10s partial-sale cap
  // (e.g. cap = 9999) deadlocks protective liquidation at t = 10s, whereas cap = 10 releases it.
  pure val checkUnboundedPartialWaitDeadlockWitness: bool = and {
    partialAllowsProtectiveExit(PartialUncertain, PARTIAL_DEADLINE_SECS, PARTIAL_DEADLINE_SECS),
    not(partialAllowsProtectiveExit(PartialUncertain, PARTIAL_DEADLINE_SECS, 9999)),
  }

  // ---------- Stateful Execution Parity Transition System ----------

  var mode: Mode
  var now: int
  var epoch: int
  var watermark: int
  var posSide: PosSide
  var posQty: int
  var protectedQty: int
  var opposingOpen: bool
  var lockTier: int
  var stopFloorBps: int
  var revPhase: RevPhase
  var revClaimed: bool
  var revEpoch: int
  var revTargetSide: PosSide
  var hasPriorClose: bool
  var lastFlatAt: int
  var lastClosedSide: PosSide
  var partialState: PartialState
  var partialStartedAt: int
  var protectiveDue: bool
  var protectiveDeadlocked: bool
  var liveBlocked24h: bool

  val unprotectedShares = if (posQty > protectedQty) posQty - protectedQty else 0

  pure def sameSideCooldownSatisfied(
    priorClose: bool,
    closedSide: PosSide,
    nextSide: PosSide,
    flatAt: int,
    curNow: int
  ): bool =
    not(priorClose) or closedSide != nextSide or (curNow - flatAt >= REENTRY_COOLDOWN_SECS)

  action initMode(m: Mode): bool = all {
    mode' = m,
    now' = 0,
    epoch' = 1,
    watermark' = 0,
    posSide' = Flat,
    posQty' = 0,
    protectedQty' = 0,
    opposingOpen' = false,
    lockTier' = 0,
    stopFloorBps' = tierFloorBps(0),
    revPhase' = RevNone,
    revClaimed' = false,
    revEpoch' = 0,
    revTargetSide' = Flat,
    hasPriorClose' = false,
    lastFlatAt' = 0,
    lastClosedSide' = Flat,
    partialState' = PartialNone,
    partialStartedAt' = 0,
    protectiveDue' = false,
    protectiveDeadlocked' = false,
    liveBlocked24h' = false,
  }

  action init = {
    nondet m = oneOf(MODES)
    initMode(m)
  }

  action advanceTime(dt: int): bool = all {
    dt >= 1,
    dt <= 60,
    now' = now + dt,
    mode' = mode, epoch' = epoch, watermark' = watermark,
    posSide' = posSide, posQty' = posQty, protectedQty' = protectedQty,
    opposingOpen' = opposingOpen, lockTier' = lockTier, stopFloorBps' = stopFloorBps,
    revPhase' = revPhase, revClaimed' = revClaimed, revEpoch' = revEpoch,
    revTargetSide' = revTargetSide, hasPriorClose' = hasPriorClose,
    lastFlatAt' = lastFlatAt, lastClosedSide' = lastClosedSide,
    partialState' = partialState, partialStartedAt' = partialStartedAt,
    protectiveDue' = protectiveDue, protectiveDeadlocked' = protectiveDeadlocked,
    liveBlocked24h' = liveBlocked24h,
  }

  action observeScan(g: int): bool = all {
    g > watermark,
    watermark' = g,
    mode' = mode, now' = now, epoch' = epoch,
    posSide' = posSide, posQty' = posQty, protectedQty' = protectedQty,
    opposingOpen' = opposingOpen, lockTier' = lockTier, stopFloorBps' = stopFloorBps,
    revPhase' = revPhase, revClaimed' = revClaimed, revEpoch' = revEpoch,
    revTargetSide' = revTargetSide, hasPriorClose' = hasPriorClose,
    lastFlatAt' = lastFlatAt, lastClosedSide' = lastClosedSide,
    partialState' = partialState, partialStartedAt' = partialStartedAt,
    protectiveDue' = protectiveDue, protectiveDeadlocked' = protectiveDeadlocked,
    liveBlocked24h' = liveBlocked24h,
  }

  action openPosition(
    side: PosSide,
    rawQty: int,
    ssrSt: SsrStatus,
    passiveOk: bool,
    reg: Regime,
    inverseFund: bool
  ): bool = {
    val qty = projectModeQty(mode, rawQty)
    all {
      posSide == Flat,
      posQty == 0,
      side != Flat,
      qty >= 1,
      not(liveBlocked24h),
      not(protectiveDue),
      revPhase != RevFlatReady,
      sameSideCooldownSatisfied(hasPriorClose, lastClosedSide, side, lastFlatAt, now),
      (side == Short) implies ssrAllowsShortIncrease(mode, ssrSt, passiveOk),
      regimeAllowsEntry(side, reg, inverseFund),
      posSide' = side,
      posQty' = qty,
      protectedQty' = qty,
      opposingOpen' = false,
      lockTier' = 0,
      stopFloorBps' = tierFloorBps(0),
      revPhase' = RevNone,
      revClaimed' = false,
      revTargetSide' = Flat,
      mode' = mode, now' = now, epoch' = epoch, watermark' = watermark,
      revEpoch' = revEpoch, hasPriorClose' = hasPriorClose,
      lastFlatAt' = lastFlatAt, lastClosedSide' = lastClosedSide,
      partialState' = PartialNone, partialStartedAt' = 0,
      protectiveDue' = false, protectiveDeadlocked' = protectiveDeadlocked,
      liveBlocked24h' = liveBlocked24h,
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
    stopFloorBps' = tierFloorBps(nextTier),
    protectedQty' = posQty,
    mode' = mode, now' = now, epoch' = epoch, watermark' = watermark,
    posSide' = posSide, posQty' = posQty, opposingOpen' = opposingOpen,
    revPhase' = revPhase, revClaimed' = revClaimed, revEpoch' = revEpoch,
    revTargetSide' = revTargetSide, hasPriorClose' = hasPriorClose,
    lastFlatAt' = lastFlatAt, lastClosedSide' = lastClosedSide,
    partialState' = partialState, partialStartedAt' = partialStartedAt,
    protectiveDue' = protectiveDue, protectiveDeadlocked' = protectiveDeadlocked,
    liveBlocked24h' = liveBlocked24h,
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
      stopFloorBps' = tierFloorBps(0),
      revPhase' = RevFlatReady,
      revClaimed' = false,
      revEpoch' = epoch,
      revTargetSide' = opp,
      hasPriorClose' = true,
      lastFlatAt' = now,
      lastClosedSide' = posSide,
      mode' = mode, now' = now, epoch' = epoch, watermark' = watermark,
      partialState' = PartialNone, partialStartedAt' = 0,
      protectiveDue' = false, protectiveDeadlocked' = protectiveDeadlocked,
      liveBlocked24h' = liveBlocked24h,
    }
  }

  // Execute opposite leg strictly after broker-confirmed flat (never simultaneous opposing legs).
  action executePendingReverse(rawQty: int, ssrSt: SsrStatus, passiveOk: bool): bool = {
    val qty = projectModeQty(mode, rawQty)
    all {
      posSide == Flat,
      posQty == 0,
      revPhase == RevFlatReady,
      revTargetSide != Flat,
      qty >= 1,
      not(liveBlocked24h),
      not(protectiveDue),
      (mode == LIVE) implies (revEpoch == epoch),
      (revTargetSide == Short) implies ssrAllowsShortIncrease(mode, ssrSt, passiveOk),
      posSide' = revTargetSide,
      posQty' = qty,
      protectedQty' = qty,
      opposingOpen' = false,
      lockTier' = 0,
      stopFloorBps' = tierFloorBps(0),
      revPhase' = RevSpent,
      revClaimed' = true,
      mode' = mode, now' = now, epoch' = epoch, watermark' = watermark,
      revEpoch' = revEpoch, revTargetSide' = revTargetSide,
      hasPriorClose' = hasPriorClose, lastFlatAt' = lastFlatAt,
      lastClosedSide' = lastClosedSide, partialState' = PartialNone,
      partialStartedAt' = 0, protectiveDue' = false,
      protectiveDeadlocked' = protectiveDeadlocked, liveBlocked24h' = liveBlocked24h,
    }
  }

  // #651 uncertain partial EOD trim triggers protective stop demand while partial ack is pending.
  action startPartialSaleUncertain: bool = all {
    posSide != Flat,
    posQty > 0,
    partialState == PartialNone,
    partialState' = PartialUncertain,
    partialStartedAt' = now,
    protectiveDue' = true,
    mode' = mode, now' = now, epoch' = epoch, watermark' = watermark,
    posSide' = posSide, posQty' = posQty, protectedQty' = protectedQty,
    opposingOpen' = opposingOpen, lockTier' = lockTier, stopFloorBps' = stopFloorBps,
    revPhase' = RevNone, revClaimed' = revClaimed, revEpoch' = revEpoch,
    revTargetSide' = Flat, hasPriorClose' = hasPriorClose,
    lastFlatAt' = lastFlatAt, lastClosedSide' = lastClosedSide,
    protectiveDeadlocked' = protectiveDeadlocked, liveBlocked24h' = liveBlocked24h,
  }

  // Independent protective liquidation: proceeds once partial wait clears or reaches PARTIAL_CAP_SECS.
  action triggerProtectiveExit: bool = all {
    posSide != Flat,
    posQty > 0,
    protectiveDue,
    partialAllowsProtectiveExit(partialState, now - partialStartedAt, PARTIAL_CAP_SECS),
    posSide' = Flat,
    posQty' = 0,
    protectedQty' = 0,
    opposingOpen' = false,
    lockTier' = 0,
    stopFloorBps' = tierFloorBps(0),
    revPhase' = RevNone,
    revClaimed' = false,
    revTargetSide' = Flat,
    hasPriorClose' = true,
    lastFlatAt' = now,
    lastClosedSide' = posSide,
    partialState' = PartialNone,
    partialStartedAt' = 0,
    protectiveDue' = false,
    mode' = mode, now' = now, epoch' = epoch, watermark' = watermark,
    revEpoch' = revEpoch, protectiveDeadlocked' = protectiveDeadlocked,
    liveBlocked24h' = liveBlocked24h,
  }

  // Deadlock probe: fires only if a protective exit is STILL blocked at/past the 10s #651 cap.
  action checkPartialExitTimeout: bool = {
    val deadlockedNow = and {
      posSide != Flat,
      posQty > 0,
      protectiveDue,
      partialState == PartialUncertain,
      now - partialStartedAt >= PARTIAL_DEADLINE_SECS,
      not(partialAllowsProtectiveExit(partialState, now - partialStartedAt, PARTIAL_CAP_SECS)),
    }
    all {
      deadlockedNow,
      protectiveDeadlocked' = true,
      mode' = mode, now' = now, epoch' = epoch, watermark' = watermark,
      posSide' = posSide, posQty' = posQty, protectedQty' = protectedQty,
      opposingOpen' = opposingOpen, lockTier' = lockTier, stopFloorBps' = stopFloorBps,
      revPhase' = revPhase, revClaimed' = revClaimed, revEpoch' = revEpoch,
      revTargetSide' = revTargetSide, hasPriorClose' = hasPriorClose,
      lastFlatAt' = lastFlatAt, lastClosedSide' = lastClosedSide,
      partialState' = partialState, partialStartedAt' = partialStartedAt,
      protectiveDue' = protectiveDue, liveBlocked24h' = liveBlocked24h,
    }
  }

  // Normal protective stop / profit-lock close to flat.
  action closePositionNormal: bool = all {
    posSide != Flat,
    posQty > 0,
    partialState == PartialNone,
    posSide' = Flat,
    posQty' = 0,
    protectedQty' = 0,
    opposingOpen' = false,
    lockTier' = 0,
    stopFloorBps' = tierFloorBps(0),
    revPhase' = RevNone,
    revClaimed' = false,
    revTargetSide' = Flat,
    hasPriorClose' = true,
    lastFlatAt' = now,
    lastClosedSide' = posSide,
    protectiveDue' = false,
    mode' = mode, now' = now, epoch' = epoch, watermark' = watermark,
    revEpoch' = revEpoch, partialState' = PartialNone, partialStartedAt' = 0,
    protectiveDeadlocked' = protectiveDeadlocked, liveBlocked24h' = liveBlocked24h,
  }

  // #640 (ADR-0044:107) process restart reconciliation.
  action restartProcess: bool = {
    val nextRev = restartReversePhase(mode, revPhase, revClaimed)
    all {
      epoch' = epoch + 1,
      revPhase' = nextRev,
      revTargetSide' = if (nextRev == RevNone) Flat else revTargetSide,
      mode' = mode, now' = now, watermark' = watermark,
      posSide' = posSide, posQty' = posQty, protectedQty' = protectedQty,
      opposingOpen' = opposingOpen, lockTier' = lockTier, stopFloorBps' = stopFloorBps,
      revClaimed' = revClaimed, revEpoch' = revEpoch,
      hasPriorClose' = hasPriorClose, lastFlatAt' = lastFlatAt,
      lastClosedSide' = lastClosedSide, partialState' = partialState,
      partialStartedAt' = partialStartedAt, protectiveDue' = protectiveDue,
      protectiveDeadlocked' = protectiveDeadlocked, liveBlocked24h' = liveBlocked24h,
    }
  }

  // #652/#654 lost entry closes after 4 clear 404s / 60s and imposes a 24h block on LIVE only.
  action recordLostEntryBlock: bool = all {
    posSide == Flat,
    posQty == 0,
    liveBlocked24h' = (mode == LIVE),
    mode' = mode, now' = now, epoch' = epoch, watermark' = watermark,
    posSide' = posSide, posQty' = posQty, protectedQty' = protectedQty,
    opposingOpen' = opposingOpen, lockTier' = lockTier, stopFloorBps' = stopFloorBps,
    revPhase' = revPhase, revClaimed' = revClaimed, revEpoch' = revEpoch,
    revTargetSide' = revTargetSide, hasPriorClose' = hasPriorClose,
    lastFlatAt' = lastFlatAt, lastClosedSide' = lastClosedSide,
    partialState' = partialState, partialStartedAt' = partialStartedAt,
    protectiveDue' = protectiveDue, protectiveDeadlocked' = protectiveDeadlocked,
  }

  action step = any {
    { nondet dt = oneOf(Set(1, 5, 10, 30, 60)) advanceTime(dt) },
    { observeScan(watermark + 1) },
    {
      nondet side = oneOf(Set(Long, Short))
      nondet qty = oneOf(Set(1, 5, 10))
      nondet ssrSt = oneOf(SSR_STATES)
      nondet passiveOk = oneOf(BOOLS)
      nondet reg = oneOf(Set(RegKnownBull, RegKnownCrash, RegUnknown))
      nondet inv = oneOf(BOOLS)
      openPosition(side, qty, ssrSt, passiveOk, reg, inv)
    },
    { nondet nxt = oneOf(1.to(MAX_LOCK_TIER)) ratchetTrailingTier(nxt) },
    initiateClimaxFlatten,
    {
      nondet qty = oneOf(Set(1, 5))
      nondet ssrSt = oneOf(SSR_STATES)
      nondet passiveOk = oneOf(BOOLS)
      executePendingReverse(qty, ssrSt, passiveOk)
    },
    startPartialSaleUncertain,
    triggerProtectiveExit,
    checkPartialExitTimeout,
    closePositionNormal,
    restartProcess,
    recordLostEntryBlock,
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
    stopFloorBps == tierFloorBps(lockTier),
    stopFloorBps >= -MAX_INITIAL_LOSS_BPS,
  }
  val invLiveStageE2eOneShareCap = (mode == LIVE) implies (posQty <= LIVE_E2E_MAX_QTY)
  val invFlattenBeforeReverseOpen = (revPhase == RevFlatReady) implies (posSide == Flat and posQty == 0)
  val invNoProtectiveDeadlock = not(protectiveDeadlocked)
  val invWatermarkAndEpochMonotone = watermark >= 0 and epoch >= 1
}

// Primary CI gate module (matches filename `execution_parity.qnt` so `quint test` and
// `quint run --backend typescript --seed 0x2a` work both with and without `--main`).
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

  // Passing invariant test 1: ADR-0007 4-tier progressive lossless trailing ratchet.
  run progressive4TierLosslessTrailTest =
    initMode(PAPER)
      .then(openPosition(Long, 10, SsrClear, true, RegKnownBull, false))
      .expect(posSide == Long and posQty == 10 and protectedQty == 10 and stopFloorBps == -200)
      .then(ratchetTrailingTier(1))
      .expect(lockTier == 1 and stopFloorBps == 10 and unprotectedShares == 0)
      .then(ratchetTrailingTier(2))
      .expect(lockTier == 2 and stopFloorBps == 45 and unprotectedShares == 0)
      .then(ratchetTrailingTier(3))
      .expect(lockTier == 3 and stopFloorBps == 135 and unprotectedShares == 0)
      .then(ratchetTrailingTier(4))
      .expect(lockTier == 4 and stopFloorBps == 235 and unprotectedShares == 0)

  // Passing invariant test 2: Flatten-first climax reverse (never simultaneous opposing legs).
  run flattenFirstClimaxReverseNeverSimultaneousTest =
    initMode(PAPER)
      .then(openPosition(Long, 10, SsrClear, true, RegKnownBull, false))
      .then(ratchetTrailingTier(4))
      .then(initiateClimaxFlatten)
      .expect(posSide == Flat and posQty == 0 and revPhase == RevFlatReady and revTargetSide == Short)
      .then(executePendingReverse(10, SsrActive, true))
      .expect(posSide == Short and posQty == 10 and protectedQty == 10 and revPhase == RevSpent and not(opposingOpen))

  // Passing invariant test 3: ADR-0007 60s same-side auto re-entry cooldown boundary.
  run autoReentry60sCooldownTest =
    initMode(SIM)
      .then(openPosition(Long, 5, SsrClear, true, RegKnownBull, false))
      .then(advanceTime(10))
      .then(closePositionNormal)
      .expect(posSide == Flat and lastFlatAt == 10)
      .then(advanceTime(59))
      .expect(not(sameSideCooldownSatisfied(hasPriorClose, lastClosedSide, Long, lastFlatAt, now)))
      .then(advanceTime(1))
      .expect(sameSideCooldownSatisfied(hasPriorClose, lastClosedSide, Long, lastFlatAt, now))
      .then(openPosition(Long, 5, SsrClear, true, RegKnownBull, false))
      .expect(posSide == Long and posQty == 5 and protectedQty == 5)

  // Passing invariant test 4: #651 10s partial-sale protective-exit cap avoids stop deadlock.
  run partialSale10sCapAvoidsDeadlockTest =
    initMode(LIVE)
      .then(openPosition(Long, 10, SsrClear, true, RegKnownBull, false))
      .expect(posQty == 1 and protectedQty == 1)
      .then(startPartialSaleUncertain)
      .expect(partialState == PartialUncertain and protectiveDue)
      .then(advanceTime(10))
      .then(triggerProtectiveExit)
      .expect(posSide == Flat and posQty == 0 and not(protectiveDue) and not(protectiveDeadlocked))

  // Passing invariant test 5: #636 mode-split UNKNOWN SSR (LIVE refuses; PAPER passive uptick).
  run ssrUnknownModeSplitTest =
    initMode(PAPER)
      .then(openPosition(Short, 10, SsrUnknown, true, RegKnownCrash, false))
      .expect(
        posSide == Short
        and posQty == 10
        and ssrAllowsShortIncrease(PAPER, SsrUnknown, true)
        and not(ssrAllowsShortIncrease(LIVE, SsrUnknown, true))
      )

  // Passing invariant test 6: #640 restart reconciliation (PAPER restores vs LIVE retires unclaimed).
  run restartReconciliationModeSplitTest =
    initMode(LIVE)
      .then(openPosition(Long, 5, SsrClear, true, RegKnownBull, false))
      .expect(posQty == 1)
      .then(initiateClimaxFlatten)
      .expect(revPhase == RevFlatReady and not(revClaimed))
      .then(restartProcess)
      .expect(
        epoch == 2
        and revPhase == RevNone
        and restartReversePhase(PAPER, RevFlatReady, false) == RevFlatReady
      )

  // Passing invariant test 7: #649 inverse-fund crash alignment (crash aligns with LONG inverse ETF).
  run inverseFundCrashAlignmentTest =
    initMode(PAPER)
      .then(openPosition(Long, 10, SsrClear, true, RegKnownCrash, true))
      .expect(
        posSide == Long
        and posQty == 10
        and protectedQty == 10
        and not(regimeAllowsEntry(Long, RegKnownCrash, false))
      )

  // Negative counterexample test (Review 07 P1-3 & P1-6): proves both that unbounded partial waits
  // deadlock protective exits at t=10s and that literal D_SIM == D_PAPER == D_LIVE is falsified.
  run negativeCounterexampleWitnessesTest =
    initMode(PAPER)
      .expect(checkUnboundedPartialWaitDeadlockWitness and checkLiteralI6CounterexampleWitness)
}

// Explicit fault-injection counterexample module (not a pass-only gate; demonstrates that
// removing #651's 10s partial-sale cap violates `invNoProtectiveDeadlock` at t = 10s).
module execution_parity_fault_deadlock {
  import execution_parity_core(PARTIAL_CAP_SECS = 9999).*

  invariant noProtectiveDeadlock = invNoProtectiveDeadlock

  run unboundedPartialWaitViolatesNoDeadlockTest =
    initMode(PAPER)
      .then(openPosition(Long, 10, SsrClear, true, RegKnownBull, false))
      .then(startPartialSaleUncertain)
      .then(advanceTime(10))
      .then(checkPartialExitTimeout)
      .expect(protectiveDeadlocked and not(invNoProtectiveDeadlock))
}
