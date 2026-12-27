// Unified auto-protected lossless trailing, climax reverse and auto re-entry: execution parity
// state machine (ADR-0007, ADR-0044, ADR-0045, ADR-0047, ADR-0063). Quint 0.35.0.
// Scenario tests replay fixed traces. Simulation samples bounded traces with the TypeScript
// backend (`just spec`). `quint verify` (Apalache) is never invoked.
//
// CODE REFERENCES
//   Unmarked references are to this repository's main. References marked @654 are to
//   src/tier0_sota/live/{execution,paper_farm}.py at the head of draft #654 (ff3cd1ca7209).
//   Four parts model held drafts and not main: the lost entry (#652, #654), the 10 s cap on a
//   partial sale (#651, carried on by #664), the UNKNOWN SSR split (#636) and the inverse-fund
//   alignment (#649).
//   src/tier0_sota/risk.py
//     tick_size_for :126, quantize_rule_612 :132, _compute_capped_stop_ticks :58-123
//   src/tier0_sota/engine.py
//     session profiles :484-517, _hard_stop :933, DEFAULT_R_LOCK_TIERS :940,
//     compute_progressive_trailing_stop :960-1066 (break-even :1030-1035, leg risk and R multiple
//     :1036-1038, R-locks :1049-1057, trail :1058-1060, result :1066)
//   src/tier0_sota/live/execution.py
//     PENDING_REVERSE_TTL_SECS :765, RAPID_REENTRY_COOLDOWN_SECS :766,
//     OPPOSITE_SIDE_REVERSE_COOLDOWN_SECS :782, _lane_reentry_cooldown_secs :1049-1095,
//     pending reverse admission :20880-20986, durable same-side cooldown gate :26368-26416
//     (exit in profit = persisted stop strictly beyond the entry :26390-26399)
//   src/tier0_sota/live/paper_farm.py: ALPACA_LANE_PROFILES :740-792
//   @654 execution.py: _give_up_entry :19438-19459, foreign shares :19531-19549, look-up
//     schedule :19599-19610, unanswered read :19734-19737
//   @654 paper_farm.py: ORDER_ARRIVAL_SECS :862, LOST_ENTRY_BLOCK_SECS :864,
//     load_lost_orders :8459, lost_entry_blocks :8468, lost_order_blocks :8476
//
// WHAT THE LEG MODEL COVERS
//   Prices are integers in $0.0001 units, the unit of risk.py's own integer kernel.
//   `progressiveStop` reproduces compute_progressive_trailing_stop with its default arguments and
//   any `natr_pct` in whole basis points: Rule 612 rounding toward the entry, the strict "behind
//   the favorable extreme" test on every candidate, and the tier, which is reported even when its
//   lock could not be placed. A tier therefore says nothing about profit; only the stop does.
//
// ENVIRONMENT ASSUMPTIONS (each narrows what a result covers)
//   E1 one name, at most one leg of ours, one unresolved entry at a time; the lost entry never
//      held shares (`held` = 0 in @654), and the broker never lists it among the open orders
//   E2 the ratchet runs at the print that made the favorable extreme, so "behind the market" and
//      "behind the favorable extreme" are the same test
//   E3 the wall clock and the monotonic clock advance together, in whole seconds
//   E4 a name that shows somebody else's shares takes no entry of ours
//
// NOT MODELLED (what it would change)
//   N1 breakeven_trigger_override and its half-R lock, the non-noise trail, catalyst multiplier,
//      breathing tiers, session break-even floor, dynamic profit stop: further candidates of the
//      live guard, each behind the same strict test; they can only tighten the stop
//   N2 a look-up that finds the entry: it leaves the lost-entry path
//   N3 a pass that defers its reads for lack of rate budget: it delays the next look-up
//   N4 the first of the two cooldown gates, Guard.is_exit_in_profit (:3914), returns true from
//      lock_tier >= 1 alone. An entry must pass both gates, so the ledger gate modelled here binds
//   N5 look-ups after the name is free (@654 watches the id for up to 90 days)

module execution_parity_core {
  const PARTIAL_CAP_SECS: int   // 10 in production (#651); 9999 in the deadlock fault model

  type Mode = SIM | PAPER | LIVE
  type PosSide = Flat | Long | Short
  type SessionKind = SessRth | SessPreMarket | SessAfterHours | SessOvernight
  type TrailSchedule = SchedTight | SchedBaseline | SchedWide
  type LaneProfile = LaneBaseline | LanePA1 | LanePA2 | LanePA3 | LaneLive1Share
  type ExitCause = CauseStop | CauseFastSell | CauseAdverseCut
  type ExitOutcome = ExitLoss | ExitWinner | ExitFastSell
  type SsrStatus = SsrClear | SsrActive | SsrUnknown
  type Regime = RegKnownBull | RegKnownCrash | RegUnknown
  type RevPhase = RevNone | RevFlatReady
  type PartialState = PartialNone | PartialUncertain
  // LostOpen: the entry's row is open and unresolved. LostClosed: the row is closed, its id stays
  // on record and holds the name until enough clear answers are in.
  type LostPhase = LostNone | LostOpen | LostClosed

  // What a leg is opened with. Prices are in $0.0001 units.
  type LegPlan = { entryTicks: int, initialStopTicks: int, natrBps: int }
  type EngineStop = { stopTicks: int, tier: int }
  // The last close of a leg of ours, as the durable cooldown gate reads it back.
  type ExitRecord = { side: PosSide, entryTicks: int, stopTicks: int, cooldownSecs: int }
  type LostEntry = {
    phase: LostPhase,
    sentAt: int,
    clear404s: int,
    nextPermittedLostEntryLookupAt: int,
    firstAskAt: int,              // UNSET until the first look-up went out
    firstClear404At: int,         // ghost, UNSET until the first clear "not found"
    foreignSharesSince: int,      // UNSET while the broker's positions show none
    closedAt: int,
    closedWithoutEvidence: bool,  // ghost, latched
  }

  pure val RAPID_REENTRY_COOLDOWN_SECS = 60          // baseline same-side
  pure val OPPOSITE_SIDE_REVERSE_COOLDOWN_SECS = 60  // opposite side
  pure val PENDING_REVERSE_TTL_SECS = 300            // pending reverse expiry
  pure val PARTIAL_DEADLINE_SECS = 10                // #651 protective-exit wait cap
  pure val LOST_ENTRY_404_THRESHOLD = 4              // @654 the fourth clear "not found" gives up
  pure val LOST_NAME_CLEAR_ANSWERS = 2               // @654 lost_order_blocks: looks < 2 blocks
  pure val ORDER_ARRIVAL_SECS = 10                   // @654
  pure val LIVE_BLOCK_24H_SECS = 86400               // @654 from the send time
  pure val MAX_LOCK_TIER = 4                         // ADR-0007
  pure val MAX_INITIAL_LOSS_BPS = 200                // risk.py MAX_STOP_LOSS_PCT
  pure val LIVE_E2E_MAX_QTY = 1                      // ADR-0045 Stage E2E

  pure val UNSET = -1
  pure val BPS = 10000
  pure val USD_1 = 10000                             // $1.00, the Rule 612 boundary
  pure val USD_100 = 1000000
  pure val PCT_SCALE = 100000000                     // 1e-8, exact for every trail percentage

  pure val NO_LEG: LegPlan = { entryTicks: 0, initialStopTicks: 0, natrBps: 0 }
  pure val NO_EXIT: ExitRecord = { side: Flat, entryTicks: 0, stopTicks: 0, cooldownSecs: 0 }
  pure val NO_LOST_ENTRY: LostEntry = {
    phase: LostNone,
    sentAt: 0,
    clear404s: 0,
    nextPermittedLostEntryLookupAt: 0,
    firstAskAt: UNSET,
    firstClear404At: UNSET,
    foreignSharesSince: UNSET,
    closedAt: 0,
    closedWithoutEvidence: false,
  }

  pure def maxInt(a: int, b: int): int = if (a >= b) a else b
  pure def minInt(a: int, b: int): int = if (a <= b) a else b
  pure def absInt(a: int): int = if (a >= 0) a else -a
  pure def ceilDiv(n: int, d: int): int = (n + d - 1) / d   // n >= 0, d > 0

  // ---------- Session profiles (engine.py SESSION_PROTECTION_24X5, POOLED_TRAILING_SCHEDULES) ----

  // initial_max_loss_pct in bps.
  pure def sessionInitialRiskBps(sess: SessionKind, sched: TrailSchedule): int =
    if (sess == SessRth) {
      if (sched == SchedTight) 150 else 200
    } else if (sess == SessPreMarket or sess == SessAfterHours) {
      if (sched == SchedTight) 125 else 150
    } else {
      100
    }

  // breakeven_trigger_pct in bps.
  pure def sessionBeTriggerBps(sess: SessionKind, sched: TrailSchedule): int =
    if (sess == SessRth) {
      if (sched == SchedTight) 25 else if (sched == SchedBaseline) 40 else 60
    } else if (sess == SessPreMarket or sess == SessAfterHours) {
      if (sched == SchedTight) 30 else if (sched == SchedBaseline) 45 else 55
    } else {
      if (sched == SchedTight) 25 else if (sched == SchedBaseline) 30 else 40
    }

  // min_trail_pct in bps.
  pure def sessionMinTrailBps(sess: SessionKind, sched: TrailSchedule): int =
    if (sess == SessRth) {
      if (sched == SchedTight) 25 else if (sched == SchedBaseline) 35 else 50
    } else if (sess == SessPreMarket or sess == SessAfterHours) {
      if (sched == SchedTight) 35 else 50
    } else {
      if (sched == SchedTight) 50 else 60
    }

  // natr_trail_mult in hundredths.
  pure def sessionNatrMultPct(sess: SessionKind, sched: TrailSchedule): int =
    if (sess == SessRth) {
      if (sched == SchedTight) 100 else if (sched == SchedBaseline) 125 else 150
    } else if (sess == SessPreMarket or sess == SessAfterHours) {
      if (sched == SchedTight) 125 else 150
    } else {
      if (sched == SchedTight) 150 else 175
    }

  // ---------- Executable stop kernel ----------

  pure def behind(side: PosSide, a: int, b: int): bool = if (side == Long) a < b else a > b
  pure def better(side: PosSide, a: int, b: int): int =
    if (side == Long) maxInt(a, b) else minInt(a, b)
  pure def tickSizeFor(ticks: int): int = if (ticks >= USD_1) 100 else 1

  // Stated apart from the rounding below, so that a rounding fault cannot vouch for itself.
  pure def onRule612Grid(ticks: int): bool = ticks > 0 and (ticks < USD_1 or ticks % 100 == 0)

  // max(TICK_SUB_DOLLAR, num/den) through quantize_rule_612(is_stop=True): a LONG stop rounds up,
  // a SHORT stop down, to $0.01 from $1.00 on and to $0.0001 below. num/den is the exact price.
  pure def quantizeStop(side: PosSide, num: int, den: int): int =
    if (num <= den) 1
    else {
      val grid = if (num >= USD_1 * den) 100 else 1
      if (side == Long) ceilDiv(num, grid * den) * grid else (num / (grid * den)) * grid
    }

  // _compute_capped_stop_ticks without a desired stop. 0 where risk.py raises: no feasible stop.
  pure def hardStop(side: PosSide, entry: int, capBps: int): int =
    if (side == Long) {
      val hard = quantizeStop(Long, maxInt(1, ceilDiv((BPS - capBps) * entry, BPS)), 1)
      val tick = if (entry > USD_1) 100 else 1
      val stop = if (hard >= entry) quantizeStop(Long, maxInt(1, entry - tick), 1) else hard
      if (stop >= entry or (entry - stop) * BPS > capBps * entry) 0 else stop
    } else {
      val hard = quantizeStop(Short, ((BPS + capBps) * entry) / BPS, 1)
      val tick = if (entry >= USD_1) 100 else 1
      val stop = if (hard <= entry) quantizeStop(Short, entry + tick, 1) else hard
      if (stop <= entry or (stop - entry) * BPS > capBps * entry) 0 else stop
    }

  // An initial stop that risk.py could have returned for this entry and session cap.
  pure def feasiblePlan(side: PosSide, plan: LegPlan, capBps: int): bool = {
    val hard = hardStop(side, plan.entryTicks, capBps)
    and {
      side != Flat,
      plan.entryTicks > 1,
      plan.natrBps >= 0,
      hard > 0,
      plan.initialStopTicks > 0,
      behind(side, plan.initialStopTicks, plan.entryTicks),
      not(behind(side, plan.initialStopTicks, hard)),
      quantizeStop(side, plan.initialStopTicks, 1) == plan.initialStopTicks,
    }
  }

  pure def legRiskTicks(plan: LegPlan): int =
    maxInt(tickSizeFor(plan.entryTicks), absInt(plan.entryTicks - plan.initialStopTicks))

  // Break-even plus the 10 bps fee buffer (4 bps per side, twice, plus 2), rounded for the broker.
  pure def breakEvenStop(side: PosSide, plan: LegPlan): int =
    quantizeStop(side, plan.entryTicks * (if (side == Long) 1001 else 999), 1000)

  // The R-lock of tiers 2, 3 and 4: entry +0.45R, +1.35R, +2.35R, rounded for the broker.
  pure def rLockStop(side: PosSide, plan: LegPlan, tier: int): int = {
    val lockPct = if (tier >= 4) 235 else if (tier == 3) 135 else 45
    val offset = lockPct * legRiskTicks(plan)
    quantizeStop(side, plan.entryTicks * 100 + (if (side == Long) offset else -offset), 100)
  }

  // eff_trail in 1e-8: the session's base trail, tightened from tier 2 on.
  pure def effectiveTrail(sess: SessionKind, sched: TrailSchedule, natrBps: int, tier: int): int = {
    val base = minInt(
      sessionInitialRiskBps(sess, sched) * 10000,
      maxInt(sessionMinTrailBps(sess, sched) * 10000, natrBps * sessionNatrMultPct(sess, sched) * 100)
    )
    if (tier <= 1) base
    else if (tier == 2) minInt(base, maxInt(150000, base * 65 / 100))
    else if (tier == 3) minInt(base, maxInt(120000, base * 40 / 100))
    else minInt(base, maxInt(100000, base * 25 / 100))
  }

  // The tier the favorable extreme has earned: break-even trigger first, then whole R multiples.
  pure def earnedTier(
    side: PosSide, sess: SessionKind, sched: TrailSchedule, plan: LegPlan, favTicks: int
  ): int = {
    val gain = absInt(better(side, plan.entryTicks, favTicks) - plan.entryTicks)
    val risk = legRiskTicks(plan)
    if (gain * BPS < sessionBeTriggerBps(sess, sched) * plan.entryTicks) 0
    else if (gain >= 3 * risk) 4
    else if (gain >= 2 * risk) 3
    else if (gain >= risk) 2
    else 1
  }

  // compute_progressive_trailing_stop. A candidate that is not strictly behind the favorable
  // extreme after rounding is dropped, and the stop stays where it was.
  pure def progressiveStop(
    side: PosSide, sess: SessionKind, sched: TrailSchedule,
    plan: LegPlan, favTicks: int, currentStop: int
  ): EngineStop = {
    val fav = better(side, plan.entryTicks, favTicks)
    val hard = hardStop(side, plan.entryTicks, sessionInitialRiskBps(sess, sched))
    val held = better(side, hard, quantizeStop(side, currentStop, 1))
    val tier = earnedTier(side, sess, sched, plan, favTicks)
    val trailPct = effectiveTrail(sess, sched, plan.natrBps, tier)
    val trail = quantizeStop(
      side, fav * (if (side == Long) PCT_SCALE - trailPct else PCT_SCALE + trailPct), PCT_SCALE
    )
    pure def tighten(stop: int, candidate: int): int =
      if (behind(side, candidate, fav)) better(side, stop, candidate) else stop
    if (tier == 0) { stopTicks: held, tier: 0 }
    else {
      val withBreakEven = tighten(held, breakEvenStop(side, plan))
      val withLock =
        if (tier >= 2) tighten(withBreakEven, rLockStop(side, plan, tier)) else withBreakEven
      { stopTicks: tighten(withLock, trail), tier: tier }
    }
  }

  // Ticks by which `price` is on the winning side of the entry; negative on the losing side.
  pure def signedGainTicks(side: PosSide, entry: int, price: int): int =
    if (side == Long) price - entry else if (side == Short) entry - price else 0

  pure def signedGainBps(side: PosSide, entry: int, price: int): int =
    if (entry <= 0) 0 else signedGainTicks(side, entry, price) * BPS / entry

  // The durable gate's row_in_profit: the persisted stop strictly beyond the entry. A stop at the
  // entry itself is a losing exit after fees, and the gate counts it as one.
  pure def exitInProfit(side: PosSide, entry: int, stop: int): bool =
    side != Flat and behind(side, entry, stop)

  // The outcome follows from the executable stop and the cause. The lock tier is not an input.
  pure def exitOutcome(side: PosSide, entry: int, stop: int, cause: ExitCause): ExitOutcome =
    if (cause == CauseAdverseCut or not(exitInProfit(side, entry, stop))) ExitLoss
    else if (cause == CauseFastSell) ExitFastSell
    else ExitWinner

  // A plan with the initial stop `riskBps` from the entry, rounded for the broker.
  pure def planAt(side: PosSide, entry: int, riskBps: int, natrBps: int): LegPlan = {
    entryTicks: entry,
    initialStopTicks:
      quantizeStop(side, entry * (if (side == Long) BPS - riskBps else BPS + riskBps), BPS),
    natrBps: natrBps,
  }
  // At $100.00 one basis point is one cent, so these legs are exact.
  pure def legAt100(side: PosSide, riskBps: int): LegPlan = planAt(side, USD_100, riskBps, 0)
  pure def favAt(side: PosSide, entry: int, gainBps: int): int =
    if (side == Long) entry + entry * gainBps / BPS else entry - entry * gainBps / BPS

  // ---------- Lost-entry look-ups ----------

  // @654 (10, 20, 30, 60)[min(looks, 3)]: the wait after the answer that follows `looks` clear
  // ones, counted from that answer and never from the send time.
  pure def waitAfterClear404(looks: int): int =
    if (looks <= 0) 10 else if (looks == 1) 20 else if (looks == 2) 30 else 60

  // The least age of the first clear answer when the `count`-th one arrives: 0, 10, 30, 60 s.
  pure def spacedLookupSpanSecs(count: int): int =
    if (count <= 1) 0 else if (count == 2) 10 else if (count == 3) 30 else 60

  // ---------- Lane, SSR, regime and mode projections ----------

  // Same-side re-entry cooldown in seconds.
  pure def laneReentryCooldownSecs(lane: LaneProfile, outcome: ExitOutcome): int =
    if (lane == LaneBaseline) RAPID_REENTRY_COOLDOWN_SECS
    else if (lane == LanePA1) {
      if (outcome == ExitFastSell) 5 else if (outcome == ExitWinner) 10 else 30
    } else if (lane == LanePA2) {
      if (outcome == ExitFastSell) 8 else if (outcome == ExitWinner) 20 else 45
    } else if (lane == LanePA3) {
      if (outcome == ExitFastSell) 5 else if (outcome == ExitWinner) 10 else 25
    } else {
      // LaneLive1Share
      if (outcome == ExitFastSell) 8 else if (outcome == ExitWinner) 15 else 60
    }

  // #636 mode-split SSR short-increase admission (longs and protective exits are never gated).
  pure def ssrAllowsShortIncrease(m: Mode, s: SsrStatus, passiveAboveNbb: bool): bool =
    if (s == SsrClear) true
    else if (s == SsrActive) passiveAboveNbb
    else if (m == LIVE) false
    else passiveAboveNbb

  // #649: a crash (-1) is aligned with a LONG in an inverse fund (SOXS, SQQQ, NVDS).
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

  // ADR-0045 mode-stage quantity projection over the shared kernel quantity.
  pure def projectModeQty(m: Mode, kernelQty: int): int =
    if (kernelQty <= 0) 0
    else if (m == LIVE and kernelQty > LIVE_E2E_MAX_QTY) LIVE_E2E_MAX_QTY
    else kernelQty

  // #640 (ADR-0044) restart policy: PAPER restores an eligible reverse, LIVE retires an unclaimed
  // one and leaves a claimed leg to the entry journal.
  pure def restartReversePhase(m: Mode, phase: RevPhase, claimed: bool): RevPhase =
    if (m == LIVE) {
      if (phase == RevFlatReady and not(claimed)) RevNone else phase
    } else {
      phase
    }

  // ---------- Pure checks: executable kernel, mode-projected parity (I6), I6 counterexample ----

  pure val MODES: Set[Mode] = Set(SIM, PAPER, LIVE)
  pure val SESSIONS: Set[SessionKind] = Set(SessRth, SessPreMarket, SessAfterHours, SessOvernight)
  pure val SCHEDULES: Set[TrailSchedule] = Set(SchedTight, SchedBaseline, SchedWide)
  pure val LANES: Set[LaneProfile] = Set(LaneBaseline, LanePA1, LanePA2, LanePA3, LaneLive1Share)
  pure val EXIT_CAUSES: Set[ExitCause] = Set(CauseStop, CauseFastSell, CauseAdverseCut)
  pure val SSR_STATES: Set[SsrStatus] = Set(SsrClear, SsrActive, SsrUnknown)
  pure val SIDES: Set[PosSide] = Set(Long, Short)
  pure val BOOLS: Set[bool] = Set(true, false)
  // Around the $1.00 tick change, where one tick is a large share of the price, and at $100.00.
  // $5.0050 is an average fill between two ticks.
  pure val SAMPLE_ENTRIES: Set[int] = Set(9900, 10000, 10100, 20000, 50050, USD_100)
  pure val SAMPLE_RISKS_BPS: Set[int] = Set(50, 100, 200)
  pure val SAMPLE_NATR_BPS: Set[int] = Set(0, 400)
  pure val SAMPLE_GAINS_BPS: List[int] = [0, 40, 100, 200, 300, 600]

  // The plans explored for a new leg. Those that risk.py could not have returned are refused by
  // the entry itself.
  pure def samplePlans(side: PosSide, sess: SessionKind, sched: TrailSchedule): Set[LegPlan] =
    tuples(SAMPLE_ENTRIES, Set(50, 100, sessionInitialRiskBps(sess, sched)), SAMPLE_NATR_BPS)
      .map(((entry, risk, natr)) => planAt(side, entry, risk, natr))

  // What every stop of the kernel satisfies at one favorable extreme, and after the next one. The
  // next one is evaluated from the stop already held: from the initial stop again it can come out
  // looser, because a jump over $1.00 can put every higher lock on the wrong side of a cent.
  pure def kernelStopIsExecutable(
    side: PosSide, sess: SessionKind, sched: TrailSchedule, plan: LegPlan, gainIx: int
  ): bool = {
    pure def at(ix: int, held: int): EngineStop = progressiveStop(
      side, sess, sched, plan, favAt(side, plan.entryTicks, SAMPLE_GAINS_BPS[ix]), held
    )
    val here = at(gainIx, plan.initialStopTicks)
    val further = at(gainIx + 1, here.stopTicks)
    and {
      onRule612Grid(here.stopTicks),
      -signedGainTicks(side, plan.entryTicks, here.stopTicks) * BPS
        <= sessionInitialRiskBps(sess, sched) * plan.entryTicks,
      behind(side, here.stopTicks, favAt(side, plan.entryTicks, SAMPLE_GAINS_BPS[gainIx])),
      not(behind(side, here.stopTicks, plan.initialStopTicks)),
      not(behind(side, further.stopTicks, here.stopTicks)),
      here.tier <= further.tier,
      exitInProfit(side, plan.entryTicks, here.stopTicks) implies here.tier >= 1,
    }
  }

  pure val checkExecutableStopKernel: bool =
    tuples(SESSIONS, SCHEDULES, SIDES, SAMPLE_ENTRIES).forall(((sess, sched, side, entry)) =>
      tuples(SAMPLE_RISKS_BPS, SAMPLE_NATR_BPS).forall(((risk, natr)) => {
        val plan = planAt(side, entry, risk, natr)
        feasiblePlan(side, plan, sessionInitialRiskBps(sess, sched)) implies
          0.to(SAMPLE_GAINS_BPS.length() - 2).forall(ix =>
            kernelStopIsExecutable(side, sess, sched, plan, ix)
          )
      })
    )

  // I6: cooldown order per lane, equal SSR verdicts wherever the status is known, and the
  // LIVE-vs-PAPER differences confined to the documented projections (ADR-0045, #636, #640).
  // The stop kernel takes no mode, so it is shared by construction.
  pure val checkModeProjectedKernelParity: bool = and {
    LANES.forall(ln => and {
      laneReentryCooldownSecs(ln, ExitFastSell) <= laneReentryCooldownSecs(ln, ExitWinner),
      laneReentryCooldownSecs(ln, ExitWinner) <= laneReentryCooldownSecs(ln, ExitLoss),
      laneReentryCooldownSecs(ln, ExitFastSell) > 0,
    }),
    tuples(MODES, BOOLS).forall(((m, passive)) => and {
      ssrAllowsShortIncrease(m, SsrClear, passive),
      ssrAllowsShortIncrease(m, SsrActive, passive) == passive,
      ssrAllowsShortIncrease(m, SsrUnknown, passive) == (m != LIVE and passive),
    }),
    projectModeQty(SIM, 10) == projectModeQty(PAPER, 10),
    projectModeQty(LIVE, 10) == LIVE_E2E_MAX_QTY,
    restartReversePhase(PAPER, RevFlatReady, false) == RevFlatReady,
    restartReversePhase(LIVE, RevFlatReady, false) == RevNone,
    restartReversePhase(LIVE, RevNone, true) == RevNone,
  }

  // Literal D_SIM == D_PAPER == D_LIVE is false under the intended fail-closed differences.
  pure val checkLiteralI6CounterexampleWitness: bool = and {
    projectModeQty(PAPER, 10) != projectModeQty(LIVE, 10),
    ssrAllowsShortIncrease(PAPER, SsrUnknown, true) != ssrAllowsShortIncrease(LIVE, SsrUnknown, true),
    restartReversePhase(PAPER, RevFlatReady, false) != restartReversePhase(LIVE, RevFlatReady, false),
  }

  // ---------- State ----------

  var mode: Mode
  var lane: LaneProfile
  var now: int
  var epoch: int
  var watermark: int
  // leg
  var posSide: PosSide
  var posQty: int
  var protectedQty: int
  var posSession: SessionKind
  var posSchedule: TrailSchedule
  var legPlan: LegPlan
  var favorableTicks: int
  var lockTier: int
  var stopTicks: int
  var tightestStopTicks: int   // ghost: the tightest stop this leg has had
  var opposingOpen: bool
  var openedViaReverse: bool
  // pending reverse
  var revPhase: RevPhase
  var revClaimed: bool
  var revEpoch: int
  var revTargetSide: PosSide
  var revEnqueuedAt: int
  // cooldowns
  var lastFlatAt: int
  var longCooldownUntil: int
  var shortCooldownUntil: int
  var lastExit: ExitRecord
  // partial sale
  var partialState: PartialState
  var partialStartedAt: int
  var protectiveDue: bool
  // lost entry
  var lost: LostEntry
  var liveBlockActive: bool
  var liveBlockUntil: int

  val unprotectedShares = if (posQty > protectedQty) posQty - protectedQty else 0
  val sessionCapBps = sessionInitialRiskBps(posSession, posSchedule)
  val legRiskBps = -signedGainBps(posSide, legPlan.entryTicks, legPlan.initialStopTicks)
  val favGainBps = signedGainBps(posSide, legPlan.entryTicks, favorableTicks)
  val stopFloorBps = signedGainBps(posSide, legPlan.entryTicks, stopTicks)
  val lostEntryActive = lost.phase == LostOpen
  val lostEntry404Count = lost.clear404s
  val nextPermittedLostEntryLookupAt = lost.nextPermittedLostEntryLookupAt
  // @654 lost_entry_blocks: the block outlives its 24 h until a look-up frees the name.
  val liveBlockedNow = mode == LIVE and liveBlockActive
  // @654 lost_order_blocks, in every mode: a closed row whose id has fewer than two clear answers.
  val lostNameBlocked = lost.phase == LostClosed and lost.clear404s < LOST_NAME_CLEAR_ANSWERS
  // No entry of ours goes out in this name: broker_submit refuses it, or its shares are not ours.
  val nameUnavailable = or {
    liveBlockedNow,
    lostEntryActive,
    lostNameBlocked,
    lost.foreignSharesSince != UNSET,
  }

  // Exact enabledness of `triggerProtectiveExit`, so that `invNoProtectiveDeadlock` does not
  // depend on a probe action.
  val triggerProtectiveExitEnabled = and {
    posSide != Flat,
    posQty > 0,
    protectiveDue,
    partialState == PartialNone or (now - partialStartedAt >= PARTIAL_CAP_SECS),
  }

  pure def sideCooldownSatisfied(
    nextSide: PosSide, curNow: int, longCdUntil: int, shortCdUntil: int
  ): bool =
    if (nextSide == Long) curNow >= longCdUntil
    else if (nextSide == Short) curNow >= shortCdUntil
    else false

  pure def oppositeReverseClockReady(flatAt: int, enqueuedAt: int, curNow: int): bool = and {
    curNow - flatAt >= OPPOSITE_SIDE_REVERSE_COOLDOWN_SECS,
    curNow - enqueuedAt >= 0,
    curNow - enqueuedAt <= PENDING_REVERSE_TTL_SECS,
  }

  // ---------- Frames: what an action leaves unchanged ----------

  action keepScope: bool = all { mode' = mode, lane' = lane, watermark' = watermark }

  action keepLeg: bool = all {
    posSide' = posSide,
    posQty' = posQty,
    protectedQty' = protectedQty,
    posSession' = posSession,
    posSchedule' = posSchedule,
    legPlan' = legPlan,
    favorableTicks' = favorableTicks,
    lockTier' = lockTier,
    stopTicks' = stopTicks,
    tightestStopTicks' = tightestStopTicks,
    opposingOpen' = opposingOpen,
    openedViaReverse' = openedViaReverse,
  }

  action keepReverse: bool = all {
    revPhase' = revPhase,
    revClaimed' = revClaimed,
    revEpoch' = revEpoch,
    revTargetSide' = revTargetSide,
    revEnqueuedAt' = revEnqueuedAt,
  }

  action keepCooldowns: bool = all {
    lastFlatAt' = lastFlatAt,
    longCooldownUntil' = longCooldownUntil,
    shortCooldownUntil' = shortCooldownUntil,
    lastExit' = lastExit,
  }

  action keepPartial: bool = all {
    partialState' = partialState,
    partialStartedAt' = partialStartedAt,
    protectiveDue' = protectiveDue,
  }

  action keepLostEntry: bool = all {
    lost' = lost,
    liveBlockActive' = liveBlockActive,
    liveBlockUntil' = liveBlockUntil,
  }

  action clearPartial: bool = all {
    partialState' = PartialNone,
    partialStartedAt' = 0,
    protectiveDue' = false,
  }

  action clearReverse: bool = all {
    revPhase' = RevNone,
    revClaimed' = false,
    revEpoch' = revEpoch,
    revTargetSide' = Flat,
    revEnqueuedAt' = 0,
  }

  // ---------- Initial state, clock and scan ----------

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
    legPlan' = NO_LEG,
    favorableTicks' = 0,
    lockTier' = 0,
    stopTicks' = 0,
    tightestStopTicks' = 0,
    opposingOpen' = false,
    openedViaReverse' = false,
    revPhase' = RevNone,
    revClaimed' = false,
    revEpoch' = 0,
    revTargetSide' = Flat,
    revEnqueuedAt' = 0,
    lastFlatAt' = 0,
    longCooldownUntil' = 0,
    shortCooldownUntil' = 0,
    lastExit' = NO_EXIT,
    partialState' = PartialNone,
    partialStartedAt' = 0,
    protectiveDue' = false,
    lost' = NO_LOST_ENTRY,
    liveBlockActive' = false,
    liveBlockUntil' = 0,
  }

  action initMode(m: Mode): bool =
    initConfig(m, if (m == LIVE) LaneLive1Share else LaneBaseline)

  action init = {
    nondet m = oneOf(MODES)
    nondet ln = oneOf(
      if (m == LIVE) Set(LaneLive1Share, LaneBaseline)
      else Set(LaneBaseline, LanePA1, LanePA2, LanePA3)
    )
    initConfig(m, ln)
  }

  action advanceTime(dt: int): bool = all {
    dt >= 1,
    dt <= LIVE_BLOCK_24H_SECS,
    now' = now + dt,
    epoch' = epoch,
    keepScope, keepLeg, keepReverse, keepCooldowns, keepPartial, keepLostEntry,
  }

  action observeScan(g: int): bool = all {
    g > watermark,
    watermark' = g,
    mode' = mode, lane' = lane, now' = now, epoch' = epoch,
    keepLeg, keepReverse, keepCooldowns, keepPartial, keepLostEntry,
  }

  // ---------- Leg ----------

  // A new leg, protected in full from its first share by its initial stop.
  action openLeg(
    side: PosSide, qty: int, sess: SessionKind, sched: TrailSchedule, plan: LegPlan, viaRev: bool
  ): bool = all {
    posSide == Flat,
    posQty == 0,
    side != Flat,
    qty >= 1,
    feasiblePlan(side, plan, sessionInitialRiskBps(sess, sched)),
    not(nameUnavailable),
    not(protectiveDue),
    posSide' = side,
    posQty' = qty,
    protectedQty' = qty,
    posSession' = sess,
    posSchedule' = sched,
    legPlan' = plan,
    favorableTicks' = plan.entryTicks,
    lockTier' = 0,
    stopTicks' = plan.initialStopTicks,
    tightestStopTicks' = plan.initialStopTicks,
    opposingOpen' = false,
    openedViaReverse' = viaRev,
    now' = now, epoch' = epoch,
    keepScope, keepCooldowns, clearPartial, keepLostEntry,
  }

  action openPosition(
    side: PosSide, rawQty: int, sess: SessionKind, sched: TrailSchedule, plan: LegPlan,
    ssrSt: SsrStatus, passiveOk: bool, reg: Regime, inverseFund: bool
  ): bool = all {
    revPhase != RevFlatReady,
    sideCooldownSatisfied(side, now, longCooldownUntil, shortCooldownUntil),
    (side == Short) implies ssrAllowsShortIncrease(mode, ssrSt, passiveOk),
    regimeAllowsEntry(side, reg, inverseFund),
    openLeg(side, projectModeQty(mode, rawQty), sess, sched, plan, false),
    clearReverse,
  }

  // A print beyond the favorable extreme so far.
  action advanceFavorableExcursion(nextFavTicks: int): bool = all {
    posSide != Flat,
    posQty > 0,
    nextFavTicks > 0,
    behind(posSide, favorableTicks, nextFavTicks),
    favorableTicks' = nextFavTicks,
    posSide' = posSide, posQty' = posQty, protectedQty' = protectedQty,
    posSession' = posSession, posSchedule' = posSchedule, legPlan' = legPlan,
    lockTier' = lockTier, stopTicks' = stopTicks, tightestStopTicks' = tightestStopTicks,
    opposingOpen' = opposingOpen, openedViaReverse' = openedViaReverse,
    now' = now, epoch' = epoch,
    keepScope, keepReverse, keepCooldowns, keepPartial, keepLostEntry,
  }

  // ADR-0007 ratchet: the engine's stop and tier for the favorable extreme. The tier is latched
  // even when no candidate could be placed, exactly as Guard.lock_tier is.
  action ratchetTrailingTier(nextTier: int): bool = {
    val engine =
      progressiveStop(posSide, posSession, posSchedule, legPlan, favorableTicks, stopTicks)
    all {
      posSide != Flat,
      posQty > 0,
      unprotectedShares == 0,
      nextTier == engine.tier,
      nextTier > lockTier or behind(posSide, stopTicks, engine.stopTicks),
      lockTier' = nextTier,
      stopTicks' = engine.stopTicks,
      tightestStopTicks' = better(posSide, tightestStopTicks, engine.stopTicks),
      protectedQty' = posQty,
      posSide' = posSide, posQty' = posQty, posSession' = posSession,
      posSchedule' = posSchedule, legPlan' = legPlan, favorableTicks' = favorableTicks,
      opposingOpen' = opposingOpen, openedViaReverse' = openedViaReverse,
      now' = now, epoch' = epoch,
      keepScope, keepReverse, keepCooldowns, keepPartial, keepLostEntry,
    }
  }

  // Flat, with the closed side's cooldown taken from the executable stop it ended on. The other
  // side's cooldown stays.
  action flattenLeg(cause: ExitCause): bool = {
    val cd = laneReentryCooldownSecs(lane, exitOutcome(posSide, legPlan.entryTicks, stopTicks, cause))
    all {
      posSide != Flat,
      posQty > 0,
      posSide' = Flat,
      posQty' = 0,
      protectedQty' = 0,
      posSession' = posSession,
      posSchedule' = posSchedule,
      legPlan' = NO_LEG,
      favorableTicks' = 0,
      lockTier' = 0,
      stopTicks' = 0,
      tightestStopTicks' = 0,
      opposingOpen' = false,
      openedViaReverse' = false,
      lastFlatAt' = now,
      longCooldownUntil' =
        if (posSide == Long) maxInt(longCooldownUntil, now + cd) else longCooldownUntil,
      shortCooldownUntil' =
        if (posSide == Short) maxInt(shortCooldownUntil, now + cd) else shortCooldownUntil,
      lastExit' = {
        side: posSide, entryTicks: legPlan.entryTicks, stopTicks: stopTicks, cooldownSecs: cd,
      },
      now' = now, epoch' = epoch,
      keepScope, clearPartial, keepLostEntry,
    }
  }

  // ADR-0007 flatten-first climax reverse: flat first, then the opposite side is queued. A leg
  // that was itself opened by a reverse can climax-flatten again.
  action initiateClimaxFlatten: bool = all {
    unprotectedShares == 0,
    partialState == PartialNone,
    not(protectiveDue),
    revPhase == RevNone,
    flattenLeg(CauseStop),
    revPhase' = RevFlatReady,
    revClaimed' = false,
    revEpoch' = epoch,
    revTargetSide' = if (posSide == Long) Short else Long,
    revEnqueuedAt' = now,
  }

  // The opposite leg, only after the confirmed flat: 60 s opposite-side cooldown, 300 s expiry.
  // revPhase returns to RevNone, so the new leg can start another climax reverse.
  action executePendingReverse(
    rawQty: int, sess: SessionKind, sched: TrailSchedule, plan: LegPlan,
    ssrSt: SsrStatus, passiveOk: bool
  ): bool = all {
    revPhase == RevFlatReady,
    oppositeReverseClockReady(lastFlatAt, revEnqueuedAt, now),
    (mode == LIVE) implies (revEpoch == epoch),
    (revTargetSide == Short) implies ssrAllowsShortIncrease(mode, ssrSt, passiveOk),
    openLeg(revTargetSide, projectModeQty(mode, rawQty), sess, sched, plan, true),
    revPhase' = RevNone,
    revClaimed' = true,
    revEpoch' = revEpoch,
    revTargetSide' = Flat,
    revEnqueuedAt' = 0,
  }

  action expirePendingReverse: bool = all {
    revPhase == RevFlatReady,
    now - revEnqueuedAt > PENDING_REVERSE_TTL_SECS,
    revPhase' = RevNone,
    revClaimed' = revClaimed,
    revEpoch' = revEpoch,
    revTargetSide' = Flat,
    revEnqueuedAt' = 0,
    now' = now, epoch' = epoch,
    keepScope, keepLeg, keepCooldowns, keepPartial, keepLostEntry,
  }

  // #651: a partial sale of unknown outcome while a protective exit is due.
  action startPartialSaleUncertain: bool = all {
    posSide != Flat,
    posQty > 0,
    partialState == PartialNone,
    partialState' = PartialUncertain,
    partialStartedAt' = now,
    protectiveDue' = true,
    revPhase' = RevNone,
    revClaimed' = revClaimed,
    revEpoch' = revEpoch,
    revTargetSide' = Flat,
    revEnqueuedAt' = 0,
    now' = now, epoch' = epoch,
    keepScope, keepLeg, keepCooldowns, keepLostEntry,
  }

  action triggerProtectiveExit: bool = all {
    triggerProtectiveExitEnabled,
    flattenLeg(CauseStop),
    clearReverse,
  }

  // Stop, fast-sell gain protection or adverse cut. The caller names the cause, never the outcome.
  action closePositionNormal(cause: ExitCause): bool = all {
    partialState == PartialNone,
    flattenLeg(cause),
    clearReverse,
  }

  // #640 (ADR-0044) for the reverse. @654 for a lost entry: the look-ups of an open row live in
  // memory and begin anew; a closed row's id comes back from the ledger with one answer counted.
  action restartProcess: bool = {
    val nextRev = restartReversePhase(mode, revPhase, revClaimed)
    all {
      epoch' = epoch + 1,
      revPhase' = nextRev,
      revClaimed' = revClaimed,
      revEpoch' = revEpoch,
      revTargetSide' = if (nextRev == RevNone) Flat else revTargetSide,
      revEnqueuedAt' = if (nextRev == RevNone) 0 else revEnqueuedAt,
      lost' =
        if (lost.phase == LostOpen) {
          ...lost,
          clear404s: 0,
          nextPermittedLostEntryLookupAt: now,
          firstAskAt: UNSET,
          firstClear404At: UNSET,
          foreignSharesSince: UNSET,
        } else if (lost.phase == LostClosed) {
          ...lost,
          clear404s: 1,
          nextPermittedLostEntryLookupAt: lost.closedAt + ORDER_ARRIVAL_SECS,
        } else lost,
      liveBlockActive' = liveBlockActive,
      liveBlockUntil' = liveBlockUntil,
      now' = now,
      keepScope, keepLeg, keepCooldowns, keepPartial,
    }
  }

  // ---------- Lost entry (@654) ----------

  // Everything but the lost entry and its LIVE block stays.
  action keepAllButLostEntry: bool = all {
    now' = now, epoch' = epoch,
    keepScope, keepLeg, keepReverse, keepCooldowns, keepPartial,
  }

  // An entry was sent and its answer was lost. The first look-up is due at once.
  action beginLostEntryProbe: bool = all {
    posSide == Flat,
    posQty == 0,
    not(nameUnavailable),
    lost' = {
      ...NO_LOST_ENTRY,
      phase: LostOpen,
      sentAt: now,
      nextPermittedLostEntryLookupAt: now,
      closedWithoutEvidence: lost.closedWithoutEvidence,
    },
    liveBlockActive' = liveBlockActive,
    liveBlockUntil' = liveBlockUntil,
    keepAllButLostEntry,
  }

  // A clear "not found". The next look-up is measured from this answer, not from the send time.
  action observeLostEntry404: bool = all {
    lostEntryActive,
    lost.clear404s < LOST_ENTRY_404_THRESHOLD,
    now >= lost.nextPermittedLostEntryLookupAt,
    lost' = {
      ...lost,
      clear404s: lost.clear404s + 1,
      nextPermittedLostEntryLookupAt: now + waitAfterClear404(lost.clear404s),
      firstAskAt: if (lost.firstAskAt == UNSET) now else lost.firstAskAt,
      firstClear404At: if (lost.firstClear404At == UNSET) now else lost.firstClear404At,
    },
    liveBlockActive' = liveBlockActive,
    liveBlockUntil' = liveBlockUntil,
    keepAllButLostEntry,
  }

  // A look-up without an answer (time-out, 5xx). It is rescheduled and counts for nothing.
  action observeLostEntryUnanswered: bool = {
    val first = if (lost.firstAskAt == UNSET) now else lost.firstAskAt
    all {
      lostEntryActive,
      lost.clear404s < LOST_ENTRY_404_THRESHOLD,
      now >= lost.nextPermittedLostEntryLookupAt,
      lost' = {
        ...lost,
        nextPermittedLostEntryLookupAt: now + minInt(now - first, ORDER_ARRIVAL_SECS),
        firstAskAt: first,
      },
      liveBlockActive' = liveBlockActive,
      liveBlockUntil' = liveBlockUntil,
      keepAllButLostEntry,
    }
  }

  // The broker's positions begin to show shares that cannot be this entry's.
  action observeForeignShares: bool = all {
    lostEntryActive,
    lost.foreignSharesSince == UNSET,
    lost' = { ...lost, foreignSharesSince: now },
    liveBlockActive' = liveBlockActive,
    liveBlockUntil' = liveBlockUntil,
    keepAllButLostEntry,
  }

  // They no longer show them: the evidence is void and its clock starts again.
  action observeNoForeignShares: bool = all {
    lost.foreignSharesSince != UNSET,
    lost' = { ...lost, foreignSharesSince: UNSET },
    liveBlockActive' = liveBlockActive,
    liveBlockUntil' = liveBlockUntil,
    keepAllButLostEntry,
  }

  // @654 _give_up_entry, the only way out of LostOpen. LIVE blocks the name for 24 h from the send
  // time. The ghost records whether the broker's answers support the closure.
  action giveUpLostEntry: bool = {
    val backedBy404s = and {
      lost.clear404s >= LOST_ENTRY_404_THRESHOLD,
      lost.firstClear404At != UNSET,
      now - lost.firstClear404At >= spacedLookupSpanSecs(LOST_ENTRY_404_THRESHOLD),
    }
    val backedByForeignShares = and {
      lost.foreignSharesSince != UNSET,
      now - lost.foreignSharesSince >= ORDER_ARRIVAL_SECS,
    }
    all {
      lostEntryActive,
      lost' = {
        ...lost,
        phase: LostClosed,
        closedAt: now,
        nextPermittedLostEntryLookupAt:
          if (lost.clear404s == 0) now else now + ORDER_ARRIVAL_SECS,
        closedWithoutEvidence:
          lost.closedWithoutEvidence or not(backedBy404s or backedByForeignShares),
      },
      liveBlockActive' = (mode == LIVE or liveBlockActive),
      liveBlockUntil' = if (mode == LIVE) lost.sentAt + LIVE_BLOCK_24H_SECS else liveBlockUntil,
      keepAllButLostEntry,
    }
  }

  // Four spaced clear answers.
  action closeLostEntryBy404: bool = all {
    lost.clear404s >= LOST_ENTRY_404_THRESHOLD,
    giveUpLostEntry,
  }

  // Somebody else's shares in every reading of the broker's positions for 10 s or more.
  action closeLostEntryByForeignShares: bool = all {
    lost.foreignSharesSince != UNSET,
    now - lost.foreignSharesSince >= ORDER_ARRIVAL_SECS,
    giveUpLostEntry,
  }

  // A closed row's id is looked up at its closure and 10 s later, until the name is free.
  action observeClosedLostOrder404: bool = all {
    lostNameBlocked,
    now >= lost.nextPermittedLostEntryLookupAt,
    lost' = {
      ...lost,
      clear404s: lost.clear404s + 1,
      nextPermittedLostEntryLookupAt: lost.closedAt + ORDER_ARRIVAL_SECS,
    },
    liveBlockActive' = liveBlockActive,
    liveBlockUntil' = liveBlockUntil,
    keepAllButLostEntry,
  }

  // The 24 h block ends by a clear look-up at or after its end, never by the clock alone.
  action releaseLiveBlockWithLookup(lookupOk: bool): bool = all {
    mode == LIVE,
    liveBlockActive,
    now >= liveBlockUntil,
    liveBlockActive' = not(lookupOk),
    liveBlockUntil' = if (lookupOk) 0 else liveBlockUntil,
    lost' = lost,
    keepAllButLostEntry,
  }

  // ---------- Bounded exploration ----------

  // Guards that need no choice come first, and each choice is tested before the next one is drawn:
  // a refusal behind many choices costs the simulator far more than the transition itself.
  action openAny: bool = all {
    posSide == Flat,
    revPhase == RevNone,
    not(nameUnavailable),
    not(protectiveDue),
    {
      nondet side = oneOf(SIDES)
      nondet reg = oneOf(Set(RegKnownBull, RegKnownCrash, RegUnknown))
      nondet inv = oneOf(BOOLS)
      all {
        sideCooldownSatisfied(side, now, longCooldownUntil, shortCooldownUntil),
        regimeAllowsEntry(side, reg, inv),
        {
          nondet qty = oneOf(Set(1, 10))
          nondet sess = oneOf(SESSIONS)
          nondet sched = oneOf(SCHEDULES)
          nondet plan = oneOf(samplePlans(side, sess, sched))
          nondet ssrSt = oneOf(SSR_STATES)
          nondet passiveOk = oneOf(BOOLS)
          openPosition(side, qty, sess, sched, plan, ssrSt, passiveOk, reg, inv)
        },
      }
    },
  }

  action reverseAny: bool = all {
    posSide == Flat,
    revPhase == RevFlatReady,
    not(nameUnavailable),
    not(protectiveDue),
    oppositeReverseClockReady(lastFlatAt, revEnqueuedAt, now),
    {
      nondet qty = oneOf(Set(1, 5))
      nondet sess = oneOf(SESSIONS)
      nondet sched = oneOf(SCHEDULES)
      nondet plan = oneOf(samplePlans(revTargetSide, sess, sched))
      nondet ssrSt = oneOf(SSR_STATES)
      nondet passiveOk = oneOf(BOOLS)
      executePendingReverse(qty, sess, sched, plan, ssrSt, passiveOk)
    },
  }

  action step = any {
    { nondet dt = oneOf(Set(1, 5, 10, 20, 30, 60, 301, 86400)) advanceTime(dt) },
    observeScan(watermark + 1),
    openAny,
    all {
      posSide != Flat,
      {
        nondet gain = oneOf(Set(40, 50, 100, 200, 300, 400, 600))
        advanceFavorableExcursion(favAt(posSide, legPlan.entryTicks, gain))
      },
    },
    all { posSide != Flat, { nondet tier = oneOf(1.to(MAX_LOCK_TIER)) ratchetTrailingTier(tier) } },
    initiateClimaxFlatten,
    reverseAny,
    expirePendingReverse,
    startPartialSaleUncertain,
    triggerProtectiveExit,
    { nondet cause = oneOf(EXIT_CAUSES) closePositionNormal(cause) },
    restartProcess,
    beginLostEntryProbe,
    observeLostEntry404,
    observeLostEntryUnanswered,
    observeForeignShares,
    observeNoForeignShares,
    closeLostEntryBy404,
    closeLostEntryByForeignShares,
    observeClosedLostOrder404,
    { nondet ok = oneOf(BOOLS) releaseLiveBlockWithLookup(ok) },
  }

  // ---------- Safety invariants ----------

  val invZeroUnprotectedShares = posQty == 0 or protectedQty == posQty

  val invNeverSimultaneousOpposingLegs = and {
    not(opposingOpen),
    posSide == Flat implies posQty == 0,
    posSide != Flat implies posQty > 0,
  }

  // The stop is one the broker accepts, within the session cap, strictly behind the favorable
  // extreme, never looser than it was, and its tier is one the favorable extreme has earned.
  val invMonotoneTrailingFloor = (posQty > 0) implies and {
    feasiblePlan(posSide, legPlan, sessionCapBps),
    onRule612Grid(stopTicks),
    -signedGainTicks(posSide, legPlan.entryTicks, stopTicks) * BPS <= sessionCapBps * legPlan.entryTicks,
    behind(posSide, stopTicks, favorableTicks),
    not(behind(posSide, stopTicks, legPlan.initialStopTicks)),
    stopTicks == tightestStopTicks,
    lockTier >= 0,
    lockTier <= earnedTier(posSide, posSession, posSchedule, legPlan, favorableTicks),
  }

  // A leg that ended on a stop at or behind its entry got the lane's full loss cooldown, and
  // re-entry on that side still waits for it.
  val invLosingExitKeepsLossCooldown = {
    val lossCd = laneReentryCooldownSecs(lane, ExitLoss)
    (lastExit.side != Flat
      and signedGainTicks(lastExit.side, lastExit.entryTicks, lastExit.stopTicks) <= 0)
    implies and {
      lastExit.cooldownSecs == lossCd,
      (if (lastExit.side == Long) longCooldownUntil else shortCooldownUntil) >= lastFlatAt + lossCd,
    }
  }

  val invLiveStageE2eOneShareCap = (mode == LIVE) implies (posQty <= LIVE_E2E_MAX_QTY)
  val invFlattenBeforeReverseOpen =
    (revPhase == RevFlatReady) implies (posSide == Flat and posQty == 0)

  // Once the 10 s of #651 are over, the actual `triggerProtectiveExit` transition is enabled.
  val invNoProtectiveDeadlock =
    (posSide != Flat and posQty > 0 and protectiveDue and partialState == PartialUncertain
      and now - partialStartedAt >= PARTIAL_DEADLINE_SECS)
    implies triggerProtectiveExitEnabled

  // The n-th clear answer of an open row is 0, 10, 30, 60 s or more after its first one.
  val invLostEntryLookupsAreSpaced = (lostEntryActive and lost.clear404s > 0) implies and {
    lost.firstClear404At != UNSET,
    lost.clear404s <= LOST_ENTRY_404_THRESHOLD,
    now - lost.firstClear404At >= spacedLookupSpanSecs(lost.clear404s),
  }

  // Time alone never closes a lost entry, in any mode, and no leg is open beside an unresolved one.
  // A leg opened once the name was free may stand beside the closed row's id: a restart counts one
  // answer for that id again, which holds back further entries and not the leg.
  val invLostEntryClosesOnBrokerEvidenceOnly = and {
    not(lost.closedWithoutEvidence),
    lostEntryActive implies posSide == Flat,
  }

  val invWatermarkAndEpochMonotone = watermark >= 0 and epoch >= 1

  // The mode projections, cheap enough for every step. The full matrices are
  // `checkModeProjectedKernelParity` and `checkExecutableStopKernel`, evaluated once by a test.
  val invModeProjectedKernelParityStep = and {
    not(ssrAllowsShortIncrease(LIVE, SsrUnknown, true)),
    ssrAllowsShortIncrease(PAPER, SsrUnknown, true),
    projectModeQty(SIM, 10) == projectModeQty(PAPER, 10),
    projectModeQty(LIVE, 10) == LIVE_E2E_MAX_QTY,
    restartReversePhase(PAPER, RevFlatReady, false) == RevFlatReady,
    restartReversePhase(LIVE, RevFlatReady, false) == RevNone,
  }
}

// Primary gate module. Its name matches the file, so `quint test` and `quint run` find it without
// `--main`.
module execution_parity {
  import execution_parity_core(PARTIAL_CAP_SECS = 10).*

  invariant zeroUnprotectedShares = invZeroUnprotectedShares
  invariant neverSimultaneousOpposingLegs = invNeverSimultaneousOpposingLegs
  invariant monotoneTrailingFloor = invMonotoneTrailingFloor
  invariant losingExitKeepsLossCooldown = invLosingExitKeepsLossCooldown
  invariant liveStageE2eOneShareCap = invLiveStageE2eOneShareCap
  invariant flattenBeforeReverseOpen = invFlattenBeforeReverseOpen
  invariant noProtectiveDeadlock = invNoProtectiveDeadlock
  invariant lostEntryLookupsAreSpaced = invLostEntryLookupsAreSpaced
  invariant lostEntryClosesOnBrokerEvidenceOnly = invLostEntryClosesOnBrokerEvidenceOnly
  invariant watermarkAndEpochMonotone = invWatermarkAndEpochMonotone
  invariant modeProjectedKernelParity = invModeProjectedKernelParityStep

  // $1.00 LONG with its stop at $0.99: one tick of room, and a one-tick gain is already +1R.
  pure val PENNY_LONG: LegPlan = { entryTicks: 10000, initialStopTicks: 9900, natrBps: 0 }

  // ---------- Pure kernel ----------

  run modeProjectedKernelParityAllProfilesTest =
    initMode(PAPER).expect(checkModeProjectedKernelParity)

  run executableStopKernelAllProfilesTest =
    initMode(PAPER).expect(checkExecutableStopKernel)

  // Results of engine.compute_progressive_trailing_stop for the same inputs, (stop, tier).
  run engineGoldenVectorsTest = {
    pure def rth(side: PosSide, plan: LegPlan, fav: int): EngineStop =
      progressiveStop(side, SessRth, SchedBaseline, plan, fav, plan.initialStopTicks)
    pure val wide = planAt(Long, USD_100, 100, 400)   // natr_pct 0.04
    initMode(PAPER).expect(and {
      // entry 1.00, stop 0.99, high 1.01 -> 0.99: break-even, R-lock and trail all round to 1.01.
      rth(Long, PENNY_LONG, 10100) == { stopTicks: 9900, tier: 2 },
      // The mirrored SHORT rounds on the sub-dollar grid and does lock: 0.9922.
      rth(Short, { entryTicks: 10000, initialStopTicks: 10100, natrBps: 0 }, 9900)
        == { stopTicks: 9922, tier: 2 },
      // Pre-market, entry 2.00, stop 1.97, high 2.01: the stop comes to the entry itself.
      progressiveStop(
        Long, SessPreMarket, SchedBaseline,
        { entryTicks: 20000, initialStopTicks: 19700, natrBps: 0 }, 20100, 19700
      ) == { stopTicks: 20000, tier: 1 },
      // entry 100.00, stop 99.00: the trail is tighter than the R-lock when natr_pct is 0 ...
      rth(Long, legAt100(Long, 100), 1004000) == { stopTicks: 1001000, tier: 1 },
      rth(Long, legAt100(Long, 100), 1010000) == { stopTicks: 1007800, tier: 2 },
      rth(Long, legAt100(Long, 100), 1020000) == { stopTicks: 1018600, tier: 3 },
      rth(Long, legAt100(Long, 100), 1030000) == { stopTicks: 1029000, tier: 4 },
      // ... and the R-lock is the binding one in tiers 2 and 3 when it is 0.04.
      rth(Long, wide, 1010000) == { stopTicks: 1004500, tier: 2 },
      rth(Long, wide, 1020000) == { stopTicks: 1013500, tier: 3 },
      rth(Long, wide, 1030000) == { stopTicks: 1024900, tier: 4 },
      // The R-locks themselves: +0.45R, +1.35R, +2.35R at 100 and at 200 bps of leg risk.
      Set((2, 1004500), (3, 1013500), (4, 1023500)).forall(((tier, stop)) =>
        rLockStop(Long, legAt100(Long, 100), tier) == stop),
      Set((2, 1009000), (3, 1027000), (4, 1047000)).forall(((tier, stop)) =>
        rLockStop(Long, legAt100(Long, 200), tier) == stop),
    })
  }

  // ---------- Leg scenarios ----------

  run progressive4TierLosslessTrailTightAndFullCapTest =
    initMode(PAPER)
      .then(openPosition(Long, 10, SessRth, SchedBaseline, legAt100(Long, 100), SsrClear, true, RegKnownBull, false))
      .expect(posSide == Long and sessionCapBps == 200 and legRiskBps == 100 and stopFloorBps == -100)
      .then(advanceFavorableExcursion(favAt(Long, USD_100, 40)))
      .then(ratchetTrailingTier(1))
      .expect(lockTier == 1 and stopFloorBps == 10 and unprotectedShares == 0)
      .then(advanceFavorableExcursion(favAt(Long, USD_100, 100)))
      .then(ratchetTrailingTier(2))
      .expect(lockTier == 2 and stopFloorBps == 78 and unprotectedShares == 0)
      .then(advanceFavorableExcursion(favAt(Long, USD_100, 200)))
      .then(ratchetTrailingTier(3))
      .expect(lockTier == 3 and stopFloorBps == 186 and unprotectedShares == 0)
      .then(advanceFavorableExcursion(favAt(Long, USD_100, 300)))
      .then(ratchetTrailingTier(4))
      .expect(lockTier == 4 and stopFloorBps == 290 and unprotectedShares == 0)
      .then(closePositionNormal(CauseStop))
      .then(advanceTime(60))
      .then(openPosition(Long, 10, SessRth, SchedBaseline, legAt100(Long, 200), SsrClear, true, RegKnownBull, false))
      .expect(legRiskBps == 200 and stopFloorBps == -200)
      .then(advanceFavorableExcursion(favAt(Long, USD_100, 200)))
      .then(ratchetTrailingTier(2))
      .expect(stopFloorBps == 177)
      .then(advanceFavorableExcursion(favAt(Long, USD_100, 400)))
      .then(ratchetTrailingTier(3))
      .expect(stopFloorBps == 386)
      .then(advanceFavorableExcursion(favAt(Long, USD_100, 600)))
      .then(ratchetTrailingTier(4))
      .expect(stopFloorBps == 590)

  // P1-6 regression: entry $1.00, stop $0.99, high $1.01. Tier 2 is earned, no lock can be placed,
  // the stop stays at -100 bps, and the exit is a loss with the lane's 30 s and not its 10 s.
  run oneTickMoveKeepsLosingStopAndLossCooldownTest =
    initConfig(PAPER, LanePA1)
      .then(openPosition(Long, 10, SessRth, SchedBaseline, PENNY_LONG, SsrClear, true, RegKnownBull, false))
      .then(advanceFavorableExcursion(10100))
      .then(ratchetTrailingTier(2))
      .expect(lockTier == 2 and stopTicks == 9900 and stopFloorBps == -100 and favGainBps == 100)
      .expect(exitOutcome(posSide, legPlan.entryTicks, stopTicks, CauseStop) == ExitLoss)
      .then(closePositionNormal(CauseStop))
      .expect(longCooldownUntil == 30 and lastExit.cooldownSecs == 30)

  // The next tick up lets break-even at $1.01 in, and the same leg ends as a winner.
  run secondTickPlacesTheLockAndWinsTest =
    initConfig(PAPER, LanePA1)
      .then(openPosition(Long, 10, SessRth, SchedBaseline, PENNY_LONG, SsrClear, true, RegKnownBull, false))
      .then(advanceFavorableExcursion(10100))
      .then(ratchetTrailingTier(2))
      .then(advanceFavorableExcursion(10200))
      .then(ratchetTrailingTier(3))
      .expect(lockTier == 3 and stopTicks == 10100 and stopFloorBps == 100)
      .then(closePositionNormal(CauseStop))
      .expect(longCooldownUntil == 10)

  // From $0.9999 to $1.0098 every new lock rounds up to $1.01 and is dropped. Evaluated from the
  // initial stop the engine would answer $0.9910; the ratchet keeps the $0.9988 it already has.
  run jumpOverOneDollarKeepsTheTighterStopTest = {
    pure val plan = { entryTicks: 9900, initialStopTicks: 9851, natrBps: 0 }
    initMode(PAPER)
      .then(openPosition(Long, 10, SessRth, SchedTight, plan, SsrClear, true, RegKnownBull, false))
      .then(advanceFavorableExcursion(9999))
      .then(ratchetTrailingTier(3))
      .expect(stopTicks == 9988)
      .then(advanceFavorableExcursion(10098))
      .then(ratchetTrailingTier(4))
      .expect(lockTier == 4 and stopTicks == 9988)
      .expect(progressiveStop(Long, SessRth, SchedTight, plan, 10098, 9851).stopTicks == 9910)
  }

  // A tier-1 stop exactly at the entry is no winner: execution.py:26397 compares strictly.
  run stopAtTheEntryIsNoWinnerTest =
    initConfig(PAPER, LanePA1)
      .then(openPosition(Long, 10, SessPreMarket, SchedBaseline,
        { entryTicks: 20000, initialStopTicks: 19700, natrBps: 0 }, SsrClear, true, RegKnownBull, false))
      .then(advanceFavorableExcursion(20100))
      .then(ratchetTrailingTier(1))
      .expect(lockTier == 1 and stopTicks == legPlan.entryTicks)
      .then(closePositionNormal(CauseFastSell))
      .expect(longCooldownUntil == 30)

  // The same three legs decide the cooldown on the other two ways out.
  run climaxAndProtectiveExitsUseTheExecutableStopTest =
    initConfig(PAPER, LanePA1)
      .then(openPosition(Long, 10, SessRth, SchedBaseline, PENNY_LONG, SsrClear, true, RegKnownBull, false))
      .then(advanceFavorableExcursion(10100))
      .then(ratchetTrailingTier(2))
      .then(initiateClimaxFlatten)
      .expect(longCooldownUntil == 30 and revPhase == RevFlatReady)
      .then(advanceTime(301))
      .then(expirePendingReverse)
      .then(openPosition(Long, 10, SessRth, SchedBaseline, PENNY_LONG, SsrClear, true, RegKnownBull, false))
      .then(advanceFavorableExcursion(10100))
      .then(ratchetTrailingTier(2))
      .then(startPartialSaleUncertain)
      .then(advanceTime(10))
      .then(triggerProtectiveExit)
      .expect(now == 311 and longCooldownUntil == 341)

  run fastSellAndAdverseCutOutcomesTest = {
    pure val won = { ...legAt100(Long, 100), initialStopTicks: 1001000 }
    initMode(PAPER).expect(and {
      exitOutcome(Long, won.entryTicks, won.initialStopTicks, CauseStop) == ExitWinner,
      exitOutcome(Long, won.entryTicks, won.initialStopTicks, CauseFastSell) == ExitFastSell,
      exitOutcome(Long, won.entryTicks, won.initialStopTicks, CauseAdverseCut) == ExitLoss,
      exitOutcome(Short, won.entryTicks, won.initialStopTicks, CauseFastSell) == ExitLoss,
    })
  }

  // Flatten-first climax reverse, and a second one from the reversed leg.
  run reversedLegCanInitiateSubsequentClimaxFlattenTest =
    initMode(PAPER)
      .then(openPosition(Long, 10, SessRth, SchedBaseline, legAt100(Long, 200), SsrClear, true, RegKnownBull, false))
      .then(advanceFavorableExcursion(favAt(Long, USD_100, 600)))
      .then(ratchetTrailingTier(4))
      .then(initiateClimaxFlatten)
      .expect(posSide == Flat and posQty == 0 and revPhase == RevFlatReady and revTargetSide == Short)
      .then(advanceTime(60))
      .then(executePendingReverse(10, SessRth, SchedBaseline, legAt100(Short, 150), SsrActive, true))
      .expect(
        posSide == Short and posQty == 10 and protectedQty == 10
        and revPhase == RevNone and openedViaReverse and not(opposingOpen)
      )
      .then(initiateClimaxFlatten)
      .expect(posSide == Flat and posQty == 0 and revPhase == RevFlatReady and revTargetSide == Long)
      .then(advanceTime(60))
      .then(executePendingReverse(10, SessRth, SchedBaseline, legAt100(Long, 150), SsrClear, true))
      .expect(posSide == Long and posQty == 10 and revPhase == RevNone and openedViaReverse)

  // Each side has its own cooldown: the LONG is free again at its own 30 s.
  run laneProjectedIndependentPerSideCooldownTest =
    initConfig(PAPER, LanePA1)
      .then(openPosition(Long, 5, SessRth, SchedTight, legAt100(Long, 150), SsrClear, true, RegKnownBull, false))
      .then(closePositionNormal(CauseStop))
      .expect(longCooldownUntil == 30 and shortCooldownUntil == 0)
      .then(openPosition(Short, 5, SessRth, SchedTight, legAt100(Short, 150), SsrClear, true, RegKnownCrash, false))
      .then(advanceTime(1))
      .then(closePositionNormal(CauseStop))
      .expect(longCooldownUntil == 30 and shortCooldownUntil == 31)
      .then(advanceTime(29))
      .then(openPosition(Long, 5, SessPreMarket, SchedTight, legAt100(Long, 125), SsrClear, true, RegKnownBull, false))
      .expect(posSide == Long and legRiskBps == 125 and protectedQty == 5)

  // #651: the exit waits at most 10 s for the partial sale.
  run partialSale10sCapAvoidsDeadlockTest =
    initMode(LIVE)
      .then(openPosition(Long, 10, SessRth, SchedBaseline, legAt100(Long, 200), SsrClear, true, RegKnownBull, false))
      .expect(posQty == 1 and protectedQty == 1)
      .then(startPartialSaleUncertain)
      .expect(partialState == PartialUncertain and protectiveDue and not(triggerProtectiveExitEnabled))
      .then(advanceTime(10))
      .expect(triggerProtectiveExitEnabled and invNoProtectiveDeadlock)
      .then(triggerProtectiveExit)
      .expect(posSide == Flat and posQty == 0 and not(protectiveDue))

  // #636: PAPER takes an UNKNOWN short passively above the bid, LIVE does not.
  run ssrUnknownModeSplitTest =
    initMode(PAPER)
      .then(openPosition(Short, 10, SessRth, SchedBaseline, legAt100(Short, 200), SsrUnknown, true, RegKnownCrash, false))
      .expect(posSide == Short and posQty == 10 and not(ssrAllowsShortIncrease(LIVE, SsrUnknown, true)))

  // #640: LIVE retires an unclaimed reverse at a restart.
  run restartReconciliationModeSplitTest =
    initMode(LIVE)
      .then(openPosition(Long, 5, SessRth, SchedBaseline, legAt100(Long, 200), SsrClear, true, RegKnownBull, false))
      .expect(posQty == 1)
      .then(initiateClimaxFlatten)
      .expect(revPhase == RevFlatReady and not(revClaimed))
      .then(restartProcess)
      .expect(
        epoch == 2
        and revPhase == RevNone
        and restartReversePhase(PAPER, RevFlatReady, false) == RevFlatReady
      )

  // #649: a crash is aligned with a LONG in an inverse fund.
  run inverseFundCrashAlignmentTest =
    initMode(PAPER)
      .then(openPosition(Long, 10, SessRth, SchedBaseline, legAt100(Long, 200), SsrClear, true, RegKnownCrash, true))
      .expect(posSide == Long and posQty == 10 and protectedQty == 10)

  run negativeCounterexampleLiteralI6Test =
    initMode(PAPER).expect(checkLiteralI6CounterexampleWitness)

  // ---------- Lost-entry scenarios ----------

  // A lost entry closed on clear answers at 0, 10, 30 and 60 s.
  action entryLostAndClosedAt60s(m: Mode): bool =
    initMode(m)
      .then(beginLostEntryProbe)
      .then(observeLostEntry404)
      .then(advanceTime(10))
      .then(observeLostEntry404)
      .then(advanceTime(20))
      .then(observeLostEntry404)
      .then(advanceTime(30))
      .then(observeLostEntry404)
      .then(closeLostEntryBy404)

  // Four clear answers at 0, 10, 30 and 60 s, then 24 h on LIVE counted from the send time
  // (86400, not 86460), and only a clear look-up frees the name.
  run lostEntrySpaced404AndEvidenceReleaseTest =
    entryLostAndClosedAt60s(LIVE)
      .expect(liveBlockedNow and liveBlockUntil == 86400)
      .then(advanceTime(86340))
      .expect(now == 86400 and liveBlockedNow)
      .then(releaseLiveBlockWithLookup(false))
      .expect(liveBlockedNow)
      .then(releaseLiveBlockWithLookup(true))
      .expect(not(liveBlockedNow))
      .then(openPosition(Long, 1, SessRth, SchedBaseline, legAt100(Long, 200), SsrClear, true, RegKnownBull, false))
      .expect(posSide == Long and posQty == 1)

  // P1-4: with the first clear answer at 60 s the others are due at 70, 90 and 120 s.
  run delayedFirst404KeepsTheSpacingTest =
    initMode(LIVE)
      .then(beginLostEntryProbe)
      .then(advanceTime(60))
      .then(observeLostEntry404)
      .expect(lostEntry404Count == 1 and nextPermittedLostEntryLookupAt == 70)
      .then(advanceTime(10))
      .then(observeLostEntry404)
      .expect(nextPermittedLostEntryLookupAt == 90)
      .then(advanceTime(20))
      .then(observeLostEntry404)
      .expect(nextPermittedLostEntryLookupAt == 120)
      .then(advanceTime(30))
      .then(observeLostEntry404)
      .then(closeLostEntryBy404)
      .expect(now == 120 and not(lostEntryActive) and liveBlockUntil == 86400)

  // P1-5: silence is rescheduled, 10 s at most, and closes nothing: not after 60 s, not after a day.
  run unansweredLookupsOnlyRescheduleTest =
    initMode(PAPER)
      .then(beginLostEntryProbe)
      .then(observeLostEntryUnanswered)
      .expect(nextPermittedLostEntryLookupAt == 0)
      .then(advanceTime(5))
      .then(observeLostEntryUnanswered)
      .expect(nextPermittedLostEntryLookupAt == 10)
      .then(advanceTime(55))
      .then(observeLostEntryUnanswered)
      .expect(now == 60 and nextPermittedLostEntryLookupAt == 70 and lostEntry404Count == 0)
      .then(advanceTime(86400))
      .expect(lostEntryActive and lostEntry404Count == 0 and nameUnavailable)

  // Silence between two clear answers delays the next one and never stands in for it.
  run unansweredLookupDoesNotCountTowardsTheFourTest =
    initMode(PAPER)
      .then(beginLostEntryProbe)
      .then(observeLostEntry404)
      .then(advanceTime(10))
      .then(observeLostEntryUnanswered)
      .expect(lostEntry404Count == 1 and nextPermittedLostEntryLookupAt == 20)
      .then(advanceTime(10))
      .then(observeLostEntry404)
      .expect(lostEntry404Count == 2 and nextPermittedLostEntryLookupAt == 40)

  // PAPER after four clear answers: the row is closed and the name is free.
  run paperLostEntryReentersAfterFourClear404sTest =
    entryLostAndClosedAt60s(PAPER)
      .expect(not(nameUnavailable) and not(liveBlockActive))
      .then(openPosition(Long, 10, SessRth, SchedBaseline, legAt100(Long, 100), SsrClear, true, RegKnownBull, false))
      .expect(posSide == Long)

  // Somebody else's shares for 10 s close the row without any 404. The name is free only when
  // they are gone and two clear answers are in.
  run foreignSharesCloseTheRowAndHoldTheNameTest =
    initMode(PAPER)
      .then(beginLostEntryProbe)
      .then(observeForeignShares)
      .then(advanceTime(10))
      .then(closeLostEntryByForeignShares)
      .expect(not(lostEntryActive) and lostNameBlocked and lostEntry404Count == 0)
      .then(observeNoForeignShares)
      .then(observeClosedLostOrder404)
      .expect(lostNameBlocked and nextPermittedLostEntryLookupAt == 20)
      .then(advanceTime(10))
      .then(observeClosedLostOrder404)
      .expect(not(nameUnavailable))

  // A restart forgets the clear answers of an open row, and all four are needed again.
  run restartBeginsTheLookupsAnewTest =
    initMode(PAPER)
      .then(beginLostEntryProbe)
      .then(observeLostEntry404)
      .then(advanceTime(10))
      .then(observeLostEntry404)
      .then(advanceTime(20))
      .then(observeLostEntry404)
      .then(restartProcess)
      .expect(lostEntryActive and lostEntry404Count == 0 and nextPermittedLostEntryLookupAt == 30)

  // After a restart the id of a closed row needs one more clear answer, also on PAPER.
  run restartBlocksAClosedLostNameAgainTest =
    entryLostAndClosedAt60s(PAPER)
      .expect(not(nameUnavailable))
      .then(restartProcess)
      .expect(nameUnavailable and lostEntry404Count == 1)
      .then(advanceTime(10))
      .then(observeClosedLostOrder404)
      .expect(not(nameUnavailable))

  // ---------- Negative controls: the last transition of each trace is refused ----------

  // Tier 2 needs 1R: 99 bps against a 100 bps leg.
  run negPrematureTier2BelowOneRDeniedTest =
    initMode(PAPER)
      .then(openPosition(Long, 10, SessRth, SchedBaseline, legAt100(Long, 100), SsrClear, true, RegKnownBull, false))
      .then(advanceFavorableExcursion(favAt(Long, USD_100, 99)))
      .then(ratchetTrailingTier(2))
      .fail()

  // Tier 4 needs 3R: 299 bps against a 100 bps leg.
  run negPrematureTier4BelowThreeRDeniedTest =
    initMode(PAPER)
      .then(openPosition(Long, 10, SessRth, SchedBaseline, legAt100(Long, 100), SsrClear, true, RegKnownBull, false))
      .then(advanceFavorableExcursion(favAt(Long, USD_100, 299)))
      .then(ratchetTrailingTier(4))
      .fail()

  // P1-6: after the losing $0.99 exit the PA1 lane stays shut at 29 s. The winner's 10 s would
  // have let this entry through.
  run negLosingExitAtTier2DoesNotShortenCooldownTest =
    initConfig(PAPER, LanePA1)
      .then(openPosition(Long, 10, SessRth, SchedBaseline, PENNY_LONG, SsrClear, true, RegKnownBull, false))
      .then(advanceFavorableExcursion(10100))
      .then(ratchetTrailingTier(2))
      .then(closePositionNormal(CauseStop))
      .then(advanceTime(29))
      .then(openPosition(Long, 10, SessRth, SchedBaseline, PENNY_LONG, SsrClear, true, RegKnownBull, false))
      .fail()

  // A stop wider than the session cap is refused with the entry.
  run negStopBeyondSessionCapDeniedTest =
    initMode(PAPER)
      .then(openPosition(Long, 10, SessOvernight, SchedBaseline, legAt100(Long, 101), SsrClear, true, RegKnownBull, false))
      .fail()

  // LONG loss at 0 s, SHORT loss at 1 s: the LONG at 2 s still waits for its own 30 s.
  run negAlternatingSideDoesNotEraseSameSideCooldownTest =
    initConfig(PAPER, LanePA1)
      .then(openPosition(Long, 5, SessRth, SchedTight, legAt100(Long, 150), SsrClear, true, RegKnownBull, false))
      .then(closePositionNormal(CauseStop))
      .then(openPosition(Short, 5, SessRth, SchedTight, legAt100(Short, 150), SsrClear, true, RegKnownCrash, false))
      .then(advanceTime(1))
      .then(closePositionNormal(CauseStop))
      .then(advanceTime(1))
      .then(openPosition(Long, 5, SessRth, SchedTight, legAt100(Long, 150), SsrClear, true, RegKnownBull, false))
      .fail()

  run negImmediate404sAtT0DeniedTest =
    initMode(LIVE)
      .then(beginLostEntryProbe)
      .then(observeLostEntry404)
      .then(observeLostEntry404)
      .fail()

  // P1-4: the first clear answer at 60 s does not make the second one due at once.
  run negDelayedFirst404DoesNotPermitSecondAtOnceTest =
    initMode(LIVE)
      .then(beginLostEntryProbe)
      .then(advanceTime(60))
      .then(observeLostEntry404)
      .then(observeLostEntry404)
      .fail()

  // P1-4: nor the fourth one before 120 s.
  run negDelayedFirst404FourthBefore120sDeniedTest =
    initMode(LIVE)
      .then(beginLostEntryProbe)
      .then(advanceTime(60))
      .then(observeLostEntry404)
      .then(advanceTime(10))
      .then(observeLostEntry404)
      .then(advanceTime(20))
      .then(observeLostEntry404)
      .then(advanceTime(29))
      .expect(now == 119 and lostEntry404Count == 3)
      .then(observeLostEntry404)
      .fail()

  // Three clear answers do not close the row.
  run negPrematureLostEntryCloseDeniedTest =
    initMode(LIVE)
      .then(beginLostEntryProbe)
      .then(observeLostEntry404)
      .then(advanceTime(10))
      .then(observeLostEntry404)
      .then(advanceTime(20))
      .then(observeLostEntry404)
      .then(advanceTime(30))
      .expect(now == 60)
      .then(closeLostEntryBy404)
      .fail()

  // P1-5: 60 s of silence on PAPER close nothing, by neither way out ...
  run negUnansweredPaperEntryCannotCloseAt60sTest =
    initMode(PAPER)
      .then(beginLostEntryProbe)
      .then(advanceTime(60))
      .expect(lostEntry404Count == 0)
      .then(any { closeLostEntryBy404, closeLostEntryByForeignShares })
      .fail()

  // ... and the name takes no other entry.
  run negUnansweredPaperEntryCannotReenterAt60sTest =
    initMode(PAPER)
      .then(beginLostEntryProbe)
      .then(advanceTime(60))
      .then(openPosition(Long, 1, SessRth, SchedBaseline, legAt100(Long, 100), SsrClear, true, RegKnownBull, false))
      .fail()

  run negForeignSharesUnderTenSecondsDoNotCloseTest =
    initMode(PAPER)
      .then(beginLostEntryProbe)
      .then(observeForeignShares)
      .then(advanceTime(9))
      .then(closeLostEntryByForeignShares)
      .fail()

  // The 10 s of evidence are uninterrupted ones.
  run negInterruptedForeignEvidenceDoesNotCloseTest =
    initMode(PAPER)
      .then(beginLostEntryProbe)
      .then(observeForeignShares)
      .then(advanceTime(9))
      .then(observeNoForeignShares)
      .then(observeForeignShares)
      .then(advanceTime(9))
      .then(closeLostEntryByForeignShares)
      .fail()

  // A row closed on foreign shares leaves its name blocked on PAPER, too.
  run negPaperReentryAfterForeignClosureNeedsClearAnswersTest =
    initMode(PAPER)
      .then(beginLostEntryProbe)
      .then(observeForeignShares)
      .then(advanceTime(10))
      .then(closeLostEntryByForeignShares)
      .then(observeNoForeignShares)
      .then(advanceTime(60))
      .then(openPosition(Long, 1, SessRth, SchedBaseline, legAt100(Long, 100), SsrClear, true, RegKnownBull, false))
      .fail()

  // 24 h alone do not free the name.
  run negLiveBlockOpenWithoutLookupAt24hDeniedTest =
    entryLostAndClosedAt60s(LIVE)
      .then(advanceTime(86340))
      .then(openPosition(Long, 1, SessRth, SchedBaseline, legAt100(Long, 200), SsrClear, true, RegKnownBull, false))
      .fail()

  // Nor does a look-up without an answer.
  run negLiveBlockOpenAfterFailedLookupDeniedTest =
    entryLostAndClosedAt60s(LIVE)
      .then(advanceTime(86340))
      .then(releaseLiveBlockWithLookup(false))
      .then(openPosition(Long, 1, SessRth, SchedBaseline, legAt100(Long, 200), SsrClear, true, RegKnownBull, false))
      .fail()

  // Nor a clear one a second too early.
  run negLiveBlockPrematureReleaseBefore24hDeniedTest =
    entryLostAndClosedAt60s(LIVE)
      .then(advanceTime(86339))
      .then(releaseLiveBlockWithLookup(true))
      .fail()

  run negActiveSsrShortDeniedTest =
    initMode(PAPER)
      .then(openPosition(Short, 10, SessRth, SchedBaseline, legAt100(Short, 200), SsrActive, false, RegKnownCrash, false))
      .fail()

  run negUnknownLiveShortDeniedTest =
    initMode(LIVE)
      .then(openPosition(Short, 1, SessRth, SchedBaseline, legAt100(Short, 200), SsrUnknown, true, RegKnownCrash, false))
      .fail()

  run negPendingReverseActiveSsrDeniedTest =
    initMode(PAPER)
      .then(openPosition(Long, 10, SessRth, SchedBaseline, legAt100(Long, 200), SsrClear, true, RegKnownBull, false))
      .then(initiateClimaxFlatten)
      .then(advanceTime(60))
      .then(executePendingReverse(10, SessRth, SchedBaseline, legAt100(Short, 200), SsrActive, false))
      .fail()

  run negPendingReverseLiveUnknownSsrDeniedTest =
    initMode(LIVE)
      .then(openPosition(Long, 1, SessRth, SchedBaseline, legAt100(Long, 200), SsrClear, true, RegKnownBull, false))
      .then(initiateClimaxFlatten)
      .then(advanceTime(60))
      .then(executePendingReverse(1, SessRth, SchedBaseline, legAt100(Short, 200), SsrUnknown, true))
      .fail()

  run negPrematureSameSideReentryDeniedTest =
    initMode(SIM)
      .then(openPosition(Long, 5, SessRth, SchedBaseline, legAt100(Long, 200), SsrClear, true, RegKnownBull, false))
      .then(closePositionNormal(CauseStop))
      .then(advanceTime(59))
      .then(openPosition(Long, 5, SessRth, SchedBaseline, legAt100(Long, 200), SsrClear, true, RegKnownBull, false))
      .fail()

  run negPrematureOppositeReverseDeniedTest =
    initMode(PAPER)
      .then(openPosition(Long, 10, SessRth, SchedBaseline, legAt100(Long, 200), SsrClear, true, RegKnownBull, false))
      .then(initiateClimaxFlatten)
      .then(advanceTime(59))
      .then(executePendingReverse(10, SessRth, SchedBaseline, legAt100(Short, 200), SsrClear, true))
      .fail()

  run negExpiredPendingReverseDeniedTest =
    initMode(PAPER)
      .then(openPosition(Long, 10, SessRth, SchedBaseline, legAt100(Long, 200), SsrClear, true, RegKnownBull, false))
      .then(initiateClimaxFlatten)
      .then(advanceTime(301))
      .then(executePendingReverse(10, SessRth, SchedBaseline, legAt100(Short, 200), SsrClear, true))
      .fail()
}

// Fault injection: without the 10 s cap of #651 the protective exit is disabled at 10 s, and
// `noProtectiveDeadlock` is violated. `just spec` runs its tests; a simulation of it must fail.
module execution_parity_fault_deadlock {
  import execution_parity_core(PARTIAL_CAP_SECS = 9999).*

  invariant noProtectiveDeadlock = invNoProtectiveDeadlock

  run unboundedPartialWaitViolatesInvariantTest =
    initMode(PAPER)
      .then(openPosition(Long, 10, SessRth, SchedBaseline, legAt100(Long, 200), SsrClear, true, RegKnownBull, false))
      .then(startPartialSaleUncertain)
      .then(advanceTime(10))
      .expect(not(triggerProtectiveExitEnabled) and not(invNoProtectiveDeadlock))

  run unboundedPartialWaitDisablesExitTransitionTest =
    initMode(PAPER)
      .then(openPosition(Long, 10, SessRth, SchedBaseline, legAt100(Long, 200), SsrClear, true, RegKnownBull, false))
      .then(startPartialSaleUncertain)
      .then(advanceTime(10))
      .then(triggerProtectiveExit)
      .fail()
}
