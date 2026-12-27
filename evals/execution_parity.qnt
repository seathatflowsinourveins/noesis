// Unified auto-protected lossless trailing, climax reverse and auto re-entry: execution parity
// state machine (ADR-0007, ADR-0044, ADR-0045, ADR-0047, ADR-0063). Quint 0.35.0.
// Scenario tests replay fixed traces. Simulation samples bounded traces with the TypeScript
// backend (`just spec`). `quint verify` (Apalache) is never invoked.
//
// CODE REFERENCES
//   Unmarked references are to this repository's main. @654 is src/tier0_sota/live/
//   {execution,paper_farm}.py at the head of draft #654 (ff3cd1ca7209), @664 the same files at the
//   head of draft #664 (b88568d0cf56), @636 at the head of draft #636 (7d5dd722cb68).
//   Four parts model held drafts and not main: the lost entry (#652, #654), the lost partial sale
//   (#664, which replaces #651), the UNKNOWN SSR split (#636) and the inverse-fund alignment
//   (#649).
//   src/tier0_sota/risk.py
//     tick_size_for :126, quantize_rule_612 :132, _compute_capped_stop_ticks :58-123
//   src/tier0_sota/engine.py
//     session profiles :484-517, _hard_stop :933, DEFAULT_R_LOCK_TIERS :940,
//     compute_progressive_trailing_stop :960-1066 (break-even :1030-1035, leg risk and R multiple
//     :1036-1038, R-locks :1049-1057, trail :1058-1060, result :1066)
//   src/tier0_sota/live/execution.py
//     PENDING_REVERSE_TTL_SECS :765, RAPID_REENTRY_COOLDOWN_SECS :766,
//     OPPOSITE_SIDE_REVERSE_COOLDOWN_SECS :782, _lane_reentry_cooldown_secs :1049-1095
//     trailing reference price :3893-3898, used by the ratchet :8588, :8855-8866
//     decision_price of the ledger :26814 (paper_farm.py :9138-9143, :9185-9190)
//     cooldown gate in memory: is_rapid_reentry_ready_for_lane :20254-20285, its record
//     :20582-20604, Guard.is_exit_in_profit :3914, ordinary entries :26190-26200, empty after a
//     restart :23174
//     cooldown gate in the ledger :26368-26416 (row in profit = persisted stop strictly beyond the
//     decision price :26390-26399)
//     pending reverse: restart :20366-20419 and :20306-20360, cooldown :20940-20951 and
//     :21107-21113, target-side rows :21220-21228, route :20470-20478 and :21032-21075, SSR refusal
//     :21166-21175, ownership after the first send :21583-21591
//   src/tier0_sota/live/paper_farm.py: ALPACA_LANE_PROFILES :740-792, overnight short :8746
//   @654 execution.py: _give_up_entry :19438-19459, foreign shares :19531-19549, clock of a look-up
//     :19539, look-up schedule :19599-19610, unanswered read :19734-19737, first send
//     :22096-22104
//   @654 paper_farm.py: ORDER_ARRIVAL_SECS :862, LOST_ENTRY_BLOCK_SECS :864,
//     load_lost_orders :8459, lost_entry_blocks :8468, lost_order_blocks :8476
//   @664 paper_farm.py: lost_order :8498-8567, load_unsettled_sales :8693-8715, second look before
//     a sale is sent :8813-8820
//   @664 execution.py: the exit waits for a lost sale :9886-9899, exit under the lost id :10434
//
// WHAT THE LEG MODEL COVERS
//   Prices are integers in $0.0001 units, the unit of risk.py's own integer kernel.
//   `progressiveStop` reproduces compute_progressive_trailing_stop with its default arguments and
//   any `natr_pct` in whole basis points: Rule 612 rounding toward the entry, the strict "behind
//   the favorable extreme" test on every candidate, and the tier, which is reported even when its
//   lock could not be placed. A tier therefore says nothing about profit; only the stop does.
//   A leg has two prices. `entryTicks` is the trailing reference: the fill, or the anchor of an
//   adopted position. `decisionTicks` is the price the entry was decided at. The ratchet reads the
//   first one, the cooldown gate in the ledger the second one.
//
// ENVIRONMENT ASSUMPTIONS (each narrows what a result covers)
//   E1 one name, at most one leg of ours, one unresolved entry at a time; the lost entry never
//      held shares (`held` = 0 in @654), and the broker never lists it among the open orders.
//      Opposing legs cannot be expressed here, so no invariant claims to exclude them
//   E2 the ratchet runs at the print that made the favorable extreme, so "behind the market" and
//      "behind the favorable extreme" are the same test
//   E3 the wall clock and the monotonic clock advance together, in whole seconds
//   E4 a name that shows somebody else's shares takes no entry of ours
//   E5 no exit fills better than its stop, so the fill that Guard.is_exit_in_profit also reads
//      never turns an exit at tier 0 into a win
//   E6 the lane is an Alpaca lane, and a name that is sold short is easy to borrow
//   E7 a look-up gives any answer at any time. A broker that contradicts itself only adds traces
//
// NOT MODELLED (what it would change)
//   N1 breakeven_trigger_override and its half-R lock, the non-noise trail, catalyst multiplier,
//      breathing tiers, session break-even floor, dynamic profit stop: further candidates of the
//      live guard, each behind the same strict test; they can only tighten the stop
//   N2 a look-up that finds the entry: it leaves the lost-entry path
//   N3 a pass that defers its reads for lack of rate budget: it delays the next look-up
//   N4 the other name a reverse is rerouted to: only that it leaves this name is modelled
//   N5 look-ups after the name is free (@654 watches the id for up to 90 days)
//   N6 the IBKR overnight short, which has its own route (:21082-21092)
//   N7 a submission the broker refuses outright. It uses up a reverse as well (:21583-21591)
//   N8 while an exit waits for a lost sale: a fill of the stop that covers the other shares, and
//      the ladder's cancel of that stop, which @664 sends in the same runs as the cancel of a sale
//      still at work. The exit itself is one step

module execution_parity_core {
  // 10 in production (@664 ORDER_ARRIVAL_SECS); 9999 in the deadlock fault model
  const PARTIAL_CAP_SECS: int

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
  // What the last look-up said about a partial sale whose own answer was lost (@664 lost_order).
  type PartialState =
    | PartialNone
    | PartialUnanswered     // no look-up yet, or the last one got no answer
    | PartialNotFound       // a clear 404: it is not at the broker, and can still arrive
    | PartialWorking        // found, still at work
    | PartialEndedUnfilled  // found, over, nothing sold
    | PartialEndedFilled    // found, over, `sold` shares sold; the position does not show it yet
    | PartialShown          // ... and now the position does
  // LostOpen: the entry's row is open and unresolved. LostClosed: the row is closed, its id stays
  // on record and holds the name until enough clear answers are in.
  type LostPhase = LostNone | LostOpen | LostClosed

  // What a leg is opened with. Prices are in $0.0001 units.
  type LegPlan = { decisionTicks: int, entryTicks: int, initialStopTicks: int, natrBps: int }
  type EngineStop = { stopTicks: int, tier: int }
  // The last close of a leg of ours, as the cooldown gate reads it back from the ledger.
  type ExitRecord =
    { side: PosSide, decisionTicks: int, stopTicks: int, tier: int, cooldownSecs: int }
  // The cooldown the running process holds for the name: the last close only, gone at a restart.
  type RapidCooldown = { closedSide: PosSide, closedAt: int, eligibleAt: int }
  type LostSale = {
    state: PartialState,
    qty: int,             // shares in the sale: no stop covers them
    sold: int,            // of those, sold; known from PartialEndedFilled on
    lostAt: int,
    askedAt: int,         // UNSET until the first look-up
    cancelAsked: bool,
  }
  // Ghost: the last protective exit that went out, and what was known of the lost sale then.
  type ProtectiveExit = {
    state: PartialState, answerAge: int, whole: bool, waited: int, sold: int, exitQty: int,
    legQty: int,
  }
  type LostEntry = {
    phase: LostPhase,
    side: PosSide,
    sentAt: int,
    clear404s: int,
    nextPermittedLostEntryLookupAt: int,
    firstAskAt: int,              // UNSET until the first look-up went out
    clearAskedAt: List[int],      // ghost: when each look-up that got a clear answer went out
    foreignSharesSince: int,      // UNSET while the broker's positions show none
    closedAt: int,
    closedWithoutEvidence: bool,  // ghost, latched
  }
  // Ghost: the last entry sent to the broker, with the raw inputs of its admission.
  type SendRecord = {
    side: PosSide,                // Flat: nothing sent yet
    sentAt: int,
    acked: bool,
    viaReverse: bool,
    sess: SessionKind,
    ssr: SsrStatus,
    passiveAboveNbb: bool,
    ledgerFreeAt: int,            // end of the side's own cooldown in the ledger
    rowClosedAt: int,             // last close of a row on that side
    memory: RapidCooldown,
    queuedAt: int,                // of the reverse
    sameProcess: bool,            // no restart since the reverse was queued
  }

  pure val RAPID_REENTRY_COOLDOWN_SECS = 60          // baseline same-side
  pure val OPPOSITE_SIDE_REVERSE_COOLDOWN_SECS = 60  // opposite side, in memory
  pure val REVERSE_TARGET_ROW_SECS = 60              // target side, in the ledger (:21220-21224)
  pure val PENDING_REVERSE_TTL_SECS = 300            // pending reverse expiry
  pure val PARTIAL_DEADLINE_SECS = 10                // @664 a sale not at the broker can still arrive
  pure val LOST_ENTRY_404_THRESHOLD = 4              // @654 the fourth clear "not found" gives up
  pure val LOST_NAME_CLEAR_ANSWERS = 2               // @654 lost_order_blocks: looks < 2 blocks
  pure val ORDER_ARRIVAL_SECS = 10                   // @654
  pure val LIVE_BLOCK_24H_SECS = 86400               // @654 from the send time
  pure val MAX_LOCK_TIER = 4                         // ADR-0007
  pure val LIVE_E2E_MAX_QTY = 1                      // ADR-0045 Stage E2E

  pure val UNSET = -1
  pure val BPS = 10000
  pure val USD_1 = 10000                             // $1.00, the Rule 612 boundary
  pure val USD_100 = 1000000
  pure val PCT_SCALE = 100000000                     // 1e-8, exact for every trail percentage

  pure val NO_LEG: LegPlan = { decisionTicks: 0, entryTicks: 0, initialStopTicks: 0, natrBps: 0 }
  pure val NO_EXIT: ExitRecord =
    { side: Flat, decisionTicks: 0, stopTicks: 0, tier: 0, cooldownSecs: 0 }
  pure val NO_MEMORY: RapidCooldown = { closedSide: Flat, closedAt: 0, eligibleAt: 0 }
  pure val NO_SALE: LostSale =
    { state: PartialNone, qty: 0, sold: 0, lostAt: 0, askedAt: UNSET, cancelAsked: false }
  pure val NO_PROTECTIVE_EXIT: ProtectiveExit = {
    state: PartialNone, answerAge: 0, whole: false, waited: 0, sold: 0, exitQty: 0, legQty: 0,
  }
  pure val NO_LOST_ENTRY: LostEntry = {
    phase: LostNone,
    side: Flat,
    sentAt: 0,
    clear404s: 0,
    nextPermittedLostEntryLookupAt: 0,
    firstAskAt: UNSET,
    clearAskedAt: [],
    foreignSharesSince: UNSET,
    closedAt: 0,
    closedWithoutEvidence: false,
  }
  pure val NO_SEND: SendRecord = {
    side: Flat,
    sentAt: 0,
    acked: true,
    viaReverse: false,
    sess: SessRth,
    ssr: SsrClear,
    passiveAboveNbb: false,
    ledgerFreeAt: 0,
    rowClosedAt: UNSET,
    memory: NO_MEMORY,
    queuedAt: 0,
    sameProcess: true,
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
      plan.decisionTicks > 0,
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

  // row_in_profit of the ledger gate: the persisted stop strictly beyond the decision price. A stop
  // at that price is a losing exit after fees, and the gate counts it as one.
  pure def exitInProfit(side: PosSide, decision: int, stop: int): bool =
    side != Flat and behind(side, decision, stop)

  // The outcome the ledger gate sees. It follows from the executable stop and the cause. Neither
  // the lock tier nor the trailing reference is an input.
  pure def exitOutcome(side: PosSide, decision: int, stop: int, cause: ExitCause): ExitOutcome =
    if (cause == CauseAdverseCut or not(exitInProfit(side, decision, stop))) ExitLoss
    else if (cause == CauseFastSell) ExitFastSell
    else ExitWinner

  // The outcome the gate in memory sees (Guard.is_exit_in_profit). Any tier counts as a win there,
  // also one whose lock could not be placed. At tier 0 the stop is still behind the reference.
  pure def rapidExitOutcome(tier: int, cause: ExitCause): ExitOutcome =
    if (cause == CauseAdverseCut or tier < 1) ExitLoss
    else if (cause == CauseFastSell) ExitFastSell
    else ExitWinner

  // A plan with the initial stop `riskBps` from the entry, rounded for the broker, and filled at
  // the price it was decided at.
  pure def planAt(side: PosSide, entry: int, riskBps: int, natrBps: int): LegPlan = {
    decisionTicks: entry,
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

  // @654 (10, 20, 30, 60)[min(looks, 3)]: the wait after a clear answer that follows `looks` clear
  // ones. It counts from the start of the look-up that got the answer, never from the send time.
  pure def waitAfterClear404(looks: int): int =
    if (looks <= 0) 10 else if (looks == 1) 20 else if (looks == 2) 30 else 60

  // Stated apart from the schedule above: each look-up that got a clear answer went out 10, 20 and
  // 30 s or more after the one before it. The sum alone would let a late third one pull the fourth
  // forward.
  pure def clearLookupsAreSpaced(askedAt: List[int]): bool = {
    pure val leastGaps = [10, 20, 30]
    and {
      askedAt.length() <= LOST_ENTRY_404_THRESHOLD,
      1.to(askedAt.length() - 1).forall(ix =>
        askedAt[ix] - askedAt[ix - 1] >= leastGaps[ix - 1]),
    }
  }

  // ---------- Lost partial sale (@664 lost_order) ----------

  // Whether the exit may be sent on this evidence. Time alone releases nothing: without an answer
  // it never goes. A sale that is not at the broker can still arrive for `cap` seconds, unless it
  // was the full end-of-day sale, which is this exit. One that is still at work has to end first,
  // and one that sold shares has to show in the position.
  pure def saleReleasesExit(state: PartialState, whole: bool, waited: int, cap: int): bool = or {
    state == PartialNotFound and (whole or waited >= cap),
    state == PartialEndedUnfilled,
    state == PartialShown,
  }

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

  // Whether a pending reverse goes out in the name that was closed. A SHORT under an active SSR, or
  // overnight on an Alpaca lane, becomes a LONG in an inverse fund instead (:20470-20478), however
  // passive its price would be. That fund is another name, so this name sees no entry.
  pure def reverseStaysInThisName(target: PosSide, sess: SessionKind, s: SsrStatus): bool =
    target == Long or (target == Short and sess != SessOvernight and s != SsrActive)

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

  // #640 (ADR-0044) restart policy for a reverse that has not been sent: PAPER restores it unless it
  // is too old, LIVE retires it. A sent one belongs to the entry journal and is not pending.
  pure def restartReversePhase(m: Mode, phase: RevPhase, age: int): RevPhase =
    if (m == LIVE or age < 0 or age > PENDING_REVERSE_TTL_SECS) RevNone else phase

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
  // The decision price against the reference: equal, a cent or 5 % to either side. The larger
  // distance stands for an adopted position, whose reference is not what was paid.
  pure val SAMPLE_DECISION_OFFSETS: Set[(int, int)] =
    Set((0, 0), (100, 0), (-100, 0), (0, 500), (0, -500))
  pure def decidedAt(plan: LegPlan, offset: (int, int)): LegPlan = {
    ...plan, decisionTicks: plan.entryTicks + offset._1 + plan.entryTicks * offset._2 / BPS,
  }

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
      behind(side, plan.entryTicks, here.stopTicks) implies here.tier >= 1,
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
  // The stop kernel takes no mode, so it is shared by construction. These are constants, so a test
  // evaluates them once. What a running trace has to keep is in `invEverySendWasAdmitted`.
  pure val checkModeProjectedKernelParity: bool = and {
    LANES.forall(ln => and {
      laneReentryCooldownSecs(ln, ExitFastSell) <= laneReentryCooldownSecs(ln, ExitWinner),
      laneReentryCooldownSecs(ln, ExitWinner) <= laneReentryCooldownSecs(ln, ExitLoss),
      laneReentryCooldownSecs(ln, ExitFastSell) > 0,
      laneReentryCooldownSecs(ln, ExitLoss) <= REVERSE_TARGET_ROW_SECS,
    }),
    tuples(MODES, BOOLS).forall(((m, passive)) => and {
      ssrAllowsShortIncrease(m, SsrClear, passive),
      ssrAllowsShortIncrease(m, SsrActive, passive) == passive,
      ssrAllowsShortIncrease(m, SsrUnknown, passive) == (m != LIVE and passive),
    }),
    projectModeQty(SIM, 10) == projectModeQty(PAPER, 10),
    projectModeQty(LIVE, 10) == LIVE_E2E_MAX_QTY,
    restartReversePhase(PAPER, RevFlatReady, 300) == RevFlatReady,
    restartReversePhase(PAPER, RevFlatReady, 301) == RevNone,
    restartReversePhase(LIVE, RevFlatReady, 1) == RevNone,
  }

  // Literal D_SIM == D_PAPER == D_LIVE is false under the intended fail-closed differences.
  pure val checkLiteralI6CounterexampleWitness: bool = and {
    projectModeQty(PAPER, 10) != projectModeQty(LIVE, 10),
    ssrAllowsShortIncrease(PAPER, SsrUnknown, true) != ssrAllowsShortIncrease(LIVE, SsrUnknown, true),
    restartReversePhase(PAPER, RevFlatReady, 1) != restartReversePhase(LIVE, RevFlatReady, 1),
  }

  // ---------- State ----------

  var mode: Mode
  var lane: LaneProfile
  var now: int
  var epoch: int
  var watermark: int
  var highestScan: int         // ghost: the highest scan generation taken so far
  // leg
  var posSide: PosSide
  var posQty: int
  var protectedQty: int        // shares under the resting stop
  var posSession: SessionKind
  var posSchedule: TrailSchedule
  var legPlan: LegPlan
  var favorableTicks: int
  var lockTier: int
  var stopTicks: int
  var tightestStopTicks: int   // ghost: the tightest stop this leg has had
  var openedViaReverse: bool
  // pending reverse
  var revPhase: RevPhase
  var revClaimed: bool         // the entry journal has the last reverse: it was sent
  var revEpoch: int
  var revTargetSide: PosSide
  var revEnqueuedAt: int
  // cooldowns: the first six are in the ledger and outlive a restart, `memory` does not
  var lastFlatAt: int
  var longCooldownUntil: int
  var shortCooldownUntil: int
  var longRowClosedAt: int     // UNSET until a row on that side closed; a lost entry's counts
  var shortRowClosedAt: int
  var lastExit: ExitRecord
  var memory: RapidCooldown
  // partial sale of unknown outcome while a protective exit is due
  var sale: LostSale
  var lastProtectiveExit: ProtectiveExit
  // entries sent and lost
  var lastSend: SendRecord
  var lost: LostEntry
  var liveBlockActive: bool
  var liveBlockUntil: int

  val sessionCapBps = sessionInitialRiskBps(posSession, posSchedule)
  val legRiskBps = -signedGainBps(posSide, legPlan.entryTicks, legPlan.initialStopTicks)
  val favGainBps = signedGainBps(posSide, legPlan.entryTicks, favorableTicks)
  val stopFloorBps = signedGainBps(posSide, legPlan.entryTicks, stopTicks)
  // Neither under the stop nor in a sale of unknown outcome.
  val unprotectedShares = maxInt(0, posQty - protectedQty - sale.qty)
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

  val protectiveDue = sale.state != PartialNone
  val saleIsWhole = sale.qty == posQty
  // The ladder looks the sale up at every run, so a "not found" or "at work" of an earlier second
  // releases nothing now. An order that has ended stays ended.
  val saleAnswerIsCurrent =
    Set(PartialEndedUnfilled, PartialShown).contains(sale.state) or sale.askedAt == now

  // Exact enabledness of `triggerProtectiveExit` and `cancelWorkingSale`, so that
  // `invNoProtectiveDeadlock` does not depend on a probe action.
  val triggerProtectiveExitEnabled = and {
    posSide != Flat,
    posQty > 0,
    protectiveDue,
    saleAnswerIsCurrent,
    saleReleasesExit(sale.state, saleIsWhole, now - sale.lostAt, PARTIAL_CAP_SECS),
  }
  val cancelWorkingSaleEnabled = and {
    sale.state == PartialWorking,
    saleAnswerIsCurrent,
    not(sale.cancelAsked),
    now - sale.lostAt >= PARTIAL_CAP_SECS,
  }

  def ledgerCooldownUntil(side: PosSide): int =
    if (side == Long) longCooldownUntil else shortCooldownUntil
  def rowClosedAt(side: PosSide): int =
    if (side == Long) longRowClosedAt else shortRowClosedAt

  // is_rapid_reentry_ready_for_lane. A process that has no record of a close holds nothing back.
  def rapidCooldownAllows(side: PosSide, oppositeSecs: int): bool =
    if (memory.closedSide == Flat) true
    else if (memory.closedSide == side) now >= memory.eligibleAt
    else now - memory.closedAt >= oppositeSecs

  // An ordinary re-entry passes both cooldown gates.
  def reentryCooldownOver(side: PosSide): bool =
    rapidCooldownAllows(side, 0) and now >= ledgerCooldownUntil(side)

  // A pending reverse waits 60 s for the opposite side only while the process that closed the leg
  // still runs. After a restart the ledger is asked about the target side alone.
  val pendingReverseIsDue = and {
    revPhase == RevFlatReady,
    now - revEnqueuedAt >= 0,
    now - revEnqueuedAt <= PENDING_REVERSE_TTL_SECS,
    rapidCooldownAllows(revTargetSide, OPPOSITE_SIDE_REVERSE_COOLDOWN_SECS),
  }
  def targetSideRowsAllow(side: PosSide): bool =
    rowClosedAt(side) == UNSET or now - rowClosedAt(side) >= REVERSE_TARGET_ROW_SECS

  // Overnight no Alpaca lane sells short (paper_farm.py:8746).
  def shortSaleRulesAllow(
    side: PosSide, sess: SessionKind, ssrSt: SsrStatus, passiveOk: bool
  ): bool = side == Short implies and {
    sess != SessOvernight,
    ssrAllowsShortIncrease(mode, ssrSt, passiveOk),
  }

  // What every entry has to pass before it is sent, whatever becomes of the answer.
  def entryCanGo(
    side: PosSide, qty: int, sess: SessionKind, sched: TrailSchedule, plan: LegPlan,
    ssrSt: SsrStatus, passiveOk: bool
  ): bool = and {
    posSide == Flat,
    posQty == 0,
    side != Flat,
    qty >= 1,
    not(nameUnavailable),
    not(protectiveDue),
    shortSaleRulesAllow(side, sess, ssrSt, passiveOk),
    feasiblePlan(side, plan, sessionInitialRiskBps(sess, sched)),
  }

  // ---------- Frames: what an action leaves unchanged ----------

  action keepScope: bool = all {
    mode' = mode, lane' = lane, watermark' = watermark, highestScan' = highestScan,
  }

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
    openedViaReverse' = openedViaReverse,
  }

  action keepReverse: bool = all {
    revPhase' = revPhase,
    revClaimed' = revClaimed,
    revEpoch' = revEpoch,
    revTargetSide' = revTargetSide,
    revEnqueuedAt' = revEnqueuedAt,
  }

  // No reverse is pending any more. `claimed`: because it was sent.
  action endReverse(claimed: bool): bool = all {
    revPhase' = RevNone,
    revClaimed' = claimed,
    revEpoch' = revEpoch,
    revTargetSide' = Flat,
    revEnqueuedAt' = 0,
  }

  action keepLedgerCooldowns: bool = all {
    lastFlatAt' = lastFlatAt,
    longCooldownUntil' = longCooldownUntil,
    shortCooldownUntil' = shortCooldownUntil,
    longRowClosedAt' = longRowClosedAt,
    shortRowClosedAt' = shortRowClosedAt,
    lastExit' = lastExit,
  }

  action keepCooldowns: bool = all { keepLedgerCooldowns, memory' = memory }

  action keepPartial: bool = all { sale' = sale, lastProtectiveExit' = lastProtectiveExit }

  action keepLiveBlock: bool = all {
    liveBlockActive' = liveBlockActive, liveBlockUntil' = liveBlockUntil,
  }

  action keepLostEntry: bool = all { lost' = lost, lastSend' = lastSend, keepLiveBlock }

  // ---------- Initial state, clock and scan ----------

  action initConfig(m: Mode, ln: LaneProfile): bool = all {
    mode' = m,
    lane' = ln,
    now' = 0,
    epoch' = 1,
    watermark' = 0,
    highestScan' = 0,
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
    openedViaReverse' = false,
    revPhase' = RevNone,
    revClaimed' = false,
    revEpoch' = 0,
    revTargetSide' = Flat,
    revEnqueuedAt' = 0,
    lastFlatAt' = 0,
    longCooldownUntil' = 0,
    shortCooldownUntil' = 0,
    longRowClosedAt' = UNSET,
    shortRowClosedAt' = UNSET,
    lastExit' = NO_EXIT,
    memory' = NO_MEMORY,
    sale' = NO_SALE,
    lastProtectiveExit' = NO_PROTECTIVE_EXIT,
    lastSend' = NO_SEND,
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

  // Only a newer scan generation is taken.
  action observeScan(g: int): bool = all {
    g > watermark,
    watermark' = g,
    highestScan' = maxInt(highestScan, g),
    mode' = mode, lane' = lane, now' = now, epoch' = epoch,
    keepLeg, keepReverse, keepCooldowns, keepPartial, keepLostEntry,
  }

  // ---------- Entries ----------

  // One entry goes out. Answered, it is a leg that its initial stop covers in full from the first
  // share. If the answer is lost, the row stays open and unresolved, and no leg is known. Every
  // guard comes before the send, so a lost answer opens no way around one.
  action sendEntry(
    side: PosSide, qty: int, sess: SessionKind, sched: TrailSchedule, plan: LegPlan,
    ssrSt: SsrStatus, passiveOk: bool, viaRev: bool, acked: bool
  ): bool = all {
    entryCanGo(side, qty, sess, sched, plan, ssrSt, passiveOk),
    lastSend' = {
      side: side,
      sentAt: now,
      acked: acked,
      viaReverse: viaRev,
      sess: sess,
      ssr: ssrSt,
      passiveAboveNbb: passiveOk,
      ledgerFreeAt: ledgerCooldownUntil(side),
      rowClosedAt: rowClosedAt(side),
      memory: memory,
      queuedAt: revEnqueuedAt,
      sameProcess: epoch == revEpoch,
    },
    if (acked) all {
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
      openedViaReverse' = viaRev,
      lost' = lost,
    } else all {
      keepLeg,
      lost' = {
        ...NO_LOST_ENTRY,
        phase: LostOpen,
        side: side,
        sentAt: now,
        nextPermittedLostEntryLookupAt: now,   // the first look-up is due at once
        closedWithoutEvidence: lost.closedWithoutEvidence,
      },
    },
    now' = now, epoch' = epoch,
    keepScope, keepCooldowns, keepPartial, keepLiveBlock,
  }

  action submitPosition(
    side: PosSide, rawQty: int, sess: SessionKind, sched: TrailSchedule, plan: LegPlan,
    ssrSt: SsrStatus, passiveOk: bool, reg: Regime, inverseFund: bool, acked: bool
  ): bool = all {
    revPhase != RevFlatReady,
    reentryCooldownOver(side),
    regimeAllowsEntry(side, reg, inverseFund),
    sendEntry(side, projectModeQty(mode, rawQty), sess, sched, plan, ssrSt, passiveOk, false, acked),
    endReverse(false),
  }

  action openPosition(
    side: PosSide, rawQty: int, sess: SessionKind, sched: TrailSchedule, plan: LegPlan,
    ssrSt: SsrStatus, passiveOk: bool, reg: Regime, inverseFund: bool
  ): bool =
    submitPosition(side, rawQty, sess, sched, plan, ssrSt, passiveOk, reg, inverseFund, true)

  // The opposite leg, only after the confirmed flat. The reverse is used up by the first send,
  // also when its answer is lost: from then on the entry journal has it (:21583-21591).
  action submitPendingReverse(
    rawQty: int, sess: SessionKind, sched: TrailSchedule, plan: LegPlan,
    ssrSt: SsrStatus, passiveOk: bool, acked: bool
  ): bool = all {
    pendingReverseIsDue,
    reverseStaysInThisName(revTargetSide, sess, ssrSt),
    targetSideRowsAllow(revTargetSide),
    sendEntry(
      revTargetSide, projectModeQty(mode, rawQty), sess, sched, plan, ssrSt, passiveOk, true, acked
    ),
    endReverse(true),
  }

  action executePendingReverse(
    rawQty: int, sess: SessionKind, sched: TrailSchedule, plan: LegPlan,
    ssrSt: SsrStatus, passiveOk: bool
  ): bool = submitPendingReverse(rawQty, sess, sched, plan, ssrSt, passiveOk, true)

  // The route leads to an inverse fund. The reverse goes on under that name and never returns.
  action reroutePendingReverse(sess: SessionKind, ssrSt: SsrStatus): bool = all {
    pendingReverseIsDue,
    not(reverseStaysInThisName(revTargetSide, sess, ssrSt)),
    endReverse(false),
    now' = now, epoch' = epoch,
    keepScope, keepLeg, keepCooldowns, keepPartial, keepLostEntry,
  }

  action expirePendingReverse: bool = all {
    revPhase == RevFlatReady,
    now - revEnqueuedAt > PENDING_REVERSE_TTL_SECS,
    endReverse(false),
    now' = now, epoch' = epoch,
    keepScope, keepLeg, keepCooldowns, keepPartial, keepLostEntry,
  }

  // ---------- Leg ----------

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
    openedViaReverse' = openedViaReverse,
    now' = now, epoch' = epoch,
    keepScope, keepReverse, keepCooldowns, keepPartial, keepLostEntry,
  }

  // ADR-0007 ratchet: the engine's stop and tier for the favorable extreme, from the trailing
  // reference. The tier is latched even when no candidate could be placed, exactly as
  // Guard.lock_tier is. A leg whose exit is due does not trail any more.
  action ratchetTrailingTier(nextTier: int): bool = {
    val engine =
      progressiveStop(posSide, posSession, posSchedule, legPlan, favorableTicks, stopTicks)
    all {
      posSide != Flat,
      posQty > 0,
      not(protectiveDue),
      nextTier == engine.tier,
      nextTier > lockTier or behind(posSide, stopTicks, engine.stopTicks),
      lockTier' = nextTier,
      stopTicks' = engine.stopTicks,
      tightestStopTicks' = better(posSide, tightestStopTicks, engine.stopTicks),
      protectedQty' = posQty,
      posSide' = posSide, posQty' = posQty, posSession' = posSession,
      posSchedule' = posSchedule, legPlan' = legPlan, favorableTicks' = favorableTicks,
      openedViaReverse' = openedViaReverse,
      now' = now, epoch' = epoch,
      keepScope, keepReverse, keepCooldowns, keepPartial, keepLostEntry,
    }
  }

  // Flat. The ledger keeps the closed side's cooldown by the executable stop against the decision
  // price, beside the other side's. The process keeps this close alone, by the tier.
  action flattenLeg(cause: ExitCause): bool = {
    val cd = laneReentryCooldownSecs(
      lane, exitOutcome(posSide, legPlan.decisionTicks, stopTicks, cause)
    )
    val rapidCd = laneReentryCooldownSecs(lane, rapidExitOutcome(lockTier, cause))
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
      openedViaReverse' = false,
      lastFlatAt' = now,
      longCooldownUntil' =
        if (posSide == Long) maxInt(longCooldownUntil, now + cd) else longCooldownUntil,
      shortCooldownUntil' =
        if (posSide == Short) maxInt(shortCooldownUntil, now + cd) else shortCooldownUntil,
      longRowClosedAt' = if (posSide == Long) now else longRowClosedAt,
      shortRowClosedAt' = if (posSide == Short) now else shortRowClosedAt,
      lastExit' = {
        side: posSide, decisionTicks: legPlan.decisionTicks, stopTicks: stopTicks,
        tier: lockTier, cooldownSecs: cd,
      },
      memory' = { closedSide: posSide, closedAt: now, eligibleAt: now + rapidCd },
      now' = now, epoch' = epoch,
      keepScope, keepLostEntry,
    }
  }

  // ADR-0007 flatten-first climax reverse: flat first, then the opposite side is queued. A leg
  // that was itself opened by a reverse can climax-flatten again.
  action initiateClimaxFlatten: bool = all {
    unprotectedShares == 0,
    not(protectiveDue),
    revPhase == RevNone,
    flattenLeg(CauseStop),
    keepPartial,
    revPhase' = RevFlatReady,
    revClaimed' = false,
    revEpoch' = epoch,
    revTargetSide' = if (posSide == Long) Short else Long,
    revEnqueuedAt' = now,
  }

  // Stop, fast-sell gain protection or adverse cut. The caller names the cause, never the outcome.
  action closePositionNormal(cause: ExitCause): bool = all {
    not(protectiveDue),
    flattenLeg(cause),
    keepPartial,
    keepReverse,
  }

  // ---------- Lost partial sale (@664) ----------

  // A sale of `qty` shares got no answer, and a protective exit is due. The stop was cut down to
  // the other shares first, so the shares in the sale have none. The sale of the whole leg is the
  // full end-of-day one, which exists in regular hours only.
  action startPartialSale(qty: int): bool = all {
    posSide != Flat,
    not(protectiveDue),
    qty >= 1,
    qty <= posQty,
    qty == posQty implies posSession == SessRth,
    sale' = { ...NO_SALE, state: PartialUnanswered, qty: qty, lostAt: now },
    lastProtectiveExit' = lastProtectiveExit,
    protectedQty' = posQty - qty,
    posSide' = posSide, posQty' = posQty, posSession' = posSession,
    posSchedule' = posSchedule, legPlan' = legPlan, favorableTicks' = favorableTicks,
    lockTier' = lockTier, stopTicks' = stopTicks, tightestStopTicks' = tightestStopTicks,
    openedViaReverse' = openedViaReverse,
    now' = now, epoch' = epoch,
    keepScope, keepReverse, keepCooldowns, keepLostEntry,
  }

  // One look-up of the sale under its own id. `sold` only for one that ended with a fill.
  action observePartialSale(answer: PartialState, sold: int): bool = all {
    Set(PartialUnanswered, PartialNotFound, PartialWorking).contains(sale.state),
    not(Set(PartialNone, PartialShown).contains(answer)),
    if (answer == PartialEndedFilled) sold >= 1 and sold <= sale.qty else sold == 0,
    sale' = { ...sale, state: answer, sold: sold, askedAt: now },
    lastProtectiveExit' = lastProtectiveExit,
    now' = now, epoch' = epoch,
    keepScope, keepLeg, keepReverse, keepCooldowns, keepLostEntry,
  }

  // The position has caught up with what the sale sold (_shows_sale).
  action observeSaleInPosition: bool = all {
    sale.state == PartialEndedFilled,
    sale' = { ...sale, state: PartialShown },
    lastProtectiveExit' = lastProtectiveExit,
    now' = now, epoch' = epoch,
    keepScope, keepLeg, keepReverse, keepCooldowns, keepLostEntry,
  }

  // A sale still at work after 10 s holds back the next sale, not its own cancel.
  action cancelWorkingSale: bool = all {
    cancelWorkingSaleEnabled,
    sale' = { ...sale, cancelAsked: true },
    lastProtectiveExit' = lastProtectiveExit,
    now' = now, epoch' = epoch,
    keepScope, keepLeg, keepReverse, keepCooldowns, keepLostEntry,
  }

  // The exit sells what the broker still holds: the leg without what the lost sale sold.
  action triggerProtectiveExit: bool = all {
    triggerProtectiveExitEnabled,
    flattenLeg(CauseStop),
    lastProtectiveExit' = {
      state: sale.state, answerAge: now - sale.askedAt, whole: saleIsWhole,
      waited: now - sale.lostAt, sold: sale.sold, exitQty: posQty - sale.sold, legQty: posQty,
    },
    sale' = NO_SALE,
    keepReverse,
  }

  // ---------- Restart ----------

  // #640 (ADR-0044) for the reverse. The cooldown record in memory is gone in every mode, and
  // nothing rebuilds it (:23174, :20366-20419). @654 for a lost entry: the look-ups of an open row
  // live in memory and begin anew; a closed row's id comes back from the ledger with one answer
  // counted. @664 for a lost sale: its id comes back from the ledger, its 10 s start again.
  action restartProcess: bool = {
    val nextRev = restartReversePhase(mode, revPhase, now - revEnqueuedAt)
    all {
      epoch' = epoch + 1,
      revPhase' = nextRev,
      revClaimed' = revClaimed,
      revEpoch' = revEpoch,
      revTargetSide' = if (nextRev == RevNone) Flat else revTargetSide,
      revEnqueuedAt' = if (nextRev == RevNone) 0 else revEnqueuedAt,
      memory' = NO_MEMORY,
      sale' =
        if (Set(PartialNone, PartialEndedUnfilled).contains(sale.state)) sale
        else { ...NO_SALE, state: PartialUnanswered, qty: sale.qty, lostAt: now },
      lastProtectiveExit' = lastProtectiveExit,
      lost' =
        if (lost.phase == LostOpen) {
          ...lost,
          clear404s: 0,
          nextPermittedLostEntryLookupAt: now,
          firstAskAt: UNSET,
          clearAskedAt: [],
          foreignSharesSince: UNSET,
        } else if (lost.phase == LostClosed) {
          ...lost,
          clear404s: 1,
          nextPermittedLostEntryLookupAt: lost.closedAt + ORDER_ARRIVAL_SECS,
        } else lost,
      lastSend' = lastSend,
      now' = now,
      keepScope, keepLeg, keepLedgerCooldowns, keepLiveBlock,
    }
  }

  // ---------- Lost entry (@654) ----------

  // Everything but the lost entry, its LIVE block and the clock stays.
  action keepAllButLostEntryAndClock: bool = all {
    epoch' = epoch, lastSend' = lastSend,
    keepScope, keepLeg, keepReverse, keepCooldowns, keepPartial,
  }
  action keepAllButLostEntry: bool = all { now' = now, keepAllButLostEntryAndClock }

  // A clear "not found" that arrives `tookSecs` after the look-up went out. @654 reads the clock
  // before the request (:19539), so the next look-up is measured from the start of this one: not
  // from its answer, and not from the send time of the entry.
  action observeLostEntry404After(tookSecs: int): bool = all {
    lostEntryActive,
    tookSecs >= 0,
    lost.clear404s < LOST_ENTRY_404_THRESHOLD,
    now >= lost.nextPermittedLostEntryLookupAt,
    lost' = {
      ...lost,
      clear404s: lost.clear404s + 1,
      nextPermittedLostEntryLookupAt: now + waitAfterClear404(lost.clear404s),
      firstAskAt: if (lost.firstAskAt == UNSET) now else lost.firstAskAt,
      clearAskedAt: lost.clearAskedAt.append(now),
    },
    now' = now + tookSecs,
    keepLiveBlock,
    keepAllButLostEntryAndClock,
  }
  action observeLostEntry404: bool = observeLostEntry404After(0)

  // A look-up without an answer (time-out, 5xx). It is rescheduled and counts for nothing.
  action observeLostEntryUnansweredAfter(tookSecs: int): bool = {
    val first = if (lost.firstAskAt == UNSET) now else lost.firstAskAt
    all {
      lostEntryActive,
      tookSecs >= 0,
      lost.clear404s < LOST_ENTRY_404_THRESHOLD,
      now >= lost.nextPermittedLostEntryLookupAt,
      lost' = {
        ...lost,
        nextPermittedLostEntryLookupAt: now + minInt(now - first, ORDER_ARRIVAL_SECS),
        firstAskAt: first,
      },
      now' = now + tookSecs,
      keepLiveBlock,
      keepAllButLostEntryAndClock,
    }
  }
  action observeLostEntryUnanswered: bool = observeLostEntryUnansweredAfter(0)

  // The broker's positions begin to show shares that cannot be this entry's.
  action observeForeignShares: bool = all {
    lostEntryActive,
    lost.foreignSharesSince == UNSET,
    lost' = { ...lost, foreignSharesSince: now },
    keepLiveBlock,
    keepAllButLostEntry,
  }

  // They no longer show them: the evidence is void and its clock starts again.
  action observeNoForeignShares: bool = all {
    lost.foreignSharesSince != UNSET,
    lost' = { ...lost, foreignSharesSince: UNSET },
    keepLiveBlock,
    keepAllButLostEntry,
  }

  // @654 _give_up_entry, the only way out of LostOpen. LIVE blocks the name for 24 h from the send
  // time. The row is closed now, which the target-side gate of a reverse sees. The ordinary gate
  // skips it: its close cause is a refused entry. The ghost records whether the broker's answers
  // support the closure.
  action giveUpLostEntry: bool = {
    val backedBy404s =
      lost.clearAskedAt.length() == LOST_ENTRY_404_THRESHOLD
      and clearLookupsAreSpaced(lost.clearAskedAt)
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
      longRowClosedAt' = if (lost.side == Long) now else longRowClosedAt,
      shortRowClosedAt' = if (lost.side == Short) now else shortRowClosedAt,
      lastFlatAt' = lastFlatAt,
      longCooldownUntil' = longCooldownUntil,
      shortCooldownUntil' = shortCooldownUntil,
      lastExit' = lastExit,
      memory' = memory,
      lastSend' = lastSend,
      now' = now, epoch' = epoch,
      keepScope, keepLeg, keepReverse, keepPartial,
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
    keepLiveBlock,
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

  // The simulator tries every combination of the later draws before it gives a refused one up. So a
  // guard that needs no choice comes first, and each choice is tested before the next one is drawn.
  // The actions keep their own guards; what they refuse is replayed by the negative tests.
  action openAny: bool = all {
    posSide == Flat,
    revPhase == RevNone,
    not(nameUnavailable),
    {
      nondet side = oneOf(SIDES)
      nondet reg = oneOf(Set(RegKnownBull, RegKnownCrash, RegUnknown))
      nondet inv = oneOf(BOOLS)
      all {
        reentryCooldownOver(side),
        regimeAllowsEntry(side, reg, inv),
        {
          nondet sess = oneOf(SESSIONS)
          nondet ssrSt = oneOf(SSR_STATES)
          nondet passiveOk = oneOf(BOOLS)
          all {
            shortSaleRulesAllow(side, sess, ssrSt, passiveOk),
            {
              nondet sched = oneOf(SCHEDULES)
              nondet entry = oneOf(SAMPLE_ENTRIES)
              nondet risk = oneOf(Set(50, 100, sessionInitialRiskBps(sess, sched)))
              all {
                feasiblePlan(
                  side, planAt(side, entry, risk, 0), sessionInitialRiskBps(sess, sched)
                ),
                {
                  nondet qty = oneOf(Set(1, 10))
                  nondet natr = oneOf(SAMPLE_NATR_BPS)
                  nondet offset = oneOf(SAMPLE_DECISION_OFFSETS)
                  nondet answer = oneOf(ANSWER_DRAWS)
                  submitPosition(
                    side, qty, sess, sched, decidedAt(planAt(side, entry, risk, natr), offset),
                    ssrSt, passiveOk, reg, inv, answer != 1
                  )
                },
              }
            },
          }
        },
      }
    },
  }

  // One answer in four is lost. With one in two, few traces hold a leg for long.
  pure val ANSWER_DRAWS: Set[int] = 1.to(4)

  // Fixed entries that are tried in every state, so that the guards of the actions refuse some of
  // them here as well. The LONG is the $1.00 one with its stop a tick away, too rare for `openAny`.
  action attemptEntry: bool = {
    nondet answer = oneOf(ANSWER_DRAWS)
    val acked = answer != 1
    any {
      submitPosition(
        Long, 10, SessRth, SchedBaseline, planAt(Long, USD_1, 100, 0), SsrClear, true,
        RegKnownBull, false, acked
      ),
      submitPosition(
        Short, 10, SessRth, SchedBaseline, legAt100(Short, 100), SsrClear, true,
        RegKnownCrash, false, acked
      ),
      submitPendingReverse(
        1, SessRth, SchedBaseline, legAt100(revTargetSide, 100), SsrClear, true, acked
      ),
    }
  }

  action reverseAny: bool = all {
    posSide == Flat,
    pendingReverseIsDue,
    {
      nondet sess = oneOf(SESSIONS)
      nondet ssrSt = oneOf(SSR_STATES)
      nondet passiveOk = oneOf(BOOLS)
      if (not(reverseStaysInThisName(revTargetSide, sess, ssrSt)))
        reroutePendingReverse(sess, ssrSt)
      else all {
        not(nameUnavailable),
        targetSideRowsAllow(revTargetSide),
        shortSaleRulesAllow(revTargetSide, sess, ssrSt, passiveOk),
        {
          nondet sched = oneOf(SCHEDULES)
          nondet entry = oneOf(SAMPLE_ENTRIES)
          nondet risk = oneOf(Set(50, 100, sessionInitialRiskBps(sess, sched)))
          all {
            feasiblePlan(
              revTargetSide, planAt(revTargetSide, entry, risk, 0),
              sessionInitialRiskBps(sess, sched)
            ),
            {
              nondet qty = oneOf(Set(1, 5))
              nondet natr = oneOf(SAMPLE_NATR_BPS)
              nondet offset = oneOf(SAMPLE_DECISION_OFFSETS)
              nondet answer = oneOf(ANSWER_DRAWS)
              submitPendingReverse(
                qty, sess, sched, decidedAt(planAt(revTargetSide, entry, risk, natr), offset),
                ssrSt, passiveOk, answer != 1
              )
            },
          }
        },
      }
    },
  }

  action lookUpSaleAny: bool = {
    nondet answer = oneOf(
      Set(PartialUnanswered, PartialNotFound, PartialWorking, PartialEndedUnfilled)
    )
    observePartialSale(answer, 0)
  }

  // One run of the exit ladder once the 10 s are over: it acts on what it knows, or asks again.
  action nextLadderRun: bool = all {
    protectiveDue,
    if (now - sale.lostAt < PARTIAL_DEADLINE_SECS)
      advanceTime(PARTIAL_DEADLINE_SECS - (now - sale.lostAt))
    else if (triggerProtectiveExitEnabled) triggerProtectiveExit
    else if (cancelWorkingSaleEnabled) cancelWorkingSale
    else lookUpSaleAny,
  }

  action partialSaleAny: bool = any {
    { nondet qty = oneOf(Set(1, 4, 10)) startPartialSale(qty) },
    all { protectiveDue, lookUpSaleAny },
    { nondet sold = oneOf(Set(1, 4, 10)) observePartialSale(PartialEndedFilled, sold) },
    observeSaleInPosition,
    cancelWorkingSale,
    triggerProtectiveExit,
  }

  // Straight to the next look-up and its clear answer. Four of them need it: a random clock and a
  // restart in between seldom leave a whole run.
  action nextClearLookup: bool = all {
    lostEntryActive,
    if (now < lost.nextPermittedLostEntryLookupAt)
      advanceTime(lost.nextPermittedLostEntryLookupAt - now)
    else {
      nondet took = oneOf(Set(0, 1, 5))
      observeLostEntry404After(took)
    },
  }

  action lostEntryAny: bool = any {
    { nondet took = oneOf(Set(0, 1, 5)) observeLostEntry404After(took) },
    { nondet took = oneOf(Set(0, 1, 5)) observeLostEntryUnansweredAfter(took) },
    observeForeignShares,
    observeNoForeignShares,
    closeLostEntryBy404,
    closeLostEntryByForeignShares,
    observeClosedLostOrder404,
    { nondet ok = oneOf(BOOLS) releaseLiveBlockWithLookup(ok) },
  }

  action environmentAny: bool = any {
    { nondet dt = oneOf(Set(1, 5, 10, 20, 30, 60, 301, 86400)) advanceTime(dt) },
    { nondet g = oneOf((watermark - 1).to(watermark + 2)) observeScan(g) },
    restartProcess,
  }

  action favorablePrintAny: bool = all {
    posSide != Flat,
    {
      nondet gain = oneOf(Set(40, 50, 100, 200, 300, 400, 600))
      advanceFavorableExcursion(favAt(posSide, legPlan.entryTicks, gain))
    },
  }
  // One tick beyond the favorable extreme, the smallest move there is.
  action favorableTick: bool = all {
    posSide != Flat,
    {
      val tick = tickSizeFor(legPlan.entryTicks)
      advanceFavorableExcursion(favorableTicks + (if (posSide == Long) tick else -tick))
    },
  }

  action step = any {
    environmentAny,
    openAny,
    attemptEntry,
    favorablePrintAny,
    favorableTick,
    all { posSide != Flat, { nondet tier = oneOf(1.to(MAX_LOCK_TIER)) ratchetTrailingTier(tier) } },
    initiateClimaxFlatten,
    { nondet cause = oneOf(EXIT_CAUSES) closePositionNormal(cause) },
    reverseAny,
    expirePendingReverse,
    partialSaleAny,
    nextLadderRun,
    nextClearLookup,
    lostEntryAny,
  }

  // ---------- Safety invariants ----------

  // Every share is under the resting stop, or in a sale of unknown outcome that no stop may cover
  // twice. Outside such a sale the stop covers the whole leg.
  val invEveryShareIsCovered = protectedQty >= 0 and protectedQty + sale.qty == posQty

  val invLegSideAndQtyAgree = and {
    posSide == Flat implies (posQty == 0 and not(protectiveDue)),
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
    lockTier <= earnedTier(posSide, posSession, posSchedule, legPlan, favorableTicks),
  }

  // P1-6 of #657 stated without the kernel: a LONG at $1.00 that has moved one cent has no room
  // for a stop above its entry.
  val invPennyLongLocksNoProfitInOneTick =
    (posSide == Long and legPlan.entryTicks == USD_1 and favorableTicks <= 10100)
    implies stopTicks <= USD_1

  // A leg that ended on a stop at or behind its decision price got the lane's full loss cooldown in
  // the ledger, and re-entry on that side still waits for it. An exit at tier 0 got it in memory.
  val invLosingExitKeepsLossCooldown = {
    val lossCd = laneReentryCooldownSecs(lane, ExitLoss)
    and {
      (lastExit.side != Flat
        and signedGainTicks(lastExit.side, lastExit.decisionTicks, lastExit.stopTicks) <= 0)
      implies and {
        lastExit.cooldownSecs == lossCd,
        ledgerCooldownUntil(lastExit.side) >= lastFlatAt + lossCd,
      },
      (memory.closedSide != Flat and lastExit.tier == 0)
      implies memory.eligibleAt >= memory.closedAt + lossCd,
    }
  }

  val invLiveStageE2eOneShareCap = (mode == LIVE) implies (posQty <= LIVE_E2E_MAX_QTY)
  val invFlattenBeforeReverseOpen =
    (revPhase == RevFlatReady) implies (posSide == Flat and posQty == 0)

  // Once the broker's answer allows it, the exit, or the cancel of a sale still at work, can go.
  // Stated with the 10 s of @664 and not with the cap of this instance. A sale nobody has answered
  // for is not on this list: there the exit has to wait, however long it takes.
  val invNoProtectiveDeadlock = and {
    (protectiveDue and or {
      sale.state == PartialEndedUnfilled,
      sale.state == PartialShown,
      sale.state == PartialNotFound and sale.askedAt == now
        and (sale.qty == posQty or now - sale.lostAt >= PARTIAL_DEADLINE_SECS),
    }) implies triggerProtectiveExitEnabled,
    (sale.state == PartialWorking and sale.askedAt == now and not(sale.cancelAsked)
      and now - sale.lostAt >= PARTIAL_DEADLINE_SECS)
    implies cancelWorkingSaleEnabled,
  }

  // No protective exit went out while the lost sale could still sell shares, and the two together
  // never sold more than the leg. The states are listed apart from `saleReleasesExit`.
  val invExitWaitsForSaleEvidence = lastProtectiveExit.legQty == 0 or and {
    lastProtectiveExit.state != PartialNone,
    lastProtectiveExit.state != PartialUnanswered,
    lastProtectiveExit.state != PartialWorking,
    lastProtectiveExit.state != PartialEndedFilled,
    lastProtectiveExit.state == PartialNotFound implies and {
      lastProtectiveExit.answerAge == 0,
      lastProtectiveExit.whole or lastProtectiveExit.waited >= PARTIAL_DEADLINE_SECS,
    },
    lastProtectiveExit.exitQty + lastProtectiveExit.sold == lastProtectiveExit.legQty,
  }

  // The look-ups with a clear answer went out 10, 20 and 30 s or more after one another.
  val invLostEntryLookupsAreSpaced = lostEntryActive implies and {
    lost.clear404s == lost.clearAskedAt.length(),
    clearLookupsAreSpaced(lost.clearAskedAt),
  }

  // Time alone never closes a lost entry, in any mode, and no leg is open beside an unresolved one.
  // A leg opened once the name was free may stand beside the closed row's id: a restart counts one
  // answer for that id again, which holds back further entries and not the leg.
  val invLostEntryClosesOnBrokerEvidenceOnly = and {
    not(lost.closedWithoutEvidence),
    lostEntryActive implies posSide == Flat,
  }

  // The last entry sent, answered or not, had passed the gates. Checked on the raw inputs that were
  // recorded with it, not on the guards that let it through.
  val invEverySendWasAdmitted = lastSend.side == Flat or and {
    lastSend.sentAt >= lastSend.ledgerFreeAt,
    lastSend.memory.closedSide == lastSend.side
      implies lastSend.sentAt >= lastSend.memory.eligibleAt,
    lastSend.side == Short implies and {
      lastSend.sess != SessOvernight,
      lastSend.ssr == SsrActive implies (lastSend.passiveAboveNbb and not(lastSend.viaReverse)),
      lastSend.ssr == SsrUnknown implies (lastSend.passiveAboveNbb and mode != LIVE),
    },
    lastSend.viaReverse implies and {
      lastSend.sentAt >= lastSend.queuedAt,
      lastSend.sentAt - lastSend.queuedAt <= 300,
      lastSend.sameProcess implies lastSend.sentAt - lastSend.queuedAt >= 60,
      mode == LIVE implies lastSend.sameProcess,
      lastSend.rowClosedAt == UNSET or lastSend.sentAt - lastSend.rowClosedAt >= 60,
    },
  }

  // An unresolved entry is one that was sent: on a side that was free, with no reverse left
  // pending beside it. A reverse is pending or in the journal, never both.
  val invLostSendUsesUpTheReverse = and {
    lostEntryActive implies and {
      revPhase == RevNone,
      not(lastSend.acked),
      lastSend.side == lost.side and lastSend.sentAt == lost.sentAt,
      lost.sentAt >= ledgerCooldownUntil(lost.side),
      lastSend.viaReverse implies revClaimed,
    },
    not(revPhase == RevFlatReady and revClaimed),
  }

  val invScanWatermarkNeverFallsBack = watermark == highestScan

  // A restart leaves no unsent reverse on LIVE.
  val invLiveReverseEndsWithItsProcess =
    (mode == LIVE and revPhase == RevFlatReady) implies revEpoch == epoch
}

// Primary gate module. Its name matches the file, so `quint test` and `quint run` find it without
// `--main`.
module execution_parity {
  import execution_parity_core(PARTIAL_CAP_SECS = 10).*

  invariant everyShareIsCovered = invEveryShareIsCovered
  invariant legSideAndQtyAgree = invLegSideAndQtyAgree
  invariant monotoneTrailingFloor = invMonotoneTrailingFloor
  invariant pennyLongLocksNoProfitInOneTick = invPennyLongLocksNoProfitInOneTick
  invariant losingExitKeepsLossCooldown = invLosingExitKeepsLossCooldown
  invariant liveStageE2eOneShareCap = invLiveStageE2eOneShareCap
  invariant flattenBeforeReverseOpen = invFlattenBeforeReverseOpen
  invariant noProtectiveDeadlock = invNoProtectiveDeadlock
  invariant exitWaitsForSaleEvidence = invExitWaitsForSaleEvidence
  invariant lostEntryLookupsAreSpaced = invLostEntryLookupsAreSpaced
  invariant lostEntryClosesOnBrokerEvidenceOnly = invLostEntryClosesOnBrokerEvidenceOnly
  invariant everySendWasAdmitted = invEverySendWasAdmitted
  invariant lostSendUsesUpTheReverse = invLostSendUsesUpTheReverse
  invariant scanWatermarkNeverFallsBack = invScanWatermarkNeverFallsBack
  invariant liveReverseEndsWithItsProcess = invLiveReverseEndsWithItsProcess

  // $1.00 LONG with its stop at $0.99: one tick of room, and a one-tick gain is already +1R.
  pure val PENNY_LONG: LegPlan =
    { decisionTicks: 10000, entryTicks: 10000, initialStopTicks: 9900, natrBps: 0 }

  // An ordinary LONG whose answer is lost. It passes the same gates as any other entry.
  action beginLostEntryProbe: bool = submitPosition(
    Long, 1, SessRth, SchedBaseline, legAt100(Long, 100), SsrClear, true, RegKnownBull, false, false
  )
  // Half of the leg is in a sale that got no answer, and a protective exit is due.
  action startPartialSaleUncertain: bool = startPartialSale(posQty / 2)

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
      rth(Short, { decisionTicks: 10000, entryTicks: 10000, initialStopTicks: 10100, natrBps: 0 }, 9900)
        == { stopTicks: 9922, tier: 2 },
      // Pre-market, entry 2.00, stop 1.97, high 2.01: the stop comes to the entry itself.
      progressiveStop(
        Long, SessPreMarket, SchedBaseline,
        { decisionTicks: 20000, entryTicks: 20000, initialStopTicks: 19700, natrBps: 0 }, 20100, 19700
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
      .expect(exitOutcome(posSide, legPlan.decisionTicks, stopTicks, CauseStop) == ExitLoss)
      .expect(invMonotoneTrailingFloor and invPennyLongLocksNoProfitInOneTick)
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
    pure val plan = { decisionTicks: 9900, entryTicks: 9900, initialStopTicks: 9851, natrBps: 0 }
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

  // A tier-1 stop exactly at the decision price is no winner: execution.py:26397 compares strictly.
  run stopAtTheEntryIsNoWinnerTest =
    initConfig(PAPER, LanePA1)
      .then(openPosition(Long, 10, SessPreMarket, SchedBaseline,
        { decisionTicks: 20000, entryTicks: 20000, initialStopTicks: 19700, natrBps: 0 }, SsrClear, true, RegKnownBull, false))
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
      .then(observePartialSale(PartialNotFound, 0))
      .then(triggerProtectiveExit)
      .expect(now == 311 and longCooldownUntil == 341)

  run fastSellAndAdverseCutOutcomesTest = {
    pure val won = { ...legAt100(Long, 100), initialStopTicks: 1001000 }
    initMode(PAPER).expect(and {
      exitOutcome(Long, won.decisionTicks, won.initialStopTicks, CauseStop) == ExitWinner,
      exitOutcome(Long, won.decisionTicks, won.initialStopTicks, CauseFastSell) == ExitFastSell,
      exitOutcome(Long, won.decisionTicks, won.initialStopTicks, CauseAdverseCut) == ExitLoss,
      exitOutcome(Short, won.decisionTicks, won.initialStopTicks, CauseFastSell) == ExitLoss,
    })
  }

  // Filled at $2.00, decided at $2.01. The ratchet works from the fill and locks a cent at $2.01.
  // The ledger compares that stop with $2.01 and counts a loss: 30 s, though the process itself
  // counts a win and would be ready after 10 s.
  action longFilledBelowItsDecisionPriceCloses: bool =
    initConfig(PAPER, LanePA1)
      .then(openPosition(Long, 1, SessRth, SchedBaseline,
        { ...planAt(Long, 20000, 100, 0), decisionTicks: 20100 }, SsrClear, true, RegKnownBull, false))
      .then(advanceFavorableExcursion(20200))
      .then(ratchetTrailingTier(2))
      .expect(stopTicks == 20100 and lockTier == 2 and stopFloorBps == 50)
      .then(closePositionNormal(CauseStop))

  run longDecisionPriceDecidesTheLedgerCooldownTest =
    longFilledBelowItsDecisionPriceCloses
      .expect(lastExit.cooldownSecs == 30 and longCooldownUntil == 30 and memory.eligibleAt == 10)
      .expect(invLosingExitKeepsLossCooldown)
      .then(advanceTime(30))
      .then(openPosition(Long, 1, SessRth, SchedBaseline, legAt100(Long, 100), SsrClear, true, RegKnownBull, false))
      .expect(posSide == Long)

  // The same for a SHORT: filled at $2.00, decided at $1.99, stop $1.99.
  action shortFilledAboveItsDecisionPriceCloses: bool =
    initConfig(PAPER, LanePA1)
      .then(openPosition(Short, 1, SessRth, SchedBaseline,
        { ...planAt(Short, 20000, 100, 0), decisionTicks: 19900 }, SsrClear, true, RegKnownCrash, false))
      .then(advanceFavorableExcursion(19800))
      .then(ratchetTrailingTier(2))
      .expect(stopTicks == 19900 and lockTier == 2 and stopFloorBps == 50)
      .then(closePositionNormal(CauseStop))

  run shortDecisionPriceDecidesTheLedgerCooldownTest =
    shortFilledAboveItsDecisionPriceCloses
      .expect(lastExit.cooldownSecs == 30 and shortCooldownUntil == 30 and memory.eligibleAt == 10)
      .expect(invLosingExitKeepsLossCooldown)
      .then(advanceTime(30))
      .then(openPosition(Short, 1, SessRth, SchedBaseline, legAt100(Short, 100), SsrClear, true, RegKnownCrash, false))
      .expect(posSide == Short)

  // Decided at the price of the fill, the same leg is a winner in both gates.
  run equalDecisionPriceKeepsTheWinnerCooldownTest =
    initConfig(PAPER, LanePA1)
      .then(openPosition(Long, 1, SessRth, SchedBaseline, planAt(Long, 20000, 100, 0), SsrClear, true, RegKnownBull, false))
      .then(advanceFavorableExcursion(20200))
      .then(ratchetTrailingTier(2))
      .then(closePositionNormal(CauseStop))
      .expect(longCooldownUntil == 10 and memory.eligibleAt == 10)

  // The other way round the gate in memory is the stricter one: decided at $1.90, filled at $2.00,
  // stopped at $1.98 without a tier. The ledger counts a win, the process a loss.
  action longFilledAboveItsDecisionPriceStopsOut: bool =
    initConfig(PAPER, LanePA1)
      .then(openPosition(Long, 1, SessRth, SchedBaseline,
        { ...planAt(Long, 20000, 100, 0), decisionTicks: 19000 }, SsrClear, true, RegKnownBull, false))
      .expect(stopTicks == 19800)
      .then(closePositionNormal(CauseStop))
      .expect(longCooldownUntil == 10 and memory.eligibleAt == 30)
      .then(advanceTime(10))

  // Known gap of main: a restart drops the stricter of the two, and this loss is over after 10 s.
  run restartLeavesOnlyTheLedgerCooldownTest =
    longFilledAboveItsDecisionPriceStopsOut
      .expect(not(reentryCooldownOver(Long)))
      .then(restartProcess)
      .expect(reentryCooldownOver(Long))
      .then(openPosition(Long, 1, SessRth, SchedBaseline, legAt100(Long, 100), SsrClear, true, RegKnownBull, false))
      .expect(now == 10 and posSide == Long)

  // Flatten-first climax reverse, and a second one from the reversed leg.
  run reversedLegCanInitiateSubsequentClimaxFlattenTest =
    initMode(PAPER)
      .then(openPosition(Long, 10, SessRth, SchedBaseline, legAt100(Long, 200), SsrClear, true, RegKnownBull, false))
      .then(advanceFavorableExcursion(favAt(Long, USD_100, 600)))
      .then(ratchetTrailingTier(4))
      .then(initiateClimaxFlatten)
      .expect(posSide == Flat and posQty == 0 and revPhase == RevFlatReady and revTargetSide == Short)
      .then(advanceTime(60))
      .then(executePendingReverse(10, SessRth, SchedBaseline, legAt100(Short, 150), SsrClear, true))
      .expect(
        posSide == Short and posQty == 10 and protectedQty == 10
        and revPhase == RevNone and openedViaReverse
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

  // ---------- Lost partial sale and the protective exit ----------

  // Ten shares, four of them in a sale that got no answer. The stop covers the other six.
  action fourOfTenInALostSale: bool =
    initMode(PAPER)
      .then(openPosition(Long, 10, SessRth, SchedBaseline, legAt100(Long, 100), SsrClear, true, RegKnownBull, false))
      .then(startPartialSale(4))
      .expect(protectedQty == 6 and sale.qty == 4 and unprotectedShares == 0)

  // Without an answer the exit waits: after 11 s, after 60 s and after a day. That is the rule of
  // @664 and no deadlock. An exit of ten and then the four would sell fourteen.
  run unansweredPartialSaleHoldsTheExitTest =
    fourOfTenInALostSale
      .then(advanceTime(11))
      .then(observePartialSale(PartialUnanswered, 0))
      .expect(not(triggerProtectiveExitEnabled) and invNoProtectiveDeadlock)
      .then(advanceTime(49))
      .then(observePartialSale(PartialUnanswered, 0))
      .expect(now == 60 and not(triggerProtectiveExitEnabled) and invNoProtectiveDeadlock)
      .then(advanceTime(86400))
      .expect(not(triggerProtectiveExitEnabled) and posQty == 10 and protectedQty == 6)

  // A clear 404 releases it at 10 s, for all ten, under the id of the lost sale.
  run clear404ReleasesTheExitAtTenSecondsTest =
    fourOfTenInALostSale
      .then(advanceTime(10))
      .then(observePartialSale(PartialNotFound, 0))
      .expect(triggerProtectiveExitEnabled and invNoProtectiveDeadlock)
      .then(triggerProtectiveExit)
      .expect(posSide == Flat and not(protectiveDue) and lastProtectiveExit.exitQty == 10)
      .expect(invExitWaitsForSaleEvidence)

  // It counts at the run that got it. The next run asks again, and silence holds the exit again.
  run earlier404DoesNotOutliveTheNextLookupTest =
    fourOfTenInALostSale
      .then(advanceTime(10))
      .then(observePartialSale(PartialNotFound, 0))
      .expect(triggerProtectiveExitEnabled)
      .then(advanceTime(1))
      .expect(not(triggerProtectiveExitEnabled))
      .then(observePartialSale(PartialUnanswered, 0))
      .expect(not(triggerProtectiveExitEnabled) and invNoProtectiveDeadlock)

  // A sale still at work: at 10 s its cancel may go, the exit not before it has ended and the
  // position shows the four. Then six are left to sell.
  run workingSaleIsCancelledAndItsFillReconciledTest =
    fourOfTenInALostSale
      .then(advanceTime(9))
      .then(observePartialSale(PartialWorking, 0))
      .expect(not(cancelWorkingSaleEnabled))
      .then(advanceTime(1))
      .then(observePartialSale(PartialWorking, 0))
      .expect(cancelWorkingSaleEnabled and not(triggerProtectiveExitEnabled) and invNoProtectiveDeadlock)
      .then(cancelWorkingSale)
      .then(advanceTime(1))
      .then(observePartialSale(PartialEndedFilled, 4))
      .expect(not(triggerProtectiveExitEnabled) and invNoProtectiveDeadlock)
      .then(observeSaleInPosition)
      .then(triggerProtectiveExit)
      .expect(posSide == Flat and lastProtectiveExit.exitQty == 6 and invExitWaitsForSaleEvidence)

  // One that ended without a fill holds nothing back, also before 10 s.
  run unfilledSaleReleasesTheExitAtOnceTest =
    fourOfTenInALostSale
      .then(advanceTime(1))
      .then(observePartialSale(PartialEndedUnfilled, 0))
      .then(triggerProtectiveExit)
      .expect(now == 1 and posSide == Flat and lastProtectiveExit.exitQty == 10)

  // One share cannot be sold in part. The full end-of-day sale goes again on the first clear 404,
  // and not without one.
  run liveWholeSaleNeedsAnAnswerButNoTenSecondsTest =
    initMode(LIVE)
      .then(openPosition(Long, 10, SessRth, SchedBaseline, legAt100(Long, 200), SsrClear, true, RegKnownBull, false))
      .expect(posQty == 1 and protectedQty == 1)
      .then(startPartialSale(1))
      .then(observePartialSale(PartialUnanswered, 0))
      .expect(not(triggerProtectiveExitEnabled))
      .then(observePartialSale(PartialNotFound, 0))
      .then(triggerProtectiveExit)
      .expect(now == 0 and posSide == Flat and posQty == 0)

  // @664 load_unsettled_sales: the sale is known after a restart, and its 10 s start again.
  run restartStartsTheTenSecondsOfALostSaleAgainTest =
    fourOfTenInALostSale
      .then(advanceTime(5))
      .then(restartProcess)
      .then(advanceTime(9))
      .then(observePartialSale(PartialNotFound, 0))
      .expect(now == 14 and not(triggerProtectiveExitEnabled) and invNoProtectiveDeadlock)
      .then(advanceTime(1))
      .then(observePartialSale(PartialNotFound, 0))
      .expect(triggerProtectiveExitEnabled)

  // ---------- Short-sale status, restart and regime ----------

  // #636: PAPER takes an UNKNOWN short passively above the bid, LIVE does not.
  run ssrUnknownModeSplitTest =
    initMode(PAPER)
      .then(openPosition(Short, 10, SessRth, SchedBaseline, legAt100(Short, 200), SsrUnknown, true, RegKnownCrash, false))
      .expect(posSide == Short and posQty == 10 and not(ssrAllowsShortIncrease(LIVE, SsrUnknown, true)))

  // An ordinary SHORT under an active SSR is accepted if it rests above the bid.
  run activeSsrOrdinaryPassiveShortTest =
    initMode(PAPER)
      .then(openPosition(Short, 10, SessRth, SchedBaseline, legAt100(Short, 200), SsrActive, true, RegKnownCrash, false))
      .expect(posSide == Short and invEverySendWasAdmitted)

  // A pending reverse is not: it leaves for the inverse fund (:20470-20478), and does not come back
  // when the restriction ends.
  run activeSsrReroutesThePendingShortReverseTest =
    initMode(PAPER)
      .then(openPosition(Long, 10, SessRth, SchedBaseline, legAt100(Long, 100), SsrClear, true, RegKnownBull, false))
      .then(initiateClimaxFlatten)
      .then(advanceTime(60))
      .then(reroutePendingReverse(SessRth, SsrActive))
      .expect(posSide == Flat and revPhase == RevNone and not(revClaimed))
      .then(executePendingReverse(10, SessRth, SchedBaseline, legAt100(Short, 100), SsrClear, true))
      .fail()

  // The reverse of a SHORT is a LONG in the same name, whatever the status.
  run activeSsrDoesNotTouchALongReverseTest =
    initMode(PAPER)
      .then(openPosition(Short, 10, SessRth, SchedBaseline, legAt100(Short, 100), SsrClear, true, RegKnownCrash, false))
      .then(initiateClimaxFlatten)
      .then(advanceTime(60))
      .then(executePendingReverse(10, SessRth, SchedBaseline, legAt100(Long, 100), SsrActive, false))
      .expect(posSide == Long and openedViaReverse)

  // #640: LIVE retires an unsent reverse at a restart, PAPER keeps it.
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
        and restartReversePhase(PAPER, RevFlatReady, 0) == RevFlatReady
      )

  // A SHORT flattened at 0 s on PAPER, and a restart a second later.
  action paperRestartsWithAPendingLongReverse: bool =
    initMode(PAPER)
      .then(openPosition(Short, 1, SessRth, SchedBaseline, legAt100(Short, 100), SsrClear, true, RegKnownCrash, false))
      .then(initiateClimaxFlatten)
      .then(advanceTime(1))
      .then(restartProcess)
      .expect(revPhase == RevFlatReady and memory == NO_MEMORY)

  // Known gap of main, recorded as it is: the reverse is restored and the 60 s of the opposite side
  // are not, so it can go at 1 s ...
  run paperRestartDropsTheOppositeSideWaitTest =
    paperRestartsWithAPendingLongReverse
      .then(executePendingReverse(1, SessRth, SchedBaseline, legAt100(Long, 100), SsrClear, true))
      .expect(now == 1 and posSide == Long and openedViaReverse and invEverySendWasAdmitted)

  // ... and at 59 s, where a process that kept running refuses it
  // (negPrematureOppositeReverseDeniedTest).
  run paperRestartAllowsTheReverseAt59sTest =
    paperRestartsWithAPendingLongReverse
      .then(advanceTime(58))
      .then(executePendingReverse(1, SessRth, SchedBaseline, legAt100(Long, 100), SsrClear, true))
      .expect(now == 59 and posSide == Long)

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

  // A lost entry with clear answers at 0, 10 and, late, 59 s.
  action thirdClearAnswerAt59s: bool =
    initMode(PAPER)
      .then(beginLostEntryProbe)
      .then(observeLostEntry404)
      .then(advanceTime(10))
      .then(observeLostEntry404)
      .then(advanceTime(49))
      .then(observeLostEntry404)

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

  // A late third answer moves the fourth one with it: 0, 10 and 59 s, then not before 89 s.
  run delayedThird404DelaysTheFourthTest =
    thirdClearAnswerAt59s
      .expect(nextPermittedLostEntryLookupAt == 89 and invLostEntryLookupsAreSpaced)
      .then(advanceTime(30))
      .then(observeLostEntry404)
      .expect(now == 89 and invLostEntryLookupsAreSpaced)
      .then(closeLostEntryBy404)
      .expect(not(lostEntryActive) and invLostEntryClosesOnBrokerEvidenceOnly)

  // The check of the spacing looks at every gap and not at the sum.
  run clearLookupSpacingChecksEveryGapTest =
    initMode(PAPER).expect(and {
      clearLookupsAreSpaced([]),
      clearLookupsAreSpaced([60]),
      clearLookupsAreSpaced([0, 10, 30, 60]),
      clearLookupsAreSpaced([0, 10, 59, 89]),
      not(clearLookupsAreSpaced([60, 60, 60, 60])),
      not(clearLookupsAreSpaced([0, 9])),
      not(clearLookupsAreSpaced([0, 40, 59])),
      not(clearLookupsAreSpaced([0, 10, 59, 60])),
      not(clearLookupsAreSpaced([0, 10, 59, 88])),
    })

  // @654 takes the time before it asks. A look-up that goes out at 59 s and is answered at 60 s is
  // followed by ones at 69, 89 and 119 s, and the fourth closes the row.
  run slowLookupIsTimedFromItsStartTest =
    initMode(PAPER)
      .then(beginLostEntryProbe)
      .then(advanceTime(59))
      .then(observeLostEntry404After(1))
      .expect(now == 60 and nextPermittedLostEntryLookupAt == 69)
      .then(advanceTime(9))
      .then(observeLostEntry404)
      .expect(nextPermittedLostEntryLookupAt == 89)
      .then(advanceTime(20))
      .then(observeLostEntry404)
      .expect(nextPermittedLostEntryLookupAt == 119)
      .then(advanceTime(30))
      .then(observeLostEntry404)
      .then(closeLostEntryBy404)
      .expect(now == 119 and not(lostEntryActive) and invLostEntryClosesOnBrokerEvidenceOnly)

  // The same holds without an answer: asked at 20 s and timed out at 25 s, it is due at 30 s.
  run slowSilenceIsTimedFromItsStartTest =
    initMode(PAPER)
      .then(beginLostEntryProbe)
      .then(observeLostEntryUnanswered)
      .then(advanceTime(20))
      .then(observeLostEntryUnansweredAfter(5))
      .expect(now == 25 and nextPermittedLostEntryLookupAt == 30 and lostEntry404Count == 0)

  // A reverse whose answer is lost is used up by the send. Its row closes after four clear answers,
  // and nothing is left that could go out a second time.
  run lostReverseBelongsToTheJournalTest =
    initMode(PAPER)
      .then(openPosition(Long, 1, SessRth, SchedBaseline, legAt100(Long, 100), SsrClear, true, RegKnownBull, false))
      .then(initiateClimaxFlatten)
      .then(advanceTime(60))
      .then(submitPendingReverse(1, SessRth, SchedBaseline, legAt100(Short, 100), SsrClear, true, false))
      .expect(lostEntryActive and lost.side == Short and revPhase == RevNone and revClaimed)
      .expect(posSide == Flat and invLostSendUsesUpTheReverse)
      .then(observeLostEntry404)
      .then(advanceTime(10))
      .then(observeLostEntry404)
      .then(advanceTime(20))
      .then(observeLostEntry404)
      .then(advanceTime(30))
      .then(observeLostEntry404)
      .then(closeLostEntryBy404)
      .expect(now == 120 and not(nameUnavailable))
      .then(executePendingReverse(1, SessRth, SchedBaseline, legAt100(Short, 100), SsrClear, true))
      .fail()

  // Its closed row counts for the target-side gate, which reads the ledger without the close cause:
  // after a restart another SHORT reverse waits out the 60 s from 60 s on.
  run closedLostRowHoldsATargetSideReverseTest =
    initMode(PAPER)
      .then(submitPosition(Short, 1, SessRth, SchedBaseline, legAt100(Short, 100), SsrClear, true, RegKnownCrash, false, false))
      .then(observeForeignShares)
      .then(advanceTime(60))
      .then(closeLostEntryByForeignShares)
      .then(observeNoForeignShares)
      .then(observeClosedLostOrder404)
      .then(advanceTime(10))
      .then(observeClosedLostOrder404)
      .then(openPosition(Long, 1, SessRth, SchedBaseline, legAt100(Long, 100), SsrClear, true, RegKnownBull, false))
      .then(initiateClimaxFlatten)
      .then(restartProcess)
      .then(advanceTime(10))
      .then(observeClosedLostOrder404)
      .expect(now == 80 and pendingReverseIsDue and not(nameUnavailable) and not(targetSideRowsAllow(Short)))
      .then(advanceTime(40))
      .expect(targetSideRowsAllow(Short))
      .then(executePendingReverse(1, SessRth, SchedBaseline, legAt100(Short, 100), SsrClear, true))
      .expect(now == 120 and posSide == Short)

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

  // The ledger's 30 s bind at 29 s, though the process itself was ready at 10 s: LONG ...
  run negLongReentryBeforeTheLedgerCooldownDeniedTest =
    longFilledBelowItsDecisionPriceCloses
      .then(advanceTime(29))
      .then(openPosition(Long, 1, SessRth, SchedBaseline, legAt100(Long, 100), SsrClear, true, RegKnownBull, false))
      .fail()

  // ... and SHORT.
  run negShortReentryBeforeTheLedgerCooldownDeniedTest =
    shortFilledAboveItsDecisionPriceCloses
      .then(advanceTime(29))
      .then(openPosition(Short, 1, SessRth, SchedBaseline, legAt100(Short, 100), SsrClear, true, RegKnownCrash, false))
      .fail()

  // Without a restart the stricter gate in memory binds.
  run negReentryBeforeTheCooldownInMemoryDeniedTest =
    longFilledAboveItsDecisionPriceStopsOut
      .then(openPosition(Long, 1, SessRth, SchedBaseline, legAt100(Long, 100), SsrClear, true, RegKnownBull, false))
      .fail()

  // P1-1: 60 s of silence about the lost sale do not let the exit go ...
  run negExitAfterSilenceAboutASaleDeniedTest =
    initMode(PAPER)
      .then(openPosition(Long, 10, SessRth, SchedBaseline, legAt100(Long, 100), SsrClear, true, RegKnownBull, false))
      .then(startPartialSaleUncertain)
      .then(advanceTime(60))
      .then(triggerProtectiveExit)
      .fail()

  // ... nor does a clear 404 at 9 s, because the sale can still arrive ...
  run negExitOn404BeforeTenSecondsDeniedTest =
    fourOfTenInALostSale
      .then(advanceTime(9))
      .then(observePartialSale(PartialNotFound, 0))
      .then(triggerProtectiveExit)
      .fail()

  // ... nor a sale that is still at work ...
  run negExitBesideAWorkingSaleDeniedTest =
    fourOfTenInALostSale
      .then(advanceTime(60))
      .then(observePartialSale(PartialWorking, 0))
      .then(triggerProtectiveExit)
      .fail()

  // ... nor one whose fill the position does not show yet.
  run negExitBeforeThePositionShowsTheSaleDeniedTest =
    fourOfTenInALostSale
      .then(advanceTime(60))
      .then(observePartialSale(PartialEndedFilled, 4))
      .then(triggerProtectiveExit)
      .fail()

  // The other ways out are shut meanwhile.
  run negNormalCloseBesideALostSaleDeniedTest =
    fourOfTenInALostSale
      .then(advanceTime(60))
      .then(any { closePositionNormal(CauseStop), initiateClimaxFlatten })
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

  // Answers at 0, 10 and 59 s: the fourth at 60 s is 60 s after the first one and still too early.
  run negDelayedThird404FourthAt60sDeniedTest =
    thirdClearAnswerAt59s
      .then(advanceTime(1))
      .expect(now == 60)
      .then(observeLostEntry404)
      .fail()

  run negDelayedThird404FourthAt88sDeniedTest =
    thirdClearAnswerAt59s
      .then(advanceTime(29))
      .expect(now == 88)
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

  // An answer cannot be lost for an entry that may not be sent: both sides are in their cooldown.
  run negLostEntryDuringBothCooldownsDeniedTest = {
    pure def losing(side: PosSide): LegPlan = legAt100(side, 100)
    initConfig(PAPER, LanePA1)
      .then(openPosition(Long, 1, SessRth, SchedBaseline, losing(Long), SsrClear, true, RegKnownBull, false))
      .then(closePositionNormal(CauseStop))
      .then(openPosition(Short, 1, SessRth, SchedBaseline, losing(Short), SsrClear, true, RegKnownCrash, false))
      .then(closePositionNormal(CauseStop))
      .expect(now == 0 and longCooldownUntil == 30 and shortCooldownUntil == 30)
      .then(any {
        beginLostEntryProbe,
        submitPosition(Short, 1, SessRth, SchedBaseline, losing(Short), SsrClear, true, RegKnownCrash, false, false),
      })
      .fail()
  }

  // Nor beside a pending reverse: an ordinary one never, the reverse itself not before its 60 s.
  run negLostEntryBesideAPendingReverseDeniedTest =
    initMode(PAPER)
      .then(openPosition(Long, 1, SessRth, SchedBaseline, legAt100(Long, 100), SsrClear, true, RegKnownBull, false))
      .then(initiateClimaxFlatten)
      .then(advanceTime(59))
      .then(any {
        beginLostEntryProbe,
        submitPosition(Short, 1, SessRth, SchedBaseline, legAt100(Short, 100), SsrClear, true, RegKnownCrash, false, false),
        submitPendingReverse(1, SessRth, SchedBaseline, legAt100(Short, 100), SsrClear, true, false),
      })
      .fail()

  // Also when the reverse is due, only the reverse itself goes, and it goes once.
  run negOrdinaryLostEntryAtTheReverseDeadlineDeniedTest =
    initMode(PAPER)
      .then(openPosition(Long, 1, SessRth, SchedBaseline, legAt100(Long, 100), SsrClear, true, RegKnownBull, false))
      .then(initiateClimaxFlatten)
      .then(advanceTime(60))
      .then(beginLostEntryProbe)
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

  // P1-3: a pending reverse does not go short under an active SSR, passive above the bid or not.
  run negPendingReverseActiveSsrPassiveDeniedTest =
    initMode(PAPER)
      .then(openPosition(Long, 1, SessRth, SchedBaseline, legAt100(Long, 100), SsrClear, true, RegKnownBull, false))
      .then(initiateClimaxFlatten)
      .then(advanceTime(60))
      .then(executePendingReverse(1, SessRth, SchedBaseline, legAt100(Short, 100), SsrActive, true))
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

  // Overnight no Alpaca lane goes short: not as a reverse, which is rerouted ...
  run negOvernightShortReverseDeniedTest =
    initMode(PAPER)
      .then(openPosition(Long, 1, SessOvernight, SchedBaseline, legAt100(Long, 100), SsrClear, true, RegKnownBull, false))
      .then(initiateClimaxFlatten)
      .then(advanceTime(60))
      .then(executePendingReverse(1, SessOvernight, SchedBaseline, legAt100(Short, 100), SsrClear, true))
      .fail()

  // ... and not as an entry, which is refused (paper_farm.py:8746).
  run negOvernightShortEntryDeniedTest =
    initMode(PAPER)
      .then(openPosition(Short, 1, SessOvernight, SchedBaseline, legAt100(Short, 100), SsrClear, true, RegKnownCrash, false))
      .fail()

  // After a restart the target side is still looked up in the ledger: a SHORT closed at 0 s holds a
  // SHORT reverse at 2 s back.
  run negRestartedReverseChecksTheTargetSideTest =
    initMode(PAPER)
      .then(openPosition(Short, 1, SessRth, SchedBaseline, legAt100(Short, 100), SsrClear, true, RegKnownCrash, false))
      .then(closePositionNormal(CauseStop))
      .then(openPosition(Long, 1, SessRth, SchedBaseline, legAt100(Long, 100), SsrClear, true, RegKnownBull, false))
      .then(advanceTime(1))
      .then(initiateClimaxFlatten)
      .then(restartProcess)
      .then(advanceTime(1))
      .expect(pendingReverseIsDue)
      .then(executePendingReverse(1, SessRth, SchedBaseline, legAt100(Short, 100), SsrClear, true))
      .fail()

  // LIVE has no reverse left after a restart.
  run negLiveReverseAfterRestartDeniedTest =
    initMode(LIVE)
      .then(openPosition(Short, 1, SessRth, SchedBaseline, legAt100(Short, 100), SsrClear, true, RegKnownCrash, false))
      .then(initiateClimaxFlatten)
      .then(restartProcess)
      .then(advanceTime(60))
      .then(executePendingReverse(1, SessRth, SchedBaseline, legAt100(Long, 100), SsrClear, true))
      .fail()

  // The scan watermark: generation 1 is taken once, and generation 0 not after it.
  run negOlderScanGenerationDeniedTest =
    initMode(PAPER)
      .then(observeScan(1))
      .expect(watermark == 1 and invScanWatermarkNeverFallsBack)
      .then(any { observeScan(0), observeScan(1) })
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

// Fault injection: a wait of 9999 s instead of the 10 s of @664. The exit stays disabled on a clear
// 404 that should release it, and `noProtectiveDeadlock` is violated. `just spec` runs its tests; a
// simulation of it must fail.
module execution_parity_fault_deadlock {
  import execution_parity_core(PARTIAL_CAP_SECS = 9999).*

  invariant noProtectiveDeadlock = invNoProtectiveDeadlock

  action fourOfTenInALostSale: bool =
    initMode(PAPER)
      .then(openPosition(Long, 10, SessRth, SchedBaseline, legAt100(Long, 200), SsrClear, true, RegKnownBull, false))
      .then(startPartialSale(4))

  run longerWaitOnAClear404ViolatesInvariantTest =
    fourOfTenInALostSale
      .then(advanceTime(10))
      .then(observePartialSale(PartialNotFound, 0))
      .expect(not(triggerProtectiveExitEnabled) and not(invNoProtectiveDeadlock))

  run longerWaitDisablesTheExitTransitionTest =
    fourOfTenInALostSale
      .then(advanceTime(10))
      .then(observePartialSale(PartialNotFound, 0))
      .then(triggerProtectiveExit)
      .fail()

  // The cancel of a sale still at work is held up in the same way.
  run longerWaitOnAWorkingSaleViolatesInvariantTest =
    fourOfTenInALostSale
      .then(advanceTime(10))
      .then(observePartialSale(PartialWorking, 0))
      .expect(not(cancelWorkingSaleEnabled) and not(invNoProtectiveDeadlock))

  // Waiting for an answer is the rule of @664. Not even this module calls it a deadlock.
  run silenceAboutASaleIsNoDeadlockTest =
    fourOfTenInALostSale
      .then(advanceTime(60))
      .then(observePartialSale(PartialUnanswered, 0))
      .expect(not(triggerProtectiveExitEnabled) and invNoProtectiveDeadlock)
}
