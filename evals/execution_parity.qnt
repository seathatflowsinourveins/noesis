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
//     pending reverse: route when it is staged :4639-4647, queued under the name it goes out in
//     :20676-20689, :20719-20726, route again before it is sent :20446-20478 and :21032-21075,
//     restart :20366-20419 and :20306-20360, cooldown :20940-20951, :20958-20986 and :21107-21113,
//     target-side rows :21220-21228, SSR refusal :21166-21175, ownership after the first send
//     :21583-21591
//     only a reverse in this very name holds an ordinary entry back :26033
//   src/tier0_sota/live/paper_farm.py: ALPACA_LANE_PROFILES :740-792, overnight short :8746
//   @654 execution.py: _give_up_entry :19438-19459, foreign shares close the row before anything is
//     asked :19545-19552, clock of a look-up :19539, look-up schedule and the fourth clear answer
//     :19599-19610, unanswered read :19734-19737, closed rows :13438-13469, first send :22096-22104
//   @654 paper_farm.py: ORDER_ARRIVAL_SECS :862, LOST_ENTRY_BLOCK_SECS :864,
//     load_lost_orders :8459, lost_entry_blocks :8468, lost_order_blocks :8476
//   @664 paper_farm.py: lost_order :8498-8567, load_unsettled_sales :8693-8715, second look before
//     a sale is sent :8813-8820
//   @664 execution.py: the exit waits for a lost sale :9886-9899, cancel of the stop :9966-9976, of
//     the orders that hold shares :9547-9645 and :10379-10388, what counts as at work :2499,
//     :11604-11627, size of the exit :9841-9865, :10171-10178 and :10401-10434, a flat leg ends
//     without an order :9488-9529, shares without cover :14248-14249, :14426-14430, :14488-14489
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
//   E7 a look-up gives any answer at any time. A broker that contradicts itself only adds traces.
//      One limit: shares it has shown as sold stay sold. An answer that knows nothing of them comes
//      only once the position is without them
//   E8 any session can follow any other at any time, which only adds traces. The session that an
//      action names is the active one from then on
//   E9 a pending reverse is one that ADR-0044 journals. A PAPER restart loses any other (:20291-20297)
//   E10 the process runs and has a fresh price of the leg. Without one nothing covers a leg outside
//      regular hours, lost sale or not (@664 _synthetic_coverage_gap :14240-14262)
//
// NOT MODELLED (what it would change)
//   N1 breakeven_trigger_override and its half-R lock, the non-noise trail, catalyst multiplier,
//      breathing tiers, session break-even floor, dynamic profit stop: further candidates of the
//      live guard, each behind the same strict test; they can only tighten the stop
//   N2 a look-up that finds the entry: it leaves the lost-entry path
//   N3 a pass that defers its reads for lack of rate budget: it delays the next look-up
//   N4 the inverse fund a reverse is routed to: its cooldowns, its price and its entry. A reverse
//      staged for the fund stays pending until it leaves this model. It never turns into one in
//      this name
//   N5 look-ups of a closed entry after the name is free (@654 watches the id for up to 90 days),
//      and their new start when somebody else's shares get a guard or change (:13435-13437)
//   N6 the IBKR overnight short, which has its own route (:21082-21092)
//   N7 a submission the broker refuses outright. It uses up a reverse as well (:21583-21591)
//   N8 while an exit waits for a lost sale: a fill of the stop that covers the other shares, and a
//      full end-of-day sale that falls due only after a partial one was lost. Also the ladder's
//      residual mode, which keeps a working stop and sells only what it does not cover
//      (`deferred_residual_exit`). The exit itself is one step: the ladder first cancels the stop,
//      and until its next run nothing covers the leg
//   N9 hours in which the market is closed. No order of this model is sent in them
//   N10 the pace at which the stop at the broker follows the guard's own stop (smallest step on
//      PAPER, cadence per lane, :8940-8955). `stopTicks` is the guard's stop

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
  // Where a pending reverse goes out: in the name that was closed, or in an inverse fund.
  type RevRoute = RouteNone | RouteThisName | RouteInverseFund
  // What the last look-up said about a partial sale whose own answer was lost (@664 lost_order).
  type PartialState =
    | PartialNone
    | PartialUnanswered       // no look-up yet, or the last one got no answer
    | PartialNotFound         // a clear 404: it is not at the broker, and can still arrive
    | PartialWorking          // found at work (`new`, `partially_filled`): its cancel may go
    | PartialCancelRequested  // ... and a cancel went out. The next look-up tells what it did
    | PartialCancelRefused    // ... and the broker refused that cancel (404, 422)
    | PartialPendingCancel    // found on its way out (`pending_cancel`): no second cancel goes
    | PartialEndedUnfilled    // found, over, nothing sold
    | PartialEndedFilled      // found, over, `sold` shares sold; the position is still to be read
    | PartialShown            // ... and the position shows it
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
  // All but `state`, `lostAt` and `askedAt` outlives a restart: the first two sizes are in the
  // ledger (@664 SaleTry), the rest is what the broker has shown.
  type LostSale = {
    state: PartialState,
    qty: int,             // shares in the sale: no stop covers them
    sizedOn: int,         // shares held when it was sent
    sold: int,            // of `qty`, sold as far as the broker has shown
    shown: int,           // of `sold`, gone from the position
    lostAt: int,
    askedAt: int,         // UNSET until the first look-up
    cancels: int,         // ghost: cancels sent for it
  }
  // Ghost: the last protective exit that went out, and what was known of the lost sale then.
  // PartialNone: none yet.
  type ProtectiveExit = {
    state: PartialState, answerAge: int, sess: SessionKind, waited: int, saleQty: int, sold: int,
    exitQty: int, legQty: int,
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
    closedAt: int,                // when the pass began that closed the row
    closedWithoutEvidence: bool,  // ghost, latched
    lastAskAt: int,               // ghost: when the last look-up of the open row went out
    closedClearAt: int,           // ghost: when the last clear answer about the closed row came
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
    closedSide: PosSide,          // the leg it reverses
    stagedIn: SessionKind,        // the session it was staged in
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
  pure val NO_SALE: LostSale = {
    state: PartialNone, qty: 0, sizedOn: 0, sold: 0, shown: 0, lostAt: 0, askedAt: UNSET,
    cancels: 0,
  }
  pure val NO_PROTECTIVE_EXIT: ProtectiveExit = {
    state: PartialNone, answerAge: 0, sess: SessRth, waited: 0, saleQty: 0, sold: 0, exitQty: 0,
    legQty: 0,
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
    lastAskAt: UNSET,
    closedClearAt: UNSET,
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
    closedSide: Flat,
    stagedIn: SessRth,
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

  // @654 :13441-13444, when the id of a closed row is looked up next, after `clear` clear answers.
  // From the third one on the look-ups go on every minute, and one falls due at the end of the LIVE
  // block at the latest (`blockEnds`, 0 without a block). That @654 asks every ten minutes from the
  // 13th on does not move that one.
  pure def closedLookupDueAt(clear: int, since: int, blockEnds: int): int =
    if (clear <= 0) since
    else if (clear == 1) since + 10
    else if (clear == 2) since + 70
    else if (blockEnds > 0) minInt(since + 60, blockEnds)
    else since + 60

  // ---------- Lost partial sale (@664 lost_order) ----------

  // Whether the exit may be sent on this evidence. Time alone releases nothing: without an answer
  // it never goes. A sale that is not at the broker can still arrive for `cap` seconds, unless it
  // was the full end-of-day sale and regular hours still run: that one is this exit. One that is
  // still at work has to end first, and one that sold shares has to show in the position.
  pure def saleReleasesExit(state: PartialState, whole: bool, waited: int, cap: int): bool = or {
    state == PartialNotFound and (whole or waited >= cap),
    state == PartialEndedUnfilled,
    state == PartialShown,
  }

  // The states in which the sale can still sell shares, and in which it is looked up again.
  pure val SALE_IS_OPEN: Set[PartialState] = Set(
    PartialUnanswered, PartialNotFound, PartialWorking, PartialCancelRequested,
    PartialCancelRefused, PartialPendingCancel
  )
  pure val SALE_ANSWERS: Set[PartialState] = Set(
    PartialUnanswered, PartialNotFound, PartialWorking, PartialPendingCancel, PartialEndedUnfilled,
    PartialEndedFilled
  )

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

  // The route a reverse is staged with (_record_reverse_candidate). Overnight no Alpaca lane sells
  // short, so the reverse of a LONG is staged as a LONG in an inverse fund.
  pure def stagedRoute(closed: PosSide, sess: SessionKind): RevRoute =
    if (closed == Long and sess == SessOvernight) RouteInverseFund else RouteThisName

  // The route it has when it is about to be sent (resolve_reverse_candidate_for_session). A SHORT
  // under an active SSR, or overnight, leaves for the fund, however passive its price would be. One
  // that was staged for the fund stays there, whatever the session is by then.
  pure def routeWhenSent(
    staged: RevRoute, target: PosSide, sess: SessionKind, s: SsrStatus
  ): RevRoute =
    if (staged == RouteThisName and (target != Short or (sess != SessOvernight and s != SsrActive)))
      RouteThisName
    else RouteInverseFund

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
  var activeSession: SessionKind
  // leg
  var posSide: PosSide
  var posQty: int              // what the broker's position shows
  var restingStopQty: int      // shares of the resting stop, whether it can act now or not
  var posSession: SessionKind  // the session it was opened in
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
  var revTargetSide: PosSide   // the side it takes in the name its route leads to
  var revRoute: RevRoute
  var revEnqueuedAt: int
  var revClosedSide: PosSide   // ghost: the leg it reverses
  var revStagedIn: SessionKind // ghost: the session it was staged in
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

  // Shares under a protection that can act now (@664 _coverage_rows). In regular hours that is the
  // resting stop. Outside them the stop is dormant and the process watches the price instead, unless
  // its exit is held up by a lost sale: then nothing covers any share.
  val protectedQty =
    if (activeSession == SessRth) restingStopQty else if (protectiveDue) 0 else posQty
  val unprotectedShares = posQty - protectedQty
  // Shares the lost sale can still sell. They are spoken for, and no stop may promise them twice.
  // That is an account of orders and no protection: they count as unprotected.
  val reservedShares = if (SALE_IS_OPEN.contains(sale.state)) sale.qty - sale.shown else 0

  // The full end-of-day sale, and only for as long as regular hours run (@664 :9891).
  val saleIsWhole = sale.qty == sale.sizedOn and activeSession == SessRth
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
  // However many cancels went before. The ladder sends one per run, and every run asks first.
  val cancelWorkingSaleEnabled = and {
    sale.state == PartialWorking,
    saleAnswerIsCurrent,
    now - sale.lostAt >= PARTIAL_CAP_SECS,
  }
  // A sale at work or on its way out lets the ladder run from 10 s on, and the first thing that run
  // cancels is the stop.
  val releaseStopEnabled = and {
    Set(PartialWorking, PartialPendingCancel).contains(sale.state),
    saleAnswerIsCurrent,
    now - sale.lostAt >= PARTIAL_CAP_SECS,
    restingStopQty > 0,
  }

  // Somebody else's shares have shown for 10 s without a break. The next pass closes the row before
  // it asks for the order again, so no look-up goes out any more (@654 :19547-19550).
  val foreignSharesHaveStood = and {
    lost.foreignSharesSince != UNSET,
    now - lost.foreignSharesSince >= ORDER_ARRIVAL_SECS,
  }
  val openLookupIsDue = and {
    lostEntryActive,
    not(foreignSharesHaveStood),
    now >= lost.nextPermittedLostEntryLookupAt,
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

  val pendingReverseIsFresh = and {
    revPhase == RevFlatReady,
    now - revEnqueuedAt >= 0,
    now - revEnqueuedAt <= PENDING_REVERSE_TTL_SECS,
  }
  // One that is queued for the fund is under the fund's name and holds nothing back in this one.
  val reversePendingHere = revPhase == RevFlatReady and revRoute == RouteThisName
  // A pending reverse waits 60 s for the opposite side only while the process that closed the leg
  // still runs. After a restart the ledger is asked about the target side alone.
  val pendingReverseIsDue = and {
    pendingReverseIsFresh,
    reversePendingHere,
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

  action keepConfig: bool = all {
    mode' = mode, lane' = lane, watermark' = watermark, highestScan' = highestScan,
  }
  action keepScope: bool = all { keepConfig, activeSession' = activeSession }

  action keepHoldings: bool = all { posQty' = posQty, restingStopQty' = restingStopQty }

  // Everything about the leg but its size and the size of its stop.
  action keepLegTerms: bool = all {
    posSide' = posSide,
    posSession' = posSession,
    posSchedule' = posSchedule,
    legPlan' = legPlan,
    favorableTicks' = favorableTicks,
    lockTier' = lockTier,
    stopTicks' = stopTicks,
    tightestStopTicks' = tightestStopTicks,
    openedViaReverse' = openedViaReverse,
  }
  action keepLeg: bool = all { keepLegTerms, keepHoldings }

  action keepReverse: bool = all {
    revPhase' = revPhase,
    revClaimed' = revClaimed,
    revEpoch' = revEpoch,
    revTargetSide' = revTargetSide,
    revRoute' = revRoute,
    revEnqueuedAt' = revEnqueuedAt,
    revClosedSide' = revClosedSide,
    revStagedIn' = revStagedIn,
  }

  // No reverse is pending any more. `claimed`: because it was sent.
  action endReverse(claimed: bool): bool = all {
    revPhase' = RevNone,
    revClaimed' = claimed,
    revEpoch' = revEpoch,
    revTargetSide' = Flat,
    revRoute' = RouteNone,
    revEnqueuedAt' = 0,
    revClosedSide' = Flat,
    revStagedIn' = SessRth,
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
    activeSession' = SessRth,
    posSide' = Flat,
    posQty' = 0,
    restingStopQty' = 0,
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
    revRoute' = RouteNone,
    revEnqueuedAt' = 0,
    revClosedSide' = Flat,
    revStagedIn' = SessRth,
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

  // Another session begins, for example PRE_MARKET at 04:00 ET.
  action changeSession(sess: SessionKind): bool = all {
    sess != activeSession,
    activeSession' = sess,
    now' = now, epoch' = epoch,
    keepConfig, keepLeg, keepReverse, keepCooldowns, keepPartial, keepLostEntry,
  }

  // Only a newer scan generation is taken.
  action observeScan(g: int): bool = all {
    g > watermark,
    watermark' = g,
    highestScan' = maxInt(highestScan, g),
    mode' = mode, lane' = lane, activeSession' = activeSession, now' = now, epoch' = epoch,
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
      closedSide: revClosedSide,
      stagedIn: revStagedIn,
      sameProcess: epoch == revEpoch,
    },
    activeSession' = sess,
    if (acked) all {
      posSide' = side,
      posQty' = qty,
      restingStopQty' = qty,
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
    keepConfig, keepCooldowns, keepPartial, keepLiveBlock,
  }

  action submitPosition(
    side: PosSide, rawQty: int, sess: SessionKind, sched: TrailSchedule, plan: LegPlan,
    ssrSt: SsrStatus, passiveOk: bool, reg: Regime, inverseFund: bool, acked: bool
  ): bool = all {
    not(reversePendingHere),
    reentryCooldownOver(side),
    regimeAllowsEntry(side, reg, inverseFund),
    sendEntry(side, projectModeQty(mode, rawQty), sess, sched, plan, ssrSt, passiveOk, false, acked),
    if (revPhase == RevFlatReady) keepReverse else endReverse(false),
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
    routeWhenSent(revRoute, revTargetSide, sess, ssrSt) == RouteThisName,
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

  // The route leads to an inverse fund: the reverse goes on under that name and never returns. Only
  // a reverse that SSR sends there has waited out this name's cooldown first (:20958-20986).
  action reroutePendingReverse(sess: SessionKind, ssrSt: SsrStatus): bool = all {
    posSide == Flat,
    pendingReverseIsFresh,
    routeWhenSent(revRoute, revTargetSide, sess, ssrSt) == RouteInverseFund,
    revRoute == RouteInverseFund or sess == SessOvernight or pendingReverseIsDue,
    endReverse(false),
    activeSession' = sess,
    now' = now, epoch' = epoch,
    keepConfig, keepLeg, keepCooldowns, keepPartial, keepLostEntry,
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
    posSide' = posSide, posSession' = posSession, posSchedule' = posSchedule, legPlan' = legPlan,
    lockTier' = lockTier, stopTicks' = stopTicks, tightestStopTicks' = tightestStopTicks,
    openedViaReverse' = openedViaReverse,
    now' = now, epoch' = epoch,
    keepScope, keepHoldings, keepReverse, keepCooldowns, keepPartial, keepLostEntry,
  }

  // ADR-0007 ratchet: the engine's stop and tier for the favorable extreme, from the trailing
  // reference and under the profile of the session that runs now. The tier is latched even when no
  // candidate could be placed, exactly as Guard.lock_tier is. A tighter session cap moves the stop
  // at tier 0 already. Where that cap leaves no feasible stop risk.py raises and nothing moves. A
  // leg whose exit is due does not trail any more.
  action ratchetTrailingTier(nextTier: int): bool = {
    val engine =
      progressiveStop(posSide, activeSession, posSchedule, legPlan, favorableTicks, stopTicks)
    all {
      posSide != Flat,
      posQty > 0,
      not(protectiveDue),
      hardStop(
        posSide, legPlan.entryTicks, sessionInitialRiskBps(activeSession, posSchedule)
      ) > 0,
      nextTier == engine.tier,
      nextTier > lockTier or behind(posSide, stopTicks, engine.stopTicks),
      lockTier' = maxInt(lockTier, nextTier),
      stopTicks' = engine.stopTicks,
      tightestStopTicks' = better(posSide, tightestStopTicks, engine.stopTicks),
      restingStopQty' = posQty,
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
      restingStopQty' = 0,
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

  // ADR-0007 flatten-first climax reverse: flat first, then the opposite side is queued, under the
  // route of the session it is staged in. A leg that was itself opened by a reverse can
  // climax-flatten again.
  action initiateClimaxFlatten: bool = {
    val route = stagedRoute(posSide, activeSession)
    all {
      unprotectedShares == 0,
      not(protectiveDue),
      not(reversePendingHere),
      flattenLeg(CauseStop),
      keepPartial,
      revPhase' = RevFlatReady,
      revClaimed' = false,
      revEpoch' = epoch,
      revTargetSide' = if (posSide == Long and route == RouteThisName) Short else Long,
      revRoute' = route,
      revEnqueuedAt' = now,
      revClosedSide' = posSide,
      revStagedIn' = activeSession,
    }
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
    qty == posQty implies activeSession == SessRth,
    sale' = { ...NO_SALE, state: PartialUnanswered, qty: qty, sizedOn: posQty, lostAt: now },
    lastProtectiveExit' = lastProtectiveExit,
    posQty' = posQty,
    restingStopQty' = posQty - qty,
    now' = now, epoch' = epoch,
    keepScope, keepLegTerms, keepReverse, keepCooldowns, keepLostEntry,
  }

  // One look-up of the sale under its own id. `sold` is what the order shows as filled: of one that
  // is over all of it, of one at work what it has so far. Fills only grow (E7).
  action observePartialSale(answer: PartialState, sold: int): bool = all {
    SALE_IS_OPEN.contains(sale.state),
    SALE_ANSWERS.contains(answer),
    if (answer == PartialEndedFilled) sold >= maxInt(1, sale.sold) and sold <= sale.qty
    else if (Set(PartialWorking, PartialPendingCancel).contains(answer))
      sold >= sale.sold and sold < sale.qty
    else sold == 0,
    Set(PartialNotFound, PartialEndedUnfilled).contains(answer) implies sale.sold == sale.shown,
    sale' = { ...sale, state: answer, sold: maxInt(sale.sold, sold), askedAt: now },
    lastProtectiveExit' = lastProtectiveExit,
    now' = now, epoch' = epoch,
    keepScope, keepLeg, keepReverse, keepCooldowns, keepLostEntry,
  }

  // The broker's position is read, and `sold` shares of the sale are gone from it. The position is
  // the one record of what is held: every later size comes from it, also after a restart. When
  // nothing is left the leg is over, and no exit is sent (@664 _end_lifecycle_when_flat).
  action positionShowsSold(sold: int): bool = all {
    sold >= 1,
    sold >= sale.shown,
    sold <= sale.qty,
    if (sold == sale.sizedOn) all { flattenLeg(CauseStop), sale' = NO_SALE }
    else all {
      sale' = {
        ...sale,
        state: if (sale.state == PartialEndedFilled) PartialShown else sale.state,
        sold: maxInt(sale.sold, sold),
        shown: sold,
      },
      posQty' = sale.sizedOn - sold,
      restingStopQty' = restingStopQty,
      now' = now, epoch' = epoch,
      keepScope, keepLegTerms, keepCooldowns, keepLostEntry,
    },
    lastProtectiveExit' = lastProtectiveExit,
    keepReverse,
  }

  // The position has caught up with what the look-ups said (_shows_sale) ...
  action observeSaleInPosition: bool = all {
    sale.state == PartialEndedFilled or sale.sold > sale.shown,
    positionShowsSold(sale.sold),
  }

  // ... or it is ahead of them: it lacks shares that no look-up has told of yet.
  action observeFillBeforeItsLookup(sold: int): bool = all {
    SALE_IS_OPEN.contains(sale.state),
    sold > sale.sold,
    positionShowsSold(sold),
  }

  // A sale still at work after 10 s holds back the next sale, not its own cancel. The ladder has
  // cancelled the stop in the run before, and for these two runs there is one step here. What the
  // cancel did is not known until the next look-up, whether the broker took it or refused it: an
  // order that still shows as at work gets another one, one in `pending_cancel` does not.
  action sendCancelOfWorkingSale(refused: bool): bool = all {
    cancelWorkingSaleEnabled,
    sale' = {
      ...sale,
      state: if (refused) PartialCancelRefused else PartialCancelRequested,
      cancels: sale.cancels + 1,
    },
    lastProtectiveExit' = lastProtectiveExit,
    posQty' = posQty,
    restingStopQty' = 0,
    now' = now, epoch' = epoch,
    keepScope, keepLegTerms, keepReverse, keepCooldowns, keepLostEntry,
  }
  action cancelWorkingSale: bool = sendCancelOfWorkingSale(false)
  action cancelWorkingSaleIsRefused: bool = sendCancelOfWorkingSale(true)

  // The first of the two runs alone. Beside a sale in `pending_cancel` there is no second one.
  action releaseStopForTheExit: bool = all {
    releaseStopEnabled,
    posQty' = posQty,
    restingStopQty' = 0,
    now' = now, epoch' = epoch,
    keepScope, keepLegTerms, keepReverse, keepCooldowns, keepPartial, keepLostEntry,
  }

  // The exit sells what the position shows.
  action triggerProtectiveExit: bool = all {
    triggerProtectiveExitEnabled,
    flattenLeg(CauseStop),
    lastProtectiveExit' = {
      state: sale.state, answerAge: now - sale.askedAt, sess: activeSession,
      waited: now - sale.lostAt, saleQty: sale.qty, sold: sale.sold, exitQty: posQty,
      legQty: sale.sizedOn,
    },
    sale' = NO_SALE,
    keepReverse,
  }

  // ---------- Restart ----------

  // #640 (ADR-0044) for the reverse. The cooldown record in memory is gone in every mode, and
  // nothing rebuilds it (:23174, :20366-20419). @654 for a lost entry: the look-ups of an open row
  // live in memory and begin anew; a closed row's id comes back from the ledger with one answer
  // counted. @664 for a lost sale: its id and its sizes come back from the ledger and its 10 s start
  // again. The position is the broker's and stays what it is, without the shares already sold. A
  // reverse that is restored keeps the route it was staged with.
  action restartProcess: bool = {
    val nextRev = restartReversePhase(mode, revPhase, now - revEnqueuedAt)
    all {
      epoch' = epoch + 1,
      revPhase' = nextRev,
      revClaimed' = revClaimed,
      revEpoch' = revEpoch,
      revTargetSide' = if (nextRev == RevNone) Flat else revTargetSide,
      revRoute' = if (nextRev == RevNone) RouteNone else revRoute,
      revEnqueuedAt' = if (nextRev == RevNone) 0 else revEnqueuedAt,
      revClosedSide' = if (nextRev == RevNone) Flat else revClosedSide,
      revStagedIn' = if (nextRev == RevNone) SessRth else revStagedIn,
      memory' = NO_MEMORY,
      sale' =
        if (Set(PartialNone, PartialEndedUnfilled).contains(sale.state)) sale
        else { ...sale, state: PartialUnanswered, lostAt: now, askedAt: UNSET },
      lastProtectiveExit' = lastProtectiveExit,
      lost' =
        if (lost.phase == LostOpen) {
          ...lost,
          clear404s: 0,
          nextPermittedLostEntryLookupAt: now,
          firstAskAt: UNSET,
          clearAskedAt: [],
          foreignSharesSince: UNSET,
          lastAskAt: UNSET,
        } else if (lost.phase == LostClosed) {
          ...lost,
          clear404s: 1,
          nextPermittedLostEntryLookupAt: closedLookupDueAt(1, lost.closedAt, 0),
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

  // @654 _give_up_entry, the only way out of LostOpen. `seen` is the record with what this pass has
  // learned, `closedAfter` the seconds from the start of the pass to the closed row. LIVE blocks the
  // name for 24 h from the send time. The target-side gate of a reverse sees the closed row. The
  // ordinary gate skips it: its close cause is a refused entry. @654 puts three clear answers on
  // record for a row that the fourth one closed. From three on the number makes no difference. The
  // ghost records whether the broker's answers support the closure.
  action giveUpLostEntry(seen: LostEntry, closedAfter: int): bool = {
    val blockEnds = if (mode == LIVE) lost.sentAt + LIVE_BLOCK_24H_SECS else 0
    val backedBy404s =
      seen.clearAskedAt.length() == LOST_ENTRY_404_THRESHOLD
      and clearLookupsAreSpaced(seen.clearAskedAt)
    val backedByForeignShares = and {
      lost.foreignSharesSince != UNSET,
      now - lost.foreignSharesSince >= ORDER_ARRIVAL_SECS,
    }
    all {
      lost' = {
        ...seen,
        phase: LostClosed,
        closedAt: now,
        nextPermittedLostEntryLookupAt: closedLookupDueAt(seen.clear404s, now, blockEnds),
        closedWithoutEvidence:
          lost.closedWithoutEvidence or not(backedBy404s or backedByForeignShares),
      },
      liveBlockActive' = (mode == LIVE or liveBlockActive),
      liveBlockUntil' = if (mode == LIVE) blockEnds else liveBlockUntil,
      longRowClosedAt' = if (lost.side == Long) now + closedAfter else longRowClosedAt,
      shortRowClosedAt' = if (lost.side == Short) now + closedAfter else shortRowClosedAt,
      lastFlatAt' = lastFlatAt,
      longCooldownUntil' = longCooldownUntil,
      shortCooldownUntil' = shortCooldownUntil,
      lastExit' = lastExit,
      memory' = memory,
      lastSend' = lastSend,
      now' = now + closedAfter, epoch' = epoch,
      keepScope, keepLeg, keepReverse, keepPartial,
    }
  }

  // A clear "not found" that arrives `tookSecs` after the look-up went out. @654 reads the clock
  // before the request (:19539), so the next look-up is measured from the start of this one: not
  // from its answer, and not from the send time of the entry. The fourth one closes the row in the
  // same pass (:19602-19610).
  action observeLostEntry404After(tookSecs: int): bool = {
    val seen = {
      ...lost,
      clear404s: lost.clear404s + 1,
      nextPermittedLostEntryLookupAt: now + waitAfterClear404(lost.clear404s),
      firstAskAt: if (lost.firstAskAt == UNSET) now else lost.firstAskAt,
      clearAskedAt: lost.clearAskedAt.append(now),
      lastAskAt: now,
    }
    all {
      openLookupIsDue,
      tookSecs >= 0,
      if (seen.clear404s >= LOST_ENTRY_404_THRESHOLD) giveUpLostEntry(seen, tookSecs)
      else all {
        lost' = seen,
        now' = now + tookSecs,
        keepLiveBlock,
        keepAllButLostEntryAndClock,
      },
    }
  }
  action observeLostEntry404: bool = observeLostEntry404After(0)

  // A look-up without an answer (time-out, 5xx). It is rescheduled and counts for nothing.
  action observeLostEntryUnansweredAfter(tookSecs: int): bool = {
    val first = if (lost.firstAskAt == UNSET) now else lost.firstAskAt
    all {
      openLookupIsDue,
      tookSecs >= 0,
      lost' = {
        ...lost,
        nextPermittedLostEntryLookupAt: now + minInt(now - first, ORDER_ARRIVAL_SECS),
        firstAskAt: first,
        lastAskAt: now,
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

  // Somebody else's shares in every reading of the broker's positions for 10 s or more. The pass
  // that finds this closes the row and asks for nothing, so no clear answer is added.
  action closeLostEntryByForeignShares: bool = all {
    lostEntryActive,
    foreignSharesHaveStood,
    giveUpLostEntry(lost, 0),
  }

  // One look-up of a closed row's id, as long as it holds the name. A clear answer counts, and at or
  // after the end of the LIVE block the same answer ends that block, too (:13461-13466). An
  // unanswered one does neither. After a time-out @654 waits 10 s, after a 5xx it asks at once.
  action lookUpClosedEntry(answered: bool): bool = {
    val clear = lost.clear404s + 1
    val endsBlock = answered and liveBlockActive and now >= liveBlockUntil
    all {
      lost.phase == LostClosed,
      liveBlockedNow or lostNameBlocked,
      now >= lost.nextPermittedLostEntryLookupAt,
      lost' =
        if (not(answered)) lost
        else {
          ...lost,
          clear404s: clear,
          nextPermittedLostEntryLookupAt: closedLookupDueAt(
            clear, if (clear > 3) now else lost.closedAt,
            if (liveBlockActive and not(endsBlock)) liveBlockUntil else 0
          ),
          closedClearAt: now,
        },
      liveBlockActive' = (liveBlockActive and not(endsBlock)),
      liveBlockUntil' = if (endsBlock) 0 else liveBlockUntil,
      keepAllButLostEntry,
    }
  }
  action observeClosedLostOrder404: bool = lookUpClosedEntry(true)

  // The look-up that can end the 24 h block. The clock alone never does.
  action releaseLiveBlockWithLookup(lookupOk: bool): bool = all {
    mode == LIVE,
    liveBlockActive,
    now >= liveBlockUntil,
    lookUpClosedEntry(lookupOk),
  }

  // ---------- Bounded exploration ----------

  // The simulator tries every combination of the later draws before it gives a refused one up. So a
  // guard that needs no choice comes first, and each choice is tested before the next one is drawn.
  // The actions keep their own guards; what they refuse is replayed by the negative tests.
  action openAny: bool = all {
    posSide == Flat,
    not(reversePendingHere),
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
    pendingReverseIsFresh,
    {
      nondet sess = oneOf(SESSIONS)
      nondet ssrSt = oneOf(SSR_STATES)
      nondet passiveOk = oneOf(BOOLS)
      if (routeWhenSent(revRoute, revTargetSide, sess, ssrSt) == RouteInverseFund)
        reroutePendingReverse(sess, ssrSt)
      else all {
        pendingReverseIsDue,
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
    nondet answer = oneOf(SALE_ANSWERS)
    nondet sold = oneOf(if (answer == PartialEndedFilled) Set(1, 2, 4, 10)
      else if (Set(PartialWorking, PartialPendingCancel).contains(answer)) Set(0, 2)
      else Set(0))
    observePartialSale(answer, sold)
  }

  // One run of the exit ladder once the 10 s are over: it acts on what it knows, or asks again.
  action nextLadderRun: bool = all {
    protectiveDue,
    if (now - sale.lostAt < PARTIAL_DEADLINE_SECS)
      advanceTime(PARTIAL_DEADLINE_SECS - (now - sale.lostAt))
    else if (triggerProtectiveExitEnabled) triggerProtectiveExit
    else if (cancelWorkingSaleEnabled)
      any { cancelWorkingSale, cancelWorkingSaleIsRefused, releaseStopForTheExit }
    else if (sale.state == PartialEndedFilled) observeSaleInPosition
    else any {
      lookUpSaleAny,
      // After a cancel, the answer that the order is at work all the same.
      all { sale.cancels > 0, observePartialSale(PartialWorking, sale.sold) },
    },
  }

  action partialSaleAny: bool = any {
    { nondet qty = oneOf(Set(1, 4, 10)) startPartialSale(qty) },
    lookUpSaleAny,
    observeSaleInPosition,
    { nondet sold = oneOf(Set(1, 2, 4)) observeFillBeforeItsLookup(sold) },
    cancelWorkingSale,
    releaseStopForTheExit,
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
    closeLostEntryByForeignShares,
    { nondet answered = oneOf(BOOLS) lookUpClosedEntry(answered) },
    releaseLiveBlockWithLookup(true),
  }

  action environmentAny: bool = any {
    { nondet dt = oneOf(Set(1, 5, 10, 20, 30, 60, 301, 86400)) advanceTime(dt) },
    { nondet sess = oneOf(SESSIONS) changeSession(sess) },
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
    all { posSide != Flat, { nondet tier = oneOf(0.to(MAX_LOCK_TIER)) ratchetTrailingTier(tier) } },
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

  // Outside a lost sale every share is covered, and the resting stop has the size of the leg.
  val invNoGapWithoutALostSale =
    not(protectiveDue) implies (unprotectedShares == 0 and restingStopQty == posQty)

  // While an exit waits for a lost sale there is a gap, and it is reported in full: what is held
  // without what the stop covers now. Shares that are reserved for the sale are not covered by that,
  // and the stop never promises them a second time. A cancel of the sale leaves no stop behind.
  val invCoverageGapIsReported = protectiveDue implies and {
    activeSession == SessRth implies unprotectedShares == posQty - restingStopQty,
    activeSession != SessRth implies unprotectedShares == posQty,
    unprotectedShares >= reservedShares,
    0 <= restingStopQty and restingStopQty + reservedShares <= posQty,
    sale.cancels > 0 implies restingStopQty == 0,
  }

  // The leg is what was held when the sale was sent, without what the position shows as sold. A
  // restart changes nothing about it.
  val invHoldingsFollowTheSale = protectiveDue implies and {
    posQty == sale.sizedOn - sale.shown,
    0 <= sale.shown and sale.shown <= sale.sold and sale.sold <= sale.qty,
  }

  // A protective exit sells shares. A leg that the lost sale has sold in full ends without one.
  val invProtectiveExitSellsShares =
    lastProtectiveExit.state != PartialNone implies lastProtectiveExit.exitQty >= 1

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
    // The break-even trigger differs between sessions, and the tier outlives the one it came from.
    SESSIONS.exists(sess =>
      lockTier <= earnedTier(posSide, sess, posSchedule, legPlan, favorableTicks)),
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
  val invFlattenBeforeReverseOpen = reversePendingHere implies (posSide == Flat and posQty == 0)

  // A reverse is pending under the route of the session it was staged in, across every change of
  // session and every restart. Overnight the reverse of a LONG is a LONG in the fund.
  val invStagedRouteIsKept = (revPhase == RevFlatReady) implies and {
    (revClosedSide == Long and revStagedIn == SessOvernight) iff revRoute == RouteInverseFund,
    revRoute == RouteInverseFund implies revTargetSide == Long,
    revRoute == RouteThisName implies revTargetSide == (if (revClosedSide == Long) Short else Long),
  }

  // Once the broker's answer allows it, the exit, or the cancel of a sale still at work, can go: the
  // cancel as often as the order shows as at work, no matter how many went before. Stated with the
  // 10 s of @664 and not with the cap of this instance. A sale nobody has answered for is not on
  // this list: there the exit has to wait, however long it takes.
  val invNoProtectiveDeadlock = and {
    (protectiveDue and or {
      sale.state == PartialEndedUnfilled,
      sale.state == PartialShown,
      sale.state == PartialNotFound and sale.askedAt == now
        and ((sale.qty == sale.sizedOn and activeSession == SessRth)
          or now - sale.lostAt >= PARTIAL_DEADLINE_SECS),
    }) implies triggerProtectiveExitEnabled,
    (sale.state == PartialWorking and sale.askedAt == now
      and now - sale.lostAt >= PARTIAL_DEADLINE_SECS)
    implies cancelWorkingSaleEnabled,
  }

  // No protective exit went out while the lost sale could still sell shares, and the two together
  // sold exactly the leg. The states are listed apart from `saleReleasesExit`.
  val invExitWaitsForSaleEvidence = lastProtectiveExit.state == PartialNone or and {
    Set(PartialNotFound, PartialEndedUnfilled, PartialShown).contains(lastProtectiveExit.state),
    lastProtectiveExit.state == PartialNotFound implies and {
      lastProtectiveExit.answerAge == 0,
      (lastProtectiveExit.saleQty == lastProtectiveExit.legQty
        and lastProtectiveExit.sess == SessRth)
      or lastProtectiveExit.waited >= PARTIAL_DEADLINE_SECS,
    },
    lastProtectiveExit.exitQty + lastProtectiveExit.sold == lastProtectiveExit.legQty,
  }

  // The look-ups with a clear answer went out 10, 20 and 30 s or more after one another.
  val invLostEntryLookupsAreSpaced = lostEntryActive implies and {
    lost.clear404s == lost.clearAskedAt.length(),
    clearLookupsAreSpaced(lost.clearAskedAt),
  }

  // The fourth clear answer closes the row in the same step, so no open row ever has four.
  val invFourthClearAnswerClosesTheRow =
    lostEntryActive implies lost.clear404s < LOST_ENTRY_404_THRESHOLD

  // Once somebody else's shares have shown for 10 s no look-up of the open row goes out any more.
  val invForeignSharesCloseBeforeALookup =
    lost.foreignSharesSince != UNSET implies lost.lastAskAt < lost.foreignSharesSince + 10

  // A clear answer about the closed row at or after the end of the LIVE block leaves no block.
  val invClearAnswerEndsTheLiveBlock = liveBlockActive implies lost.closedClearAt < liveBlockUntil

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
      lastSend.closedSide == (if (lastSend.side == Long) Short else Long),
      lastSend.side == Short implies lastSend.stagedIn != SessOvernight,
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
      not(reversePendingHere),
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

  invariant noGapWithoutALostSale = invNoGapWithoutALostSale
  invariant coverageGapIsReported = invCoverageGapIsReported
  invariant holdingsFollowTheSale = invHoldingsFollowTheSale
  invariant protectiveExitSellsShares = invProtectiveExitSellsShares
  invariant legSideAndQtyAgree = invLegSideAndQtyAgree
  invariant monotoneTrailingFloor = invMonotoneTrailingFloor
  invariant pennyLongLocksNoProfitInOneTick = invPennyLongLocksNoProfitInOneTick
  invariant losingExitKeepsLossCooldown = invLosingExitKeepsLossCooldown
  invariant liveStageE2eOneShareCap = invLiveStageE2eOneShareCap
  invariant flattenBeforeReverseOpen = invFlattenBeforeReverseOpen
  invariant stagedRouteIsKept = invStagedRouteIsKept
  invariant noProtectiveDeadlock = invNoProtectiveDeadlock
  invariant exitWaitsForSaleEvidence = invExitWaitsForSaleEvidence
  invariant lostEntryLookupsAreSpaced = invLostEntryLookupsAreSpaced
  invariant fourthClearAnswerClosesTheRow = invFourthClearAnswerClosesTheRow
  invariant foreignSharesCloseBeforeALookup = invForeignSharesCloseBeforeALookup
  invariant clearAnswerEndsTheLiveBlock = invClearAnswerEndsTheLiveBlock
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

  // The ratchet runs under the session of the print. A leg from regular hours with its stop 2 % away
  // is held to the 1 % of OVERNIGHT from the first print there on, without any tier, and earns tier
  // 1 at 30 bps instead of 40. Back in regular hours the stop and the tier stay.
  run ratchetFollowsTheActiveSessionTest =
    initMode(PAPER)
      .then(openPosition(Long, 10, SessRth, SchedBaseline, legAt100(Long, 200), SsrClear, true, RegKnownBull, false))
      .then(changeSession(SessOvernight))
      .then(ratchetTrailingTier(0))
      .expect(stopTicks == 990000 and lockTier == 0 and invMonotoneTrailingFloor)
      .then(advanceFavorableExcursion(favAt(Long, USD_100, 30)))
      .then(ratchetTrailingTier(1))
      .expect(stopTicks == 1001000 and lockTier == 1)
      .then(changeSession(SessRth))
      .then(advanceFavorableExcursion(favAt(Long, USD_100, 39)))
      .then(ratchetTrailingTier(0))
      .fail()

  // Tier 1 is earned in regular hours at 40 bps, though no lock fits under $1.01. PRE_MARKET asks for
  // 45 bps and holds the stop to 1.5 %: the stop moves, and the tier is not taken back.
  run tierOutlivesTheSessionThatEarnedItTest =
    initMode(PAPER)
      .then(openPosition(Long, 10, SessRth, SchedBaseline, planAt(Long, USD_1, 200, 0), SsrClear, true, RegKnownBull, false))
      .then(advanceFavorableExcursion(10040))
      .then(ratchetTrailingTier(1))
      .expect(stopTicks == 9800 and lockTier == 1)
      .then(changeSession(SessPreMarket))
      .then(ratchetTrailingTier(0))
      .expect(stopTicks == 9850 and lockTier == 1 and invMonotoneTrailingFloor)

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

  // Ten shares, four of them in a sale that got no answer. The stop covers the other six, and the
  // four have no protection: they are reserved for the sale, which is not the same.
  action fourOfTenInALostSale: bool =
    initMode(PAPER)
      .then(openPosition(Long, 10, SessRth, SchedBaseline, legAt100(Long, 100), SsrClear, true, RegKnownBull, false))
      .then(startPartialSale(4))
      .expect(posQty == 10 and protectedQty == 6 and unprotectedShares == 4 and reservedShares == 4)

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
      .expect(unprotectedShares == 4 and invCoverageGapIsReported)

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

  // Held, stopped and unprotected as @664 _coverage_rows gives them for the same leg: 10/6/4, 8/6/2
  // and 6/6/0. The reservation shrinks with every fill, and the gap follows the position alone.
  run coverageGapFollowsThePositionTest =
    fourOfTenInALostSale
      .then(observeFillBeforeItsLookup(2))
      .expect((posQty, protectedQty, unprotectedShares, reservedShares) == (8, 6, 2, 2))
      .then(observePartialSale(PartialEndedFilled, 4))
      .expect((posQty, protectedQty, unprotectedShares, reservedShares) == (8, 6, 2, 0))
      .then(observeSaleInPosition)
      .expect((posQty, protectedQty, unprotectedShares, reservedShares) == (6, 6, 0, 0))
      .expect(invCoverageGapIsReported and invHoldingsFollowTheSale)

  // 10/0/10: beside the full end-of-day sale there is no stop at all.
  run wholeSaleLeavesNoShareCoveredTest =
    initMode(PAPER)
      .then(openPosition(Long, 10, SessRth, SchedBaseline, legAt100(Long, 100), SsrClear, true, RegKnownBull, false))
      .then(startPartialSale(10))
      .expect((posQty, protectedQty, unprotectedShares) == (10, 0, 10) and invCoverageGapIsReported)

  // After the close the six are under a stop that is dormant, and the process that would watch them
  // instead is held up by the lost sale. Without one it covers the whole leg.
  run lostSaleAfterTheCloseCoversNothingTest =
    initMode(PAPER)
      .then(openPosition(Long, 10, SessRth, SchedBaseline, legAt100(Long, 100), SsrClear, true, RegKnownBull, false))
      .then(changeSession(SessAfterHours))
      .expect(unprotectedShares == 0 and invNoGapWithoutALostSale)
      .then(startPartialSale(4))
      .expect((posQty, restingStopQty, unprotectedShares) == (10, 6, 10) and invCoverageGapIsReported)
      .then(changeSession(SessRth))
      .expect(unprotectedShares == 4)

  // A sale still at work: at 10 s its cancel may go, the exit not before it has ended and the
  // position shows the four. Then six are left to sell. The stop went before the cancel, so in
  // between nothing covers any share.
  run workingSaleIsCancelledAndItsFillReconciledTest =
    fourOfTenInALostSale
      .then(advanceTime(9))
      .then(observePartialSale(PartialWorking, 0))
      .expect(not(cancelWorkingSaleEnabled) and not(releaseStopEnabled))
      .then(advanceTime(1))
      .then(observePartialSale(PartialWorking, 0))
      .expect(cancelWorkingSaleEnabled and not(triggerProtectiveExitEnabled) and invNoProtectiveDeadlock)
      .then(cancelWorkingSale)
      .expect((posQty, protectedQty, unprotectedShares) == (10, 0, 10))
      .then(advanceTime(1))
      .then(observePartialSale(PartialEndedFilled, 4))
      .expect(not(triggerProtectiveExitEnabled) and invNoProtectiveDeadlock)
      .then(observeSaleInPosition)
      .then(triggerProtectiveExit)
      .expect(posSide == Flat and lastProtectiveExit.exitQty == 6 and invExitWaitsForSaleEvidence)

  // An order that stays `new` gets a cancel in every run: at 10, 11 and 60 s. Neither one that was
  // sent nor one that was refused uses the next one up.
  run saleThatStaysAtWorkIsCancelledAgainTest =
    fourOfTenInALostSale
      .then(advanceTime(10))
      .then(observePartialSale(PartialWorking, 0))
      .then(cancelWorkingSale)
      .expect(sale.state == PartialCancelRequested and invNoProtectiveDeadlock)
      .then(advanceTime(1))
      .then(observePartialSale(PartialWorking, 0))
      .then(cancelWorkingSaleIsRefused)
      .expect(sale.state == PartialCancelRefused and invNoProtectiveDeadlock)
      .then(advanceTime(49))
      .then(observePartialSale(PartialWorking, 0))
      .expect(now == 60 and cancelWorkingSaleEnabled and not(triggerProtectiveExitEnabled))
      .then(cancelWorkingSale)
      .expect(sale.cancels == 3)

  // The same with two of the four sold already. The position is without them at once, so eight are
  // held, and eight are sold when the rest of the sale has been cancelled.
  run partlyFilledSaleAtWorkIsCancelledAgainTest =
    fourOfTenInALostSale
      .then(advanceTime(10))
      .then(observePartialSale(PartialWorking, 2))
      .then(observeSaleInPosition)
      .expect(sale.state == PartialWorking and posQty == 8 and unprotectedShares == 2)
      .then(cancelWorkingSale)
      .then(advanceTime(1))
      .then(observePartialSale(PartialWorking, 2))
      .expect(cancelWorkingSaleEnabled and unprotectedShares == 8)
      .then(cancelWorkingSale)
      .then(advanceTime(1))
      .then(observePartialSale(PartialPendingCancel, 2))
      .expect(not(cancelWorkingSaleEnabled) and not(triggerProtectiveExitEnabled))
      .then(advanceTime(1))
      .then(observePartialSale(PartialEndedFilled, 2))
      .then(observeSaleInPosition)
      .then(triggerProtectiveExit)
      .expect(sale == NO_SALE and lastProtectiveExit.exitQty == 8 and lastProtectiveExit.sold == 2)

  // `pending_cancel` can end with the order at work again. Then the next cancel may go.
  run cancelThatFailsAtTheVenueIsSentAgainTest =
    fourOfTenInALostSale
      .then(advanceTime(10))
      .then(observePartialSale(PartialPendingCancel, 0))
      .expect(not(cancelWorkingSaleEnabled) and releaseStopEnabled)
      .then(releaseStopForTheExit)
      .expect((posQty, protectedQty, unprotectedShares) == (10, 0, 10))
      .then(advanceTime(1))
      .then(observePartialSale(PartialWorking, 0))
      .expect(cancelWorkingSaleEnabled and invNoProtectiveDeadlock)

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

  // Across the close it is no day order any more. The same 404 waits out the 10 s then, at 1 s and
  // at 9 s, and a sale lost after hours is never a full one in this sense.
  run wholeSaleCrossingTheCloseWaitsTenSecondsTest =
    initMode(PAPER)
      .then(openPosition(Long, 10, SessRth, SchedBaseline, legAt100(Long, 100), SsrClear, true, RegKnownBull, false))
      .then(startPartialSale(10))
      .then(advanceTime(1))
      .then(changeSession(SessAfterHours))
      .then(observePartialSale(PartialNotFound, 0))
      .expect(not(saleIsWhole) and not(triggerProtectiveExitEnabled) and invNoProtectiveDeadlock)
      .then(advanceTime(8))
      .then(observePartialSale(PartialNotFound, 0))
      .expect(now == 9 and not(triggerProtectiveExitEnabled))
      .then(advanceTime(1))
      .then(observePartialSale(PartialNotFound, 0))
      .then(triggerProtectiveExit)
      .expect(now == 10 and lastProtectiveExit.exitQty == 10 and invExitWaitsForSaleEvidence)

  // Two of the four are sold and the position shows eight. A restart forgets the answer and not the
  // position: the exit that a later 404 releases sells eight.
  run restartKeepsWhatTheSaleHasSoldTest =
    fourOfTenInALostSale
      .then(observePartialSale(PartialEndedFilled, 2))
      .then(observeSaleInPosition)
      .then(restartProcess)
      .expect(sale.state == PartialUnanswered and posQty == 8 and unprotectedShares == 2)
      .then(advanceTime(10))
      .then(observePartialSale(PartialNotFound, 0))
      .then(triggerProtectiveExit)
      .expect((lastProtectiveExit.legQty, lastProtectiveExit.exitQty, lastProtectiveExit.sold) == (10, 8, 2))
      .expect(invExitWaitsForSaleEvidence and invProtectiveExitSellsShares)

  // Found again after the restart, the sale is compared with the size it was sent for. The position
  // of eight shows it, and the two are not taken off a second time.
  run saleFoundAgainAfterARestartCountsOnceTest =
    fourOfTenInALostSale
      .then(observePartialSale(PartialEndedFilled, 2))
      .then(observeSaleInPosition)
      .then(restartProcess)
      .then(observePartialSale(PartialEndedFilled, 2))
      .then(observeSaleInPosition)
      .expect(now == 0 and sale.state == PartialShown and posQty == 8)
      .then(triggerProtectiveExit)
      .expect(lastProtectiveExit.exitQty == 8)

  // One share, sold in full by the lost sale: the leg is over, its cooldown runs, and no exit of
  // zero shares goes out.
  run fullyFilledSaleEndsTheLegWithoutAnExitTest =
    initMode(LIVE)
      .then(openPosition(Long, 1, SessRth, SchedBaseline, legAt100(Long, 100), SsrClear, true, RegKnownBull, false))
      .then(startPartialSale(1))
      .then(observePartialSale(PartialEndedFilled, 1))
      .then(observeSaleInPosition)
      .expect(posSide == Flat and posQty == 0 and not(protectiveDue) and longCooldownUntil == 60)
      .expect(lastProtectiveExit == NO_PROTECTIVE_EXIT)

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

  // The reverse of a LONG that is closed overnight is staged for the fund. It keeps that route when
  // PRE_MARKET begins at 04:00 ET, and over a restart.
  action overnightLongIsClimaxFlattened: bool =
    initMode(PAPER)
      .then(openPosition(Long, 1, SessOvernight, SchedBaseline, legAt100(Long, 100), SsrClear, true, RegKnownBull, false))
      .then(initiateClimaxFlatten)
      .expect(revRoute == RouteInverseFund and revTargetSide == Long and invStagedRouteIsKept)

  run overnightRouteOutlivesTheRolloverTest =
    overnightLongIsClimaxFlattened
      .then(advanceTime(60))
      .then(changeSession(SessPreMarket))
      .expect(pendingReverseIsFresh and revRoute == RouteInverseFund and not(pendingReverseIsDue))
      .then(restartProcess)
      .expect(revPhase == RevFlatReady and revRoute == RouteInverseFund and invStagedRouteIsKept)
      .then(reroutePendingReverse(SessPreMarket, SsrClear))
      .expect(posSide == Flat and revPhase == RevNone and not(revClaimed))

  // Queued under the fund's name, it holds no ordinary entry in this one back (:26033).
  run reverseForTheFundLeavesThisNameFreeTest =
    initConfig(PAPER, LanePA1)
      .then(openPosition(Long, 1, SessOvernight, SchedBaseline, legAt100(Long, 100), SsrClear, true, RegKnownBull, false))
      .then(initiateClimaxFlatten)
      .then(advanceTime(30))
      .then(openPosition(Long, 1, SessOvernight, SchedBaseline, legAt100(Long, 100), SsrClear, true, RegKnownBull, false))
      .expect(posSide == Long and not(openedViaReverse) and revRoute == RouteInverseFund)
      .expect(invFlattenBeforeReverseOpen and invStagedRouteIsKept)

  // A direct SHORT that is pending when OVERNIGHT begins leaves at once, without the 60 s: the
  // cooldown belongs to this name, and the fund is another one (:20958-20986).
  run directReverseLeavesWhenOvernightBeginsTest =
    initMode(PAPER)
      .then(openPosition(Long, 1, SessAfterHours, SchedBaseline, legAt100(Long, 100), SsrClear, true, RegKnownBull, false))
      .then(initiateClimaxFlatten)
      .expect(revRoute == RouteThisName and revTargetSide == Short)
      .then(advanceTime(1))
      .then(reroutePendingReverse(SessOvernight, SsrClear))
      .expect(now == 1 and activeSession == SessOvernight and revPhase == RevNone)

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

  // A lost entry closed by the fourth of its clear answers, at 0, 10, 30 and 60 s.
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
      .expect(now == 120 and not(lostEntryActive) and liveBlockUntil == 86400)

  // A late third answer moves the fourth one with it: 0, 10 and 59 s, then not before 89 s.
  run delayedThird404DelaysTheFourthTest =
    thirdClearAnswerAt59s
      .expect(nextPermittedLostEntryLookupAt == 89 and invLostEntryLookupsAreSpaced)
      .then(advanceTime(30))
      .then(observeLostEntry404)
      .expect(now == 89 and not(lostEntryActive) and invLostEntryClosesOnBrokerEvidenceOnly)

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

  // The fourth clear answer is the closure. No open row with four of them is left behind that would
  // need a second step, also when that answer takes its time: the row is closed when it is in, and
  // the look-ups that follow count from when it was asked.
  run fourthClearAnswerClosesTheRowTest =
    initMode(LIVE)
      .then(beginLostEntryProbe)
      .then(observeLostEntry404)
      .then(advanceTime(10))
      .then(observeLostEntry404)
      .then(advanceTime(20))
      .then(observeLostEntry404)
      .then(advanceTime(30))
      .expect(lostEntryActive and lostEntry404Count == 3)
      .then(observeLostEntry404After(5))
      .expect(lost.phase == LostClosed and lostEntry404Count == 4 and invFourthClearAnswerClosesTheRow)
      .expect(now == 65 and longRowClosedAt == 65 and nextPermittedLostEntryLookupAt == 120)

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

  // Clear answers beside somebody else's shares: at 10 s the pass closes the row and asks nothing,
  // so the one answer from 0 s is all there is. The shares are gone at 11 s, and the name stays
  // blocked until the second answer at 20 s.
  run foreignSharesCloseBeforeTheSecondLookupTest =
    initMode(PAPER)
      .then(beginLostEntryProbe)
      .then(observeForeignShares)
      .then(observeLostEntry404)
      .then(advanceTime(10))
      .expect(foreignSharesHaveStood and not(openLookupIsDue))
      .then(closeLostEntryByForeignShares)
      .expect(lostEntry404Count == 1 and invForeignSharesCloseBeforeALookup)
      .then(advanceTime(1))
      .then(observeNoForeignShares)
      .expect(now == 11 and nameUnavailable and nextPermittedLostEntryLookupAt == 20)
      .then(advanceTime(9))
      .expect(nameUnavailable)
      .then(observeClosedLostOrder404)
      .expect(now == 20 and lostEntry404Count == 2 and not(nameUnavailable))
      .then(beginLostEntryProbe)
      .expect(lostEntryActive)

  // Gone again before the pass at 10 s, the shares close nothing and the look-ups go on.
  run shortLivedForeignSharesLeaveTheLookupsAloneTest =
    initMode(PAPER)
      .then(beginLostEntryProbe)
      .then(observeForeignShares)
      .then(observeLostEntry404)
      .then(advanceTime(10))
      .then(observeNoForeignShares)
      .then(observeLostEntry404)
      .expect(lostEntryActive and lostEntry404Count == 2 and nextPermittedLostEntryLookupAt == 30)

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

  // LIVE, 24 h after the send, after a restart: one clear answer is the second on record and ends the
  // block as well. Two of them would let the name out later than @654 does.
  run oneAnswerEndsTheLiveBlockAfterARestartTest =
    entryLostAndClosedAt60s(LIVE)
      .then(advanceTime(86340))
      .then(restartProcess)
      .expect(now == 86400 and lostEntry404Count == 1 and liveBlockedNow and lostNameBlocked)
      .then(releaseLiveBlockWithLookup(true))
      .expect(lostEntry404Count == 2 and not(liveBlockedNow) and not(nameUnavailable))
      .expect(invClearAnswerEndsTheLiveBlock)
      .then(openPosition(Long, 1, SessRth, SchedBaseline, legAt100(Long, 200), SsrClear, true, RegKnownBull, false))
      .expect(posSide == Long)

  // The look-ups of a closed row, 10, 60 and 60 s apart. From the third answer on one falls due at
  // the end of the block at the latest. After two answers that is not so: a row closed at 86395 s is
  // asked about at 86465 s, and the block of 86400 s lasts that long.
  run closedRowLookupScheduleTest =
    initMode(LIVE)
      .expect(and {
        closedLookupDueAt(0, 60, 86400) == 60,
        closedLookupDueAt(1, 60, 86400) == 70,
        closedLookupDueAt(2, 60, 86400) == 130,
        closedLookupDueAt(3, 60, 86400) == 120,
        closedLookupDueAt(4, 86370, 86400) == 86400,
        closedLookupDueAt(2, 86395, 86400) == 86465,
        closedLookupDueAt(4, 60, 0) == 120,
      })
      .then(beginLostEntryProbe)
      .then(advanceTime(86380))
      .then(observeLostEntry404)
      .then(advanceTime(5))
      .then(observeForeignShares)
      .then(advanceTime(5))
      .then(observeLostEntry404)
      .then(advanceTime(5))
      .then(closeLostEntryByForeignShares)
      .expect(now == 86395 and lostEntry404Count == 2 and nextPermittedLostEntryLookupAt == 86465)
      .then(observeNoForeignShares)
      .then(advanceTime(70))
      .then(observeClosedLostOrder404)
      .expect(not(liveBlockActive) and not(nameUnavailable))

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

  // ... nor one whose cancel was sent ...
  run negExitBesideARequestedCancelDeniedTest =
    fourOfTenInALostSale
      .then(advanceTime(10))
      .then(observePartialSale(PartialWorking, 0))
      .then(cancelWorkingSale)
      .then(triggerProtectiveExit)
      .fail()

  // ... or refused ...
  run negExitBesideARefusedCancelDeniedTest =
    fourOfTenInALostSale
      .then(advanceTime(10))
      .then(observePartialSale(PartialWorking, 0))
      .then(cancelWorkingSaleIsRefused)
      .then(triggerProtectiveExit)
      .fail()

  // ... or is still pending.
  run negExitBesideAPendingCancelDeniedTest =
    fourOfTenInALostSale
      .then(advanceTime(10))
      .then(observePartialSale(PartialPendingCancel, 0))
      .then(triggerProtectiveExit)
      .fail()

  // No second cancel for an order that is in `pending_cancel` ...
  run negCancelOfAPendingCancelDeniedTest =
    fourOfTenInALostSale
      .then(advanceTime(10))
      .then(observePartialSale(PartialWorking, 0))
      .then(cancelWorkingSale)
      .then(advanceTime(1))
      .then(observePartialSale(PartialPendingCancel, 0))
      .then(cancelWorkingSale)
      .fail()

  // ... and none without a look-up after the first one.
  run negCancelWithoutANewLookupDeniedTest =
    fourOfTenInALostSale
      .then(advanceTime(10))
      .then(observePartialSale(PartialWorking, 0))
      .then(cancelWorkingSale)
      .then(advanceTime(1))
      .then(cancelWorkingSale)
      .fail()

  // Shares that the broker has shown as sold do not come back.
  run negFillsNeverShrinkTest =
    fourOfTenInALostSale
      .then(observePartialSale(PartialWorking, 2))
      .then(any {
        observePartialSale(PartialWorking, 1),
        observePartialSale(PartialNotFound, 0),
        observePartialSale(PartialEndedUnfilled, 0),
      })
      .fail()

  // A leg that the lost sale has sold in full has nothing left for an exit.
  run negExitOfAnEmptyLegDeniedTest =
    initMode(LIVE)
      .then(openPosition(Long, 1, SessRth, SchedBaseline, legAt100(Long, 100), SsrClear, true, RegKnownBull, false))
      .then(startPartialSale(1))
      .then(observePartialSale(PartialEndedFilled, 1))
      .then(observeSaleInPosition)
      .then(triggerProtectiveExit)
      .fail()

  // The sale of the whole leg is a day order of regular hours. After the close there is none.
  run negWholeSaleAfterTheCloseDeniedTest =
    initMode(PAPER)
      .then(openPosition(Long, 10, SessRth, SchedBaseline, legAt100(Long, 100), SsrClear, true, RegKnownBull, false))
      .then(changeSession(SessAfterHours))
      .then(startPartialSale(10))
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

  // Three clear answers do not close the row, and the name takes no other entry.
  run negEntryAfterThreeClearAnswersDeniedTest =
    initMode(PAPER)
      .then(beginLostEntryProbe)
      .then(observeLostEntry404)
      .then(advanceTime(10))
      .then(observeLostEntry404)
      .then(advanceTime(20))
      .then(observeLostEntry404)
      .then(advanceTime(30))
      .expect(now == 60 and lostEntryActive)
      .then(openPosition(Long, 1, SessRth, SchedBaseline, legAt100(Long, 100), SsrClear, true, RegKnownBull, false))
      .fail()

  // P1-5: 60 s of silence on PAPER close nothing ...
  run negUnansweredPaperEntryCannotCloseAt60sTest =
    initMode(PAPER)
      .then(beginLostEntryProbe)
      .then(advanceTime(60))
      .expect(lostEntry404Count == 0 and lostEntryActive)
      .then(closeLostEntryByForeignShares)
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

  // After 10 s of somebody else's shares the row closes first: no look-up goes out before that, and
  // so none is counted, whether the broker would answer it or not.
  run negLookupBesideStandingForeignSharesDeniedTest =
    initMode(PAPER)
      .then(beginLostEntryProbe)
      .then(observeForeignShares)
      .then(observeLostEntry404)
      .then(advanceTime(10))
      .then(any { observeLostEntry404, observeLostEntryUnanswered })
      .fail()

  // And the name that was closed this way at 10 s takes no entry at 11 s or at 19 s.
  run negReentryBeforeTheSecondClearAnswerDeniedTest =
    initMode(PAPER)
      .then(beginLostEntryProbe)
      .then(observeForeignShares)
      .then(observeLostEntry404)
      .then(advanceTime(10))
      .then(closeLostEntryByForeignShares)
      .then(advanceTime(1))
      .then(observeNoForeignShares)
      .then(advanceTime(8))
      .expect(now == 19)
      .then(any { observeClosedLostOrder404, beginLostEntryProbe })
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

  // ... not after the rollover to PRE_MARKET either, with the route it was staged with, as SHORT ...
  run negOvernightRouteAfterTheRolloverDeniedTest =
    overnightLongIsClimaxFlattened
      .then(advanceTime(60))
      .then(any {
        executePendingReverse(1, SessPreMarket, SchedBaseline, legAt100(Short, 100), SsrClear, true),
        executePendingReverse(1, SessPreMarket, SchedBaseline, legAt100(Long, 100), SsrClear, true),
      })
      .fail()

  // ... or after a restart on top of it ...
  run negOvernightRouteAfterRolloverAndRestartDeniedTest =
    overnightLongIsClimaxFlattened
      .then(advanceTime(60))
      .then(changeSession(SessPreMarket))
      .then(restartProcess)
      .then(executePendingReverse(1, SessPreMarket, SchedBaseline, legAt100(Short, 100), SsrClear, true))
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
