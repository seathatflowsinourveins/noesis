// Entry hold (R13) for one off-hours position after the broker refuses a native
// stop at or through its validation price (HTTP 422). Quint 0.34.0.
// Scenario tests replay fixed traces. Simulation samples bounded traces with the
// TypeScript backend. An unreached observation does not fail the simulation.
//
// Code references below are in src/tier0_sota/live/execution.py at 1296f96f
// unless marked with the historical revision 6f98fc9.
//   constants: STOP_COVERAGE_RECONCILE_SECS :678, STOP_ATTACH_BACKOFF_* :691-692,
//     CROSSED_STOP_RETRY_GRACE_SECS and its comment :693-699 ("audits coverage first and
//     attaches after" is :695-696), GUARD_PRICE_REST_FALLBACK_SECS :716,
//     GUARD_REST_POLL_SECS :717, GUARD_DATA_STALE_SECS :718, SYNTHETIC_PRICE_AGE_MAX_SECS :1065
//   Guard fields :1401-1404, :1410-1412; Guard._reset_stop_attach_backoff :1588-1591
//   drive_guard_price :3480-3548: REST same-trade confirmation :3514-3517, stamp and source
//     :3518-3520, price age restarts in on_price :3522 (-> :2646), wait ends :3532-3543,
//     PR #200 anchor of the first retry :3544-3547
//   _note_stop_fault, crossed-price 422 branch :3787-3814
//   _stop_mutation_gate (BACKOFF :3850-3851, DEFERRED_RATE_BUDGET :3852-3856)
//   _ensure_guard_stop_coverage, attach branch :4014-4068 (no qty :4020-4023, waiting or
//     position price at/through the stop :4024-4030, gate :4031-4032, refusal :4041-4056,
//     accepted :4062)
//   _synthetic_coverage_gap :4334-4378 (DATA_STALE :4344-4359)
//   _coverage_rows: :4404 (now_mono), :4455-4475 (off-hours: a gap reason makes every share
//     unprotected), :4518-4540 (crossed-price excuse and gap rule; grace at :4527)
//   audit_coverage :10153-10204 (complete :10173, raise and clear :10183-10204)
//   _reconcile_stop_coverage: audit :10262, then attach :10263-10265
//   attach WITHOUT an audit: _reconcile_live_guards :10105-10108, called by refresh() at
//     :10684, :10710, :10752; the loop calls refresh() at :12400 before the timer reconcile
//   poll_stale_guards :12222-12301: starving guards only (:12240); latest quote first, fed as
//     source REST_QUOTE (:12251-12281); latest trade, source REST, only for symbols the quote
//     did not feed (:12282-12301)
//   supervisor loop :12380-12469: wait(timeout=1) :12381, timer reconcile once 2 s have passed
//     or a fill forced it :12427-12433, poll once per GUARD_REST_POLL_SECS :12463-12466
// FIX = 0 is main before PR #200 (6f98fc9): no anchor in the print block (:3271-3282), the
//   422 branch sets the retry time only from the second refusal on (:3530-3540), the excuse
//   is `next_stop_attach_mono > now_mono` (:4258-4264).
// FIX = 1 is PR #200 (the behavior at 1296f96f).
// FIX = 2 is a CANDIDATE one-line change, not in any branch: :3544 reads
//   `guard.next_stop_attach_mono < now_mono` instead of `== 0.0`. The review found
//   (claim C) that it moves the overdue boundary from due + GRACE to print + GRACE while the
//   wait is still open when the print comes, once per refusal (the line sits inside the
//   `native_stop_waiting_for_price` block and only a 422 sets that flag again, :3796).
//   Whether that is wanted is a design ruling for the code's author (review claim B).
//
// ENVIRONMENT ASSUMPTIONS (each narrows what a result covers):
//   E1 one guarded position of at least one whole share; session PRE_MARKET, AFTER_HOURS or
//      OVERNIGHT throughout, no session change; no protection fault; fresh heartbeat
//   E2 the guard is not triggered, not reverse-flattening, no exit order in flight, no Reg-T
//      trim; every price is in session and not at or through the guard stop
//   E3 the exchange time of a new print or quote equals its arrival time, and the wall clock
//      and the monotonic clock advance together (the code compares now_utc - stamp at :4355
//      and :3538, and the monotonic price age at :4357)
//   E4 the only refusal is the crossed-price 422; an accepted stop is listed as working at the
//      next audit and stays
//   E5 two timer reconciles are at least 2 s apart (no forced reconcile) and at most MAX_GAP
//      apart; MAX_GAP is a host-load assumption, the code has no upper bound (:12381, :12430)
//   E6 in OVERNIGHT the asset read in the audit succeeds on every audit (:4364-4377)
//   E7 the refusal is stamped at the audit's time (the code stamps it after the broker round
//      trip, :3805, which only widens the excuse by that round trip)
//   E8 the REST poll may run whenever the guard is starving; the code also limits it to once
//      per GUARD_REST_POLL_SECS and to after the reconcile in a loop iteration (superset)
//
// NOT MODELLED (one line each; what it would change):
//   N1 non-422 refusals :3815-3842 and a `rejected` status :4057-4061: they set the timer and
//      keep native_stop_crossed_price_backoff (cleared only at :1588-1591), so :4526-4527
//      excuses for delay + 4 s after a refusal that was not a crossed price (pre-existing:
//      :4262@6f98fc9 excused for delay); would need a refusal kind and the property "excused
//      only while the last refusal was a crossed price"
//   N2 a stop accepted but not yet listed (pending_new, :4424-4432): one-cycle hold after the
//      accept; adds holds only
//   N3 OVERNIGHT asset read :4364-4370 (read slot spent or get_asset error): a hold on that
//      audit; adds holds only, and the unexcused-hold label would have to exclude such audits
//   N4 forced reconcile on a fill (:12191, :12427): an audit sooner than 2 s; it can only make
//      the first audit after the wait ends earlier
//   N5 a failed reconcile (:12459-12461): covered as a long gap in the *_slow modules
//   N6 older-stamp prints taken while starving (:3511-3513, :3518 STREAM moves last_trade_ts
//      back) and new prints more than 5 s old (:3537-3539): only make the price staler (more
//      holds); a new quote more than 5 s old moves last_trade_ts without ending the wait
//   N7 session change (PRICE_OUTSIDE_SESSION :4360-4361), RTH (:4519), protection faults
//      (:4342-4343, :4521), heartbeat (:4362-4363): each adds holds (fail-closed)
//   N8 snapshot timing: the audit reads the snapshot taken before the reconcile acts (:10261);
//      the model reads the state at the tick
//   N9 V8 of the review: `2^e` with a negative e is never formed here (the exponent is clamped
//      at 0 in backoffDelay); a symbolic backend was not run
//   N10 whether alpaca-py's data client offers get_stock_latest_quote (:12231 takes it by
//      getattr): unverified; without it every poll is the latest-trade path (REST)
//
// THE TWO PROPERTIES
//   failClosedAfterAudit: after a complete audit, the spec owed a hold => held. Owed when the
//     price is stale by the code's thresholds (:4350-4359), or when the wait is closed, no stop
//     rests and the retry has been sendable for longer than GRACE (ghost sendableAt). The ghost
//     is the time the retry became sendable: its due time, or the moment the wait ended if
//     that was later. Prints that do not end a wait never move it, so a change that lets prints
//     extend the excuse (m_anchor_any) or excuses forever (m_inf_grace) is caught.
//     NOTE added after the recheck: "owed" here is the looser of two readings. It starts the
//     grace at the moment the wait ended, and the print that ends a wait does move the ghost,
//     by design. That is the boundary the candidate (FIX = 2) introduces. PR #200's own test
//     (tests/test_paper_lane_strategy_assignment.py:1078-1081) asserts the stricter reading:
//     a hold is owed from due + GRACE. FABLE ran that boundary block on the real code with
//     the wait still open (cadence 2.0, 32 cycles): PR #200 holds, the candidate does not.
//     So this property cannot judge the candidate's boundary move; it is the code author's
//     ruling. For the gate modules (FIX = 1) the code holds at least as early as "owed".
//   noUnexcusedHold (candidate only): no complete audit holds with an "unexcused one-cycle hold
//     after the wait ends": price fresh, crossed-price refusal pending, no stop, the retry
//     became sendable at most GRACE ago, and no attach turn (timer reconcile or refresh path)
//     has run since it became sendable. Under PR #200 this happens when the first audit after
//     the wait ends is later than the retry time + GRACE (scripted below; review claim A).
//     This is a label, not a verdict: whether the hold is unwanted is review claim B.

module entry_hold_core {
  const FIX: int      // 0 main before PR #200, 1 PR #200 (main now), 2 candidate
  const U: int        // time units per second; must be even (H = half a second)
  const MAX_GAP: int  // longest gap between two timer reconciles, in time units (E5)

  pure val H = U / 2
  pure val MIN_GAP = 2 * U          // STOP_COVERAGE_RECONCILE_SECS (:678, :12430)
  pure val GRACE = 4 * U            // CROSSED_STOP_RETRY_GRACE_SECS (:699)
  pure val PRICE_AGE_MAX = 5 * U    // SYNTHETIC_PRICE_AGE_MAX_SECS (:1065)
  pure val REST_STALE = 30 * U      // GUARD_DATA_STALE_SECS (:718)
  pure val REST_FALLBACK = 2 * U    // GUARD_PRICE_REST_FALLBACK_SECS (:716)
  pure val BACKOFF_BASE = 2 * U     // STOP_ATTACH_BACKOFF_BASE_SECS (:691)
  pure val BACKOFF_MAX = 60 * U     // STOP_ATTACH_BACKOFF_MAX_SECS (:692)
  pure val T0 = 100 * U             // monotonic clock at start; 0 stays the "unset" sentinel
  pure val HORIZON = 60 * U         // time explored per trace

  pure def minInt(a: int, b: int): int = if (a < b) a else b
  pure def maxInt(a: int, b: int): int = if (a > b) a else b
  // :3799-3804 for the n-th refusal; the exponent is clamped at 0 (review V8)
  pure def backoffDelay(n: int): int =
    if (n >= 2) minInt(BACKOFF_MAX, BACKOFF_BASE * 2^minInt(maxInt(n - 2, 0), 6)) else 0

  // guard and audit state
  var now: int
  var lastTick: int        // when the timer reconcile last ran
  var lastPrint: int       // guard.last_price_mono
  var lastTrade: int       // guard.last_trade_ts (E3: as arrival time)
  var src: str             // guard.last_price_source: "STREAM", "REST_QUOTE" or "REST"
  var hasStop: bool        // a working GTC stop covers the whole shares
  var waiting: bool        // guard.native_stop_waiting_for_price
  var backoff: bool        // guard.native_stop_crossed_price_backoff
  var faults: int          // guard.stop_attach_fault_count
  var nextAttach: int      // guard.next_stop_attach_mono
  var held: bool           // entry_hold["held"]
  var holdsTotal: int      // entry_hold["holds_total"]; includes the hold at T0 (no stop yet)
  // ghosts (not in the code)
  var sendableAt: int      // when the pending retry became sendable; 0 = not sendable
  var turnSince: bool      // an attach turn has run since sendableAt
  var owedHold: bool       // the last complete audit was owed a hold by the spec
  var unexcusedAudits: int // complete audits that held with an unexcused one-cycle hold

  // The retry is sendable: refused as crossed, no stop, wait over, due time reached (:4024,
  // :3850). Whether it is actually sent also depends on canSend (rate budget, position price).
  val sendable = backoff and not(hasStop) and not(waiting) and now >= nextAttach
  val attachWouldSend = not(hasStop) and not(waiting) and now >= nextAttach

  // ---- _coverage_rows for this position (:4344-4359, :4518-4540), as the code has it ----
  val priceFresh = and {
    now - lastPrint <= PRICE_AGE_MAX,
    now - lastTrade <= (if (src == "STREAM") PRICE_AGE_MAX else REST_STALE),
  }
  val retryTimerExcuses =
    if (FIX == 0) nextAttach > now else now <= nextAttach + GRACE
  val crossedPriceSupervised = priceFresh and (waiting or (backoff and retryTimerExcuses))
  val gap = (not(hasStop) and not(crossedPriceSupervised)) or not(priceFresh)

  // ---- the spec side, written apart from the modelled rule above ----
  // DATA_STALE by the code's thresholds (:4350-4359), restated so a change to priceFresh shows
  val staleByCode =
    now - lastPrint > 5 * U or now - lastTrade > (if (src == "STREAM") 5 * U else 30 * U)
  val overdue = not(waiting) and not(hasStop) and backoff and sendableAt > 0
    and now > sendableAt + GRACE
  val mustHold = staleByCode or overdue
  val unexcusedState = priceFresh and backoff and not(hasStop) and not(waiting)
    and sendableAt > 0 and not(turnSince) and now <= sendableAt + GRACE

  action init = all {
    now' = T0, lastTick' = T0 - MIN_GAP, lastPrint' = T0, lastTrade' = T0, src' = "STREAM",
    hasStop' = false, waiting' = false, backoff' = false, faults' = 0, nextAttach' = 0,
    held' = false, holdsTotal' = 0,
    sendableAt' = 0, turnSince' = false, owedHold' = false, unexcusedAudits' = 0,
  }

  // Time passes; the timer reconcile may not fall further behind than MAX_GAP (E5).
  action advance(dt: int): bool = {
    val becomes = not(sendable) and backoff and not(hasStop) and not(waiting)
      and now + dt >= nextAttach
    all {
      dt >= 1,
      now + dt - lastTick <= MAX_GAP,
      now + dt <= T0 + HORIZON,
      now' = now + dt,
      // the retry became sendable at its due time
      sendableAt' = if (becomes) nextAttach else sendableAt,
      turnSince' = if (becomes) false else turnSince,
      lastTick' = lastTick, lastPrint' = lastPrint, lastTrade' = lastTrade, src' = src,
      hasStop' = hasStop, waiting' = waiting, backoff' = backoff, faults' = faults,
      nextAttach' = nextAttach, held' = held, holdsTotal' = holdsTotal,
      owedHold' = owedHold, unexcusedAudits' = unexcusedAudits,
    }
  }

  // drive_guard_price (:3480-3548). isNew: the exchange stamp is newer than the last one, so
  // the price ends a wait (:3536; with E2/E3 the other conditions of :3532-3542 hold).
  // Not new: an equal stamp (or, for REST, the same trade, :3514-3517): the price age
  // restarts and the source is written, nothing else.
  action feed(source: str, isNew: bool): bool = {
    val endsWait = isNew and waiting
    val anchored =
      // PR #200 :3544-3547: the print that ends the first wait anchors the retry here
      if (FIX == 1 and endsWait and backoff and nextAttach == 0) now
      // candidate: so does the print that ends any wait whose retry time has passed
      else if (FIX == 2 and isNew and waiting and backoff and nextAttach < now) now
      else nextAttach
    val becomes = not(sendable) and backoff and not(hasStop) and not(waiting and not(isNew))
      and now >= anchored
    all {
      source == "STREAM" or now - lastPrint > REST_FALLBACK,  // polls only for starving guards
      lastPrint' = now,
      src' = source,
      lastTrade' = if (isNew) now else lastTrade,
      waiting' = (waiting and not(isNew)),
      nextAttach' = anchored,
      sendableAt' = if (becomes) now else sendableAt,
      turnSince' = if (becomes) false else turnSince,
      now' = now, lastTick' = lastTick, hasStop' = hasStop, backoff' = backoff,
      faults' = faults, held' = held, holdsTotal' = holdsTotal,
      owedHold' = owedHold, unexcusedAudits' = unexcusedAudits,
    }
  }

  // A trade on the market stream.
  action streamPrint(isNew: bool): bool = feed("STREAM", isNew)
  // poll_stale_guards (:12222-12301): the latest quote first; a usable quote is fed as
  // REST_QUOTE and ends the wait when its stamp is new; an unusable quote (no protective side,
  // bid > ask, :3465-3477) falls back to the latest trade, fed as REST. An unchanged quote and
  // a same-trade confirmation both only restart the price age: one branch covers both.
  action restPoll(quoteUsable: bool, isNew: bool): bool =
    feed(if (quoteUsable) "REST_QUOTE" else "REST", isNew)

  // The attach step of _ensure_guard_stop_coverage for this position (:4014-4068), from the
  // current state. canSend = false: it returns without sending and without touching the
  // flags (position price at or through the stop :4024-4030, DEFERRED_RATE_BUDGET :3856,
  // UNCOVERED_NO_QTY_AVAILABLE :4023, VERIFY_FAULT :3948, lane not read :4193-4194).
  action attachTurn(accepts: bool, canSend: bool, nextTick: int): bool = {
    val sends = attachWouldSend and canSend
    val refused = sends and not(accepts)
    val accepted = sends and accepts
    val n = faults + 1
    val delay = backoffDelay(n)
    all {
      lastTick' = nextTick,
      hasStop' = (hasStop or accepted),
      waiting' = (waiting or refused),                                  // :3796
      backoff' = if (refused) true else if (accepted) false else backoff, // :3797, :1591
      faults' = if (refused) n else if (accepted) 0 else faults,         // :3787, :1589
      nextAttach' =
        if (accepted) 0                                                  // :1590
        else if (refused) {
          if (FIX == 0) { if (n >= 2) now + delay else nextAttach }       // :3534-3540@6f98fc9
          else { if (delay > 0) now + delay else 0 }                     // :3805
        }
        else nextAttach,
      sendableAt' = if (sends) 0 else sendableAt,
      turnSince' = true,
      now' = now, lastPrint' = lastPrint, lastTrade' = lastTrade, src' = src,
    }
  }

  // One timer reconcile (:10250-10265): the audit on the state as it is, then the attach.
  // complete = false: a lane was not read, the audit decides nothing (:10173, :10183).
  action tick(accepts: bool, canSend: bool, complete: bool): bool = all {
    now - lastTick >= MIN_GAP,
    held' = if (complete) gap else held,
    holdsTotal' = if (complete and gap and not(held)) holdsTotal + 1 else holdsTotal,
    owedHold' = if (complete) mustHold else owedHold,
    unexcusedAudits' =
      if (complete and gap and unexcusedState) unexcusedAudits + 1 else unexcusedAudits,
    attachTurn(accepts, canSend, now),
  }

  // The attach without an audit: refresh() -> _reconcile_live_guards (:10105-10108), on a new
  // scan generation, a ledger change or a closing guard (:10684, :10710, :10752).
  action attachOnly(accepts: bool, canSend: bool): bool = all {
    held' = held, holdsTotal' = holdsTotal, owedHold' = owedHold,
    unexcusedAudits' = unexcusedAudits,
    attachTurn(accepts, canSend, lastTick),
  }

  // Sampling bias only (the set of behaviours is unchanged): a price event is a new stream
  // trade 1 time in 10, a same-stamp stream trade 2 in 10, otherwise a REST poll (a new stamp
  // 1 in 7); the broker accepts 1 send in 4; 1 audit in 4 is incomplete; the refresh-path
  // attach is offered 1 time in 4. Quiet periods and deep refusal chains are then sampled.
  action step = any {
    { nondet dt = 1.to(2 * U).oneOf() advance(dt) },
    {
      nondet r = 0.to(9).oneOf()
      nondet quoteUsable = Set(true, false).oneOf()
      feed(if (r <= 2) "STREAM" else if (quoteUsable) "REST_QUOTE" else "REST", r == 0 or r == 3)
    },
    {
      nondet a = 0.to(3).oneOf()
      nondet canSend = Set(true, false).oneOf()
      nondet c = 0.to(3).oneOf()
      tick(a == 0, canSend, c > 0)
    },
    {
      nondet r = 0.to(3).oneOf()
      nondet a = 0.to(3).oneOf()
      nondet canSend = Set(true, false).oneOf()
      all { r == 0, attachOnly(a == 0, canSend) }
    },
  }

  // ---- properties ----
  val failClosed = owedHold implies held
  val noUnexcused = unexcusedAudits == 0

  // ---- observations (information only) ----
  // the wait is still open past due + GRACE on a fresh price (the late-print precondition)
  val latePrintPre = waiting and backoff and nextAttach > 0 and now > nextAttach + GRACE
    and priceFresh
  // a timer reconcile has just held on the overdue clause and sent nothing
  val overdueHoldNow = lastTick == now and held and overdue and priceFresh
  val deepRefusals = faults >= 3

  // ---- scripted steps (each asserts what the attach does, so no argument is idle) ----
  action reconcileNothingDue = all { not(attachWouldSend), tick(false, true, true) }
  action reconcileRefused = all { attachWouldSend, tick(false, true, true) }
  action reconcileDeferred = all { attachWouldSend, tick(false, false, true) }
  action refreshRefused = all { attachWouldSend, attachOnly(false, true) }
  action refreshDeferred = all { attachWouldSend, attachOnly(false, false) }
  action newPrint = streamPrint(true)
  action quoteUnchanged = restPoll(true, false)
  action quoteNew = restPoll(true, true)
  action restSameTrade = restPoll(false, false)

  // The shape of PR #200's regression test (first refusal). At T0 the audit holds because no
  // stop rests yet (holdsTotal counts it); the first attach is refused (delay 0).
  run flapScenario =
    init
      .then(reconcileRefused)                       // T0     hold 1; refusal 1
      .then(advance(2 * U)).then(reconcileNothingDue) // T0+2  waiting excuses: hold cleared
      .then(advance(U)).then(newPrint)              // T0+3   wait ends
      .then(advance(U)).then(reconcileRefused)      // T0+4   audit, then refusal 2 (due T0+6)

  // After refusal 2 no trade prints and the NBBO does not change; the REST poll keeps the
  // price age under 5 s. The first fresh print ends the wait at T0+11, past due + GRACE.
  run latePrintPrefix =
    flapScenario
      .then(advance(2 * U)).then(reconcileNothingDue)   // T0+6   waiting: excused
      .then(advance(U)).then(quoteUnchanged)            // T0+7   REST_QUOTE, age restarts
      .then(advance(U)).then(reconcileNothingDue)       // T0+8   waiting: excused
      .then(advance(2 * U)).then(restSameTrade)         // T0+10  quote unusable, same trade
      .then(reconcileNothingDue)                        // T0+10  waiting: excused
      .then(advance(U)).then(newPrint)                  // T0+11  wait ends
  run latePrintScenario =
    latePrintPrefix.then(advance(U)).then(reconcileRefused)  // T0+12 audit, then refusal 3

  // Review V7 / claim A: the print comes INSIDE the grace (due + 3.5 s) and the first audit
  // after it is at due + 5 s, with 2.5 s reconcile gaps.
  run printInsideGraceScenario =
    flapScenario
      .then(advance(2 * U + H)).then(reconcileNothingDue)  // T0+6.5  waiting
      .then(advance(U + H)).then(quoteUnchanged)           // T0+8    age restarts
      .then(advance(U)).then(reconcileNothingDue)          // T0+9    waiting
      .then(advance(H)).then(newPrint)                     // T0+9.5  wait ends (due + 3.5)
      .then(advance(U + H)).then(reconcileRefused)         // T0+11   audit at due + 5

  // The refresh path sends the retry before the next audit (refused: waiting again).
  run refreshFirstScenario =
    latePrintPrefix
      .then(advance(H)).then(refreshRefused)               // T0+11.5 attach only
      .then(advance(H)).then(reconcileNothingDue)          // T0+12   waiting: excused
  // The refresh path has its turn but cannot send (rate budget or position price).
  run refreshDeferredScenario =
    latePrintPrefix
      .then(advance(H)).then(refreshDeferred)              // T0+11.5 attach turn, no send
      .then(advance(H)).then(reconcileRefused)             // T0+12   audit, then refusal 3

  // A new quote from the REST poll ends the first wait (source REST_QUOTE).
  run quoteEndsWaitScenario =
    init
      .then(reconcileRefused)                              // T0     refusal 1
      .then(advance(2 * U)).then(reconcileNothingDue)      // T0+2
      .then(advance(U)).then(quoteNew)                     // T0+3   new quote ends the wait
      .then(advance(U)).then(reconcileRefused)             // T0+4   audit, then refusal 2

  // Pins the `<=` of :4527 at half a second (as the PR test :1076-1081 does). The wait ends
  // before the due time; every later reconcile cannot send. Audit at due + GRACE + extra.
  run graceEdgeScenario(extra: int): bool =
    flapScenario                                           // T0+4   refusal 2, due T0+6
      .then(advance(U)).then(newPrint)                     // T0+5   wait ends before due
      .then(advance(U)).then(reconcileDeferred)            // T0+6   due; not sent
      .then(advance(2 * U)).then(reconcileDeferred)        // T0+8   not sent
      .then(advance(U)).then(newPrint)                     // T0+9   a print, wait closed
      .then(advance(U + extra)).then(reconcileDeferred)    // T0+10+extra

  // A stale price holds even while the wait is open (DATA_STALE, :4356-4359).
  run staleWhileWaitingScenario =
    init
      .then(reconcileRefused)                              // T0     refusal 1, waiting
      .then(advance(2 * U)).then(reconcileNothingDue)      // T0+2   excused
      .then(advance(H)).then(quoteUnchanged)               // T0+2.5 age restarts
      .then(advance(2 * U)).then(reconcileNothingDue)      // T0+4.5 excused
      .then(advance(2 * U + H)).then(reconcileNothingDue)  // T0+7   price 4.5 s old
      .then(advance(2 * U)).then(reconcileNothingDue)      // T0+9   price 6.5 s old: stale

  // The late print under the candidate: at T0+12 the excuse runs from the print (T0+11);
  // with no send possible, the hold comes at the first audit after T0+15, and a later print
  // (wait closed) does not move it again.
  run boundaryMovedScenario =
    latePrintPrefix
      .then(advance(U)).then(reconcileDeferred)            // T0+12
      .then(advance(2 * U)).then(reconcileDeferred)        // T0+14
  run boundaryOncePerRefusalScenario =
    boundaryMovedScenario
      .then(advance(H)).then(newPrint)                     // T0+14.5 wait closed: no anchor
      .then(advance(U + H)).then(reconcileDeferred)        // T0+16

  // Reconcile gap above GRACE (*_slow modules): the retry is sendable from T0+6 and the next
  // reconcile comes at T0+10.5, 6.5 s after the previous one: overdue, the audit holds.
  run slowReconcileScenario =
    flapScenario                                           // T0+4   refusal 2, due T0+6
      .then(advance(H)).then(newPrint)                     // T0+4.5 wait ends
      .then(advance(3 * U)).then(newPrint)                 // T0+7.5
      .then(advance(3 * U)).then(reconcileRefused)         // T0+10.5
}

// Modules at half-second resolution (U = 2). CI selects the two PR #200 modules.

// main before PR #200 (6f98fc9), reconcile gaps 2 to 3 s
module entry_hold_main {
  import entry_hold_core(FIX = 0, U = 2, MAX_GAP = 6).*
  invariant failClosedAfterAudit = failClosed
  observation latePrintState = latePrintPre
  observation unexcusedHoldSeen = unexcusedAudits > 0
  // The flap PR #200 fixes: the audit at T0+4 holds although the retry became sendable at
  // T0+3 and no reconcile has had a turn since.
  run flapOnMainTest = flapScenario.expect(held and unexcusedAudits == 1 and holdsTotal == 2)
}

// PR #200 (as wired at 1296f96f), reconcile gaps 2 to 3 s
module entry_hold_pr200 {
  import entry_hold_core(FIX = 1, U = 2, MAX_GAP = 6).*
  invariant failClosedAfterAudit = failClosed
  observation latePrintState = latePrintPre
  observation unexcusedHoldSeen = unexcusedAudits > 0
  observation overdueHoldSeen = overdueHoldNow
  observation deepRefusalSeen = deepRefusals
  // its own regression shape no longer holds (holdsTotal 1 = the hold at T0)
  run noFlapTest = flapScenario.expect(not(held) and unexcusedAudits == 0 and holdsTotal == 1)
  // Characterization of the current one-cycle hold after the second refusal.
  run latePrintHoldTest =
    latePrintScenario.expect(held and unexcusedAudits == 1 and holdsTotal == 2 and faults == 3)
  // V7: the print inside the grace, the first audit after it past due + GRACE
  run printInsideGraceHoldTest = printInsideGraceScenario.expect(held and unexcusedAudits == 1)
  // the refresh path sends first: no hold
  run refreshFirstNoHoldTest = refreshFirstScenario.expect(not(held) and unexcusedAudits == 0)
  // two-sided label: a hold after an attach turn that could not send is not "unexcused"
  run refreshDeferredHoldTest =
    refreshDeferredScenario.expect(held and owedHold == false and unexcusedAudits == 0)
  run quoteEndsWaitTest =
    quoteEndsWaitScenario.expect(not(held) and faults == 2 and src == "REST_QUOTE")
  run graceEdgeNotHeldTest = graceEdgeScenario(0).expect(not(held))
  run graceEdgeHeldTest = graceEdgeScenario(H).expect(held and owedHold and unexcusedAudits == 0)
  run staleWhileWaitingTest = staleWhileWaitingScenario.expect(held and owedHold and waiting)
  // PR #200 holds at the first audit after the late print
  run boundaryNotMovedTest = boundaryMovedScenario.expect(held and unexcusedAudits == 1)
}

// PR #200 with reconcile gaps up to 7 s (above GRACE): the hold is raised
module entry_hold_pr200_slow {
  import entry_hold_core(FIX = 1, U = 2, MAX_GAP = 14).*
  invariant failClosedAfterAudit = failClosed
  observation overdueHoldSeen = overdueHoldNow
  run slowReconcileHoldsTest =
    slowReconcileScenario.expect(held and owedHold and unexcusedAudits == 0)
}

// candidate (FIX = 2), reconcile gaps 2 to 3 s
module entry_hold_candidate {
  import entry_hold_core(FIX = 2, U = 2, MAX_GAP = 6).*
  invariant failClosedAfterAudit = failClosed
  invariant noUnexcusedHold = noUnexcused
  observation latePrintState = latePrintPre
  observation overdueHoldSeen = overdueHoldNow
  observation deepRefusalSeen = deepRefusals
  run noFlapTest = flapScenario.expect(not(held) and unexcusedAudits == 0 and holdsTotal == 1)
  run latePrintNoHoldTest = latePrintScenario.expect(not(held) and unexcusedAudits == 0)
  run printInsideGraceNoHoldTest = printInsideGraceScenario.expect(not(held))
  run graceEdgeNotHeldTest = graceEdgeScenario(0).expect(not(held))
  run graceEdgeHeldTest = graceEdgeScenario(H).expect(held and owedHold)
  run staleWhileWaitingTest = staleWhileWaitingScenario.expect(held and owedHold)
  // claim C: the overdue boundary moves from due + GRACE (T0+10) to print + GRACE (T0+15) ...
  run boundaryMovedTest = boundaryMovedScenario.expect(not(held) and not(owedHold))
  // ... once per refusal: a later print does not move it again
  run boundaryOncePerRefusalTest = boundaryOncePerRefusalScenario.expect(held and owedHold)
}

// candidate with reconcile gaps up to 7 s (above GRACE): the hold is raised
module entry_hold_candidate_slow {
  import entry_hold_core(FIX = 2, U = 2, MAX_GAP = 14).*
  invariant failClosedAfterAudit = failClosed
  invariant noUnexcusedHold = noUnexcused
  observation overdueHoldSeen = overdueHoldNow
  run slowReconcileHoldsTest =
    slowReconcileScenario.expect(held and owedHold and unexcusedAudits == 0)
}
