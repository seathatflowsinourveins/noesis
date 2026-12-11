// Entry hold (R13) for one off-hours position after the broker refuses a native
// stop at or through its validation price (HTTP 422), and for a quiet book whose REST
// quote is older than the stale cap (Item 831). Quint 0.34.0.
// Scenario tests replay fixed traces. Simulation samples bounded traces with the
// TypeScript backend. An unreached observation does not fail the simulation.
//
// Code references below are in src/tier0_sota/live/execution.py at 070b383f (main with
// PR #336 and PR #340) unless marked with the historical revision 6f98fc9. The quiet-book
// rule is added by the change that follows that commit; it is referred to by name.
//   constants: STOP_COVERAGE_RECONCILE_SECS :709, STOP_ATTACH_BACKOFF_* :723-724,
//     CROSSED_STOP_RETRY_GRACE_SECS and its comment :725-731 ("audits coverage first and
//     attaches after" is :727-728), GUARD_PRICE_REST_FALLBACK_SECS :751,
//     GUARD_REST_POLL_SECS :752, GUARD_DATA_STALE_SECS :753, SYNTHETIC_PRICE_AGE_MAX_SECS :1606
//   Guard fields :2671-2674, :2693-2697; Guard._reset_stop_attach_backoff :2913-2916
//   drive_guard_price :8392-8564: REST same-trade confirmation :8526-8530, stamp and source
//     :8531-8534, price age restarts in on_price :8536 (-> :6543), wait ends :8548-8559,
//     PR #200 anchor of the first retry :8560-8563
//   _note_stop_fault, crossed-price 422 branch :9671-9698
//   _stop_mutation_gate (BACKOFF :9734-9735, DEFERRED_RATE_BUDGET :9736-9740)
//   _ensure_guard_stop_coverage, attach branch :10029-10090 (no qty :10036-10039, waiting or
//     position price at/through the stop :10040-10047, gate :10048-10049, refusal :10058-10073,
//     accepted :10079)
//   _synthetic_coverage_gap :10439-10483 (DATA_STALE :10449-10464); Item 831 adds to it
//     quiet_book_verdict, QuietBookPass and tally_quiet_book_pass, and the constants
//     QUIET_BOOK_* and OVERNIGHT_FEED_SWITCH_*
//   _coverage_rows: :10509 (now_mono), :10609-10665 (off-hours: a gap reason makes every share
//     unprotected), :10739-10769 (crossed-price excuse and gap rule; grace at :10748)
//   audit_coverage :17827-17925 (complete :17847, raise and clear :17858-17879, the status
//     report of a raise or a clear :17921-17922)
//   _reconcile_stop_coverage: audit :17941, then attach :17942-17944
//   attach WITHOUT an audit: _reconcile_live_guards :17769-17782, called by refresh() at
//     :18509, :18533, :18577; the loop calls refresh() at :21374 before the timer reconcile
//   REST poll, in three steps since PR #336: collect_guard_price_poll :21073-21109 picks the
//     guards whose price is older than the fallback in event time or whose stream runs late
//     (:21094-21097); fetch_guard_prices :21111-21171 asks with the supervisor lock released,
//     the latest quote first (:21133-21153) and the latest trade only for symbols no quote
//     serves (:21154-21168); apply_guard_prices :21173-21226 feeds a usable quote as source
//     REST_QUOTE (:21194-21213) and a trade as source REST (:21214-21226)
//   feed state: classify_feed_status :1313-1352, the supervisor's feed_status :17538-17549,
//     report() and what it overlays :18076-18098, the status heartbeat :21385-21396
//   supervisor loop :21342-21457: wait(timeout=1) :21343, timer reconcile once 2 s have passed
//     or a fill forced it :21402-21408, poll once per GUARD_REST_POLL_SECS :21451-21454
// FIX = 0 is main before PR #200 (6f98fc9, and these three references are into it): no anchor
//   in the print block (:3271-3282), the 422 branch sets the retry time only from the second
//   refusal on (:3530-3540), the excuse is `next_stop_attach_mono > now_mono` (:4258-4264).
// FIX = 1 is PR #200 (the behavior at 070b383f).
// FIX = 2 is a CANDIDATE one-line change, not in any branch: :8560 reads
//   `guard.next_stop_attach_mono < now_mono` instead of `== 0.0`. The review found
//   (claim C) that it moves the overdue boundary from due + GRACE to print + GRACE while the
//   wait is still open when the print comes, once per refusal (the line sits inside the
//   `native_stop_waiting_for_price` block and only a 422 sets that flag again, :9680).
//   Whether that is wanted is a design ruling for the code's author (review claim B).
//
// ENVIRONMENT ASSUMPTIONS (each narrows what a result covers):
//   E1 one guarded position of at least one whole share; one session throughout, no session
//      change: PRE_MARKET, AFTER_HOURS or OVERNIGHT, or RTH only to check that the quiet-book
//      rule never applies there (the model has no native cover, so nothing else about RTH is
//      claimed); the lane is PAPER or LIVE throughout; the switch of the active feed at the
//      overnight open is a time in the trace (switchAt) or absent; no protection fault; the
//      guard's own heartbeat is fresh
//   E2 the guard is not triggered, not reverse-flattening, no exit order in flight, no Reg-T
//      trim; every price is in session and not at or through the guard stop
//   E3 the exchange time of a new print or quote equals its arrival time, and the wall clock
//      and the monotonic clock advance together (the code compares now_utc - stamp at :10460
//      and :8554, and the price age at :10462). Since PR #336 that price age is in event time:
//      Guard.price_age_secs (:2985-2997) is the time since the price was taken plus how old it
//      already was then, which is the arrival lag of a stream print (:8477-8481) and the time
//      a REST answer waited after it was received (:8482-8483). Under E3 both are zero and
//      `now - lastPrint` is that age. Outside E3 the lag only adds age (more holds). One thing
//      from outside E3 is carried all the same, because the quiet-book rule reads it: a
//      stream print that arrived late marks the guard's stream as late (lateSeenAt)
//   E4 the only refusal is the crossed-price 422; an accepted stop is listed as working at the
//      next audit and stays
//   E5 two timer reconciles are at least 2 s apart (no forced reconcile) and at most MAX_GAP
//      apart; MAX_GAP is a host-load assumption, the code has no upper bound (:21343, :21405)
//   E6 in OVERNIGHT the asset read in the audit succeeds on every audit (:10469-10482)
//   E7 the refusal is stamped at the audit's time (the code stamps it after the broker round
//      trip, :9689, which only widens the excuse by that round trip)
//   E8 the REST poll may run whenever the guard is starving or its stream is marked late
//      (Guard.stream_is_lagging :2999-3013, selection :21094-21097); the code also limits it to
//      once per GUARD_REST_POLL_SECS and to after the reconcile in a loop iteration (superset).
//      The poll is one step here. In the code the answer is applied after the lock was
//      released (:21461-21466): a guard picked while starving can take a stream print
//      meanwhile, and an answer stamped at or after the guard's last stamp is then fed without
//      a starving test (:8498-8525 tests only an older stamp). NOT MODELLED
//
// NOT MODELLED (one line each; what it would change):
//   N1 non-422 refusals :9699-9726 and a `rejected` status :10074-10078: they set the timer and
//      keep native_stop_crossed_price_backoff (cleared only at :2913-2916), so :10747-10748
//      excuses for delay + 4 s after a refusal that was not a crossed price (pre-existing:
//      :4262@6f98fc9 excused for delay); would need a refusal kind and the property "excused
//      only while the last refusal was a crossed price"
//   N2 a stop accepted but not yet listed (pending_new: _classify_open_stop_orders reads it as
//      NOT_WORKING_STOP at :9101, and _coverage_rows counts only classified cover,
//      :10567-10581): one-cycle hold after the accept; adds holds only
//   N3 OVERNIGHT asset read :10469-10475 (read slot spent or get_asset error): a hold on that
//      audit; adds holds only, and the unexcused-hold label would have to exclude such audits
//   N4 forced reconcile on a fill (:21006, :21402): an audit sooner than 2 s; it can only make
//      the first audit after the wait ends earlier
//   N5 a failed reconcile (:21446-21448): covered as a long gap in the *_slow modules
//   N6 a stream print older than the last stamp the guard acted on is refused (:8504-8515),
//      and so is an older REST latest trade (:8516-8525): neither is a feed event here. One
//      case still moves last_trade_ts back (:8531-8533): the last stamp is further ahead of
//      the clock than FEED_PRINT_FUTURE_TOLERANCE_SECS, the guard has had no price for the
//      fallback window, and the print is itself on time (:8509-8514). It needs a bad
//      timestamp, which E3 excludes. An older-stamped REST quote is still taken by a starving
//      guard that took no price after the request was sent, and does not move last_trade_ts
//      (:8516-8525, :8531): that is feed(REST_QUOTE, not new). A refused print still writes
//      the guard's heartbeat (:8468) and, when it is late, the late mark (:8477-8481). New
//      prints more than 5 s old (:8553-8555) only make the price staler (more holds); a new
//      quote more than 5 s old moves last_trade_ts without ending the wait
//   N7 session change (PRICE_OUTSIDE_SESSION :10465-10466, and the quiet-book rule's own test
//      that the quote is of this session), RTH native cover (:10740), protection faults
//      (:10447-10448, :10742), the guard's heartbeat (:10467-10468): each adds holds
//   N8 snapshot timing: the audit reads the snapshot taken before the reconcile acts (:17940);
//      the model reads the state at the tick
//   N9 V8 of the review: `2^e` with a negative e is never formed here (the exponent is clamped
//      at 0 in backoffDelay); a symbolic backend was not run
//   N10 whether alpaca-py's data client offers get_stock_latest_quote (:21085, :21130 take it
//      by getattr): unverified; without it every poll is the latest-trade path (REST)
//   N11 a guard that has no price yet: the first-print floor (:8484-8497) and
//      NO_CONFIRMED_PRICE (:10449-10451). The model starts from a priced guard; adds holds only
//   N12 the quiet-book inputs are inputs: the feed state is set by an action of its own and is
//      not derived from prints, so silence and lag have no dynamics here, and "no print yet"
//      and "silence after a late print" are one value (AWAITING_MARKET_DATA). "The stream has
//      something newer" is one flag for its two cases in the code: a print stamped after the
//      quote that the guard took, and a stream quote stamped after it. The two-sided NBBO is
//      a flag of the quote. The published status is whatever was last written; only a mutant
//      reads it
//
// THE TWO PROPERTIES
//   failClosedAfterAudit: after a complete audit, the spec owed a hold => held. Owed when the
//     price is stale by the code's thresholds (:10455-10464, less the quiet book: staleByCode
//     restates both with literals), or when the wait is closed, no stop
//     rests and the retry has been sendable for longer than GRACE (ghost sendableAt). The ghost
//     is the time the retry became sendable: its due time, or the moment the wait ended if
//     that was later. Prints that do not end a wait never move it, so a change that lets prints
//     extend the excuse (m_anchor_any) or excuses forever (m_inf_grace) is caught.
//     NOTE added after the recheck: "owed" here is the looser of two readings. It starts the
//     grace at the moment the wait ended, and the print that ends a wait does move the ghost,
//     by design. That is the boundary the candidate (FIX = 2) introduces. PR #200's own test
//     (tests/test_paper_lane_strategy_assignment.py:1278-1281) asserts the stricter reading:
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
//
// THE QUIET BOOK (Item 831; rulings of the trading lead of 10 and 11 December 2026)
//   Outside regular hours the stamp of a REST quote is the time the NBBO last changed. On a
//   quiet book it passes REST_STALE while REST confirms the same quote every poll. On a PAPER
//   lane such a quote keeps the price fresh up to QUIET_CEIL_EXT (PRE_MARKET, AFTER_HOURS) or
//   QUIET_CEIL_ON (OVERNIGHT) while every line of quietRelaxed holds; otherwise the cap stands.
//   The code side is baseFresh or quietRelaxed; the spec side (staleByCap, quietWithheld) is
//   written apart from it, as a list of what withholds. Both take the lane, the session, the
//   switch window, the feed state, "the stream has something newer", the 5 s confirmation and
//   the ceilings, and beside them the two-sided NBBO, the guard's own late mark and the
//   supervisor's heartbeat.
//   The feed state is an input: what classify_feed_status returns at the audit. `published`
//   is the status last written. The rule never reads it; m_quiet_earlier_status does.
//   Sampling reaches neither ceiling (50 steps of at most 2 s) and does not move the rule's
//   inputs (see `step`), so the rule is pinned by scripted tests: quietBook replays a quiet
//   book audit by audit and the tests of entry_hold_pr200 read the last one, on both sides of
//   each ceiling. A relaxed price also keeps the 422 wait excused past REST_STALE
//   (quietWhileWaitingTest), because that excuse needs a fresh price and nothing else.

module entry_hold_core {
  const FIX: int      // 0 main before PR #200, 1 PR #200 (main now), 2 candidate
  const U: int        // time units per second; must be even (H = half a second)
  const MAX_GAP: int  // longest gap between two timer reconciles, in time units (E5)

  pure val H = U / 2
  pure val MIN_GAP = 2 * U          // STOP_COVERAGE_RECONCILE_SECS (:709, :21405)
  pure val GRACE = 4 * U            // CROSSED_STOP_RETRY_GRACE_SECS (:731)
  pure val PRICE_AGE_MAX = 5 * U    // SYNTHETIC_PRICE_AGE_MAX_SECS (:1606)
  pure val REST_STALE = 30 * U      // GUARD_DATA_STALE_SECS (:753)
  pure val REST_FALLBACK = 2 * U    // GUARD_PRICE_REST_FALLBACK_SECS (:751)
  pure val BACKOFF_BASE = 2 * U     // STOP_ATTACH_BACKOFF_BASE_SECS (:723)
  pure val BACKOFF_MAX = 60 * U     // STOP_ATTACH_BACKOFF_MAX_SECS (:724)
  pure val QUIET_CEIL_EXT = 180 * U // QUIET_BOOK_MAX_AGE_EXT_SECS
  pure val QUIET_CEIL_ON = 300 * U  // QUIET_BOOK_MAX_AGE_OVERNIGHT_SECS
  pure val QUIET_CONFIRM = 5 * U    // QUIET_BOOK_PRICE_AGE_MAX_SECS
  pure val HEARTBEAT_MAX = 10 * U   // QUIET_BOOK_HEARTBEAT_MAX_SECS
  pure val SWITCH_GRACE = 90 * U    // OVERNIGHT_FEED_SWITCH_GRACE_SECS
  pure val T0 = 100 * U             // monotonic clock at start; 0 stays the "unset" sentinel
  pure val HORIZON = 320 * U        // time explored per trace; past QUIET_CEIL_ON

  pure def minInt(a: int, b: int): int = if (a < b) a else b
  pure def maxInt(a: int, b: int): int = if (a > b) a else b
  // :9683-9688 for the n-th refusal; the exponent is clamped at 0 (review V8)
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
  // the quiet book (Item 831): what quiet_book_verdict reads beside the guard's price
  var lane: str            // "PAPER" or "LIVE"; fixed in a trace
  var session: str         // "PRE_MARKET", "AFTER_HOURS", "OVERNIGHT" or "RTH"; fixed in a trace
  var switchAt: int        // when the active feed switched at the overnight open; 0 = not here
  var feedState: str       // classify_feed_status for the active feed, as of now (an input)
  var published: str       // the status the supervisor last wrote; the rule never reads it
  var lastBeat: int        // when the supervisor last wrote its status (its heartbeat)
  var streamNewer: bool    // something newer than the REST quote pricing the guard is known:
                           // a print taken after it, or a stream quote stamped after it
  var twoSided: bool       // that REST quote was a valid NBBO with both sides
  var lateSeenAt: int      // guard.stream_lag_mono of a late stream print; 0 = none

  // The retry is sendable: refused as crossed, no stop, wait over, due time reached (:10040,
  // :9734). Whether it is actually sent also depends on canSend (rate budget, position price).
  val sendable = backoff and not(hasStop) and not(waiting) and now >= nextAttach
  val attachWouldSend = not(hasStop) and not(waiting) and now >= nextAttach

  // ---- _coverage_rows for this position (:10449-10464, :10739-10769), as the code has it ----
  val baseFresh = and {
    now - lastPrint <= PRICE_AGE_MAX,
    now - lastTrade <= (if (src == "STREAM") PRICE_AGE_MAX else REST_STALE),
  }
  // quiet_book_verdict (Item 831). The code asks it only when the test above reads the price
  // as stale, and a relaxed answer replaces that test alone. Every line is needed on its own.
  val switchTouched = switchAt > 0 and now >= switchAt and lastTrade <= switchAt + SWITCH_GRACE
  val lateMarked = lateSeenAt > 0 and now - lateSeenAt <= REST_STALE  // Guard.stream_is_lagging
  val quietCeiling = if (session == "OVERNIGHT") QUIET_CEIL_ON else QUIET_CEIL_EXT
  val quietRelaxed = and {
    lane == "PAPER",
    Set("PRE_MARKET", "AFTER_HOURS", "OVERNIGHT").contains(session),
    src == "REST_QUOTE",
    now - lastPrint <= QUIET_CONFIRM,
    twoSided,
    not(streamNewer),
    feedState == "SUPERVISING",
    not(lateMarked),
    now - lastBeat <= HEARTBEAT_MAX,
    not(switchTouched),
    now - lastTrade <= quietCeiling,
  }
  val priceFresh = baseFresh or quietRelaxed
  val retryTimerExcuses =
    if (FIX == 0) nextAttach > now else now <= nextAttach + GRACE
  val crossedPriceSupervised = priceFresh and (waiting or (backoff and retryTimerExcuses))
  val gap = (not(hasStop) and not(crossedPriceSupervised)) or not(priceFresh)

  // ---- the spec side, written apart from the modelled rule above ----
  // DATA_STALE by the cap (:10455-10464), restated so a change to baseFresh shows
  val staleByCap =
    now - lastPrint > 5 * U or now - lastTrade > (if (src == "STREAM") 5 * U else 30 * U)
  // The quiet book as ruled on 10 and 11 December 2026, restated with literals so a change to
  // quietRelaxed shows. Any one of these withholds the relaxation.
  val quietWithheld = or {
    lane != "PAPER",                                // never when the lane is live
    session == "RTH",                               // never in regular hours
    src != "REST_QUOTE",                            // the last price source is the REST quote
    now - lastPrint > 5 * U,                        // REST confirmed it within 5.0 s
    not(twoSided),                                  // a valid NBBO with both sides, not crossed
    streamNewer,                                    // the stream has nothing newer
    feedState != "SUPERVISING",                     // an allow-list of one feed state
    lateSeenAt > 0 and now - lateSeenAt <= 30 * U,  // the guard's own stream is not marked late
    now - lastBeat > 10 * U,                        // the supervisor's heartbeat is fresh
    // never across 20:00:00 to 20:01:30 ET
    switchAt > 0 and now >= switchAt and lastTrade <= switchAt + 90 * U,
    // the hard ceiling: 180 s before the open and after the close, 300 s overnight
    now - lastTrade > (if (session == "OVERNIGHT") 300 * U else 180 * U),
  }
  val staleByCode = staleByCap and quietWithheld
  val overdue = not(waiting) and not(hasStop) and backoff and sendableAt > 0
    and now > sendableAt + GRACE
  val mustHold = staleByCode or overdue
  val unexcusedState = priceFresh and backoff and not(hasStop) and not(waiting)
    and sendableAt > 0 and not(turnSince) and now <= sendableAt + GRACE

  // The guard starts priced by a stream print at T0, so no REST quote prices it yet. The feed
  // reads SUPERVISING and the supervisor has just written its first status.
  action initAs(l: str, s: str, sw: int): bool = all {
    now' = T0, lastTick' = T0 - MIN_GAP, lastPrint' = T0, lastTrade' = T0, src' = "STREAM",
    hasStop' = false, waiting' = false, backoff' = false, faults' = 0, nextAttach' = 0,
    held' = false, holdsTotal' = 0,
    sendableAt' = 0, turnSince' = false, owedHold' = false, unexcusedAudits' = 0,
    lane' = l, session' = s, switchAt' = sw,
    feedState' = "SUPERVISING", published' = "AWAITING_MARKET_DATA", lastBeat' = T0,
    streamNewer' = true, twoSided' = false, lateSeenAt' = 0,
  }
  // Sampled traces: a PAPER lane after the close, no feed switch in the trace.
  action init = initAs("PAPER", "AFTER_HOURS", 0)

  // frames
  action guardSame = all {
    now' = now, lastTick' = lastTick, lastPrint' = lastPrint, lastTrade' = lastTrade,
    src' = src, hasStop' = hasStop, waiting' = waiting, backoff' = backoff, faults' = faults,
    nextAttach' = nextAttach, held' = held, holdsTotal' = holdsTotal,
    sendableAt' = sendableAt, turnSince' = turnSince, owedHold' = owedHold,
    unexcusedAudits' = unexcusedAudits,
  }
  action placeSame = all { lane' = lane, session' = session, switchAt' = switchAt }
  action quietSame = all {
    feedState' = feedState, published' = published, lastBeat' = lastBeat,
    streamNewer' = streamNewer, twoSided' = twoSided, lateSeenAt' = lateSeenAt,
  }

  // Time passes; the timer reconcile may not fall further behind than MAX_GAP (E5).
  // beats: the supervisor also writes its status at the end of that time (its heartbeat).
  action elapse(dt: int, beats: bool): bool = {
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
      lastBeat' = if (beats) now + dt else lastBeat,
      published' = if (not(beats)) published else if (held) "ENTRY_HELD" else feedState,
      feedState' = feedState, streamNewer' = streamNewer, twoSided' = twoSided,
      lateSeenAt' = lateSeenAt,
      placeSame,
    }
  }
  action advance(dt: int): bool = elapse(dt, false)

  // drive_guard_price (:8392-8564). isNew: the exchange stamp is newer than the last one, so
  // the price ends a wait (:8552; with E2/E3 the other conditions of :8548-8558 hold).
  // Not new: an equal stamp (or, for REST, the same trade, :8526-8530): the price age
  // restarts and the source is written, nothing else.
  // Item 831: a taken REST quote is recorded as the quote that prices the guard. A new one is
  // the newest thing known (streamNewer clears) and bothSides says whether it was a valid NBBO
  // with both sides; the same quote again changes neither. A new print from the stream, or a
  // new REST latest trade, is something newer than that quote.
  action feed(source: str, isNew: bool, bothSides: bool): bool = {
    val endsWait = isNew and waiting
    val anchored =
      // PR #200 :8560-8563: the print that ends the first wait anchors the retry here
      if (FIX == 1 and endsWait and backoff and nextAttach == 0) now
      // candidate: so does the print that ends any wait whose retry time has passed
      else if (FIX == 2 and isNew and waiting and backoff and nextAttach < now) now
      else nextAttach
    val becomes = not(sendable) and backoff and not(hasStop) and not(waiting and not(isNew))
      and now >= anchored
    all {
      // polls only for a starving guard, or one whose stream is marked late (E8)
      source == "STREAM" or now - lastPrint > REST_FALLBACK or lateMarked,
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
      streamNewer' = if (not(isNew)) streamNewer else source != "REST_QUOTE",
      twoSided' = if (source == "REST_QUOTE" and isNew) bothSides else twoSided,
      feedState' = feedState, published' = published, lastBeat' = lastBeat,
      lateSeenAt' = lateSeenAt,
      placeSame,
    }
  }

  // A trade on the market stream.
  action streamPrint(isNew: bool): bool = feed("STREAM", isNew, false)
  // The REST poll (:21073-21226): the latest quote first; a usable quote is fed as
  // REST_QUOTE and ends the wait when its stamp is new; an unusable quote (no protective side,
  // bid > ask, :8377-8389) falls back to the latest trade, fed as REST. An unchanged quote and
  // a same-trade confirmation both only restart the price age: one branch covers both.
  action restPoll(quoteUsable: bool, isNew: bool): bool =
    feed(if (quoteUsable) "REST_QUOTE" else "REST", isNew, true)

  // ---- the inputs of the quiet-book rule that no price moves ----
  // The classifier's answer for the active feed changes (an input: N12).
  action feedBecomes(state: str): bool = all {
    feedState' = state, published' = published, lastBeat' = lastBeat,
    streamNewer' = streamNewer, twoSided' = twoSided, lateSeenAt' = lateSeenAt,
    guardSame, placeSame,
  }
  // The supervisor writes its status (report, :18076-18098): the feed state, or ENTRY_HELD
  // over it while the hold stands. This is also its heartbeat.
  action publish = all {
    published' = (if (held) "ENTRY_HELD" else feedState), lastBeat' = now,
    feedState' = feedState, streamNewer' = streamNewer, twoSided' = twoSided,
    lateSeenAt' = lateSeenAt,
    guardSame, placeSame,
  }
  // The quote stream shows an NBBO stamped after the REST quote that prices the guard.
  action streamQuote = all {
    streamNewer' = true,
    feedState' = feedState, published' = published, lastBeat' = lastBeat,
    twoSided' = twoSided, lateSeenAt' = lateSeenAt,
    guardSame, placeSame,
  }
  // A stream print for the symbol arrives late and is refused as older than the last stamp
  // (N6): no price, only the guard's late mark (outside E3, see there).
  action lateRefusedPrint = all {
    lateSeenAt' = now,
    feedState' = feedState, published' = published, lastBeat' = lastBeat,
    streamNewer' = streamNewer, twoSided' = twoSided,
    guardSame, placeSame,
  }

  // The attach step of _ensure_guard_stop_coverage for this position (:10029-10090), from the
  // current state. canSend = false: it returns without sending and without touching the
  // flags (position price at or through the stop :10040-10047, DEFERRED_RATE_BUDGET :9740,
  // UNCOVERED_NO_QTY_AVAILABLE :10039, VERIFY_FAULT :9870, lane not read :10248-10249).
  action attachTurn(accepts: bool, canSend: bool, nextTick: int): bool = {
    val sends = attachWouldSend and canSend
    val refused = sends and not(accepts)
    val accepted = sends and accepts
    val n = faults + 1
    val delay = backoffDelay(n)
    all {
      lastTick' = nextTick,
      hasStop' = (hasStop or accepted),
      waiting' = (waiting or refused),                                  // :9680
      backoff' = if (refused) true else if (accepted) false else backoff, // :9681, :2916
      faults' = if (refused) n else if (accepted) 0 else faults,         // :9671, :2914
      nextAttach' =
        if (accepted) 0                                                  // :2915
        else if (refused) {
          if (FIX == 0) { if (n >= 2) now + delay else nextAttach }       // :3534-3540@6f98fc9
          else { if (delay > 0) now + delay else 0 }                     // :9689
        }
        else nextAttach,
      sendableAt' = if (sends) 0 else sendableAt,
      turnSince' = true,
      now' = now, lastPrint' = lastPrint, lastTrade' = lastTrade, src' = src,
      placeSame, quietSame,
    }
  }

  // One timer reconcile (:17927-17944): the audit on the state as it is, then the attach.
  // complete = false: a lane was not read, the audit decides nothing (:17847, :17858).
  action tick(accepts: bool, canSend: bool, complete: bool): bool = all {
    now - lastTick >= MIN_GAP,
    held' = if (complete) gap else held,
    holdsTotal' = if (complete and gap and not(held)) holdsTotal + 1 else holdsTotal,
    owedHold' = if (complete) mustHold else owedHold,
    unexcusedAudits' =
      if (complete and gap and unexcusedState) unexcusedAudits + 1 else unexcusedAudits,
    attachTurn(accepts, canSend, now),
  }

  // The attach without an audit: refresh() -> _reconcile_live_guards (:17769-17782), on a new
  // scan generation, a ledger change or a closing guard (:18509, :18533, :18577).
  action attachOnly(accepts: bool, canSend: bool): bool = all {
    held' = held, holdsTotal' = holdsTotal, owedHold' = owedHold,
    unexcusedAudits' = unexcusedAudits,
    attachTurn(accepts, canSend, lastTick),
  }

  // Sampling bias only (the set of behaviours is unchanged): a price event is a new stream
  // trade 1 time in 10, a same-stamp stream trade 2 in 10, otherwise a REST poll (a new stamp
  // 1 in 7); the broker accepts 1 send in 4; 1 audit in 4 is incomplete; the refresh-path
  // attach is offered 1 time in 4. Quiet periods and deep refusal chains are then sampled.
  // The quiet book in sampled traces: a REST quote has one side only 1 time in 10 and the
  // supervisor's heartbeat is kept fresh. The other inputs of the rule stay as init leaves
  // them (the feed SUPERVISING, no stream quote, no late mark); only the scripted tests move
  // them. The turns and their draws are those the model had before the rule, so the sampled
  // traces of the 422 wait are the same ones.
  action step = any {
    { nondet dt = 1.to(2 * U).oneOf() elapse(dt, true) },
    {
      nondet r = 0.to(9).oneOf()
      nondet quoteUsable = Set(true, false).oneOf()
      feed(
        if (r <= 2) "STREAM" else if (quoteUsable) "REST_QUOTE" else "REST",
        r == 0 or r == 3,
        r != 9
      )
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
  action reconcileAccepted = all { attachWouldSend, tick(true, true, true) }
  action quoteOneSidedNew = feed("REST_QUOTE", true, false)
  action tradeNew = restPoll(false, true)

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

  // Pins the `<=` of :10748 at half a second (as the PR test :1276-1281 does). The wait ends
  // before the due time; every later reconcile cannot send. Audit at due + GRACE + extra.
  run graceEdgeScenario(extra: int): bool =
    flapScenario                                           // T0+4   refusal 2, due T0+6
      .then(advance(U)).then(newPrint)                     // T0+5   wait ends before due
      .then(advance(U)).then(reconcileDeferred)            // T0+6   due; not sent
      .then(advance(2 * U)).then(reconcileDeferred)        // T0+8   not sent
      .then(advance(U)).then(newPrint)                     // T0+9   a print, wait closed
      .then(advance(U + extra)).then(reconcileDeferred)    // T0+10+extra

  // A stale price holds even while the wait is open (DATA_STALE, :10461-10464).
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

  // ---- the quiet book (Item 831) ----
  // One audit of a quiet book, dt after the last one: REST confirms the price first, with the
  // unchanged quote or (byTrade) with the latest trade the guard already has.
  action confirmed(byTrade: bool): bool = if (byTrade) restSameTrade else quoteUnchanged
  run quietAudit(dt: int): bool =
    advance(dt).then(quoteUnchanged).then(reconcileNothingDue)
  // The same with the supervisor writing its status in between (its heartbeat).
  run quietCycleBy(byTrade: bool, dt: int): bool =
    advance(dt).then(confirmed(byTrade)).then(publish).then(reconcileNothingDue)
  run quietCycle(dt: int): bool = quietCycleBy(false, dt)

  // A guarded position whose stop rests: accepted at T0, where the audit holds because no
  // stop rested yet (holdsTotal counts that hold). At T0+3 REST prices the guard anew: with a
  // new two-sided quote ("QUOTE"), a new quote with one side ("ONE_SIDED") or a new latest
  // trade ("TRADE"). From then on the book is quiet and audited every 2.5 s. The last audit
  // of the run reads the quote `first + n * 2.5 s` after its stamp: first = 5 and n = 71 is
  // 180.0 s, first = 6 and n = 71 is 180.5 s.
  run quietBook(l: str, s: str, sw: int, pricing: str, byTrade: bool, first: int, n: int): bool =
    initAs(l, s, sw)
      .then(reconcileAccepted)                             // T0     hold 1; the stop rests
      .then(advance(3 * U))
      .then(
        if (pricing == "QUOTE") quoteNew
        else if (pricing == "ONE_SIDED") quoteOneSidedNew
        else tradeNew
      )                                                    // T0+3   the price that then stands
      .then(publish).then(reconcileNothingDue)             // T0+3   covered: hold cleared
      .then(quietCycleBy(byTrade, first))
      .then(n.reps(_ => quietCycleBy(byTrade, 2 * U + H)))

  // The quiet book on a PAPER lane after the close, relaxed, its quote 57.5 s old.
  run quietAt57 = quietBook("PAPER", "AFTER_HOURS", 0, "QUOTE", false, 5, 22)
  // ... and the next audit, 2.5 s later, after the classifier's answer changed. The supervisor
  // writes no status in between: `published` still says what it said before.
  run quietFeedScenario(state: str): bool =
    quietAt57.then(feedBecomes(state)).then(quietAudit(2 * U + H))
  // The latch: the hold is on and ENTRY_HELD is what the supervisor last wrote, while the
  // classifier says SUPERVISING again.
  run quietLatchScenario =
    quietAt57
      .then(feedBecomes("FEED_LAGGING")).then(quietCycle(2 * U + H))  // 60 s    held
      .then(publish)                                                  //         ENTRY_HELD
      .then(feedBecomes("SUPERVISING")).then(quietAudit(2 * U + H))   // 62.5 s
  // REST stops confirming: the audits come 3 s and 5.5 s after the last confirmation.
  run quietConfirmLostScenario =
    quietAt57
      .then(advance(3 * U)).then(reconcileNothingDue)      // 60.5 s  confirmed 3 s ago
      .then(advance(2 * U + H)).then(reconcileNothingDue)  // 63 s    confirmed 5.5 s ago
  // The supervisor stops writing its status: four audits to a heartbeat 10.0 s old, a fifth.
  run quietHeartbeatScenario(audits: int): bool =
    quietAt57.then(audits.reps(_ => quietAudit(2 * U + H)))
  // A late stream print marks the guard's stream; the mark is `2.5 s * audits` old at the end.
  run quietLateMarkScenario(audits: int): bool =
    quietAt57.then(lateRefusedPrint).then(audits.reps(_ => quietCycle(2 * U + H)))
  // The 422 wait stays open on the quiet book: the stop is refused at T0+3, after the quote
  // that prices the guard, and no new price ends the wait. The quote is `2.5 s * (n + 1)` old.
  run quietWhileWaitingScenario(l: str, n: int): bool =
    initAs(l, "AFTER_HOURS", 0)
      .then(reconcileDeferred)                             // T0     hold 1; nothing sent
      .then(advance(3 * U)).then(quoteNew).then(publish)
      .then(reconcileRefused)                              // T0+3   refusal 1: waiting
      .then((n + 1).reps(_ => quietCycle(2 * U + H)))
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

  // ---- the quiet book (Item 831) ----
  // holdsTotal == 1: only the hold at T0, so no audit up to the last one held.
  // holdsTotal == 2: the last audit is the first to hold after it.
  // The finding's first test: a quote 60 s old that REST confirms, the feed SUPERVISING.
  run quietCoveredTest =
    quietBook("PAPER", "AFTER_HOURS", 0, "QUOTE", false, 5, 23)
      .expect(not(held) and not(owedHold) and holdsTotal == 1 and now - lastTrade == 60 * U)
  // Both sides of the ceiling after the close and before the open: 180.0 s and 180.5 s.
  run quietExtAtCeilingCoveredTest =
    quietBook("PAPER", "AFTER_HOURS", 0, "QUOTE", false, 5, 71)
      .expect(not(held) and not(owedHold) and holdsTotal == 1 and now - lastTrade == 180 * U)
  run quietExtPastCeilingHeldTest =
    quietBook("PAPER", "AFTER_HOURS", 0, "QUOTE", false, 6, 71)
      .expect(held and owedHold and holdsTotal == 2 and now - lastTrade == 180 * U + H)
  run quietPreAtCeilingCoveredTest =
    quietBook("PAPER", "PRE_MARKET", 0, "QUOTE", false, 5, 71)
      .expect(not(held) and not(owedHold) and holdsTotal == 1 and now - lastTrade == 180 * U)
  run quietPrePastCeilingHeldTest =
    quietBook("PAPER", "PRE_MARKET", 0, "QUOTE", false, 6, 71)
      .expect(held and owedHold and holdsTotal == 2 and now - lastTrade == 180 * U + H)
  // Both sides of the overnight ceiling: 300.0 s and 300.5 s (and so 180.5 s is covered).
  run quietOvernightAtCeilingCoveredTest =
    quietBook("PAPER", "OVERNIGHT", 0, "QUOTE", false, 5, 119)
      .expect(not(held) and not(owedHold) and holdsTotal == 1 and now - lastTrade == 300 * U)
  run quietOvernightPastCeilingHeldTest =
    quietBook("PAPER", "OVERNIGHT", 0, "QUOTE", false, 6, 119)
      .expect(held and owedHold and holdsTotal == 2 and now - lastTrade == 300 * U + H)
  // Where the cap stands as it was: covered at 30.0 s, held at 30.5 s.
  run quietLiveAtCapCoveredTest =
    quietBook("LIVE", "AFTER_HOURS", 0, "QUOTE", false, 5, 11)
      .expect(not(held) and not(owedHold) and holdsTotal == 1 and now - lastTrade == 30 * U)
  run quietLiveHeldTest =
    quietBook("LIVE", "AFTER_HOURS", 0, "QUOTE", false, 6, 11)
      .expect(held and owedHold and holdsTotal == 2 and now - lastTrade == 30 * U + H)
  run quietRthHeldTest =
    quietBook("PAPER", "RTH", 0, "QUOTE", false, 6, 11)
      .expect(held and owedHold and holdsTotal == 2)
  // The feed switched at T0 and the quote is stamped 3 s into the 90 s window.
  run quietSwitchWindowHeldTest =
    quietBook("PAPER", "OVERNIGHT", T0, "QUOTE", false, 6, 11)
      .expect(held and owedHold and holdsTotal == 2)
  run quietOneSidedHeldTest =
    quietBook("PAPER", "AFTER_HOURS", 0, "ONE_SIDED", false, 6, 11)
      .expect(held and owedHold and holdsTotal == 2 and src == "REST_QUOTE")
  // A REST latest trade confirms the price, not the quote: source REST.
  run quietRestTradeHeldTest =
    quietBook("PAPER", "AFTER_HOURS", 0, "QUOTE", true, 6, 11)
      .expect(held and owedHold and holdsTotal == 2 and src == "REST" and not(streamNewer))
  // The feed state is an allow-list of one value, read from the classifier at the audit.
  run quietLaggingHeldTest =
    quietFeedScenario("FEED_LAGGING").expect(held and owedHold and holdsTotal == 2)
  run quietAwaitingHeldTest =
    quietFeedScenario("AWAITING_MARKET_DATA").expect(held and owedHold and holdsTotal == 2)
  run quietClosedHeldTest =
    quietFeedScenario("CLOSED").expect(held and owedHold and holdsTotal == 2)
  run quietUnlistedHeldTest =
    quietFeedScenario("SOMETHING_NEW").expect(held and owedHold and holdsTotal == 2)
  // The unsafe direction: the status last written says SUPERVISING, the classifier does not.
  run quietEarlierStatusHeldTest =
    quietFeedScenario("FEED_LAGGING")
      .expect(held and owedHold and published == "SUPERVISING" and feedState == "FEED_LAGGING")
  // The latch: the status last written is ENTRY_HELD, the classifier says SUPERVISING.
  run quietLatchClearsTest =
    quietLatchScenario
      .expect(not(held) and not(owedHold) and published == "ENTRY_HELD" and holdsTotal == 2)
  run quietStreamNewerHeldTest =
    quietAt57.then(streamQuote).then(quietAudit(2 * U + H))
      .expect(held and owedHold and holdsTotal == 2)
  run quietConfirmLostHeldTest =
    quietConfirmLostScenario
      .expect(held and owedHold and holdsTotal == 2 and now - lastPrint == 5 * U + H)
  // The heartbeat is 10.0 s old at the fourth audit and 12.5 s old at the fifth.
  run quietHeartbeatFreshCoveredTest =
    quietHeartbeatScenario(4)
      .expect(not(held) and not(owedHold) and holdsTotal == 1 and now - lastBeat == 10 * U)
  run quietHeartbeatStaleHeldTest =
    quietHeartbeatScenario(5).expect(held and owedHold and holdsTotal == 2)
  // The guard's own late mark withholds, and clears by age with no print: 30.0 s, 32.5 s.
  run quietLateMarkHeldTest =
    quietLateMarkScenario(12)
      .expect(held and owedHold and holdsTotal == 2 and now - lateSeenAt == 30 * U)
  run quietLateMarkClearsTest =
    quietLateMarkScenario(13).expect(not(held) and not(owedHold) and holdsTotal == 2)
  // The 422 wait stays excused on a relaxed quiet book (60 s); on a live lane it ends with
  // the cap (30.0 s excused, 32.5 s held).
  run quietWhileWaitingTest =
    quietWhileWaitingScenario("PAPER", 23)
      .expect(not(held) and waiting and not(hasStop) and now - lastTrade == 60 * U)
  run quietWhileWaitingLiveAtCapTest =
    quietWhileWaitingScenario("LIVE", 11)
      .expect(not(held) and waiting and now - lastTrade == 30 * U)
  run quietWhileWaitingLiveHeldTest =
    quietWhileWaitingScenario("LIVE", 12).expect(held and owedHold and waiting)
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
