"""Join the scanner's background SIP requests in tests of an overnight scan (item 1606)."""

import threading

# Fields of item 1606 that documents written before it do not have.
ADDED_FIELDS = (
    "prior_close_feed",
    "late_close_count",
    "regime_known",
    "regime_unknown_reason",
    "adv20_not_arrived_capped_count",
)


def join_last_closes() -> None:
    """Wait for the background SIP answers. A scan itself never does."""
    for thread in threading.enumerate():
        if thread.name.startswith("last-close") and thread is not threading.current_thread():
            thread.join(10)
            assert not thread.is_alive()
