"""Join the scanner's background SIP requests in tests of an overnight scan (item 1606)."""

import threading


def join_last_closes() -> None:
    """Wait for the background SIP answers. A scan itself never does."""
    for thread in threading.enumerate():
        if thread.name.startswith("last-close"):
            thread.join(10)
            assert not thread.is_alive()
