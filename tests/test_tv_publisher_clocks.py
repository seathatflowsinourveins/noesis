import pytest

from tier0_sota.tv import publisher as p


@pytest.mark.parametrize(
    ("low", "high", "verdict"),
    [
        (0, 1, "AVAILABLE"),
        (179999998, 179999999, "AVAILABLE"),
        (180000000, 180000001, "UNAVAILABLE_STALE"),
        (-2, -1, "UNAVAILABLE_INVALID"),
        (-1, 0, "UNAVAILABLE_CLOCK_UNVERIFIED"),
        (179999999, 180000000, "UNAVAILABLE_CLOCK_UNVERIFIED"),
        (None, None, "UNAVAILABLE_CLOCK_UNVERIFIED"),
    ],
)
def test_publisher_accepts_only_consistent_shared_intervals(low, high, verdict):
    evidence = {
        "available": verdict == "AVAILABLE",
        "verdict": verdict,
        "ceiling_us": 180000000,
        "lower_bound_us": low,
        "upper_bound_us": high,
    }
    assert p.qualified_freshness(evidence, ceiling_us=180000000) == verdict
    if verdict != "AVAILABLE":
        assert (
            p.qualified_freshness(
                {**evidence, "available": True, "verdict": "AVAILABLE"}, ceiling_us=180000000
            )
            != "AVAILABLE"
        )


@pytest.mark.parametrize(
    ("low", "high", "verdict"),
    [
        (0, 0, "AVAILABLE"),
        (59999999, 59999999, "AVAILABLE"),
        (60000000, 60000000, "UNAVAILABLE_STALE"),
        (-400000, 600000, "UNAVAILABLE_CLOCK_UNVERIFIED"),
        (59999000, 60000000, "UNAVAILABLE_CLOCK_UNVERIFIED"),
    ],
)
def test_completed_read_boundary(low, high, verdict):
    result = {
        "available": verdict == "AVAILABLE",
        "verdict": verdict,
        "lower_bound_us": low,
        "upper_bound_us": high,
        "ceiling_us": 60000000,
    }
    assert p.qualified_freshness(result, ceiling_us=60000000) == verdict


def test_native_capture_uses_one_wall_sample_inside_boot_clock_bracket():
    import time

    from tier0_sota.live import ranking_contract as rc

    bracket, observed = p._capture_publication_clock(rc)
    retained = p.PublisherClock.model_validate(observed)
    assert retained.model_dump() == observed
    if hasattr(time, "CLOCK_BOOTTIME"):
        assert bracket.boottime_before_ns <= observed["boottime_ns"] <= bracket.boottime_after_ns
    else:
        assert bracket.boottime_before_ns is bracket.boottime_after_ns is None
