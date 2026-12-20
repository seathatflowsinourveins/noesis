"""Keep the risk and layout checks from the retired ignition and turning-point previews."""

from __future__ import annotations

import hashlib
from decimal import Decimal
from pathlib import Path

from tier0_sota import risk as risk_kernel
from tier0_sota.provenance import EXPECTED_RISK_SHA256
from tier0_sota.tv.tv_indicator_layout_manifest import VERIFIED_UPSTREAM_LIBRARY_EXPORTS


def test_rule_612_stops_and_risk_kernel_digest() -> None:
    assert (
        hashlib.sha256(Path(risk_kernel.__file__).read_bytes()).hexdigest() == EXPECTED_RISK_SHA256
    )
    assert risk_kernel.quantize_rule_612(Decimal("120.08"), side="LONG", is_stop=False) == Decimal(
        "120.08"
    )
    assert risk_kernel.compute_capped_stop_price(Decimal("140.00"), "LONG") == Decimal("137.20")
    assert risk_kernel.compute_capped_stop_price(
        Decimal("120.08"), "LONG", max_loss_pct=Decimal("0.0150")
    ) == Decimal("118.28")
    assert risk_kernel.compute_capped_stop_price(Decimal("4.25"), "LONG") == Decimal("4.17")
    short_entry = Decimal("6.48")
    assert risk_kernel.quantize_rule_612(short_entry, side="SHORT", is_stop=False) == short_entry
    short_stop = risk_kernel.compute_capped_stop_price(short_entry, "SHORT")
    assert short_stop > short_entry
    assert short_stop == Decimal("6.60")


def test_verified_ta14_turning_point_exports() -> None:
    assert {
        "er",
        "kama",
        "kvo",
        "relativeVolume",
        "requestUpAndDownVolume",
        "requestVolumeDelta",
        "vStop2",
        "vzo",
        "williamsFractal",
    } <= VERIFIED_UPSTREAM_LIBRARY_EXPORTS["TradingView/ta/14"]
