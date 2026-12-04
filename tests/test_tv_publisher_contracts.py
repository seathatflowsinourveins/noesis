"""Original offline controls for the governed publisher schemas and application rules."""

import json
from pathlib import Path

import pytest

from tier0_sota.tv import publisher as p


def _shapes(root):
    shapes = {}

    def visit(node, path):
        if not isinstance(node, dict):
            return
        if "$ref" in node:
            visit(root["$defs"][node["$ref"].split("/")[-1]], path)
            return
        alternatives = node.get("anyOf", node.get("oneOf", ()))
        for child in alternatives:
            visit(child, path)
        declared = node.get("type", [])
        types = {declared} if isinstance(declared, str) else set(declared)
        if not types:
            json_types = {
                str: "string",
                int: "integer",
                bool: "boolean",
                float: "number",
                type(None): "null",
            }
            for value in [node["const"]] if "const" in node else node.get("enum", []):
                types.add(json_types[type(value)])
        if types:
            shapes.setdefault(path, set()).update(types)
        # The envelope delegates this subtree to the legacy frozen wire and its own validator.
        if path.endswith(".alerts[].payload"):
            return
        for name, child in node.get("properties", {}).items():
            visit(child, f"{path}.{name}")
        if "items" in node:
            visit(node["items"], path + "[]")
        if "prefixItems" in node:
            for child in node["prefixItems"]:
                visit(child, path + "[]")

    visit(root, "$")
    return shapes


@pytest.mark.parametrize(
    ("filename", "model"),
    [
        ("live_meta_trend_manifest.v1.schema.json", p.MetaManifest),
        ("tv_alert_publication.v1.schema.json", p.AlertManifest),
        ("tv_watchlist_sync_payload.v2.schema.json", p.DisplayPayload),
        ("tv_publication_receipt.v1.schema.json", p.PublicationReceipt),
    ],
)
def test_governed_field_names_types_and_nullability(filename, model):
    expected = _shapes(json.loads(Path(p.__file__).with_name(filename).read_bytes()))
    actual = _shapes(model.model_json_schema())
    assert actual == expected


@pytest.mark.parametrize(
    "mark",
    [
        {"disarmed": True},
        {"opportunity_track": " disarmed "},
        {"status": "DISARMED"},
        {"confidence_tier": "DISARMED_FALSE_ALARM"},
        {"decisive_setup_mode": "DISARMED_FALSE_ALARM"},
        {"disarm_reasons": ["synthetic"]},
    ],
)
def test_section_four_rejects_legacy_disarm_marks_and_counts_exclusion(mark):
    from tier0_sota.live import ranking_contract as rc

    rows = [
        {"symbol": "FXXA", "exchange": "NYSE", "rvol": 2, **mark},
        {
            "symbol": "FXXB",
            "exchange": "NYSE",
            "rvol": 2,
            "spread_bps": 100,
            "last_price": 0.1,
            "expected_edge": -1,
        },
    ]
    excluded = set()
    assert p.darkpool_members(
        rows, resolve_identity=rc.resolve_canonical_symbol_identity, excluded=excluded
    ) == ["NYSE:FXXB"]
    assert excluded == {"NYSE:FXXA"}


def test_stale_schema_pin_fails_publication_receipt():
    from tests.test_tv_publisher_previews import _fixture

    frame = _fixture()
    receipt = frame.proof(p.META_FILE, None, None)
    receipt.update(
        schema_version="tier0.tv-publication-receipt.v1",
        document_sha256="a" * 64,
        readback_sha256="a" * 64,
        confirmed_at_utc=frame.publisher_clock.wall_utc,
        confirmed_by="SAME_TICK",
        byte_length=1,
        output_schema_sha256="f" * 64,
    )
    with pytest.raises(ValueError, match="schema pin mismatch"):
        p._pinned_receipt(receipt)


@pytest.mark.parametrize("constant", [False, 0.0])
def test_fixed_integer_receipt_counts_require_json_integers(constant):
    with pytest.raises(ValueError):
        p.LedgerCounts(rows_total=0, eligible_total=0, eligible_disarmed=constant)


def test_strict_json_refuses_overflowed_exponent():
    with pytest.raises(ValueError):
        p._read_object(b'{"field":1e400}')


@pytest.mark.parametrize("opposite", ["QUALIFIED", "NOT_QUALIFIED", "UNAVAILABLE"])
def test_receipt_allows_separate_calibration_evidence_for_each_side(opposite):
    from tests.test_tv_publisher_previews import _fixture

    frame = _fixture()
    doc = p._meta_document(frame)
    proof = p._receipt_context(frame.proof(p.META_FILE, None, None), p._json_bytes(doc))
    proof.update(
        confirmed_at_utc=proof["published_at_utc"],
        confirmed_by="SAME_TICK",
        readback_sha256=proof["document_sha256"],
    )
    long = dict(
        evidence_id="fiction/long",
        evidence_sha256="2" * 64,
        status="QUALIFIED",
        reason=None,
        qualified_count=1,
        cohort_count=15,
    )
    short = (
        proof["calibration"]["SHORT"]
        if opposite == "UNAVAILABLE"
        else dict(
            evidence_id="fiction/short",
            evidence_sha256="3" * 64,
            status=opposite,
            qualified_count=int(opposite == "QUALIFIED"),
            cohort_count=15,
            reason=None if opposite == "QUALIFIED" else "NO_QUALIFYING_ENTRY_RULE",
        )
    )
    proof["calibration"] = {"LONG": long, "SHORT": short}
    assert p._pinned_receipt(proof).calibration.SHORT.status == opposite
    long["qualified_count"] = 0
    with pytest.raises(ValueError):
        p._pinned_receipt(proof)
