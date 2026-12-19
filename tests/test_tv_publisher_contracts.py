"""Original offline controls for the governed publisher schemas and application rules."""

import json
from pathlib import Path

import jsonschema
import pytest
from jsonschema import Draft202012Validator, FormatChecker

from tier0_sota.tv import publisher as p

GOVERNED_MODELS = [
    ("live_meta_trend_manifest.v1.schema.json", p.MetaManifest),
    ("tv_alert_publication.v1.schema.json", p.AlertManifest),
    ("tv_watchlist_sync_payload.v2.schema.json", p.DisplayPayload),
    ("tv_publication_receipt.v1.schema.json", p.PublicationReceipt),
    ("tv_subminute_alert_receipt.v1.schema.json", p.SubMinuteAlertReceipt),
]

FIXTURE_CASES = [
    ("live_meta_trend_manifest.v1.schema.json", "meta", "rows", "not-an-array"),
    ("tv_alert_publication.v1.schema.json", "alert", "alerts", "not-an-array"),
    ("tv_watchlist_sync_payload.v2.schema.json", "display", "sections", "not-an-array"),
    ("tv_publication_receipt.v1.schema.json", "receipt", "byte_length", "not-an-integer"),
]


def _load_schema(filename: str) -> dict:
    return json.loads(Path(p.__file__).with_name(filename).read_bytes())


def _fixture_payloads() -> dict[str, dict]:
    from tests.test_tv_publisher_previews import _fixture

    frame = _fixture()
    stamp = frame.publisher_clock.wall_utc
    meta_doc = p.MetaManifest.model_validate(p._meta_document(frame)).model_dump(
        by_alias=True, mode="json"
    )
    with p.duckdb.connect(":memory:") as db:
        db.execute(p.LEDGER_SCHEMA)
        alert_doc = p.AlertManifest.model_validate(
            p._alert_document(db, frame, frame, stamp)
        ).model_dump(by_alias=True, mode="json")
    projected = p.build_sections(
        meta_doc["rows"],
        frame.darkpool_symbols,
        disarmed=frame.disarmed,
        source_available=frame.source.unavailable_reason is None,
    )
    display_doc = p.build_display_payload(
        projected,
        p.DisplayPublication(
            output=p.PAYLOAD_FILE,
            published_at_utc=stamp,
            publisher_code_digest=frame.publisher_digest,
        ),
        p.SourceIdentity.model_validate(
            frame.source.model_dump(include=set(p.SourceIdentity.model_fields))
        ),
    ).model_dump(by_alias=True, mode="json")
    proof = p._receipt_context(frame.proof(p.META_FILE, None, None), p._json_bytes(meta_doc))
    proof.update(
        confirmed_at_utc=stamp,
        confirmed_by="SAME_TICK",
        readback_sha256=proof["document_sha256"],
    )
    receipt_doc = p._pinned_receipt(proof).model_dump(by_alias=True, mode="json")
    return {
        "meta": meta_doc,
        "alert": alert_doc,
        "display": display_doc,
        "receipt": receipt_doc,
    }


def _shapes(root: dict) -> dict[str, set[str]]:
    shapes: dict[str, set[str]] = {}
    json_types = {
        str: "string",
        int: "integer",
        bool: "boolean",
        float: "number",
        type(None): "null",
    }

    def visit(node: object, path: str) -> None:
        if not isinstance(node, dict):
            return
        if "$ref" in node:
            visit(root["$defs"][node["$ref"].split("/")[-1]], path)
            return
        for child in node.get("anyOf", node.get("oneOf", ())):
            visit(child, path)
        declared = node.get("type", [])
        types = {declared} if isinstance(declared, str) else set(declared)
        if not types:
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


@pytest.mark.parametrize(("filename", "model"), GOVERNED_MODELS)
def test_governed_schemas_are_valid_draft_2020_12_with_model_parity(filename, model):
    schema = _load_schema(filename)
    Draft202012Validator.check_schema(schema)
    model_schema = model.model_json_schema()
    assert set(model_schema["properties"]) == set(schema["properties"])
    assert set(model_schema.get("required", ())) == set(schema.get("required", ()))
    assert _shapes(model_schema) == _shapes(schema)


def test_nested_nullability_drift_is_rejected_by_shape_parity():
    schema = _load_schema("tv_publication_receipt.v1.schema.json")
    model_schema = p.PublicationReceipt.model_json_schema()
    model_schema["$defs"]["ProducerClock"]["properties"]["generated_at_utc"] = {
        "type": ["string", "null"]
    }
    expected = _shapes(schema)
    actual = _shapes(model_schema)
    assert actual != expected
    assert expected["$.producer_clock.generated_at_utc"] == {"string"}
    assert actual["$.producer_clock.generated_at_utc"] == {"string", "null"}


@pytest.mark.parametrize(("filename", "payload_key", "bad_field", "bad_value"), FIXTURE_CASES)
def test_fixture_payloads_validate_and_fail_closed_under_jsonschema(
    filename, payload_key, bad_field, bad_value
):
    schema = _load_schema(filename)
    validator = Draft202012Validator(schema, format_checker=FormatChecker())
    doc = _fixture_payloads()[payload_key]

    validator.validate(doc)

    with pytest.raises(jsonschema.ValidationError, match="Additional properties are not allowed"):
        validator.validate({**doc, "unexpected_extra_field": True})

    with pytest.raises(jsonschema.ValidationError, match="is not of type"):
        validator.validate({**doc, bad_field: bad_value})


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
