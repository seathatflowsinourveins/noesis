"""Fixture-only ADR-0038 controls through the FINOS paper order routes."""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import UTC, datetime, timedelta
from functools import partial
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from tier0_sota.live import execution
from tier0_sota.openbb_backend import main

pytestmark = pytest.mark.usefixtures("no_live_broker_access")

PREVIEW = "/tier0/629b-paper-order/preview"
SUBMIT = "/tier0/629b-paper-order/submit"
PHRASE = "CONFIRM PAPER ORDER"
RECEIPTS = (
    "review_623",
    "five_fill_match_627",
    "source_read_627",
    "clearance_411",
    "finos_629b_e2e",
)


def _record() -> dict[str, Any]:
    return {
        "schema_version": "tier0.finos-629b-paper-enablement.v1",
        "enabled": True,
        "receipt_sha256": {key: hashlib.sha256(key.encode()).hexdigest() for key in RECEIPTS},
    }


def _stage_629b(path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    from tests.test_tv_automation import _valid_alert

    from tier0_sota.tv import bridge

    now = datetime(2026, 2, 4, 20, 55, tzinfo=UTC)
    monkeypatch.setattr(main, "datetime", Mock(wraps=datetime, now=Mock(return_value=now)))
    row = bridge.validate_tv_alert_payload(
        _valid_alert(
            venue="ALPACA",
            session="RTH",
            order_type="STOP_MARKET",
            limit_collar_bps=0.0,
            ts_utc_ms=int(now.timestamp() * 1000),
            data_source="alpaca_sip",
        ),
        venue="ALPACA",
    )
    row["staged_at_utc"] = now.isoformat()
    aid = str(row["alert_id"])
    contract = bridge.staged_contract(row, origin=bridge.PresetOrigin.SCAN)
    path.write_text(json.dumps({"presets": [row], "preset_contracts_by_alert_id": {aid: contract}}))
    return aid


@pytest.fixture
def recorder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Mock:
    monkeypatch.setattr(main, "MANIFEST_DIR", tmp_path)
    for cache in (
        "_FINOS_629B_PREVIEW_CACHE",
        "_FINOS_629B_CONSUMED_EXPIRY",
        "_FINOS_629B_LATEST_PREVIEW_BY_ALERT",
        "_FINOS_629B_SUBMIT_RECEIPTS",
    ):
        monkeypatch.setattr(main, cache, {})
    _stage_629b(tmp_path / "staged_tv_presets.json", monkeypatch)
    submit = Mock(
        return_value={
            "broker_order_id": "private-broker",
            "client_order_id": "private-client",
            "lane_account": "private-lane",
            "nested": {"broker_order_id": "private-nested"},
        }
    )
    monkeypatch.setattr(execution, "submit_confirmed_tv_preset_paper", submit)
    return submit


def _preview(client: TestClient, *, dry_run: bool = False) -> dict[str, Any]:
    aid = json.loads((main.MANIFEST_DIR / "staged_tv_presets.json").read_text())["presets"][0][
        "alert_id"
    ]
    order = {"alert_id": aid, "qty": 1, "dry_run": dry_run}
    response = client.post(PREVIEW, json=order)
    assert response.status_code == 200
    doc = response.json()
    assert doc["broker_calls"] == 0
    return {
        **order,
        "preview_token": doc["preview_token"],
        "confirm_paper_only": True,
        "human_confirm_phrase": PHRASE,
    }


def test_submit_requires_enablement(recorder: Mock) -> None:
    client = TestClient(main.app)
    response = client.post(SUBMIT, json=_preview(client))
    assert (response.status_code, response.json().get("status"), recorder.call_count) == (
        403,
        None,
        0,
    )
    assert response.json()["detail"] == "PAPER_629B_NOT_ENABLED"


def test_preview_omits_phrase(
    recorder: Mock, monkeypatch: pytest.MonkeyPatch, subtests: pytest.Subtests
) -> None:
    client = TestClient(main.app)
    path = main.MANIFEST_DIR / "staged_tv_presets.json"
    staged = json.loads(path.read_text())
    row = staged["presets"][0]
    request = {"alert_id": row["alert_id"], "dry_run": False}
    with subtests.test("prior session"), monkeypatch.context() as m:
        tomorrow = datetime(2026, 2, 5, 14, 35, tzinfo=UTC)
        m.setattr(main, "datetime", Mock(wraps=datetime, now=Mock(return_value=tomorrow)))
        refused = client.post(PREVIEW, json=request)
        assert refused.status_code == 403 and "expired" in refused.json()["detail"]
    with subtests.test("display only"):
        path.write_text(
            json.dumps(
                {
                    "presets": [row | {"data_source": "tradingview_pine_v6"}],
                    "preset_contracts_by_alert_id": {},
                }
            )
        )
        refused = client.post(PREVIEW, json=request)
        assert refused.status_code == 403 and "display only" in refused.json()["detail"]
    path.write_text(json.dumps(staged))
    response = client.post(PREVIEW, json=request)
    assert response.status_code == 200
    assert response.json()["preview_token"]
    assert "confirm_phrase_required" not in response.json()
    assert PHRASE not in response.text
    recorder.assert_not_called()


def test_receipt_is_public_projection(recorder: Mock) -> None:
    client = TestClient(main.app)
    order = _preview(client, dry_run=True)
    response = client.post(SUBMIT, json=order)
    assert response.status_code == 200
    assert recorder.call_args.kwargs["dry_run"] is True
    assert (
        not {"broker_order_id", "client_order_id", "lane_account"}
        & response.json()["receipt"].keys()
    )
    assert "private-" not in response.text
    assert response.json()["receipt"] == {
        "status": "DRY_RUN_VERIFIED",
        "preset_sha256": recorder.call_args.kwargs["expected_preset_sha256"],
    }


@pytest.mark.parametrize("missing", RECEIPTS)
def test_every_receipt_required(tmp_path: Path, recorder: Mock, missing: str) -> None:
    client = TestClient(main.app)
    doc = _record()
    del doc["receipt_sha256"][missing]
    (tmp_path / "finos_629b_paper_enablement.json").write_text(json.dumps(doc))
    response = client.post(SUBMIT, json={**_preview(client), **_record()})
    assert response.status_code == 403
    assert response.json()["detail"] == "PAPER_629B_NOT_ENABLED"
    recorder.assert_not_called()


def test_invalid_records_fail_closed(tmp_path: Path, recorder: Mock) -> None:
    client = TestClient(main.app)
    path = tmp_path / "finos_629b_paper_enablement.json"
    doc = _record()
    for invalid in (
        "{",
        "[]",
        json.dumps({**doc, "enabled": False}),
        json.dumps({**doc, "enabled": 1}),
        json.dumps({**doc, "schema_version": "unknown"}),
        json.dumps({**doc, "receipt_sha256": []}),
        json.dumps({**doc, "receipt_sha256": {**doc["receipt_sha256"], "review_623": " "}}),
        json.dumps(doc).replace('"enabled": true', '"enabled": false, "enabled": true'),
    ):
        path.write_text(invalid)
        response = client.post(SUBMIT, json=_preview(client))
        assert response.status_code == 403
        assert response.json()["detail"] == "PAPER_629B_NOT_ENABLED"
    recorder.assert_not_called()


def test_enabled_submit_still_requires_bound_confirmation(tmp_path: Path, recorder: Mock) -> None:
    client = TestClient(main.app)
    path = tmp_path / "finos_629b_paper_enablement.json"
    path.write_text(json.dumps(_record()))
    order = _preview(client)
    wrong = client.post(SUBMIT, json={**order, "human_confirm_phrase": "wrong"})
    assert wrong.status_code == 400
    assert PHRASE not in wrong.text
    assert client.post(SUBMIT, json={**order, "confirm_paper_only": False}).status_code == 400
    assert client.post(SUBMIT, json={**order, "qty": 2}).status_code == 409
    assert client.post(SUBMIT, json={**order, "dry_run": True}).status_code == 409
    recorder.assert_not_called()

    response = client.post(SUBMIT, json=order)
    assert response.status_code == 200
    assert recorder.call_args.kwargs["dry_run"] is False
    assert response.json()["receipt"] == {
        "status": "SUBMITTED_PAPER",
        "preset_sha256": recorder.call_args.kwargs["expected_preset_sha256"],
    }
    assert "private-" not in response.text
    assert client.post(SUBMIT, json=order).status_code == 409

    expired = _preview(client)
    main._FINOS_629B_PREVIEW_CACHE[expired["preview_token"]]["expires_at_utc"] = (
        main.datetime.now(UTC) - timedelta(seconds=1)
    ).isoformat()
    assert client.post(SUBMIT, json=expired).status_code == 409

    pending = _preview(client)
    path.unlink()
    assert client.post(SUBMIT, json=pending).status_code == 403
    path.write_text(json.dumps(_record()))
    assert client.post(SUBMIT, json=pending).status_code == 409
    recorder.assert_called_once()


# `int` refuses the first two and reads the third as 20202021.
@pytest.mark.parametrize(
    "digits", ["\u00b2", "9" * 5000, "2020_2021"], ids=["superscript two", "too long", "two years"]
)
def test_unusual_digits_are_neither_a_year_nor_a_server_error(
    tmp_path: Path, recorder: Mock, request: pytest.FixtureRequest, digits: str
) -> None:
    request.addfinalizer(partial(sys.set_int_max_str_digits, sys.get_int_max_str_digits()))
    sys.set_int_max_str_digits(4300)  # Python's own limit, which a setting can change
    client = TestClient(main.app, raise_server_exceptions=False)
    (tmp_path / "persymbol_e2e_2020_2026_rows.parquet").touch()  # else no query is built
    matrix = client.get("/tier0/persymbol-e2e-matrix", params={"year_regime": digits})
    preview = client.post(PREVIEW, json={"alert_id": "x", "qty": digits, "dry_run": True})
    assert (matrix.status_code, preview.status_code) == (200, 400)
    assert matrix.json()[0]["year"] == 0
    recorder.assert_not_called()
