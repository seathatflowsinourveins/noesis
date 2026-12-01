"""Tests for packaged ADR-0045 stage manifest schema, resolver, and scan_code_digest stamp."""

from __future__ import annotations

import copy
import hashlib
import json
import shutil
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest
from pydantic import ValidationError
from tests import live_launch_flags as llf

from tier0_sota.live import scanner as scanner_mod
from tier0_sota.live import stage_manifest as sm
from tier0_sota.live.scanner import ExtremeMoverScanner
from tier0_sota.release_digest import release_code_digest

REPO_ROOT = Path(__file__).resolve().parents[1]
STAGE_FIXTURES_DIR = REPO_ROOT / "tests/fixtures/stage_manifest"
SCAN_RELEASE_FIXTURES_DIR = STAGE_FIXTURES_DIR / "scan_release_fixtures"
RELEASE_FIXTURE_ROOT = REPO_ROOT / "tests/fixtures/release_digest"
RELEASE_FIXTURE_GOLDEN = "c5f334493f9445e32777d9a1a20c4ad21ef40f4316e90a68aebd1e506a76d4e6"


def _make_stub_scanner() -> tuple[ExtremeMoverScanner, datetime]:
    """Build an offline ExtremeMoverScanner with deterministic fixture bars and snapshots."""
    now_utc = datetime(2026, 10, 15, 14, 30, 15, tzinfo=UTC)  # 10:30:15 ET RTH
    last_open = now_utc.replace(second=0, microsecond=0) - timedelta(minutes=1)
    start_ts = last_open - timedelta(minutes=19)

    def _mk_bars(start_px: float, end_px: float, vol_per_bar: float) -> list[SimpleNamespace]:
        bars: list[SimpleNamespace] = []
        for i in range(20):
            px = start_px + (end_px - start_px) * (i / 19.0)
            bars.append(
                SimpleNamespace(
                    timestamp=start_ts + timedelta(minutes=i),
                    open=px * 0.999,
                    high=px * 1.002,
                    low=px * 0.998,
                    close=px,
                    volume=vol_per_bar,
                )
            )
        return bars

    bars_map: dict[str, list[SimpleNamespace]] = {
        "SPY": _mk_bars(500.0, 502.5, 150_000.0),
        "QQQ": _mk_bars(420.0, 424.0, 180_000.0),
        "SOXX": _mk_bars(220.0, 224.0, 90_000.0),
        "NVDA": _mk_bars(135.0, 144.0, 260_000.0),
        "TQQQ": _mk_bars(70.0, 76.0, 250_000.0),
    }
    prev_closes: dict[str, float] = {
        "SPY": 495.0,
        "QQQ": 414.0,
        "SOXX": 212.0,
        "VIXY": 32.0,
        "NVDA": 133.5,
        "TQQQ": 69.5,
    }
    snaps: dict[str, SimpleNamespace] = {}
    for sym, pc in prev_closes.items():
        px = 29.5 if sym == "VIXY" else float(bars_map[sym][-1].close)
        dvol = 120_000.0 if sym == "VIXY" else sum(float(b.volume) for b in bars_map[sym])
        snaps[sym] = SimpleNamespace(
            latest_trade=SimpleNamespace(price=px),
            latest_quote=SimpleNamespace(bid_price=px * 0.9995, ask_price=px * 1.0005),
            daily_bar=SimpleNamespace(open=px * 0.99, close=px, volume=dvol, vwap=px * 0.995),
            previous_daily_bar=SimpleNamespace(close=pc, volume=1_500_000.0),
        )

    class _Trading:
        def get_all_assets(self, _req: Any) -> list[SimpleNamespace]:
            return [
                SimpleNamespace(symbol=s, tradable=True, exchange="NASDAQ")
                for s in ("NVDA", "TQQQ", "SPY", "QQQ", "SOXX", "VIXY")
            ]

        def get_asset(self, sym: str) -> SimpleNamespace:
            return SimpleNamespace(
                symbol=sym, shortable=True, easy_to_borrow=True, exchange="NASDAQ"
            )

    class _Data:
        def get_stock_snapshot(self, req: Any) -> dict[str, Any]:
            syms = (
                [req.symbol_or_symbols]
                if isinstance(req.symbol_or_symbols, str)
                else list(req.symbol_or_symbols)
            )
            return {s: snaps[s] for s in syms if s in snaps}

        def get_stock_bars(self, req: Any) -> SimpleNamespace:
            syms = (
                [req.symbol_or_symbols]
                if isinstance(req.symbol_or_symbols, str)
                else list(req.symbol_or_symbols)
            )
            if "Day" in str(getattr(req, "timeframe", "")):
                return SimpleNamespace(data={})
            return SimpleNamespace(data={s: bars_map[s] for s in syms if s in bars_map})

        def get_stock_trades(self, _req: Any) -> SimpleNamespace:
            return SimpleNamespace(data={})

    scanner = ExtremeMoverScanner(
        data_client=_Data(),
        trading_client=_Trading(),
        pin_symbols=("NVDA", "TQQQ"),
        enable_sec_pit_catalysts=False,
        enable_full_market_sweep=True,
    )
    return scanner, now_utc


def test_stage_model_schema_equals_frozen_fixture() -> None:
    frozen_schema = json.loads((STAGE_FIXTURES_DIR / "schema.v1.json").read_text(encoding="utf-8"))
    assert sm.LiveE2EStageManifest.model_json_schema() == frozen_schema


def test_stage_model_mutation_corpus() -> None:
    corpus = json.loads(
        (STAGE_FIXTURES_DIR / "mutation_corpus.v1.json").read_text(encoding="utf-8")
    )
    valid_cases = corpus["valid"]
    invalid_cases = corpus["invalid"]
    assert len(valid_cases) >= 3
    assert len(invalid_cases) >= 20

    for case in valid_cases:
        doc = case["document"]
        parsed_obj = sm.LiveE2EStageManifest.model_validate(doc)
        parsed_json = sm.LiveE2EStageManifest.model_validate_json(json.dumps(doc))
        assert parsed_obj == parsed_json, case["id"]

    for case in invalid_cases:
        doc = case["document"]
        with pytest.raises(ValidationError, match=r".+"):
            sm.LiveE2EStageManifest.model_validate(doc)
        with pytest.raises(ValidationError, match=r".+"):
            sm.LiveE2EStageManifest.model_validate_json(json.dumps(doc))


def test_tests_live_launch_flags_reexports_packaged_models() -> None:
    assert llf.LiveE2EStageManifest is sm.LiveE2EStageManifest
    assert llf.StageContract is sm.StageContract
    assert llf.STAGES is sm.STAGES
    assert llf.Evidence is sm.Evidence
    assert llf.ChecklistItem is sm.ChecklistItem
    assert llf.Stage == sm.Stage
    assert llf.LIVE == sm.LIVE
    assert llf.MICRO == sm.MICRO
    assert llf.DYNAMIC == sm.DYNAMIC
    assert llf.LEVERAGE == sm.LEVERAGE
    assert llf.CHECKLIST_IDS == sm.CHECKLIST_IDS


def test_resolver_compares_actual_scan_and_release_fixtures(tmp_path: Path) -> None:
    assert sm.SCAN_CODE_DIGEST_FIELD == "scan_code_digest"
    assert sm.resolve_release_digest(RELEASE_FIXTURE_ROOT) == RELEASE_FIXTURE_GOLDEN
    assert release_code_digest(RELEASE_FIXTURE_ROOT) == RELEASE_FIXTURE_GOLDEN

    match = sm.load_and_compare_scan_artifact(
        SCAN_RELEASE_FIXTURES_DIR / "scan_match.json",
        release_root=RELEASE_FIXTURE_ROOT,
    )
    assert match.status == "MATCH"
    assert match.ok is True
    assert match.scan_code_digest == RELEASE_FIXTURE_GOLDEN
    assert match.release_code_digest == RELEASE_FIXTURE_GOLDEN

    missing_payload = json.loads(
        (SCAN_RELEASE_FIXTURES_DIR / "scan_missing_digest.json").read_text(encoding="utf-8")
    )
    assert sm.extract_scan_code_digest(missing_payload) is None
    missing = sm.load_and_compare_scan_artifact(
        SCAN_RELEASE_FIXTURES_DIR / "scan_missing_digest.json",
        release_root=RELEASE_FIXTURE_ROOT,
    )
    assert missing.status == "MISSING_SCAN_DIGEST"
    assert missing.ok is False
    assert missing.scan_code_digest is None
    assert missing.release_code_digest == RELEASE_FIXTURE_GOLDEN

    malformed_payload = json.loads(
        (SCAN_RELEASE_FIXTURES_DIR / "scan_malformed_digest.json").read_text(encoding="utf-8")
    )
    with pytest.raises(sm.InvalidScanDigestError):
        sm.extract_scan_code_digest(malformed_payload)
    malformed = sm.load_and_compare_scan_artifact(
        SCAN_RELEASE_FIXTURES_DIR / "scan_malformed_digest.json",
        release_root=RELEASE_FIXTURE_ROOT,
    )
    assert malformed.status == "INVALID_SCAN_DIGEST"
    assert malformed.ok is False
    assert malformed.scan_code_digest is None
    assert malformed.release_code_digest == RELEASE_FIXTURE_GOLDEN

    mismatch = sm.load_and_compare_scan_artifact(
        SCAN_RELEASE_FIXTURES_DIR / "scan_mismatch_digest.json",
        release_root=RELEASE_FIXTURE_ROOT,
    )
    assert mismatch.status == "MISMATCH"
    assert mismatch.ok is False
    assert mismatch.scan_code_digest == "f" * 64
    assert mismatch.release_code_digest == RELEASE_FIXTURE_GOLDEN

    conflict_payload = json.loads(
        (SCAN_RELEASE_FIXTURES_DIR / "scan_row_conflict.json").read_text(encoding="utf-8")
    )
    with pytest.raises(sm.InconsistentScanDigestError):
        sm.extract_scan_code_digest(conflict_payload)
    conflict = sm.load_and_compare_scan_artifact(
        SCAN_RELEASE_FIXTURES_DIR / "scan_row_conflict.json",
        release_root=RELEASE_FIXTURE_ROOT,
    )
    assert conflict.status == "INCONSISTENT_SCAN_DIGEST"
    assert conflict.ok is False
    assert conflict.scan_code_digest is None
    assert conflict.release_code_digest == RELEASE_FIXTURE_GOLDEN

    # Symlinked or regular-file src/ must fail closed (never hash as empty-tree).
    symlink_root = tmp_path / "symlink_release"
    symlink_root.mkdir()
    (symlink_root / "src").symlink_to(RELEASE_FIXTURE_ROOT / "src")
    with pytest.raises(NotADirectoryError):
        sm.resolve_running_code_digest(symlink_root)
    with pytest.raises(NotADirectoryError):
        sm.resolve_release_digest(symlink_root)
    symlink_cmp = sm.load_and_compare_scan_artifact(
        SCAN_RELEASE_FIXTURES_DIR / "scan_match.json",
        release_root=symlink_root,
    )
    assert symlink_cmp.status == "RELEASE_DIGEST_UNAVAILABLE"
    assert symlink_cmp.ok is False
    assert symlink_cmp.scan_code_digest == RELEASE_FIXTURE_GOLDEN
    assert symlink_cmp.release_code_digest is None

    file_src_root = tmp_path / "file_src_release"
    file_src_root.mkdir()
    (file_src_root / "src").write_text("not a directory", encoding="utf-8")
    with pytest.raises(NotADirectoryError):
        sm.resolve_release_digest(file_src_root)

    # RELEASE_MANIFEST.sha256 agreement (including via a `current` symlink to the release dir)
    # and fail-closed refusal when tampered.
    frozen_release = tmp_path / "20261201T140000Z-c5f334493f94"
    shutil.copytree(RELEASE_FIXTURE_ROOT, frozen_release)
    rel_files = sorted(
        (p for p in (frozen_release / "src").rglob("*") if p.is_file()),
        key=lambda p: p.as_posix().encode("utf-8"),
    )
    manifest_lines = [
        "# tier0-live-release v1",
        f"# files_sha256={RELEASE_FIXTURE_GOLDEN}",
        *[
            (
                f"{hashlib.sha256(p.read_bytes()).hexdigest()}  "
                f"{p.relative_to(frozen_release).as_posix()}"
            )
            for p in rel_files
        ],
    ]
    manifest_file = frozen_release / sm.RELEASE_MANIFEST_FILENAME
    manifest_file.write_text("\n".join(manifest_lines) + "\n", encoding="utf-8")

    current_link = tmp_path / "current"
    current_link.symlink_to(frozen_release)
    assert sm.resolve_release_digest(current_link) == RELEASE_FIXTURE_GOLDEN
    via_current = sm.load_and_compare_scan_artifact(
        SCAN_RELEASE_FIXTURES_DIR / "scan_match.json",
        release_root=current_link,
    )
    assert via_current.status == "MATCH" and via_current.ok is True

    # Tampered RELEASE_MANIFEST.sha256 header fails closed.
    manifest_file.write_text(
        "# tier0-live-release v1\n" + f"# files_sha256={'0' * 64}\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="files_sha256 mismatch"):
        sm.resolve_release_digest(frozen_release)
    tampered = sm.load_and_compare_scan_artifact(
        SCAN_RELEASE_FIXTURES_DIR / "scan_match.json",
        release_root=frozen_release,
    )
    assert tampered.status == "RELEASE_DIGEST_UNAVAILABLE"
    assert tampered.ok is False


def test_scan_rows_carry_code_digest() -> None:
    expected_digest = release_code_digest(REPO_ROOT)
    assert sm.resolve_running_code_root() == REPO_ROOT
    assert sm.resolve_running_code_digest() == expected_digest

    scanner, now_utc = _make_stub_scanner()
    with patch.object(
        scanner_mod,
        "resolve_running_code_digest",
        wraps=sm.resolve_running_code_digest,
    ) as digest_spy:
        doc = scanner.scan(top_k=5, now_utc=now_utc)

    assert digest_spy.call_count == 1
    assert doc[sm.SCAN_CODE_DIGEST_FIELD] == expected_digest
    assert len(doc["entries"]) >= 2
    for row in doc["entries"]:
        assert row[sm.SCAN_CODE_DIGEST_FIELD] == expected_digest
    for key in (
        "early_stage_ignition_movers",
        "full_market_top_movers",
        "first_hint_unusual_volume_movers",
        "unusual_volume_anomalies",
    ):
        for row in doc[key]:
            assert row[sm.SCAN_CODE_DIGEST_FIELD] == expected_digest

    comparison = sm.compare_scan_and_release_digests(doc, release_root=REPO_ROOT)
    assert comparison.status == "MATCH"
    assert comparison.ok is True
    assert comparison.scan_code_digest == expected_digest
    assert comparison.release_code_digest == expected_digest


def test_scan_digest_write_read_roundtrip_match_missing_and_mismatch(tmp_path: Path) -> None:
    expected_digest = release_code_digest(REPO_ROOT)
    scanner, now_utc = _make_stub_scanner()
    scan_path = tmp_path / "whole_market_movers_manifest.json"
    scanner.scan(top_k=5, output_path=scan_path, now_utc=now_utc)
    assert scan_path.is_file()

    # 1. Intact write -> read roundtrip matches the running tree.
    intact = sm.load_and_compare_scan_artifact(scan_path, release_root=REPO_ROOT)
    assert intact.status == "MATCH"
    assert intact.ok is True
    assert intact.scan_code_digest == expected_digest
    assert intact.release_code_digest == expected_digest

    # Also verify the sibling multi-interval decision manifest carries scan_code_digest.
    mtf_path = tmp_path / scanner_mod.DEFAULT_MULTI_INTERVAL_MANIFEST_FILENAME
    assert mtf_path.is_file()
    mtf_cmp = sm.load_and_compare_scan_artifact(mtf_path, release_root=REPO_ROOT)
    assert mtf_cmp.status == "MATCH" and mtf_cmp.ok is True

    # 2. Removing scan_code_digest from the written artifact fails closed as MISSING_SCAN_DIGEST.
    persisted = json.loads(scan_path.read_text(encoding="utf-8"))
    stripped = copy.deepcopy(persisted)
    stripped.pop(sm.SCAN_CODE_DIGEST_FIELD, None)
    for key in sm.SCAN_ROW_COLLECTION_KEYS:
        if isinstance(stripped.get(key), list):
            for row in stripped[key]:
                if isinstance(row, dict):
                    row.pop(sm.SCAN_CODE_DIGEST_FIELD, None)
    missing_path = tmp_path / "scan_missing.json"
    missing_path.write_text(json.dumps(stripped, indent=2) + "\n", encoding="utf-8")
    missing_cmp = sm.load_and_compare_scan_artifact(missing_path, release_root=REPO_ROOT)
    assert missing_cmp.status == "MISSING_SCAN_DIGEST"
    assert missing_cmp.ok is False
    assert missing_cmp.scan_code_digest is None
    assert missing_cmp.release_code_digest == expected_digest

    # 3. Altering scan_code_digest fails closed as MISMATCH.
    altered_digest = "0" * 64 if expected_digest != "0" * 64 else "1" * 64
    altered = copy.deepcopy(persisted)
    altered[sm.SCAN_CODE_DIGEST_FIELD] = altered_digest
    for key in sm.SCAN_ROW_COLLECTION_KEYS:
        if isinstance(altered.get(key), list):
            for row in altered[key]:
                if isinstance(row, dict) and sm.SCAN_CODE_DIGEST_FIELD in row:
                    row[sm.SCAN_CODE_DIGEST_FIELD] = altered_digest
    altered_path = tmp_path / "scan_altered.json"
    altered_path.write_text(json.dumps(altered, indent=2) + "\n", encoding="utf-8")
    altered_cmp = sm.load_and_compare_scan_artifact(altered_path, release_root=REPO_ROOT)
    assert altered_cmp.status == "MISMATCH"
    assert altered_cmp.ok is False
    assert altered_cmp.scan_code_digest == altered_digest
    assert altered_cmp.release_code_digest == expected_digest

    # 4. Comparing the intact artifact against a different release tree also returns MISMATCH.
    other_release_cmp = sm.load_and_compare_scan_artifact(
        scan_path, release_root=RELEASE_FIXTURE_ROOT
    )
    assert other_release_cmp.status == "MISMATCH"
    assert other_release_cmp.ok is False
    assert other_release_cmp.scan_code_digest == expected_digest
    assert other_release_cmp.release_code_digest == RELEASE_FIXTURE_GOLDEN

    # 5. Partially stripping one row in entries detects INCONSISTENT_SCAN_DIGEST.
    partial = copy.deepcopy(persisted)
    partial["entries"][0].pop(sm.SCAN_CODE_DIGEST_FIELD)
    partial_path = tmp_path / "scan_partial.json"
    partial_path.write_text(json.dumps(partial, indent=2) + "\n", encoding="utf-8")
    partial_cmp = sm.load_and_compare_scan_artifact(partial_path, release_root=REPO_ROOT)
    assert partial_cmp.status == "INCONSISTENT_SCAN_DIGEST"
    assert partial_cmp.ok is False

    # 6. Corrupt JSON and absent artifact path both fail closed.
    corrupt_path = tmp_path / "scan_corrupt.json"
    corrupt_path.write_text("{not valid json", encoding="utf-8")
    corrupt_cmp = sm.load_and_compare_scan_artifact(corrupt_path, release_root=REPO_ROOT)
    assert corrupt_cmp.status == "INVALID_SCAN_DIGEST"
    assert corrupt_cmp.ok is False

    absent_cmp = sm.load_and_compare_scan_artifact(
        tmp_path / "does_not_exist.json", release_root=REPO_ROOT
    )
    assert absent_cmp.status == "MISSING_SCAN_DIGEST"
    assert absent_cmp.ok is False
