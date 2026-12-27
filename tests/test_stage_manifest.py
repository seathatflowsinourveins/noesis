"""Tests for packaged ADR-0045 stage manifest schema, resolver, and scan_code_digest stamp."""

from __future__ import annotations

import copy
import hashlib
import json
import os
import shutil
import subprocess
import sys
import zipfile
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
FROZEN_RELEASE_FIXTURE_ROOT = STAGE_FIXTURES_DIR / "release_fixture"
RAW_RELEASE_FIXTURE_ROOT = REPO_ROOT / "tests/fixtures/release_digest"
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
            latest_trade=SimpleNamespace(price=px, timestamp=now_utc),
            latest_quote=SimpleNamespace(
                timestamp=now_utc, bid_price=px * 0.9995, ask_price=px * 1.0005
            ),
            daily_bar=SimpleNamespace(
                timestamp=now_utc, open=px * 0.99, close=px, volume=dvol, vwap=px * 0.995
            ),
            previous_daily_bar=SimpleNamespace(
                timestamp=now_utc - timedelta(days=1), close=pc, volume=1_500_000.0
            ),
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


def _write_valid_release_manifest(release_root: Path) -> tuple[str, list[str]]:
    rel_files = sorted(
        (
            p
            for p in (release_root / "src").rglob("*")
            if p.is_file() and "__pycache__" not in p.parts and not p.name.endswith(".pyc")
        ),
        key=lambda p: os.fsencode(p.relative_to(release_root).as_posix()),
    )
    body = [
        f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(release_root).as_posix()}"
        for p in rel_files
    ]
    digest = hashlib.sha256(("\n".join(body) + "\n").encode("utf-8")).hexdigest()
    manifest_lines = [
        "# tier0-live-release v1",
        f"# files_sha256={digest}",
        *body,
    ]
    (release_root / sm.RELEASE_MANIFEST_FILENAME).write_text(
        "\n".join(manifest_lines) + "\n", encoding="utf-8"
    )
    return digest, body


def _copy_clean_src_tree(src_root: Path, dst_release_root: Path) -> None:
    """Copy src_root/src into dst_release_root/src excluding __pycache__ and *.pyc."""
    shutil.copytree(
        src_root / "src",
        dst_release_root / "src",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )


def _strip_all_stamps(payload: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(payload)
    out.pop(sm.SCAN_CODE_DIGEST_FIELD, None)
    for key in (*sm.SCAN_ROW_COLLECTION_KEYS, *sm.GRAND_RANKING_ROW_COLLECTION_KEYS):
        if isinstance(out.get(key), list):
            for row in out[key]:
                if isinstance(row, dict):
                    row.pop(sm.SCAN_CODE_DIGEST_FIELD, None)
    for dec_key in sm.SYMBOL_DECISION_COLLECTION_KEYS:
        if isinstance(out.get(dec_key), dict):
            for entry in out[dec_key].values():
                if isinstance(entry, dict):
                    entry.pop(sm.SCAN_CODE_DIGEST_FIELD, None)
    if isinstance(out.get("tracks"), dict):
        for rows in out["tracks"].values():
            if isinstance(rows, list):
                for row in rows:
                    if isinstance(row, dict):
                        row.pop(sm.SCAN_CODE_DIGEST_FIELD, None)
    for gr_key in sm.NESTED_GRAND_RANKING_KEYS:
        if isinstance(out.get(gr_key), dict) and out[gr_key]:
            out[gr_key] = _strip_all_stamps(out[gr_key])
    return out


def _re_stamp_payload(payload: dict[str, Any], digest: str) -> dict[str, Any]:
    out = copy.deepcopy(payload)
    out[sm.SCAN_CODE_DIGEST_FIELD] = digest
    for key in (*sm.SCAN_ROW_COLLECTION_KEYS, *sm.GRAND_RANKING_ROW_COLLECTION_KEYS):
        if isinstance(out.get(key), list):
            for row in out[key]:
                if isinstance(row, dict):
                    row[sm.SCAN_CODE_DIGEST_FIELD] = digest
    for dec_key in sm.SYMBOL_DECISION_COLLECTION_KEYS:
        if isinstance(out.get(dec_key), dict):
            for entry in out[dec_key].values():
                if isinstance(entry, dict):
                    entry[sm.SCAN_CODE_DIGEST_FIELD] = digest
    if isinstance(out.get("tracks"), dict):
        for rows in out["tracks"].values():
            if isinstance(rows, list):
                for row in rows:
                    if isinstance(row, dict):
                        row[sm.SCAN_CODE_DIGEST_FIELD] = digest
    for gr_key in sm.NESTED_GRAND_RANKING_KEYS:
        if isinstance(out.get(gr_key), dict) and out[gr_key]:
            out[gr_key] = _re_stamp_payload(out[gr_key], digest)
    return out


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
    assert sm.resolve_release_digest(FROZEN_RELEASE_FIXTURE_ROOT) == RELEASE_FIXTURE_GOLDEN
    assert release_code_digest(FROZEN_RELEASE_FIXTURE_ROOT) == RELEASE_FIXTURE_GOLDEN
    assert release_code_digest(RAW_RELEASE_FIXTURE_ROOT) == RELEASE_FIXTURE_GOLDEN

    match = sm.load_and_compare_scan_artifact(
        SCAN_RELEASE_FIXTURES_DIR / "scan_match.json",
        release_root=FROZEN_RELEASE_FIXTURE_ROOT,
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
        release_root=FROZEN_RELEASE_FIXTURE_ROOT,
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
        release_root=FROZEN_RELEASE_FIXTURE_ROOT,
    )
    assert malformed.status == "INVALID_SCAN_DIGEST"
    assert malformed.ok is False
    assert malformed.scan_code_digest is None
    assert malformed.release_code_digest == RELEASE_FIXTURE_GOLDEN

    mismatch = sm.load_and_compare_scan_artifact(
        SCAN_RELEASE_FIXTURES_DIR / "scan_mismatch_digest.json",
        release_root=FROZEN_RELEASE_FIXTURE_ROOT,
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
        release_root=FROZEN_RELEASE_FIXTURE_ROOT,
    )
    assert conflict.status == "INCONSISTENT_SCAN_DIGEST"
    assert conflict.ok is False
    assert conflict.scan_code_digest is None
    assert conflict.release_code_digest == RELEASE_FIXTURE_GOLDEN

    # Symlinked or regular-file src/ must fail closed (never hash as empty-tree).
    symlink_root = tmp_path / "symlink_release"
    symlink_root.mkdir()
    (symlink_root / "src").symlink_to(FROZEN_RELEASE_FIXTURE_ROOT / "src")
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


def test_frozen_release_receipt_and_nested_non_regular_fail_closed(tmp_path: Path) -> None:
    """P1-1 & P2-4: enforce RELEASE_MANIFEST.sha256 receipt, file list, and regular src/ tree."""
    # Missing RELEASE_MANIFEST.sha256 on an explicit release root fails closed,
    # while editable checkout hashing in resolve_running_code_digest still works.
    assert sm.resolve_running_code_digest(RAW_RELEASE_FIXTURE_ROOT) == RELEASE_FIXTURE_GOLDEN
    with pytest.raises(FileNotFoundError, match=sm.RELEASE_MANIFEST_FILENAME):
        sm.resolve_release_digest(RAW_RELEASE_FIXTURE_ROOT)
    missing_receipt = sm.load_and_compare_scan_artifact(
        SCAN_RELEASE_FIXTURES_DIR / "scan_match.json",
        release_root=RAW_RELEASE_FIXTURE_ROOT,
    )
    assert missing_receipt.status == "RELEASE_DIGEST_UNAVAILABLE"
    assert missing_receipt.ok is False

    # Valid frozen release accessed directly AND via a top-level `current` symlink passes.
    frozen_release = tmp_path / "20261201T140000Z-c5f334493f94"
    shutil.copytree(RAW_RELEASE_FIXTURE_ROOT, frozen_release)
    digest, body_lines = _write_valid_release_manifest(frozen_release)
    assert digest == RELEASE_FIXTURE_GOLDEN

    current_link = tmp_path / "current"
    current_link.symlink_to(frozen_release)
    assert sm.resolve_release_digest(current_link) == RELEASE_FIXTURE_GOLDEN
    via_current = sm.load_and_compare_scan_artifact(
        SCAN_RELEASE_FIXTURES_DIR / "scan_match.json",
        release_root=current_link,
    )
    assert via_current.status == "MATCH" and via_current.ok is True

    manifest_file = frozen_release / sm.RELEASE_MANIFEST_FILENAME

    # Header-only receipt (valid matching digest, zero body lines) fails closed.
    manifest_file.write_text(
        f"# tier0-live-release v1\n# files_sha256={RELEASE_FIXTURE_GOLDEN}\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="missing its file-checksum list"):
        sm.resolve_release_digest(frozen_release)
    header_only_cmp = sm.load_and_compare_scan_artifact(
        SCAN_RELEASE_FIXTURES_DIR / "scan_match.json",
        release_root=frozen_release,
    )
    assert header_only_cmp.status == "RELEASE_DIGEST_UNAVAILABLE"
    assert header_only_cmp.ok is False

    # Blank file list for a nonempty tree fails closed.
    manifest_file.write_text(
        f"# tier0-live-release v1\n# files_sha256={RELEASE_FIXTURE_GOLDEN}\n\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="file-checksum list does not match"):
        sm.resolve_release_digest(frozen_release)

    # Reordered entries fail closed.
    manifest_file.write_text(
        "# tier0-live-release v1\n"
        + f"# files_sha256={RELEASE_FIXTURE_GOLDEN}\n"
        + "\n".join(reversed(body_lines))
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="file-checksum list does not match"):
        sm.resolve_release_digest(frozen_release)

    # Missing entry fails closed.
    manifest_file.write_text(
        "# tier0-live-release v1\n"
        + f"# files_sha256={RELEASE_FIXTURE_GOLDEN}\n"
        + "\n".join(body_lines[:-1])
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="file-checksum list does not match"):
        sm.resolve_release_digest(frozen_release)

    # Extra entry fails closed.
    manifest_file.write_text(
        "# tier0-live-release v1\n"
        + f"# files_sha256={RELEASE_FIXTURE_GOLDEN}\n"
        + "\n".join([*body_lines, f"{'0' * 64}  src/extra.py"])
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="file-checksum list does not match"):
        sm.resolve_release_digest(frozen_release)

    # Tampered header digest fails closed.
    manifest_file.write_text(
        f"# tier0-live-release v1\n# files_sha256={'0' * 64}\n" + "\n".join(body_lines) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="files_sha256 mismatch"):
        sm.resolve_release_digest(frozen_release)

    # No-argument comparison against a running frozen release MUST validate its on-disk receipt.
    match_doc = json.loads((SCAN_RELEASE_FIXTURES_DIR / "scan_match.json").read_text("utf-8"))
    with patch.object(sm, "resolve_running_code_root", return_value=frozen_release):
        running_tampered = sm.compare_scan_and_release_digests(match_doc)
        assert running_tampered.status == "RELEASE_DIGEST_UNAVAILABLE"
        assert running_tampered.ok is False

        # Restore valid receipt -> running frozen release comparison now matches!
        _write_valid_release_manifest(frozen_release)
        running_valid = sm.compare_scan_and_release_digests(match_doc)
        assert running_valid.status == "MATCH"
        assert running_valid.ok is True

    # P2-4: nested symlink inside release src/ fails closed even when manifest is otherwise valid!
    nested_link = frozen_release / "src" / "example" / "nested_symlink.py"
    nested_link.symlink_to(frozen_release / "src" / "example.py")
    with pytest.raises(ValueError, match="Non-regular, non-directory entry"):
        sm.resolve_release_digest(frozen_release)
    symlink_in_src_cmp = sm.load_and_compare_scan_artifact(
        SCAN_RELEASE_FIXTURES_DIR / "scan_match.json",
        release_root=frozen_release,
    )
    assert symlink_in_src_cmp.status == "RELEASE_DIGEST_UNAVAILABLE"
    assert symlink_in_src_cmp.ok is False
    with patch.object(sm, "resolve_running_code_root", return_value=frozen_release):
        running_nested_link = sm.compare_scan_and_release_digests(match_doc)
        assert running_nested_link.status == "RELEASE_DIGEST_UNAVAILABLE"
        assert running_nested_link.ok is False
    nested_link.unlink()

    # Broken nested symlink also fails closed.
    broken_link = frozen_release / "src" / "example" / "dangling_link.py"
    broken_link.symlink_to(frozen_release / "src" / "does_not_exist.py")
    with pytest.raises(ValueError, match="Non-regular, non-directory entry"):
        sm.resolve_release_digest(frozen_release)
    broken_link.unlink()

    # Nested FIFO under src/ also fails closed.
    fifo_path = frozen_release / "src" / "example" / "pipe.fifo"
    os.mkfifo(fifo_path)
    try:
        with pytest.raises(ValueError, match="Non-regular, non-directory entry"):
            sm.resolve_release_digest(frozen_release)
    finally:
        fifo_path.unlink()

    # Empty src/ tree fails closed as a frozen release.
    empty_release = tmp_path / "empty_release"
    (empty_release / "src").mkdir(parents=True)
    empty_digest = release_code_digest(empty_release)
    (empty_release / sm.RELEASE_MANIFEST_FILENAME).write_text(
        f"# tier0-live-release v1\n# files_sha256={empty_digest}\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="contains no source files"):
        sm.resolve_release_digest(empty_release)


def test_envelope_and_every_populated_row_collection_required() -> None:
    """P1-2 & NB-1: partial/null-alongside-valid -> INCONSISTENT; zero valid -> MISSING."""
    base = json.loads((SCAN_RELEASE_FIXTURES_DIR / "scan_match.json").read_text("utf-8"))
    assert sm.extract_scan_code_digest(base) == RELEASE_FIXTURE_GOLDEN

    # 1. Removing ONLY top-level stamp while rows remain stamped -> INCONSISTENT_SCAN_DIGEST.
    no_top = copy.deepcopy(base)
    no_top.pop(sm.SCAN_CODE_DIGEST_FIELD)
    with pytest.raises(sm.InconsistentScanDigestError):
        sm.extract_scan_code_digest(no_top)
    cmp_no_top = sm.compare_scan_and_release_digests(
        no_top, release_root=FROZEN_RELEASE_FIXTURE_ROOT
    )
    assert cmp_no_top.status == "INCONSISTENT_SCAN_DIGEST"
    assert cmp_no_top.ok is False

    # 1b. Explicit null top-level alongside stamped rows -> INCONSISTENT_SCAN_DIGEST.
    null_top = copy.deepcopy(base)
    null_top[sm.SCAN_CODE_DIGEST_FIELD] = None
    with pytest.raises(sm.InconsistentScanDigestError):
        sm.extract_scan_code_digest(null_top)
    cmp_null_top = sm.compare_scan_and_release_digests(
        null_top, release_root=FROZEN_RELEASE_FIXTURE_ROOT
    )
    assert cmp_null_top.status == "INCONSISTENT_SCAN_DIGEST"
    assert cmp_null_top.ok is False

    # 2. Removing ALL stamps from entries while top-level & other collections stay stamped ->
    #    INCONSISTENT_SCAN_DIGEST.
    no_entry_stamps = copy.deepcopy(base)
    for row in no_entry_stamps["entries"]:
        row.pop(sm.SCAN_CODE_DIGEST_FIELD)
    with pytest.raises(sm.InconsistentScanDigestError):
        sm.extract_scan_code_digest(no_entry_stamps)
    cmp_no_entries = sm.compare_scan_and_release_digests(
        no_entry_stamps, release_root=FROZEN_RELEASE_FIXTURE_ROOT
    )
    assert cmp_no_entries.status == "INCONSISTENT_SCAN_DIGEST"
    assert cmp_no_entries.ok is False

    # 3. Removing a single stamp or setting null on one row in entries -> INCONSISTENT_SCAN_DIGEST.
    one_row_missing = copy.deepcopy(base)
    one_row_missing["entries"][1].pop(sm.SCAN_CODE_DIGEST_FIELD)
    cmp_one_missing = sm.compare_scan_and_release_digests(
        one_row_missing, release_root=FROZEN_RELEASE_FIXTURE_ROOT
    )
    assert cmp_one_missing.status == "INCONSISTENT_SCAN_DIGEST"
    assert cmp_one_missing.ok is False

    one_row_null = copy.deepcopy(base)
    one_row_null["entries"][1][sm.SCAN_CODE_DIGEST_FIELD] = None
    with pytest.raises(sm.InconsistentScanDigestError):
        sm.extract_scan_code_digest(one_row_null)
    cmp_one_null = sm.compare_scan_and_release_digests(
        one_row_null, release_root=FROZEN_RELEASE_FIXTURE_ROOT
    )
    assert cmp_one_null.status == "INCONSISTENT_SCAN_DIGEST"
    assert cmp_one_null.ok is False

    # 4. Removing stamp from another populated collection -> INCONSISTENT_SCAN_DIGEST.
    other_col_missing = copy.deepcopy(base)
    other_col_missing["early_stage_ignition_movers"][0].pop(sm.SCAN_CODE_DIGEST_FIELD)
    cmp_other_missing = sm.compare_scan_and_release_digests(
        other_col_missing, release_root=FROZEN_RELEASE_FIXTURE_ROOT
    )
    assert cmp_other_missing.status == "INCONSISTENT_SCAN_DIGEST"
    assert cmp_other_missing.ok is False

    # 4b. Document with zero valid stamps (all absent or all null) -> MISSING_SCAN_DIGEST.
    fully_unstamped = _strip_all_stamps(base)
    assert sm.extract_scan_code_digest(fully_unstamped) is None
    cmp_fully_unstamped = sm.compare_scan_and_release_digests(
        fully_unstamped, release_root=FROZEN_RELEASE_FIXTURE_ROOT
    )
    assert cmp_fully_unstamped.status == "MISSING_SCAN_DIGEST"
    assert cmp_fully_unstamped.ok is False

    all_null = {
        sm.SCAN_CODE_DIGEST_FIELD: None,
        "entries": [{"symbol": "NVDA", sm.SCAN_CODE_DIGEST_FIELD: None}],
    }
    assert sm.extract_scan_code_digest(all_null) is None
    cmp_all_null = sm.compare_scan_and_release_digests(
        all_null, release_root=FROZEN_RELEASE_FIXTURE_ROOT
    )
    assert cmp_all_null.status == "MISSING_SCAN_DIGEST"
    assert cmp_all_null.ok is False

    # 5. Empty collections ([] / {}) remain valid when envelope is stamped.
    empty_cols = {
        sm.SCAN_CODE_DIGEST_FIELD: RELEASE_FIXTURE_GOLDEN,
        "entries": [],
        "early_stage_ignition_movers": [],
        "full_market_top_movers": [],
        "first_hint_unusual_volume_movers": [],
        "unusual_volume_anomalies": [],
        "symbol_mtf_decisions": {},
        "per_symbol_decisions": {},
        "grand_market_ranking": {},
        "grand_ranking": {},
    }
    cmp_empty = sm.compare_scan_and_release_digests(
        empty_cols, release_root=FROZEN_RELEASE_FIXTURE_ROOT
    )
    assert cmp_empty.status == "MATCH"
    assert cmp_empty.ok is True

    # 6. Populated per_symbol_decisions and grand_ranking nested aliases are also enforced.
    with_aliases: dict[str, Any] = {
        sm.SCAN_CODE_DIGEST_FIELD: RELEASE_FIXTURE_GOLDEN,
        "entries": [],
        "per_symbol_decisions": {
            "NVDA": {"symbol": "NVDA", sm.SCAN_CODE_DIGEST_FIELD: RELEASE_FIXTURE_GOLDEN}
        },
        "grand_ranking": {
            sm.SCAN_CODE_DIGEST_FIELD: RELEASE_FIXTURE_GOLDEN,
            "top_candidates": [
                {"symbol": "NVDA", sm.SCAN_CODE_DIGEST_FIELD: RELEASE_FIXTURE_GOLDEN}
            ],
        },
    }
    assert (
        sm.compare_scan_and_release_digests(
            with_aliases, release_root=FROZEN_RELEASE_FIXTURE_ROOT
        ).status
        == "MATCH"
    )

    missing_alias_decision = copy.deepcopy(with_aliases)
    missing_alias_decision["per_symbol_decisions"]["NVDA"].pop(sm.SCAN_CODE_DIGEST_FIELD)
    assert (
        sm.compare_scan_and_release_digests(
            missing_alias_decision, release_root=FROZEN_RELEASE_FIXTURE_ROOT
        ).status
        == "INCONSISTENT_SCAN_DIGEST"
    )

    conflict_alias_gr = copy.deepcopy(with_aliases)
    conflict_alias_gr["grand_ranking"]["top_candidates"][0][sm.SCAN_CODE_DIGEST_FIELD] = "a" * 64
    assert (
        sm.compare_scan_and_release_digests(
            conflict_alias_gr, release_root=FROZEN_RELEASE_FIXTURE_ROOT
        ).status
        == "INCONSISTENT_SCAN_DIGEST"
    )


def test_scan_rows_and_derived_artifacts_carry_code_digest(tmp_path: Path) -> None:
    """P2-5: single digest call stamps entries, symbol_mtf_decisions, and grand_market_ranking."""
    expected_digest = release_code_digest(REPO_ROOT)
    assert sm.resolve_running_code_root() == REPO_ROOT
    assert sm.resolve_running_code_digest() == expected_digest

    scanner, now_utc = _make_stub_scanner()
    scan_path = tmp_path / "whole_market_movers_manifest.json"
    with patch.object(
        scanner_mod,
        "resolve_running_code_digest",
        wraps=sm.resolve_running_code_digest,
    ) as digest_spy:
        doc = scanner.scan(top_k=5, output_path=scan_path, now_utc=now_utc)

    # Computed strictly ONCE per scan() call even with derived artifacts built.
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

    # Embedded grand_market_ranking envelope and every record carry scan_code_digest.
    embedded_gr = doc["grand_market_ranking"]
    assert embedded_gr[sm.SCAN_CODE_DIGEST_FIELD] == expected_digest
    gr_records_checked = 0
    for key in sm.GRAND_RANKING_ROW_COLLECTION_KEYS:
        for row in embedded_gr.get(key, []):
            assert row[sm.SCAN_CODE_DIGEST_FIELD] == expected_digest
            gr_records_checked += 1
    for track_rows in embedded_gr.get("tracks", {}).values():
        for row in track_rows:
            assert row[sm.SCAN_CODE_DIGEST_FIELD] == expected_digest
            gr_records_checked += 1
    assert gr_records_checked >= 2

    # Standalone grand_market_ranking_manifest.json is stamped and validates via loader.
    gr_path = tmp_path / scanner_mod.DEFAULT_GRAND_MARKET_RANKING_FILENAME
    assert gr_path.is_file()
    gr_cmp = sm.load_and_compare_scan_artifact(gr_path)
    assert gr_cmp.status == "MATCH" and gr_cmp.ok is True
    assert gr_cmp.scan_code_digest == expected_digest

    # Sibling multi_interval_sota_decision_manifest.json stamps every symbol_mtf_decisions entry.
    mtf_path = tmp_path / scanner_mod.DEFAULT_MULTI_INTERVAL_MANIFEST_FILENAME
    assert mtf_path.is_file()
    mtf_doc = json.loads(mtf_path.read_text(encoding="utf-8"))
    assert mtf_doc[sm.SCAN_CODE_DIGEST_FIELD] == expected_digest
    assert len(mtf_doc["symbol_mtf_decisions"]) >= 2
    for dec_entry in mtf_doc["symbol_mtf_decisions"].values():
        assert dec_entry[sm.SCAN_CODE_DIGEST_FIELD] == expected_digest
    mtf_cmp = sm.load_and_compare_scan_artifact(mtf_path)
    assert mtf_cmp.status == "MATCH" and mtf_cmp.ok is True

    # Whole scan comparison against running checkout succeeds.
    comparison = sm.compare_scan_and_release_digests(doc)
    assert comparison.status == "MATCH"
    assert comparison.ok is True
    assert comparison.scan_code_digest == expected_digest
    assert comparison.release_code_digest == expected_digest

    # Tampering nested symbol_mtf_decisions fails closed.
    mtf_missing = copy.deepcopy(mtf_doc)
    first_sym = next(iter(mtf_missing["symbol_mtf_decisions"]))
    mtf_missing["symbol_mtf_decisions"][first_sym].pop(sm.SCAN_CODE_DIGEST_FIELD)
    assert sm.compare_scan_and_release_digests(mtf_missing).status == "INCONSISTENT_SCAN_DIGEST"

    mtf_conflict = copy.deepcopy(mtf_doc)
    mtf_conflict["symbol_mtf_decisions"][first_sym][sm.SCAN_CODE_DIGEST_FIELD] = "b" * 64
    assert sm.compare_scan_and_release_digests(mtf_conflict).status == "INCONSISTENT_SCAN_DIGEST"

    # Tampering embedded grand_market_ranking envelope or nested record fails closed.
    gr_env_missing = copy.deepcopy(doc)
    gr_env_missing["grand_market_ranking"].pop(sm.SCAN_CODE_DIGEST_FIELD)
    assert sm.compare_scan_and_release_digests(gr_env_missing).status == "INCONSISTENT_SCAN_DIGEST"

    gr_rec_conflict = copy.deepcopy(doc)
    mutated = False
    for key in sm.GRAND_RANKING_ROW_COLLECTION_KEYS:
        if gr_rec_conflict["grand_market_ranking"].get(key):
            gr_rec_conflict["grand_market_ranking"][key][0][sm.SCAN_CODE_DIGEST_FIELD] = "c" * 64
            mutated = True
            break
    assert mutated is True
    assert sm.compare_scan_and_release_digests(gr_rec_conflict).status == "INCONSISTENT_SCAN_DIGEST"


def test_scan_digest_write_read_roundtrip_match_missing_mismatch_and_utf8(tmp_path: Path) -> None:
    """Roundtrip write->read verification including P2-6 invalid UTF-8 fail-closed handling."""
    expected_digest = release_code_digest(REPO_ROOT)
    scanner, now_utc = _make_stub_scanner()
    scan_path = tmp_path / "whole_market_movers_manifest.json"
    scanner.scan(top_k=5, output_path=scan_path, now_utc=now_utc)
    assert scan_path.is_file()

    # 1. Intact write -> read roundtrip matches the running tree.
    intact = sm.load_and_compare_scan_artifact(scan_path)
    assert intact.status == "MATCH"
    assert intact.ok is True
    assert intact.scan_code_digest == expected_digest
    assert intact.release_code_digest == expected_digest

    # 2. Removing all scan_code_digest stamps from the written artifact -> MISSING_SCAN_DIGEST.
    persisted = json.loads(scan_path.read_text(encoding="utf-8"))
    stripped = _strip_all_stamps(persisted)
    missing_path = tmp_path / "scan_missing.json"
    missing_path.write_text(json.dumps(stripped, indent=2) + "\n", encoding="utf-8")
    missing_cmp = sm.load_and_compare_scan_artifact(missing_path)
    assert missing_cmp.status == "MISSING_SCAN_DIGEST"
    assert missing_cmp.ok is False
    assert missing_cmp.scan_code_digest is None
    assert missing_cmp.release_code_digest == expected_digest

    # 3. Altering scan_code_digest uniformly fails closed as MISMATCH.
    altered_digest = "0" * 64 if expected_digest != "0" * 64 else "1" * 64
    altered = _re_stamp_payload(persisted, altered_digest)
    altered_path = tmp_path / "scan_altered.json"
    altered_path.write_text(json.dumps(altered, indent=2) + "\n", encoding="utf-8")
    altered_cmp = sm.load_and_compare_scan_artifact(altered_path)
    assert altered_cmp.status == "MISMATCH"
    assert altered_cmp.ok is False
    assert altered_cmp.scan_code_digest == altered_digest
    assert altered_cmp.release_code_digest == expected_digest

    # 4. Comparing the intact artifact against a different frozen release returns MISMATCH.
    other_release_cmp = sm.load_and_compare_scan_artifact(
        scan_path, release_root=FROZEN_RELEASE_FIXTURE_ROOT
    )
    assert other_release_cmp.status == "MISMATCH"
    assert other_release_cmp.ok is False
    assert other_release_cmp.scan_code_digest == expected_digest
    assert other_release_cmp.release_code_digest == RELEASE_FIXTURE_GOLDEN

    # 5. Partially stripping one row in entries detects INCONSISTENT_SCAN_DIGEST (Round-1 contract).
    partial = copy.deepcopy(persisted)
    partial["entries"][0].pop(sm.SCAN_CODE_DIGEST_FIELD)
    partial_path = tmp_path / "scan_partial.json"
    partial_path.write_text(json.dumps(partial, indent=2) + "\n", encoding="utf-8")
    partial_cmp = sm.load_and_compare_scan_artifact(partial_path)
    assert partial_cmp.status == "INCONSISTENT_SCAN_DIGEST"
    assert partial_cmp.ok is False

    # 6. Corrupt JSON, invalid UTF-8 bytes (P2-6), and absent artifact path all fail closed.
    corrupt_path = tmp_path / "scan_corrupt.json"
    corrupt_path.write_text("{not valid json", encoding="utf-8")
    corrupt_cmp = sm.load_and_compare_scan_artifact(corrupt_path)
    assert corrupt_cmp.status == "INVALID_SCAN_DIGEST"
    assert corrupt_cmp.ok is False

    bad_utf8_path = tmp_path / "scan_bad_utf8.json"
    bad_utf8_path.write_bytes(b"\xff\xfe\x80\x81\x00not-utf8")
    bad_utf8_cmp = sm.load_and_compare_scan_artifact(
        bad_utf8_path, release_root=FROZEN_RELEASE_FIXTURE_ROOT
    )
    assert bad_utf8_cmp.status == "INVALID_SCAN_DIGEST"
    assert bad_utf8_cmp.ok is False
    assert bad_utf8_cmp.scan_code_digest is None
    assert bad_utf8_cmp.release_code_digest == RELEASE_FIXTURE_GOLDEN

    absent_cmp = sm.load_and_compare_scan_artifact(tmp_path / "does_not_exist.json")
    assert absent_cmp.status == "MISSING_SCAN_DIGEST"
    assert absent_cmp.ok is False


def test_installed_wheel_site_packages_layout_resolves_and_scans_offline(tmp_path: Path) -> None:
    """P1-2: installed wheel uses canonical #209 src/tier0_sota/... paths and matches release."""
    checkout_digest = release_code_digest(REPO_ROOT)
    wheel_path = tmp_path / "noesis-0.1.0-py3-none-any.whl"
    pkg_src = REPO_ROOT / "src" / "tier0_sota"
    dist_info = "noesis-0.1.0.dist-info"
    with zipfile.ZipFile(wheel_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file_path in sorted(pkg_src.rglob("*"), key=lambda p: p.as_posix()):
            if not file_path.is_file():
                continue
            if "__pycache__" in file_path.parts or file_path.name.endswith(".pyc"):
                continue
            arcname = f"tier0_sota/{file_path.relative_to(pkg_src).as_posix()}"
            zf.write(file_path, arcname=arcname)
        zf.writestr(
            f"{dist_info}/METADATA", "Metadata-Version: 2.1\nName: noesis\nVersion: 0.1.0\n"
        )
        zf.writestr(
            f"{dist_info}/WHEEL",
            "Wheel-Version: 1.0\nGenerator: test\nRoot-Is-Purelib: true\nTag: py3-none-any\n",
        )
        zf.writestr(f"{dist_info}/RECORD", "")

    site_packages = tmp_path / "venv_site_packages"
    site_packages.mkdir()
    with zipfile.ZipFile(wheel_path, "r") as zf:
        zf.extractall(site_packages)

    installed_pkg = site_packages / "tier0_sota"
    assert (installed_pkg / "__init__.py").is_file()
    assert not (site_packages / "src").exists()

    # Cross-layout equality: installed wheel digest MUST equal #209 release_code_digest(REPO_ROOT).
    assert sm.resolve_running_code_digest(installed_pkg) == checkout_digest

    # Bytecode caches under installed site-packages/tier0_sota remain ignored (matching #209).
    wheel_pycache = installed_pkg / "__pycache__"
    wheel_pycache.mkdir()
    (wheel_pycache / "__init__.cpython-313.pyc").write_bytes(b"bytecode")
    assert sm.resolve_running_code_digest(installed_pkg) == checkout_digest

    # Cut a verified frozen release from the exact same checkout source tree.
    verified_release = tmp_path / "tier0-live-releases" / f"20261201T140000Z-{checkout_digest[:12]}"
    _copy_clean_src_tree(REPO_ROOT, verified_release)
    rel_digest, _ = _write_valid_release_manifest(verified_release)
    assert rel_digest == checkout_digest
    assert sm.resolve_release_digest(verified_release) == checkout_digest

    bash = shutil.which("bash")
    assert bash is not None
    verify_proc = subprocess.run(
        [bash, str(REPO_ROOT / "scripts/live_release.sh"), "--verify", str(verified_release)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "LIVE_RELEASE_VERIFIED" in verify_proc.stdout

    # Execute isolated subprocess importing tier0_sota strictly from extracted wheel site-packages.
    wheel_scan_path = tmp_path / "wheel_scan.json"
    runner_script = tmp_path / "wheel_probe.py"
    runner_script.write_text(
        "\n".join(
            [
                "import json",
                "from datetime import UTC, datetime, timedelta",
                "from pathlib import Path",
                "from types import SimpleNamespace",
                "import tier0_sota",
                "from tier0_sota.live import stage_manifest as sm",
                "from tier0_sota.live.scanner import ExtremeMoverScanner",
                "",
                f"site_pkg = Path({str(site_packages)!r}).resolve()",
                "pkg_file = Path(tier0_sota.__file__).resolve()",
                "assert pkg_file.is_relative_to(site_pkg), f'wrong import: {pkg_file}'",
                "assert 'src' not in pkg_file.relative_to(site_pkg).parts",
                "root = sm.resolve_running_code_root()",
                "digest = sm.resolve_running_code_digest()",
                "assert root == site_pkg / 'tier0_sota', f'unexpected root: {root}'",
                "assert sm.is_valid_sha256_hex(digest), f'invalid digest: {digest}'",
                "",
                "now_utc = datetime(2026, 10, 15, 14, 30, 15, tzinfo=UTC)",
                "last_open = now_utc.replace(second=0, microsecond=0) - timedelta(minutes=1)",
                "start_ts = last_open - timedelta(minutes=19)",
                "def _mk_bars(a, b, vol):",
                "    return [",
                "        SimpleNamespace(",
                "            timestamp=start_ts + timedelta(minutes=i),",
                "            open=(a + (b - a) * (i / 19.0)) * 0.999,",
                "            high=(a + (b - a) * (i / 19.0)) * 1.002,",
                "            low=(a + (b - a) * (i / 19.0)) * 0.998,",
                "            close=a + (b - a) * (i / 19.0),",
                "            volume=vol,",
                "        )",
                "        for i in range(20)",
                "    ]",
                "bars_map = {",
                "    'SPY': _mk_bars(500.0, 502.5, 150000.0),",
                "    'QQQ': _mk_bars(420.0, 424.0, 180000.0),",
                "    'SOXX': _mk_bars(220.0, 224.0, 90000.0),",
                "    'NVDA': _mk_bars(135.0, 144.0, 260000.0),",
                "    'TQQQ': _mk_bars(70.0, 76.0, 250000.0),",
                "}",
                "prev_closes = {",
                "    'SPY': 495.0, 'QQQ': 414.0, 'SOXX': 212.0,",
                "    'VIXY': 32.0, 'NVDA': 133.5, 'TQQQ': 69.5,",
                "}",
                "snaps = {}",
                "for sym, pc in prev_closes.items():",
                "    px = 29.5 if sym == 'VIXY' else float(bars_map[sym][-1].close)",
                "    dvol = (",
                "        120000.0 if sym == 'VIXY'",
                "        else sum(float(b.volume) for b in bars_map[sym])",
                "    )",
                "    snaps[sym] = SimpleNamespace(",
                "        latest_trade=SimpleNamespace(price=px, timestamp=now_utc),",
                "        latest_quote=SimpleNamespace(",
                "            timestamp=now_utc, bid_price=px * 0.9995, ask_price=px * 1.0005",
                "        ),",
                "        daily_bar=SimpleNamespace(",
                "            timestamp=now_utc, open=px * 0.99, close=px,",
                "            volume=dvol, vwap=px * 0.995",
                "        ),",
                "        previous_daily_bar=SimpleNamespace(",
                "            timestamp=now_utc - timedelta(days=1), close=pc, volume=1500000.0",
                "        ),",
                "    )",
                "class _Trading:",
                "    def get_all_assets(self, _req):",
                "        syms = ('NVDA', 'TQQQ', 'SPY', 'QQQ', 'SOXX', 'VIXY')",
                "        return [",
                "            SimpleNamespace(symbol=s, tradable=True, exchange='NASDAQ')",
                "            for s in syms",
                "        ]",
                "    def get_asset(self, sym):",
                "        return SimpleNamespace(",
                "            symbol=sym, shortable=True,",
                "            easy_to_borrow=True, exchange='NASDAQ',",
                "        )",
                "class _Data:",
                "    def get_stock_snapshot(self, req):",
                "        raw = req.symbol_or_symbols",
                "        syms = [raw] if isinstance(raw, str) else list(raw)",
                "        return {s: snaps[s] for s in syms if s in snaps}",
                "    def get_stock_bars(self, req):",
                "        raw = req.symbol_or_symbols",
                "        syms = [raw] if isinstance(raw, str) else list(raw)",
                "        if 'Day' in str(getattr(req, 'timeframe', '')):",
                "            return SimpleNamespace(data={})",
                "        return SimpleNamespace(",
                "            data={s: bars_map[s] for s in syms if s in bars_map}",
                "        )",
                "    def get_stock_trades(self, _req):",
                "        return SimpleNamespace(data={})",
                "",
                "scanner = ExtremeMoverScanner(",
                "    data_client=_Data(),",
                "    trading_client=_Trading(),",
                "    pin_symbols=('NVDA', 'TQQQ'),",
                "    enable_sec_pit_catalysts=False,",
                "    enable_full_market_sweep=True,",
                ")",
                f"out_path = Path({str(wheel_scan_path)!r})",
                "doc = scanner.scan(top_k=5, output_path=out_path, now_utc=now_utc)",
                "cmp_res = sm.load_and_compare_scan_artifact(out_path)",
                "assert cmp_res.status == 'MATCH' and cmp_res.ok is True, cmp_res",
                "payload = {",
                "    'root': str(root),",
                "    'digest': digest,",
                "    'scan_digest': doc['scan_code_digest'],",
                "    'entries': len(doc['entries']),",
                "}",
                "print(json.dumps(payload))",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    env = os.environ.copy()
    env["PYTHONPATH"] = str(site_packages)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    proc = subprocess.run(
        [sys.executable, str(runner_script)],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    probe_out = json.loads(proc.stdout.strip().splitlines()[-1])
    assert probe_out["digest"] == checkout_digest
    assert probe_out["scan_digest"] == checkout_digest
    assert probe_out["entries"] >= 2

    # Wheel-emitted scan compares as MATCH against the byte-identical verified frozen release.
    cross_layout_cmp = sm.load_and_compare_scan_artifact(
        wheel_scan_path, release_root=verified_release
    )
    assert cross_layout_cmp.status == "MATCH"
    assert cross_layout_cmp.ok is True
    assert cross_layout_cmp.scan_code_digest == checkout_digest
    assert cross_layout_cmp.release_code_digest == checkout_digest

    # Symlink inside installed wheel package directory fails closed.
    bad_pkg_link = installed_pkg / "sneaky_link.py"
    bad_pkg_link.symlink_to(installed_pkg / "__init__.py")
    with pytest.raises(ValueError, match="Non-regular, non-directory entry"):
        sm.resolve_running_code_digest(installed_pkg)
    bad_pkg_link.unlink()

    # Symlinked tier0_sota package directory itself fails closed.
    symlinked_pkg_parent = tmp_path / "symlinked_site"
    symlinked_pkg_parent.mkdir()
    symlinked_pkg = symlinked_pkg_parent / "tier0_sota"
    symlinked_pkg.symlink_to(installed_pkg)
    with pytest.raises(NotADirectoryError, match="not a real directory"):
        sm.resolve_running_code_digest(symlinked_pkg)


def test_running_frozen_release_deleted_receipt_returns_unavailable(tmp_path: Path) -> None:
    """P1-1: deleting RELEASE_MANIFEST.sha256 from running tier0-live-releases/current fails."""
    checkout_digest = release_code_digest(REPO_ROOT)
    releases_root = tmp_path / "tier0-live-releases"
    release_dir = releases_root / f"20261201T150000Z-{checkout_digest[:12]}"
    _copy_clean_src_tree(REPO_ROOT, release_dir)
    rel_digest, _ = _write_valid_release_manifest(release_dir)
    assert rel_digest == checkout_digest

    current_link = releases_root / "current"
    current_link.symlink_to(release_dir)

    scan_doc = {
        sm.SCAN_CODE_DIGEST_FIELD: checkout_digest,
        "entries": [{"symbol": "NVDA", sm.SCAN_CODE_DIGEST_FIELD: checkout_digest}],
    }
    scan_path = tmp_path / "scan_match.json"
    scan_path.write_text(json.dumps(scan_doc) + "\n", encoding="utf-8")

    probe_script = tmp_path / "frozen_probe.py"
    probe_script.write_text(
        "\n".join(
            [
                "import json",
                "from pathlib import Path",
                "from tier0_sota.live import stage_manifest as sm",
                f"res = sm.load_and_compare_scan_artifact(Path({str(scan_path)!r}))",
                "print(json.dumps({",
                "    'root': str(sm.resolve_running_code_root()),",
                "    'status': res.status,",
                "    'ok': res.ok,",
                "    'scan_code_digest': res.scan_code_digest,",
                "    'release_code_digest': res.release_code_digest,",
                "}))",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    env = os.environ.copy()
    env["PYTHONPATH"] = str(current_link / "src")
    env["PYTHONDONTWRITEBYTECODE"] = "1"

    # 1. With intact RELEASE_MANIFEST.sha256, running from current/src compares as MATCH.
    intact_proc = subprocess.run(
        [sys.executable, str(probe_script)],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    intact_out = json.loads(intact_proc.stdout.strip().splitlines()[-1])
    assert intact_out["root"] == str(release_dir.resolve())
    assert intact_out["status"] == "MATCH"
    assert intact_out["ok"] is True

    # 2. Delete RELEASE_MANIFEST.sha256 from running tier0-live-releases/current ->
    #    MUST return RELEASE_DIGEST_UNAVAILABLE (never fall back to raw source hashing!).
    (release_dir / sm.RELEASE_MANIFEST_FILENAME).unlink()
    deleted_proc = subprocess.run(
        [sys.executable, str(probe_script)],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    deleted_out = json.loads(deleted_proc.stdout.strip().splitlines()[-1])
    assert deleted_out["status"] == "RELEASE_DIGEST_UNAVAILABLE"
    assert deleted_out["ok"] is False
    assert deleted_out["scan_code_digest"] == checkout_digest
    assert deleted_out["release_code_digest"] is None

    # 3. In-process check with current_link AND a non-git frozen dir outside tier0-live-releases.
    with patch.object(sm, "resolve_running_code_root", return_value=current_link):
        cmp_current = sm.compare_scan_and_release_digests(scan_doc)
        assert cmp_current.status == "RELEASE_DIGEST_UNAVAILABLE"
        assert cmp_current.ok is False

    arbitrary_frozen = tmp_path / "standalone_frozen_release"
    shutil.copytree(RAW_RELEASE_FIXTURE_ROOT, arbitrary_frozen)
    fixture_doc = json.loads((SCAN_RELEASE_FIXTURES_DIR / "scan_match.json").read_text("utf-8"))
    with patch.object(sm, "resolve_running_code_root", return_value=arbitrary_frozen):
        cmp_arbitrary = sm.compare_scan_and_release_digests(fixture_doc)
        assert cmp_arbitrary.status == "RELEASE_DIGEST_UNAVAILABLE"
        assert cmp_arbitrary.ok is False


def test_git_checkout_named_current_returns_match(tmp_path: Path) -> None:
    """Round 4 P2: ordinary Git checkout renamed `current` must compare as MATCH."""
    checkout_digest = release_code_digest(REPO_ROOT)
    git_current = tmp_path / "current"
    _copy_clean_src_tree(REPO_ROOT, git_current)
    shutil.copy2(REPO_ROOT / "pyproject.toml", git_current / "pyproject.toml")
    (git_current / ".git").mkdir()

    scan_doc = {
        sm.SCAN_CODE_DIGEST_FIELD: checkout_digest,
        "entries": [{"symbol": "NVDA", sm.SCAN_CODE_DIGEST_FIELD: checkout_digest}],
    }
    scan_path = tmp_path / "scan_match.json"
    scan_path.write_text(json.dumps(scan_doc) + "\n", encoding="utf-8")

    probe_script = tmp_path / "git_current_probe.py"
    probe_script.write_text(
        "\n".join(
            [
                "import json",
                "from pathlib import Path",
                "from tier0_sota.live import stage_manifest as sm",
                f"res = sm.load_and_compare_scan_artifact(Path({str(scan_path)!r}))",
                "print(json.dumps({",
                "    'root': str(sm.resolve_running_code_root()),",
                "    'status': res.status,",
                "    'ok': res.ok,",
                "    'scan_code_digest': res.scan_code_digest,",
                "    'release_code_digest': res.release_code_digest,",
                "}))",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    env = os.environ.copy()
    env["PYTHONPATH"] = str(git_current / "src")
    env["PYTHONDONTWRITEBYTECODE"] = "1"

    # 1. Standard Git checkout (.git directory) renamed `current` -> MATCH.
    proc_dir = subprocess.run(
        [sys.executable, str(probe_script)],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    out_dir = json.loads(proc_dir.stdout.strip().splitlines()[-1])
    assert out_dir["root"] == str(git_current.resolve())
    assert out_dir["status"] == "MATCH"
    assert out_dir["ok"] is True
    assert out_dir["scan_code_digest"] == checkout_digest
    assert out_dir["release_code_digest"] == checkout_digest

    # 2. Git worktree checkout (.git regular file) renamed `current` -> MATCH.
    (git_current / ".git").rmdir()
    (git_current / ".git").write_text("gitdir: /tmp/fake-worktree-gitdir\n", encoding="utf-8")
    proc_worktree = subprocess.run(
        [sys.executable, str(probe_script)],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    out_worktree = json.loads(proc_worktree.stdout.strip().splitlines()[-1])
    assert out_worktree["root"] == str(git_current.resolve())
    assert out_worktree["status"] == "MATCH"
    assert out_worktree["ok"] is True
    assert out_worktree["release_code_digest"] == checkout_digest

    # 3. Explicit release_root still requires a frozen RELEASE_MANIFEST.sha256 receipt.
    explicit_cmp = sm.load_and_compare_scan_artifact(scan_path, release_root=git_current)
    assert explicit_cmp.status == "RELEASE_DIGEST_UNAVAILABLE"
    assert explicit_cmp.ok is False


def test_research_container_source_layout_without_git_returns_match(tmp_path: Path) -> None:
    """Round 4 P2: baked-in Dockerfile.research layout (src + pyproject.toml + uv.lock) matches."""
    checkout_digest = release_code_digest(REPO_ROOT)
    workspace = tmp_path / "workspace"
    _copy_clean_src_tree(REPO_ROOT, workspace)
    shutil.copy2(REPO_ROOT / "pyproject.toml", workspace / "pyproject.toml")
    shutil.copy2(REPO_ROOT / "uv.lock", workspace / "uv.lock")
    assert not (workspace / ".git").exists()
    assert not (workspace / sm.RELEASE_MANIFEST_FILENAME).exists()

    scan_doc = {
        sm.SCAN_CODE_DIGEST_FIELD: checkout_digest,
        "entries": [{"symbol": "NVDA", sm.SCAN_CODE_DIGEST_FIELD: checkout_digest}],
    }
    scan_path = tmp_path / "scan_match.json"
    scan_path.write_text(json.dumps(scan_doc) + "\n", encoding="utf-8")

    probe_script = tmp_path / "docker_layout_probe.py"
    probe_script.write_text(
        "\n".join(
            [
                "import json",
                "from pathlib import Path",
                "from tier0_sota.live import stage_manifest as sm",
                f"res = sm.load_and_compare_scan_artifact(Path({str(scan_path)!r}))",
                "print(json.dumps({",
                "    'root': str(sm.resolve_running_code_root()),",
                "    'status': res.status,",
                "    'ok': res.ok,",
                "    'scan_code_digest': res.scan_code_digest,",
                "    'release_code_digest': res.release_code_digest,",
                "}))",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    env = os.environ.copy()
    env["PYTHONPATH"] = f"{workspace / 'src'}{os.pathsep}{workspace}"
    env["PYTHONDONTWRITEBYTECODE"] = "1"

    # 1. Full Dockerfile.research layout (src/ + pyproject.toml + uv.lock, no .git) -> MATCH.
    proc_ok = subprocess.run(
        [sys.executable, str(probe_script)],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    out_ok = json.loads(proc_ok.stdout.strip().splitlines()[-1])
    assert out_ok["root"] == str(workspace.resolve())
    assert out_ok["status"] == "MATCH"
    assert out_ok["ok"] is True
    assert out_ok["scan_code_digest"] == checkout_digest
    assert out_ok["release_code_digest"] == checkout_digest

    # 2. Removing uv.lock (non-git partial layout: src/ + pyproject.toml only) -> UNAVAILABLE.
    (workspace / "uv.lock").unlink()
    proc_partial = subprocess.run(
        [sys.executable, str(probe_script)],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    out_partial = json.loads(proc_partial.stdout.strip().splitlines()[-1])
    assert out_partial["root"] == str(workspace.resolve())
    assert out_partial["status"] == "RELEASE_DIGEST_UNAVAILABLE"
    assert out_partial["ok"] is False
    assert out_partial["release_code_digest"] is None

    # 3. Same packaged layout placed under tier0-live-releases/ without receipt -> UNAVAILABLE.
    under_releases = tmp_path / "tier0-live-releases" / "workspace"
    _copy_clean_src_tree(REPO_ROOT, under_releases)
    shutil.copy2(REPO_ROOT / "pyproject.toml", under_releases / "pyproject.toml")
    shutil.copy2(REPO_ROOT / "uv.lock", under_releases / "uv.lock")
    with patch.object(sm, "resolve_running_code_root", return_value=under_releases):
        cmp_under = sm.compare_scan_and_release_digests(scan_doc)
        assert cmp_under.status == "RELEASE_DIGEST_UNAVAILABLE"
        assert cmp_under.ok is False


def test_tampered_receipt_header_allows_scan_but_fails_comparison(tmp_path: Path) -> None:
    """P2-1: tampered receipt header does not break scan(), while comparison fails closed."""
    releases_root = tmp_path / "tier0-live-releases"
    release_dir = releases_root / f"20261201T151500Z-{RELEASE_FIXTURE_GOLDEN[:12]}"
    shutil.copytree(RAW_RELEASE_FIXTURE_ROOT, release_dir)
    _, body_lines = _write_valid_release_manifest(release_dir)

    # Tamper ONLY the receipt header digest.
    tampered_header_digest = "0" * 64
    (release_dir / sm.RELEASE_MANIFEST_FILENAME).write_text(
        f"# tier0-live-release v1\n# files_sha256={tampered_header_digest}\n"
        + "\n".join(body_lines)
        + "\n",
        encoding="utf-8",
    )

    scanner, now_utc = _make_stub_scanner()
    scan_path = tmp_path / "tampered_receipt_scan.json"
    with patch.object(sm, "resolve_running_code_root", return_value=release_dir):
        # Producer succeeds cleanly and stamps the readable running-source digest.
        doc = scanner.scan(top_k=5, output_path=scan_path, now_utc=now_utc)
        assert doc[sm.SCAN_CODE_DIGEST_FIELD] == RELEASE_FIXTURE_GOLDEN
        assert len(doc["entries"]) >= 2
        for row in doc["entries"]:
            assert row[sm.SCAN_CODE_DIGEST_FIELD] == RELEASE_FIXTURE_GOLDEN

        # Comparison/verification enforces the receipt and returns RELEASE_DIGEST_UNAVAILABLE.
        cmp_mem = sm.compare_scan_and_release_digests(doc)
        assert cmp_mem.status == "RELEASE_DIGEST_UNAVAILABLE"
        assert cmp_mem.ok is False
        assert cmp_mem.scan_code_digest == RELEASE_FIXTURE_GOLDEN
        assert cmp_mem.release_code_digest is None

        cmp_disk = sm.load_and_compare_scan_artifact(scan_path)
        assert cmp_disk.status == "RELEASE_DIGEST_UNAVAILABLE"
        assert cmp_disk.ok is False
        assert cmp_disk.scan_code_digest == RELEASE_FIXTURE_GOLDEN
        assert cmp_disk.release_code_digest is None


def test_frozen_release_rejects_unlisted_pyc_matching_live_release_verify(tmp_path: Path) -> None:
    """P2-2: unlisted .pyc/__pycache__ in frozen release fails Python + live_release.sh --verify."""
    # 1. Fixture frozen release with an unlisted .pyc directly under src/ and under __pycache__/.
    frozen_fixture = tmp_path / "20261201T152000Z-c5f334493f94"
    shutil.copytree(RAW_RELEASE_FIXTURE_ROOT, frozen_fixture)
    digest, _ = _write_valid_release_manifest(frozen_fixture)
    assert digest == RELEASE_FIXTURE_GOLDEN
    assert sm.resolve_release_digest(frozen_fixture) == RELEASE_FIXTURE_GOLDEN

    loose_pyc = frozen_fixture / "src" / "example" / "unlisted.pyc"
    loose_pyc.write_bytes(b"stale-bytecode")
    with pytest.raises(ValueError, match="file-checksum list does not match"):
        sm.resolve_release_digest(frozen_fixture)
    cmp_loose = sm.load_and_compare_scan_artifact(
        SCAN_RELEASE_FIXTURES_DIR / "scan_match.json",
        release_root=frozen_fixture,
    )
    assert cmp_loose.status == "RELEASE_DIGEST_UNAVAILABLE"
    assert cmp_loose.ok is False
    loose_pyc.unlink()
    assert sm.resolve_release_digest(frozen_fixture) == RELEASE_FIXTURE_GOLDEN

    pycache_dir = frozen_fixture / "src" / "example" / "__pycache__"
    pycache_dir.mkdir()
    cached_pyc = pycache_dir / "example.cpython-313.pyc"
    cached_pyc.write_bytes(b"stale-bytecode")
    with pytest.raises(ValueError, match="file-checksum list does not match"):
        sm.resolve_release_digest(frozen_fixture)
    cmp_pycache = sm.load_and_compare_scan_artifact(
        SCAN_RELEASE_FIXTURES_DIR / "scan_match.json",
        release_root=frozen_fixture,
    )
    assert cmp_pycache.status == "RELEASE_DIGEST_UNAVAILABLE"
    assert cmp_pycache.ok is False
    cached_pyc.unlink()
    pycache_dir.rmdir()

    # 2. Full checkout release parity with scripts/live_release.sh --verify.
    checkout_digest = release_code_digest(REPO_ROOT)
    real_frozen = tmp_path / "tier0-live-releases" / f"20261201T152500Z-{checkout_digest[:12]}"
    _copy_clean_src_tree(REPO_ROOT, real_frozen)
    _write_valid_release_manifest(real_frozen)
    bash = shutil.which("bash")
    assert bash is not None
    ok_proc = subprocess.run(
        [bash, str(REPO_ROOT / "scripts/live_release.sh"), "--verify", str(real_frozen)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert ok_proc.returncode == 0
    assert sm.resolve_release_digest(real_frozen) == checkout_digest

    extra_pyc = real_frozen / "src" / "tier0_sota" / "extra.pyc"
    extra_pyc.write_bytes(b"unlisted-pyc")
    fail_proc = subprocess.run(
        [bash, str(REPO_ROOT / "scripts/live_release.sh"), "--verify", str(real_frozen)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert fail_proc.returncode == 1
    with pytest.raises(ValueError, match="file-checksum list does not match"):
        sm.resolve_release_digest(real_frozen)

    # 3. Normal dev checkout hashing still preserves #209 bytecode exclusion.
    dev_checkout = tmp_path / "dev_checkout"
    shutil.copytree(RAW_RELEASE_FIXTURE_ROOT, dev_checkout)
    (dev_checkout / ".git").mkdir()
    (dev_checkout / "pyproject.toml").write_text("[project]\nname = 'test'\n", encoding="utf-8")
    (dev_checkout / "src" / "example" / "dev_only.pyc").write_bytes(b"dev-pyc")
    dev_cache = dev_checkout / "src" / "example" / "__pycache__"
    dev_cache.mkdir()
    (dev_cache / "mod.cpython-313.pyc").write_bytes(b"dev-pyc")
    assert release_code_digest(dev_checkout) == RELEASE_FIXTURE_GOLDEN
    assert sm.resolve_running_code_digest(dev_checkout) == RELEASE_FIXTURE_GOLDEN
    fixture_doc = json.loads((SCAN_RELEASE_FIXTURES_DIR / "scan_match.json").read_text("utf-8"))
    with patch.object(sm, "resolve_running_code_root", return_value=dev_checkout):
        dev_cmp = sm.compare_scan_and_release_digests(fixture_doc)
        assert dev_cmp.status == "MATCH"
        assert dev_cmp.ok is True


def test_build_grand_market_ranking_rejects_conflicting_input_stamps(tmp_path: Path) -> None:
    """P2-3: direct build_grand_market_ranking fails closed on conflicting pre-stamped inputs."""
    running_digest = release_code_digest(REPO_ROOT)
    digest_a = "a" * 64
    digest_b = "b" * 64

    def _row(sym: str, digest: Any = ...) -> dict[str, Any]:
        rec: dict[str, Any] = {
            "symbol": sym,
            "last_price": 140.0 if sym == "NVDA" else 500.0,
            "daily_change_pct": 5.5 if sym == "NVDA" else 1.2,
            "dollar_vol": 250_000_000.0,
            "spread_bps": 4.0,
            "side": "BUY",
        }
        if digest is not ...:
            rec[sm.SCAN_CODE_DIGEST_FIELD] = digest
        return rec

    out_path = tmp_path / "should_not_exist.json"

    # 1. NVDA stamped with digest A vs SPY stamped with digest B -> fails closed (no overwrite!).
    with pytest.raises(sm.InconsistentScanDigestError, match="Conflicting"):
        scanner_mod.build_grand_market_ranking(
            [_row("NVDA", digest_a), _row("SPY", digest_b)],
            output_path=out_path,
        )
    assert not out_path.exists()

    # 2. Even when NVDA matches the current running digest, SPY with digest B fails closed.
    with pytest.raises(sm.InconsistentScanDigestError, match="Conflicting"):
        scanner_mod.build_grand_market_ranking(
            [_row("NVDA", running_digest), _row("SPY", digest_b)],
            output_path=out_path,
        )
    assert not out_path.exists()

    # 3. Explicit scan_code_digest=digest_a still fails when SPY carries digest_b.
    with pytest.raises(sm.InconsistentScanDigestError, match="Conflicting"):
        scanner_mod.build_grand_market_ranking(
            [_row("NVDA", digest_a), _row("SPY", digest_b)],
            scan_code_digest=digest_a,
            output_path=out_path,
        )
    assert not out_path.exists()

    # 4. Single pre-stamped row disagreeing with resolved running digest fails closed.
    with pytest.raises(sm.InconsistentScanDigestError, match="disagrees with target scan digest"):
        scanner_mod.build_grand_market_ranking(
            [_row("NVDA", digest_a)],
            output_path=out_path,
        )
    assert not out_path.exists()

    # 5. Conflicting snap_meta vs candidates stamp for same symbol caught BEFORE merging.
    with pytest.raises(sm.InconsistentScanDigestError, match="Conflicting"):
        scanner_mod.build_grand_market_ranking(
            [_row("NVDA", running_digest)],
            snap_meta={"NVDA": {"last_price": 140.0, sm.SCAN_CODE_DIGEST_FIELD: digest_b}},
            output_path=out_path,
        )
    assert not out_path.exists()

    # 6. Malformed or null pre-existing stamp on input row fails closed.
    with pytest.raises(sm.InvalidScanDigestError, match="expected 64-char lowercase SHA-256 hex"):
        scanner_mod.build_grand_market_ranking([_row("NVDA", "not-a-sha256")])

    with pytest.raises(sm.InconsistentScanDigestError, match="Null"):
        scanner_mod.build_grand_market_ranking([_row("NVDA", None)])

    with pytest.raises(sm.InvalidScanDigestError, match="expected 64-char lowercase SHA-256 hex"):
        scanner_mod.build_grand_market_ranking([_row("NVDA")], scan_code_digest="BAD")

    # 7. Uniform pre-stamped rows matching running digest succeed and compare as MATCH.
    ok_out = tmp_path / "grand_ranking_ok.json"
    doc = scanner_mod.build_grand_market_ranking(
        [_row("NVDA", running_digest), _row("SPY", running_digest)],
        output_path=ok_out,
    )
    assert ok_out.is_file()
    cmp_ok = sm.compare_scan_and_release_digests(doc)
    assert cmp_ok.status == "MATCH"
    assert cmp_ok.ok is True
    assert cmp_ok.scan_code_digest == running_digest
