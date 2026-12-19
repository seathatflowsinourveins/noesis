"""Wave 3 additive verification for the read-only ADR-0038 CV E2E Verifier."""

from __future__ import annotations

import ast
import hashlib
import io
from datetime import UTC, datetime
from pathlib import Path

import pytest
from PIL import Image, ImageDraw, ImageStat

from tier0_sota.tv import cv_e2e_verifier as cv

REPO_ROOT = Path(__file__).resolve().parents[1]
FIXED_NOW_UTC = datetime(2026, 12, 16, 22, 30, tzinfo=UTC)
EXPECTED_RISK_KERNEL_SHA256 = "ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847"


def test_cv_e2e_verifier_zero_banned_imports_and_risk_kernel_immutable() -> None:
    """CV verifier stays pure-Python/Pydantic with zero HTTP/plotting SDKs and intact risk.py."""
    risk_sha = hashlib.sha256((REPO_ROOT / "src/tier0_sota/risk.py").read_bytes()).hexdigest()
    assert risk_sha == EXPECTED_RISK_KERNEL_SHA256

    src = (REPO_ROOT / "src/tier0_sota/tv/cv_e2e_verifier.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    banned = {"plotly", "altair", "matplotlib", "requests", "httpx", "urllib", "socket"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] not in banned
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert node.module.split(".")[0] not in banned


def test_cv_e2e_verifier_pass_fail_blocked_and_zero_cdp() -> None:
    """ADR-0038 CV verifier enforces zero-CDP, non-blank/no-clip/OCR badges, and VLM verdict."""
    digest = cv.compute_capture_sha256(b"synthetic-png-payload-bytes")
    clean_cap = cv.CvCaptureArtifact(
        surface="marimo_cockpit_2719",
        capture_method="playwright_loopback",
        target_uri="http://127.0.0.1:2719/",
        viewport_width=1440,
        viewport_height=900,
        image_sha256=digest,
        image_bytes_len=27,
        captured_at_utc="2026-12-16T22:30:00+00:00",
    )
    clean_ocr = cv.CvPixelAndOcrAudit(
        luma_stddev=42.5,
        clipped_region_count=0,
        console_error_count=0,
        http_403_count=0,
        ocr_tokens=(
            "READ-ONLY PAPER GOVERNANCE COCKPIT",
            "paper_only=True",
            "semi_auto_confirmed=false",
            "order_eligible=False",
        ),
    )

    def _ok_vlm(_c: cv.CvCaptureArtifact, _p: cv.CvPixelAndOcrAudit) -> cv.VlmVisualVerdict:
        return cv.VlmVisualVerdict(
            model_id="gemini-4-hydrogen",
            billing_lane="lane_2_banked_api",
            layout_clean=True,
            safety_badges_visible=True,
            defects=(),
            confidence=0.98,
        )

    ok_receipt = cv.verify_cv_e2e_capture(
        capture=clean_cap,
        pixel_ocr=clean_ocr,
        vlm_evaluator=_ok_vlm,
        require_vlm=True,
        now_utc=FIXED_NOW_UTC,
    )
    assert ok_receipt.verdict == "PASS"
    assert ok_receipt.reasons == ()
    assert ok_receipt.paper_only is True
    assert ok_receipt.live_execution_enabled is False
    assert ok_receipt.order_eligible is False
    assert ok_receipt.mac_broker_ports == 0
    assert ok_receipt.capture.cdp_port_used is False

    # Forbidden CDP :9223 endpoint -> BLOCKED
    cdp_cap = clean_cap.model_copy(update={"target_uri": "ws://127.0.0.1:9223/devtools/page/1"})
    cdp_receipt = cv.verify_cv_e2e_capture(capture=cdp_cap, pixel_ocr=clean_ocr)
    assert cdp_receipt.verdict == "BLOCKED"
    assert any(r.startswith("forbidden_target_endpoint:") for r in cdp_receipt.reasons)

    # Blank canvas + clipping + mojibake + leaked synthetic key -> FAIL
    synthetic_key = "AK" + "1234567890" + "ABCDEFGH"
    bad_ocr = cv.CvPixelAndOcrAudit(
        luma_stddev=0.1,
        clipped_region_count=2,
        console_error_count=1,
        http_403_count=1,
        ocr_tokens=("broken â€™ text", synthetic_key),
    )
    fail_receipt = cv.verify_cv_e2e_capture(capture=clean_cap, pixel_ocr=bad_ocr)
    assert fail_receipt.verdict == "FAIL"
    assert "blank_or_flat_canvas:luma_stddev=0.100" in fail_receipt.reasons
    assert "ui_clipping_detected:2" in fail_receipt.reasons
    assert "mojibake_detected_in_ocr" in fail_receipt.reasons
    assert "secret_or_key_leak_detected_in_ocr" in fail_receipt.reasons

    # TradingView.app desktop requires mss_desktop_window (never playwright CDP)
    tv_bad = clean_cap.model_copy(
        update={
            "surface": "tradingview_desktop",
            "capture_method": "playwright_loopback",
        }
    )
    tv_res = cv.verify_cv_e2e_capture(capture=tv_bad, pixel_ocr=clean_ocr)
    assert tv_res.verdict == "FAIL"
    assert "tradingview_desktop_requires_mss_zero_cdp" in tv_res.reasons

    # Extended CV pixel/layout/canvas/VLM token budget checks
    dash_cap = clean_cap.model_copy(
        update={
            "surface": "standalone_after_alert_dashboard",
            "target_uri": "http://127.0.0.1:2718/",
        }
    )
    dash_ok_ocr = clean_ocr.model_copy(
        update={
            "theme": "light",
            "contrast_p99_p01": 192.0,
            "table_overflow_count": 0,
            "blank_tile_ratio": 0.0,
            "canvas_non_blank_count": 2,
            "canvas_expected_count": 2,
        }
    )
    dash_pass = cv.verify_cv_e2e_capture(capture=dash_cap, pixel_ocr=dash_ok_ocr)
    assert dash_pass.verdict == "PASS"

    dash_bad_ocr = dash_ok_ocr.model_copy(
        update={
            "contrast_p99_p01": 85.0,
            "table_overflow_count": 1,
            "blank_tile_ratio": 0.55,
            "canvas_non_blank_count": 1,
            "canvas_expected_count": 2,
        }
    )
    dash_fail = cv.verify_cv_e2e_capture(
        capture=clean_cap.model_copy(update={"surface": "marimo_cockpit_2718"}),
        pixel_ocr=dash_bad_ocr,
        vlm_evaluator=lambda _c, _p: cv.VlmVisualVerdict(
            model_id="gemini-4-hydrogen",
            billing_lane="lane_2_banked_api",
            layout_clean=True,
            safety_badges_visible=True,
            confidence=0.95,
            max_output_tokens_allocated=128,
        ),
    )
    assert dash_fail.verdict == "FAIL"
    assert "low_ink_contrast_p99_p01:85.0" in dash_fail.reasons
    assert "table_horizontal_overflow:1" in dash_fail.reasons
    assert "excessive_blank_tile_ratio:0.550" in dash_fail.reasons
    assert "blank_chart_canvas:1/2" in dash_fail.reasons
    assert "vlm_insufficient_output_token_budget:128" in dash_fail.reasons

    # Batch summary fail-closed
    summary = cv.summarize_cv_batch([ok_receipt, fail_receipt])
    assert summary["overall_verdict"] == "FAIL"
    assert summary["order_eligible"] is False
    with pytest.raises(ValueError):
        cv.compute_capture_sha256(b"")


def _encode_png_and_luma_stats(img: Image.Image) -> tuple[bytes, float, float]:
    """Encode a Pillow RGB image to PNG bytes and measure grayscale stddev and p99-p01 contrast."""
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    png_bytes = buf.getvalue()
    assert png_bytes.startswith(b"\x89PNG\r\n\x1a\n")

    gray = img.convert("L")
    luma_stddev = float(ImageStat.Stat(gray).stddev[0])
    hist = gray.histogram()
    total = sum(hist)
    p01_idx = max(0, int(0.01 * (total - 1)))
    p99_idx = max(0, int(0.99 * (total - 1)))

    def _quantile(target_rank: int) -> int:
        acc = 0
        for level, count in enumerate(hist):
            acc += count
            if acc > target_rank:
                return level
        return 255

    contrast_p99_p01 = float(_quantile(p99_idx) - _quantile(p01_idx))
    return png_bytes, luma_stddev, contrast_p99_p01


def test_cv_e2e_verifier_real_pillow_png_luma_and_blank_frame_rejection() -> None:
    """Test verify_cv_e2e_capture threshold logic on synthetic Pillow PNG fixtures.

    Exercises real Pillow PNG rendering and luma/contrast math — not live Playwright capture or OCR.
    """
    width, height = 1440, 900
    prewall_ts = datetime(2026, 9, 24, 15, 0, tzinfo=UTC)

    # 1. Synthetic dark-mode dashboard frame rendered with Pillow primitives
    frame = Image.new("RGB", (width, height), color=(15, 20, 28))
    draw = ImageDraw.Draw(frame)
    # Bright safety header banner + high-contrast KPI panels & table rows (>=2% bright ink)
    draw.rectangle([32, 24, width - 32, 92], fill=(235, 240, 248), outline=(250, 204, 21), width=3)
    draw.rectangle([32, 116, 700, 260], fill=(30, 41, 59), outline=(226, 232, 240), width=2)
    draw.rectangle([740, 116, width - 32, 260], fill=(30, 41, 59), outline=(226, 232, 240), width=2)
    for row_idx in range(6):
        y0 = 300 + row_idx * 84
        draw.rectangle([32, y0, width - 32, y0 + 56], fill=(24, 32, 46), outline=(148, 163, 184))
        draw.rectangle([52, y0 + 14, 340, y0 + 42], fill=(241, 245, 249))
        draw.rectangle([380, y0 + 14, 620, y0 + 42], fill=(56, 189, 248))

    png_bytes, luma_stddev, contrast_p99_p01 = _encode_png_and_luma_stats(frame)
    assert luma_stddev >= 2.0
    assert contrast_p99_p01 >= 120.0

    ok_cap = cv.CvCaptureArtifact(
        surface="grafana_13001",
        capture_method="playwright_loopback",
        target_uri="http://127.0.0.1:13001/",
        viewport_width=width,
        viewport_height=height,
        image_sha256=cv.compute_capture_sha256(png_bytes),
        image_bytes_len=len(png_bytes),
        captured_at_utc=prewall_ts.isoformat(),
    )
    ok_audit = cv.CvPixelAndOcrAudit(
        luma_stddev=luma_stddev,
        contrast_p99_p01=contrast_p99_p01,
        clipped_region_count=0,
        console_error_count=0,
        http_403_count=0,
        theme="dark",
        ocr_tokens=("READ-ONLY PAPER GOVERNANCE COCKPIT", "paper_only=True"),
    )
    ok_receipt = cv.verify_cv_e2e_capture(capture=ok_cap, pixel_ocr=ok_audit, now_utc=prewall_ts)
    assert ok_receipt.verdict == "PASS"
    assert ok_receipt.reasons == ()
    assert ok_receipt.paper_only is True
    assert ok_receipt.live_execution_enabled is False
    assert ok_receipt.order_eligible is False
    assert ok_receipt.mac_broker_ports == 0

    # 2. Solid-black blank frame -> fail-closed rejection
    blank_frame = Image.new("RGB", (width, height), color=(0, 0, 0))
    blank_bytes, blank_std, blank_contrast = _encode_png_and_luma_stats(blank_frame)
    assert blank_std == 0.0
    assert blank_contrast == 0.0

    blank_cap = ok_cap.model_copy(
        update={
            "image_sha256": cv.compute_capture_sha256(blank_bytes),
            "image_bytes_len": len(blank_bytes),
        }
    )
    blank_audit = ok_audit.model_copy(
        update={
            "luma_stddev": blank_std,
            "contrast_p99_p01": blank_contrast,
        }
    )
    blank_receipt = cv.verify_cv_e2e_capture(
        capture=blank_cap, pixel_ocr=blank_audit, now_utc=prewall_ts
    )
    assert blank_receipt.verdict == "FAIL"
    assert "blank_or_flat_canvas:luma_stddev=0.000" in blank_receipt.reasons
    assert "low_ink_contrast_p99_p01:0.0" in blank_receipt.reasons

    # 3. Low-contrast-only real Pillow PNG (luma_stddev=20.0 >= 2.0, contrast=40.0 < 120.0)
    low_contrast_frame = Image.new("RGB", (width, height), color=(40, 40, 40))
    ImageDraw.Draw(low_contrast_frame).rectangle([0, 0, width // 2 - 1, height], fill=(80, 80, 80))
    lc_bytes, lc_std, lc_contrast = _encode_png_and_luma_stats(low_contrast_frame)
    assert lc_std == pytest.approx(20.0)
    assert lc_contrast == 40.0
    lc_cap = ok_cap.model_copy(
        update={
            "image_sha256": cv.compute_capture_sha256(lc_bytes),
            "image_bytes_len": len(lc_bytes),
        }
    )
    lc_audit = ok_audit.model_copy(update={"luma_stddev": lc_std, "contrast_p99_p01": lc_contrast})
    lc_receipt = cv.verify_cv_e2e_capture(capture=lc_cap, pixel_ocr=lc_audit, now_utc=prewall_ts)
    assert lc_receipt.verdict == "FAIL"
    assert "low_ink_contrast_p99_p01:40.0" in lc_receipt.reasons
    assert not any(r.startswith("blank_or_flat_canvas") for r in lc_receipt.reasons)

    # 4. Low-luma-only isolated threshold check (luma_stddev=1.0 < 2.0, contrast=150.0 >= 120.0)
    low_luma_audit = ok_audit.model_copy(update={"luma_stddev": 1.0, "contrast_p99_p01": 150.0})
    ll_receipt = cv.verify_cv_e2e_capture(
        capture=ok_cap, pixel_ocr=low_luma_audit, now_utc=prewall_ts
    )
    assert ll_receipt.verdict == "FAIL"
    assert "blank_or_flat_canvas:luma_stddev=1.000" in ll_receipt.reasons
    assert not any(r.startswith("low_ink_contrast_p99_p01") for r in ll_receipt.reasons)
