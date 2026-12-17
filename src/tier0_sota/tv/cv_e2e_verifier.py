"""Read-Only ADR-0038 Computer Vision E2E Verification Runner Contract (PR-T4 / ADR-0055).

Defines the strictly read-only, zero-CDP 3-stage visual E2E verification pipeline contract:
  1. Capture Stage: ``playwright 1.65.3`` (loopback FINOS :1420 / Marimo :2719 / Grafana :13001)
     or ``mss 10.2.0`` (native desktop screenshot of unmodified TradingView.app; ZERO CDP :9223).
  2. Deterministic CV + OCR Stage: ``opencv-python-headless 5.1.0.95`` (non-blank luminance/edge
     variance & viewport clipping checks) + ``rapidocr 3.10.1`` (safety-badge OCR verification,
     zero console/403/mojibake checks, and zero secret/account-ID leakage audit).
  3. Off-Hot-Path Banked-API VLM Verdict Stage: structured JSON verdict schema evaluated strictly
     off the execution hot path (``gemini-4-hydrogen`` / ``gemini-4-neon`` via
     ``fnox --profile banked_api`` in ``evals/``; injectable offline callback for CI determinism).

Governance: ``paper_only=True``, ``live_execution_enabled=False``, ``semi_auto_confirmed=False``,
``order_eligible=False``, ``mac_broker_ports=0``, zero raw HTTP/sockets/LLM SDKs in ``src/``.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from typing import Final, Literal

from pydantic import BaseModel, ConfigDict, Field

from tier0_sota.tv.bridge import refuse_live_endpoints

_ACCOUNT_ID_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:PA|DU)[0-9][0-9A-Z]{6,13}\b|\b(?:U|F|I)[0-9]{7,9}\b|\b(?:AK|PK)[0-9A-Z]{16,28}\b|\b\d{8,12}\b"
)
_EMAIL_RE: Final[re.Pattern[str]] = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")


def sanitize_display_text(raw: object) -> str:
    """Strip any raw broker account IDs, API key prefixes, or email addresses before UI display."""
    text = str(raw) if raw is not None else ""
    text = _EMAIL_RE.sub("<REDACTED_EMAIL>", text)
    text = _ACCOUNT_ID_RE.sub("<REDACTED_ID>", text)
    return text


SCHEMA_VERSION: Final[Literal["tier0.tv-cv-e2e-verifier.v1"]] = "tier0.tv-cv-e2e-verifier.v1"

CV_UPSTREAM_STACK_PINS: Final[dict[str, str]] = {
    "web_capture": "playwright==1.65.3",
    "desktop_capture": "mss==10.2.0",
    "cv_pixel_audit": "opencv-python-headless==5.1.0.95",
    "ocr_reader": "rapidocr==3.10.1",
    "chart_engine": "lightweight-charts==5.4.0",
    "off_hot_path_vlm": (
        "google:gemini-4-hydrogen|gemini-4-neon|gemini-4-carbon (banked_api off-hot-path)"
    ),
}
VLM_MIN_MAX_OUTPUT_TOKENS: Final[int] = 1024

CaptureMethod = Literal["playwright_loopback", "mss_desktop_window"]
SurfaceKind = Literal[
    "tradingview_desktop",
    "finos_workspace_1420",
    "marimo_cockpit_2718",
    "marimo_cockpit_2719",
    "standalone_after_alert_dashboard",
    "grafana_13001",
    "mlflow_15000",
]
CvVerdictStatus = Literal["PASS", "FAIL", "BLOCKED"]

_MIN_VIEWPORT_W: Final[int] = 1280
_MIN_VIEWPORT_H: Final[int] = 720
_MIN_LUMA_STD: Final[float] = 2.0
_MIN_CONTRAST_P99_P01: Final[float] = 120.0
_MAX_BLANK_TILE_RATIO: Final[float] = 0.40
_FORBIDDEN_CDP_RE: Final[re.Pattern[str]] = re.compile(r"(?i)(?:cdp://|ws://[^/]*:9223|:9223\b)")
_MOJIBAKE_RE: Final[re.Pattern[str]] = re.compile(r"(?:\ufffd|Ã[\x80-\xbf]|â€[™“”–—])")
_SECRET_LEAK_RE: Final[re.Pattern[str]] = re.compile(
    r"(?i)(?:\b(?:sk-ant-|sk-proj-|AIza[0-9A-Za-z_-]{20}|AK[0-9A-Z]{16,28}|PK[0-9A-Z]{16,28})\b"
    r"|AGE-SECRET-KEY-1[0-9A-Z]+)"
)


class CvCaptureArtifact(BaseModel):
    """Stage-1 screenshot capture artifact with integrity digest and zero-CDP provenance."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    surface: SurfaceKind
    capture_method: CaptureMethod
    target_uri: str = Field(min_length=1)
    viewport_width: int = Field(gt=0)
    viewport_height: int = Field(gt=0)
    image_sha256: str = Field(min_length=64, max_length=64)
    image_bytes_len: int = Field(gt=0)
    captured_at_utc: str
    cdp_port_used: Literal[False] = False


class CvPixelAndOcrAudit(BaseModel):
    """Stage-2 deterministic OpenCV + RapidOCR visual & text audit metrics."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    luma_stddev: float = Field(ge=0.0)
    clipped_region_count: int = Field(default=0, ge=0)
    console_error_count: int = Field(default=0, ge=0)
    http_403_count: int = Field(default=0, ge=0)
    ocr_tokens: tuple[str, ...] = ()
    required_badges: tuple[str, ...] = ("paper_only", "READ-ONLY")
    theme: Literal["dark", "light"] = "dark"
    contrast_p99_p01: float | None = Field(default=None, ge=0.0)
    table_overflow_count: int = Field(default=0, ge=0)
    blank_tile_ratio: float = Field(default=0.0, ge=0.0, le=1.0)
    canvas_non_blank_count: int | None = Field(default=None, ge=0)
    canvas_expected_count: int | None = Field(default=None, ge=0)


class VlmVisualVerdict(BaseModel):
    """Stage-3 off-hot-path banked-API VLM structured JSON visual layout verdict."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    model_id: Literal["gemini-4-hydrogen", "gemini-4-neon", "gemini-4-carbon", "offline-fixture"]
    billing_lane: Literal["lane_2_banked_api", "offline_test"]
    layout_clean: bool
    safety_badges_visible: bool
    defects: tuple[str, ...] = ()
    confidence: float = Field(ge=0.0, le=1.0)
    max_output_tokens_allocated: int = Field(default=VLM_MIN_MAX_OUTPUT_TOKENS, ge=1)


class CvE2EReceipt(BaseModel):
    """Fail-closed ADR-0038 Computer Vision E2E verification receipt."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["tier0.tv-cv-e2e-verifier.v1"] = SCHEMA_VERSION
    verdict: CvVerdictStatus
    reasons: tuple[str, ...]
    capture: CvCaptureArtifact
    pixel_ocr: CvPixelAndOcrAudit
    vlm_verdict: VlmVisualVerdict | None = None
    stack_pins: dict[str, str] = Field(default_factory=lambda: dict(CV_UPSTREAM_STACK_PINS))
    verified_at_utc: str
    paper_only: Literal[True] = True
    live_execution_enabled: Literal[False] = False
    semi_auto_confirmed: Literal[False] = False
    order_eligible: Literal[False] = False
    mac_broker_ports: Literal[0] = 0


VlmEvaluatorFn = Callable[[CvCaptureArtifact, CvPixelAndOcrAudit], VlmVisualVerdict]


def compute_capture_sha256(image_bytes: bytes) -> str:
    """Compute exact SHA-256 digest of captured screenshot bytes."""
    if not image_bytes:
        raise ValueError("Captured screenshot bytes must be non-empty")
    return hashlib.sha256(image_bytes).hexdigest()


def _assert_safe_target(target_uri: str) -> list[str]:
    try:
        refuse_live_endpoints({"target_uri": target_uri})
    except ValueError:
        return [f"forbidden_target_endpoint:{sanitize_display_text(target_uri)}"]
    if _FORBIDDEN_CDP_RE.search(target_uri):
        return [f"forbidden_target_endpoint:{sanitize_display_text(target_uri)}"]
    return []


def verify_cv_e2e_capture(
    *,
    capture: CvCaptureArtifact,
    pixel_ocr: CvPixelAndOcrAudit,
    vlm_evaluator: VlmEvaluatorFn | None = None,
    require_vlm: bool = False,
    now_utc: datetime | None = None,
) -> CvE2EReceipt:
    """Run fail-closed ADR-0038 3-stage visual E2E verification over a captured receipt."""
    ts_utc = (now_utc or datetime.now(UTC)).astimezone(UTC).isoformat()
    reasons: list[str] = []

    # 1. Target & zero-CDP / zero-live-port hygiene
    reasons.extend(_assert_safe_target(capture.target_uri))
    if capture.surface == "tradingview_desktop" and capture.capture_method != "mss_desktop_window":
        reasons.append("tradingview_desktop_requires_mss_zero_cdp")

    # 2. Deterministic OpenCV + RapidOCR checks
    if capture.viewport_width < _MIN_VIEWPORT_W or capture.viewport_height < _MIN_VIEWPORT_H:
        reasons.append(f"viewport_too_small:{capture.viewport_width}x{capture.viewport_height}")
    if pixel_ocr.luma_stddev < _MIN_LUMA_STD:
        reasons.append(f"blank_or_flat_canvas:luma_stddev={pixel_ocr.luma_stddev:.3f}")
    if (
        pixel_ocr.contrast_p99_p01 is not None
        and pixel_ocr.contrast_p99_p01 < _MIN_CONTRAST_P99_P01
    ):
        reasons.append(f"low_ink_contrast_p99_p01:{pixel_ocr.contrast_p99_p01:.1f}")
    if pixel_ocr.clipped_region_count > 0:
        reasons.append(f"ui_clipping_detected:{pixel_ocr.clipped_region_count}")
    if pixel_ocr.table_overflow_count > 0:
        reasons.append(f"table_horizontal_overflow:{pixel_ocr.table_overflow_count}")
    if pixel_ocr.blank_tile_ratio > _MAX_BLANK_TILE_RATIO:
        reasons.append(f"excessive_blank_tile_ratio:{pixel_ocr.blank_tile_ratio:.3f}")
    if (
        pixel_ocr.canvas_expected_count is not None
        and pixel_ocr.canvas_non_blank_count is not None
        and pixel_ocr.canvas_non_blank_count < pixel_ocr.canvas_expected_count
    ):
        reasons.append(
            f"blank_chart_canvas:{pixel_ocr.canvas_non_blank_count}/{pixel_ocr.canvas_expected_count}"
        )
    if pixel_ocr.console_error_count > 0:
        reasons.append(f"console_errors_detected:{pixel_ocr.console_error_count}")
    if pixel_ocr.http_403_count > 0:
        reasons.append(f"http_403_detected:{pixel_ocr.http_403_count}")

    joined_ocr = "\n".join(pixel_ocr.ocr_tokens)
    if _MOJIBAKE_RE.search(joined_ocr):
        reasons.append("mojibake_detected_in_ocr")
    if _SECRET_LEAK_RE.search(joined_ocr):
        reasons.append("secret_or_key_leak_detected_in_ocr")
    if sanitize_display_text(joined_ocr) != joined_ocr:
        reasons.append("raw_account_id_or_email_visible_in_ocr")

    lower_ocr = joined_ocr.lower()
    for badge in pixel_ocr.required_badges:
        if badge.lower() not in lower_ocr:
            reasons.append(f"missing_required_badge:{badge}")

    # 3. Optional / Required off-hot-path Banked-API VLM structured layout verdict
    vlm_result: VlmVisualVerdict | None = None
    if vlm_evaluator is not None and not any(
        r.startswith("forbidden_target_endpoint:") for r in reasons
    ):
        vlm_result = vlm_evaluator(capture, pixel_ocr)
        if not vlm_result.layout_clean:
            reasons.append("vlm_layout_not_clean")
        if not vlm_result.safety_badges_visible:
            reasons.append("vlm_safety_badges_not_visible")
        if (
            vlm_result.model_id in {"gemini-4-hydrogen", "gemini-4-neon"}
            and vlm_result.max_output_tokens_allocated < VLM_MIN_MAX_OUTPUT_TOKENS
        ):
            reasons.append(
                f"vlm_insufficient_output_token_budget:{vlm_result.max_output_tokens_allocated}"
            )
        for defect in vlm_result.defects:
            reasons.append(f"vlm_defect:{sanitize_display_text(defect)}")
    elif require_vlm and vlm_evaluator is None:
        reasons.append("missing_required_off_hot_path_vlm_evaluator")

    if any(
        r.startswith(("forbidden_target_endpoint:", "missing_required_off_hot_path_vlm"))
        for r in reasons
    ):
        verdict: CvVerdictStatus = "BLOCKED"
    elif reasons:
        verdict = "FAIL"
    else:
        verdict = "PASS"

    return CvE2EReceipt(
        verdict=verdict,
        reasons=tuple(reasons),
        capture=capture,
        pixel_ocr=pixel_ocr,
        vlm_verdict=vlm_result,
        verified_at_utc=ts_utc,
    )


def summarize_cv_batch(receipts: Sequence[CvE2EReceipt]) -> dict[str, object]:
    """Summarize a batch of ADR-0038 CV E2E receipts fail-closed."""
    passed = sum(1 for r in receipts if r.verdict == "PASS")
    failed = sum(1 for r in receipts if r.verdict == "FAIL")
    blocked = sum(1 for r in receipts if r.verdict == "BLOCKED")
    overall: CvVerdictStatus = (
        "BLOCKED" if (not receipts or blocked > 0) else ("FAIL" if failed > 0 else "PASS")
    )
    return {
        "schema_version": SCHEMA_VERSION,
        "overall_verdict": overall,
        "total": len(receipts),
        "passed": passed,
        "failed": failed,
        "blocked": blocked,
        "paper_only": True,
        "live_execution_enabled": False,
        "order_eligible": False,
        "mac_broker_ports": 0,
    }
