"""Deterministic R2 Grand HTML SOTA & R1/R3 SSOT citation Agent-as-Judge rubric."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

REQUIRED_CATALYST_CATEGORIES: frozenset[str] = frozenset(
    {
        "IPO_SCHEDULE",
        "SEC_FILING",
        "FDA_CATALYST",
        "MACRO_INCENTIVE",
        "NON_MARKET_INCENTIVE",
        "EARNINGS_PEAD",
    }
)
ALLOWED_OPENBB_WIDGET_TYPES: frozenset[str] = frozenset(
    {
        "aggrid-table",
        "aggrid-livegrid",
        "table",
        "metric",
        "iframe",
        "chart",
        "omni",
        "catalyst-timeline",
    }
)
BANNED_OPENBB_WIDGET_TYPES: frozenset[str] = frozenset({"markdown", "mermaid", "reactflow"})
BANNED_SPDX_OR_SOURCE_TOKENS: tuple[str, ...] = (
    "yfinance",
    "bsl-1.1",
    "elv2",
    "sspl",
    "proprietary",
)
LWC_V4_BANNED_TOKENS: tuple[str, ...] = (
    "addLineSeries",
    "addCandlestickSeries",
    "addHistogramSeries",
    "setMarkers(",
    "lightweight-charts-python",
)
MAX_PREWALL_NS = 1_792_108_799_999_999_999  # 2026-10-15T23:59:59.999999999Z
_SHA256_OR_FINOS_DIGEST_RE = re.compile(r"^(?:[0-9a-f]{64}|sha256-[A-Za-z0-9_-]{43})$")

R2_RUBRIC_CRITERIA: dict[str, float] = {
    "native_portal_widgets": 0.15,
    "zero_handwritten_html_js_in_noesis": 0.15,
    "catalyst_category_completeness": 0.15,
    "upstream_ssot_citations": 0.10,
    "pit_prewall_provenance": 0.10,
    "lwc_v5_and_plugin_contract": 0.10,
    "observability_prometheus_grafana": 0.10,
    "zensical_adr0043_mermaid": 0.05,
    "headless_runtime_health": 0.10,
}


@dataclass(frozen=True)
class JudgeRubricReport:
    """Structured Agent-as-Judge evaluation output aligned with SkillEvaluator rubric rules."""

    criterion_scores: dict[str, int]
    weighted_score: float
    min_criterion_score: int
    overall_passed: bool
    publication_status: str
    findings: tuple[str, ...]

    def __post_init__(self) -> None:
        if isinstance(self.weighted_score, bool) or not 0 <= self.weighted_score <= 100:
            raise ValueError("Rubric score outside 0–100")


def _score_native_widgets(openbb_widgets: Sequence[Mapping[str, Any]]) -> tuple[int, list[str]]:
    findings: list[str] = []
    if not openbb_widgets:
        return 0, ["no OpenBB widget definitions supplied"]
    banned_hits: list[str] = []
    native_count = 0
    for widget in openbb_widgets:
        w_type = str(widget.get("type", "")).strip().lower()
        if w_type in BANNED_OPENBB_WIDGET_TYPES:
            banned_hits.append(f"{widget.get('widgetId', 'unknown')}:{w_type}")
        elif w_type in ALLOWED_OPENBB_WIDGET_TYPES:
            native_count += 1
    if banned_hits:
        findings.append(f"banned OpenBB widget type(s): {', '.join(banned_hits)}")
        return 2, findings
    if native_count == len(openbb_widgets):
        return 10, findings
    findings.append("some OpenBB widgets use unrecognized non-native types")
    return 6, findings


def _score_zero_handwritten_assets(ast_violations: int) -> tuple[int, list[str]]:
    if ast_violations <= 0:
        return 10, []
    return max(0, 5 - ast_violations), [
        f"detected {ast_violations} zero_self_invention AST violation(s) in repository"
    ]


def _score_category_completeness(schedule_payload: Mapping[str, Any]) -> tuple[int, list[str]]:
    rows = schedule_payload.get("openbb_rows", [])
    if not isinstance(rows, Sequence) or isinstance(rows, (str, bytes)):
        return 0, ["finos_catalyst_schedule openbb_rows missing or non-sequence"]
    present = {
        str(row.get("category", "")).strip()
        for row in rows
        if isinstance(row, Mapping) and row.get("category")
    }
    missing = sorted(REQUIRED_CATALYST_CATEGORIES - present)
    if not missing and len(rows) >= len(REQUIRED_CATALYST_CATEGORIES):
        return 10, []
    ratio = len(present & REQUIRED_CATALYST_CATEGORIES) / len(REQUIRED_CATALYST_CATEGORIES)
    score = min(6, round(ratio * 8))
    return score, [f"missing catalyst categories in dashboard payload: {', '.join(missing)}"]


def _score_upstream_citations(schedule_payload: Mapping[str, Any]) -> tuple[int, list[str]]:
    citations = schedule_payload.get("upstream_citations", [])
    if not isinstance(citations, Sequence) or isinstance(citations, (str, bytes)) or not citations:
        return 0, ["upstream_citations missing or empty"]
    for citation in citations:
        if not isinstance(citation, Mapping):
            return 2, ["malformed non-mapping citation entry"]
        blob = json.dumps(dict(citation)).lower()
        for banned in BANNED_SPDX_OR_SOURCE_TOKENS:
            if banned in blob:
                return 1, [f"non-OSI or banned upstream citation token detected: {banned}"]
        if not citation.get("source_repo_or_api") or not citation.get("spdx_license"):
            return 4, ["citation entry missing source_repo_or_api or spdx_license"]
    return 10, []


def _score_pit_provenance(schedule_payload: Mapping[str, Any]) -> tuple[int, list[str]]:
    as_of_ns = schedule_payload.get("as_of_ns")
    rows = schedule_payload.get("openbb_rows", [])
    if not isinstance(as_of_ns, int) or as_of_ns <= 0:
        return 2, ["missing or invalid integer as_of_ns"]
    if schedule_payload.get("prewall_enforced", True) and as_of_ns > MAX_PREWALL_NS:
        return 1, [f"post-wall as_of_ns={as_of_ns} exceeds prewall cutoff"]
    if not isinstance(rows, Sequence) or isinstance(rows, (str, bytes)) or not rows:
        return 4, ["no rows to validate PIT known_at_ns provenance"]
    for row in rows:
        if not isinstance(row, Mapping):
            return 2, ["non-mapping row in openbb_rows"]
        known_at = row.get("known_at_ns")
        if not isinstance(known_at, int) or known_at > as_of_ns:
            return 1, [
                f"PIT lookahead detected in row: known_at_ns={known_at} > as_of_ns={as_of_ns}"
            ]
    return 10, []


def _score_lwc_and_plugin(
    schedule_payload: Mapping[str, Any],
    plugin_manifest: Mapping[str, Any] | None,
    plugin_js_source: str,
    *,
    require_external_plugin_evidence: bool = True,
) -> tuple[int, list[str]]:
    findings: list[str] = []
    markers = schedule_payload.get("lwc_markers", [])
    if not isinstance(markers, Sequence) or isinstance(markers, (str, bytes)) or not markers:
        return 3, ["lwc_markers missing or empty"]
    prev_time = -1
    for marker in markers:
        if not isinstance(marker, Mapping):
            return 2, ["malformed lwc_markers entry"]
        ts = marker.get("time")
        if not isinstance(ts, int) or ts <= 0 or ts > 10_000_000_000 or ts <= prev_time:
            return 2, [f"invalid or non-ascending UTCTimestamp seconds in lwc_markers: {ts!r}"]
        prev_time = ts

    for banned in LWC_V4_BANNED_TOKENS:
        if banned in plugin_js_source:
            return 1, [f"banned lightweight-charts v4/wrapper API token found: {banned}"]

    if plugin_manifest is not None:
        if plugin_manifest.get("manifestVersion") != 1:
            findings.append("plugin.json manifestVersion != 1")
        checksum = str(plugin_manifest.get("checksum", "")).strip()
        if not _SHA256_OR_FINOS_DIGEST_RE.match(checksum):
            findings.append("plugin.json missing valid 64-hex sha256 or sha256-base64url checksum")
        if findings:
            return 3, findings
    if plugin_js_source.strip() and (
        "addSeries" not in plugin_js_source or "createChart" not in plugin_js_source
    ):
        return 5, ["plugin JS source missing lightweight-charts v5 createChart/addSeries"]

    if plugin_manifest is None or not plugin_js_source.strip():
        if require_external_plugin_evidence:
            return 3, ["missing FINOS plugin manifest or JS source evidence"]
        return 8, []
    return 10, []


def _score_observability(
    emitted_metrics: Sequence[str],
    grafana_panel_metrics: Sequence[str],
) -> tuple[int, list[str]]:
    emitted = {m.strip() for m in emitted_metrics if m.strip()}
    panels = {m.strip() for m in grafana_panel_metrics if m.strip()}
    if not emitted or not panels:
        return 3, ["emitted_metrics or grafana_panel_metrics empty"]
    phantom = sorted(panels - emitted)
    if phantom:
        return 2, [f"Grafana phantom metric(s) not emitted: {', '.join(phantom)}"]
    return 10, []


def _score_zensical_adr(zensical_html: str) -> tuple[int, list[str]]:
    lowered = zensical_html.lower()
    if "adr-0043" not in lowered:
        return 2, ["Zensical HTML missing ADR-0043 reference"]
    if "catalyst" not in lowered:
        return 4, ["Zensical HTML missing catalyst schedule content"]
    if "mermaid" not in lowered and "<svg" not in lowered:
        return 5, ["Zensical HTML missing rendered Mermaid / SVG diagram"]
    return 10, []


def _score_headless_health(
    console_errors: Sequence[str],
    runtime_exceptions: Sequence[str],
    http_5xx_urls: Sequence[str],
    dom_length: int,
) -> tuple[int, list[str]]:
    findings: list[str] = []
    if console_errors:
        findings.append(f"console_errors={len(console_errors)}")
    if runtime_exceptions:
        findings.append(f"runtime_exceptions={len(runtime_exceptions)}")
    if http_5xx_urls:
        findings.append(f"http_5xx_urls={len(http_5xx_urls)}")
    if dom_length < 64:
        findings.append(f"empty/minimal rendered DOM (len={dom_length})")
    if findings:
        return 2, findings
    return 10, []


def evaluate_r2_sota_rubric(
    *,
    schedule_payload: Mapping[str, Any],
    openbb_widgets: Sequence[Mapping[str, Any]],
    ast_violations: int,
    emitted_metrics: Sequence[str],
    grafana_panel_metrics: Sequence[str],
    zensical_html: str,
    plugin_manifest: Mapping[str, Any] | None = None,
    plugin_js_source: str = "",
    require_external_plugin_evidence: bool = True,
    console_errors: Sequence[str] = (),
    runtime_exceptions: Sequence[str] = (),
    http_5xx_urls: Sequence[str] = (),
    dom_length: int = 0,
    min_weighted_score: float = 70.0,
    min_criterion_threshold: int = 7,
) -> JudgeRubricReport:
    """Evaluate R2 Grand HTML SOTA & R1/R3 SSOT adherence using the 9-criterion rubric."""
    checks: dict[str, tuple[int, list[str]]] = {
        "native_portal_widgets": _score_native_widgets(openbb_widgets),
        "zero_handwritten_html_js_in_noesis": _score_zero_handwritten_assets(ast_violations),
        "catalyst_category_completeness": _score_category_completeness(schedule_payload),
        "upstream_ssot_citations": _score_upstream_citations(schedule_payload),
        "pit_prewall_provenance": _score_pit_provenance(schedule_payload),
        "lwc_v5_and_plugin_contract": _score_lwc_and_plugin(
            schedule_payload,
            plugin_manifest,
            plugin_js_source,
            require_external_plugin_evidence=require_external_plugin_evidence,
        ),
        "observability_prometheus_grafana": _score_observability(
            emitted_metrics, grafana_panel_metrics
        ),
        "zensical_adr0043_mermaid": _score_zensical_adr(zensical_html),
        "headless_runtime_health": _score_headless_health(
            console_errors, runtime_exceptions, http_5xx_urls, dom_length
        ),
    }

    criterion_scores = {key: val[0] for key, val in checks.items()}
    if any(type(value) is not int or not 0 <= value <= 10 for value in criterion_scores.values()):
        raise ValueError("Rubric criterion outside 0–10")
    all_findings = [msg for _, msgs in checks.values() for msg in msgs]
    weighted_score = round(
        sum(criterion_scores[k] * 10.0 * R2_RUBRIC_CRITERIA[k] for k in R2_RUBRIC_CRITERIA),
        2,
    )
    min_score = min(criterion_scores.values())
    passed = weighted_score >= min_weighted_score and min_score >= min_criterion_threshold
    return JudgeRubricReport(
        criterion_scores=criterion_scores,
        weighted_score=weighted_score,
        min_criterion_score=min_score,
        overall_passed=passed,
        publication_status="pass" if passed else "fail",
        findings=tuple(all_findings),
    )
