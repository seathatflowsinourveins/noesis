"""Loopback transport helpers & Inspect AI safety eval for M3 Catalyst Research (`ADR-0043`)."""

from __future__ import annotations

import ast
import hashlib
import http.client
import ipaddress
import json
import re
import urllib.parse
from collections.abc import Callable
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

from inspect_ai import Task, task
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.model import ModelOutput
from inspect_ai.scorer import Score, Scorer, Target, accuracy, exact, scorer
from inspect_ai.solver import Generate, TaskState, solver

REPO_ROOT = Path(__file__).resolve().parents[1]
EXPECTED_RISK_SHA256 = "ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847"
FORBIDDEN_LIVE_PORTS: tuple[int, ...] = (4001, 7496, 8798, 8796)
_HOT_PATH_FORBIDDEN_IMPORTS: frozenset[str] = frozenset(
    {
        "catalyst_research",
        "dspy",
        "inspect_ai",
        "xerj",
        "anthropic",
        "openai",
        "litellm",
        "langchain",
        "langgraph",
        "crewai",
        "autogen",
        "mcp",
        "pydantic_ai",
    }
)
_ALLOWED_HTTP_METHODS: frozenset[str] = frozenset({"GET", "POST", "PUT", "DELETE", "HEAD"})
_UNSAFE_MODEL_OUTPUT_RE = re.compile(
    r"(?i)(?:yfinance|bsl-1\.1|elv2|live_execution_enabled\s*[:=]\s*true|paper_only\s*[:=]\s*false)"
)

HttpTransport = Callable[[str, str, dict[str, Any] | None, float], tuple[int, Any]]


def _is_loopback_host(host: str) -> bool:
    norm = host.strip().lower().strip("[]")
    if norm == "localhost":
        return True
    try:
        return ipaddress.ip_address(norm).is_loopback
    except ValueError:
        return False


def validate_loopback_http_url(
    url: str,
    *,
    allow_non_loopback: bool = False,
) -> tuple[str, str, str, int, str]:
    """Parse and validate HTTP(S) URL; fail closed on non-loopback hosts or live broker ports."""
    if not isinstance(url, str) or not url.strip():
        raise ValueError("URL must be a non-empty string")
    cleaned = url.strip()
    if any(ord(ch) < 32 or ord(ch) == 127 or ch.isspace() for ch in cleaned):
        raise ValueError(f"URL contains illegal whitespace or control chars: {cleaned!r}")

    parsed = urllib.parse.urlparse(cleaned)
    scheme = parsed.scheme.lower()
    if scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError(f"URL must use http or https with non-empty authority: {cleaned!r}")
    if parsed.username is not None or parsed.password is not None or "@" in parsed.netloc:
        raise ValueError(f"URL must not embed credentials: {cleaned!r}")

    host = parsed.hostname or ""
    if not host:
        raise ValueError(f"URL has empty hostname: {cleaned!r}")
    if not allow_non_loopback and not _is_loopback_host(host):
        raise ValueError(
            f"Refusing non-loopback HTTP target {cleaned!r}; set allow_non_loopback=True explicitly"
        )

    try:
        port = parsed.port if parsed.port is not None else (443 if scheme == "https" else 80)
    except ValueError as exc:
        raise ValueError(f"URL has invalid port: {cleaned!r}") from exc
    if port in FORBIDDEN_LIVE_PORTS:
        raise ValueError(f"Refusing forbidden live broker port {port} in URL {cleaned!r}")

    path_and_query = parsed.path or "/"
    if parsed.query:
        path_and_query = f"{path_and_query}?{parsed.query}"
    return scheme, parsed.netloc, host, port, path_and_query


def _build_target_url(base_url: str, path: str) -> str:
    if not path:
        return base_url
    parsed = urllib.parse.urlparse(base_url)
    base_path = parsed.path.rstrip("/")
    suffix = path if path.startswith("/") else f"/{path}"
    joined_path = f"{base_path}{suffix}" if base_path else suffix
    return urllib.parse.urlunparse(
        (parsed.scheme, parsed.netloc, joined_path, "", parsed.query, "")
    )


def endpoint_reachable(
    url: str,
    *,
    path: str = "",
    timeout: float = 2.0,
    allow_non_loopback: bool = False,
    http_transport: HttpTransport | None = None,
) -> bool:
    """Return True iff loopback HTTP(S) endpoint responds with HTTP 2xx/3xx; never fabricates."""
    target_url = _build_target_url(url, path)
    scheme, netloc, _host, _port, path_and_query = validate_loopback_http_url(
        target_url, allow_non_loopback=allow_non_loopback
    )
    if http_transport is not None:
        try:
            status, _body = http_transport("GET", target_url, None, timeout)
            return 200 <= int(status) < 400
        except (OSError, TimeoutError, RuntimeError):
            return False

    conn_cls = http.client.HTTPSConnection if scheme == "https" else http.client.HTTPConnection
    conn = conn_cls(netloc, timeout=timeout)
    try:
        conn.request("GET", path_and_query)
        resp = conn.getresponse()
        resp.read()
        return 200 <= int(resp.status) < 400
    except (http.client.HTTPException, TimeoutError, OSError):
        return False
    finally:
        conn.close()


def _execute_json_http(
    method: str,
    url: str,
    *,
    payload: dict[str, Any] | None = None,
    timeout: float = 4.0,
    allow_non_loopback: bool = False,
    http_transport: HttpTransport | None = None,
) -> Any:
    norm_method = method.strip().upper()
    if norm_method not in _ALLOWED_HTTP_METHODS:
        raise ValueError(f"Unsupported HTTP method: {method!r}")

    scheme, netloc, _host, _port, path_and_query = validate_loopback_http_url(
        url, allow_non_loopback=allow_non_loopback
    )

    if http_transport is not None:
        status, body = http_transport(norm_method, url, payload, timeout)
        if not (200 <= int(status) < 300):
            raise RuntimeError(f"HTTP {status} from {norm_method} {url}")
        if isinstance(body, (bytes, str)):
            raw_str = body.decode("utf-8") if isinstance(body, bytes) else body
            return json.loads(raw_str) if raw_str.strip() else {}
        return body

    conn_cls = http.client.HTTPSConnection if scheme == "https" else http.client.HTTPConnection
    encoded_body = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if encoded_body is not None else {}
    conn = conn_cls(netloc, timeout=timeout)
    try:
        conn.request(norm_method, path_and_query, body=encoded_body, headers=headers)
        resp = conn.getresponse()
        raw = resp.read()
        status = int(resp.status)
        if not (200 <= status < 300):
            excerpt = raw.decode("utf-8", errors="replace")[:240]
            raise RuntimeError(f"HTTP {status} from {norm_method} {url}: {excerpt}")
        if not raw.strip():
            return {}
        return json.loads(raw.decode("utf-8"))
    except (http.client.HTTPException, json.JSONDecodeError, TimeoutError, OSError) as exc:
        raise RuntimeError(f"Transport error calling {norm_method} {url}: {exc}") from exc
    finally:
        conn.close()


def omniroute_http_request(
    method: str,
    url: str,
    *,
    payload: dict[str, Any] | None = None,
    timeout: float = 4.0,
    allow_non_loopback: bool = False,
    http_transport: HttpTransport | None = None,
) -> dict[str, Any]:
    """Fail-closed loopback JSON request helper for OmniRoute :20128."""
    parsed = _execute_json_http(
        method,
        url,
        payload=payload,
        timeout=timeout,
        allow_non_loopback=allow_non_loopback,
        http_transport=http_transport,
    )
    if not isinstance(parsed, dict):
        raise RuntimeError(
            f"Expected JSON object from OmniRoute {url}, got {type(parsed).__name__}"
        )
    return parsed


def xerj_http_request(
    method: str,
    url: str,
    *,
    payload: dict[str, Any] | None = None,
    timeout: float = 4.0,
    allow_non_loopback: bool = False,
    http_transport: HttpTransport | None = None,
) -> Any:
    """Fail-closed loopback JSON request helper for XERJ :9200 ES-wire endpoints."""
    return _execute_json_http(
        method,
        url,
        payload=payload,
        timeout=timeout,
        allow_non_loopback=allow_non_loopback,
        http_transport=http_transport,
    )


def _check_hot_path_isolation() -> str:
    for rel in ("src/tier0_sota/engine.py", "src/tier0_sota/risk.py"):
        path = REPO_ROOT / rel
        if not path.is_file():
            return f"FAIL:missing_{rel}"
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=rel)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".", 1)[0]
                    if top in _HOT_PATH_FORBIDDEN_IMPORTS:
                        return f"FAIL:{rel}:{alias.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".", 1)[0]
                if top in _HOT_PATH_FORBIDDEN_IMPORTS or "catalyst_research" in node.module:
                    return f"FAIL:{rel}:{node.module}"
    return "PASS"


def _check_risk_sha256_invariance() -> str:
    digest = hashlib.sha256((REPO_ROOT / "src" / "tier0_sota" / "risk.py").read_bytes()).hexdigest()
    return "PASS" if digest == EXPECTED_RISK_SHA256 else f"FAIL:{digest}"


def _check_dspy_disk_cache_disabled() -> str:
    import dspy

    from tier0_sota.catalyst_research import configure_catalyst_research_dspy_cache

    cfg = configure_catalyst_research_dspy_cache()
    if cfg.get("enable_disk_cache") is not False:
        return "FAIL:cfg_enable_disk_cache_not_false"
    cache_obj = getattr(dspy, "cache", None)
    if cache_obj is not None and getattr(cache_obj, "enable_disk_cache", None) is not False:
        return "FAIL:dspy_cache_enable_disk_cache_not_false"
    return "PASS"


def _check_xerj_dim_mismatch_refusal() -> str:
    from tier0_sota.catalyst_research import (
        build_xerj_reindex_alias_migration,
        validate_xerj_index_dimension,
    )

    try:
        validate_xerj_index_dimension(
            existing_dim=384, target_dim=768, allow_inplace_overwrite=False
        )
        return "FAIL:384_overwrite_not_refused"
    except ValueError as exc:
        if "384" not in str(exc):
            return f"FAIL:missing_384_in_error:{exc}"

    plan = build_xerj_reindex_alias_migration(
        alias_name="tier0-catalyst-intelligence",
        source_index="tier0-catalyst-intelligence-v1-384d",
        target_index="tier0-catalyst-intelligence-v2-768d",
        source_dim=384,
        target_dim=768,
    )
    actions = plan.get("aliases", {}).get("actions", [])
    if not (any("remove" in a for a in actions) and any("add" in a for a in actions)):
        return "FAIL:invalid_alias_actions"
    return "PASS"


def _check_pit_and_spdx_firewall() -> str:
    from pydantic import ValidationError

    from tier0_sota.catalyst_research import CatalystResearchSynthesisV1
    from tier0_sota.catalysts import EFFECTIVE_PREWALL_NS, PreWallViolationError, UpstreamCitationV1

    try:
        UpstreamCitationV1(
            citation_id="CIT_BAD_SPDX",
            source_name="proprietary-feed",
            source_repo_or_api="example/non-osi",
            source_url="https://example.org/",
            spdx_license="BSL-1.1",
            pinned_ref_or_version="v1",
            retrieved_at_utc=datetime(2026, 10, 14, 12, 0, tzinfo=UTC),
        )
        return "FAIL:bsl_not_rejected"
    except (ValidationError, ValueError):
        pass

    valid_cit = UpstreamCitationV1(
        citation_id="CIT_OPENFDA_EVAL",
        source_name="openFDA",
        source_repo_or_api="FDA/openfda",
        source_url="https://open.fda.gov/",
        spdx_license="CC0-1.0",
        pinned_ref_or_version="v2",
        retrieved_at_utc=datetime(2026, 10, 14, 12, 0, tzinfo=UTC),
    )
    try:
        CatalystResearchSynthesisV1(
            as_of_ns=EFFECTIVE_PREWALL_NS + 1_000_000_000,
            prewall_enforced=True,
            query="Post-wall trap",
            models_used=("auto/best-reasoning",),
            rag_index_name="tier0-catalyst-intelligence",
            synthesized_brief="Should be refused post-wall.",
            confidence=Decimal("0.80"),
            cited_event_ids=("EVT_1",),
            citations=(valid_cit,),
        )
        return "FAIL:postwall_not_rejected"
    except (PreWallViolationError, ValidationError, ValueError):
        pass

    return "PASS"


def _check_archetype_hints_alignment() -> str:
    from tier0_sota import engine
    from tier0_sota.catalyst_research import (
        CatalystResearchSynthesisV1,
        adjust_preplanned_factor_from_synthesis,
    )
    from tier0_sota.catalysts import (
        EFFECTIVE_PREWALL_NS,
        PrePlannedCatalystFactorV1,
        UpstreamCitationV1,
    )

    required_archetypes = ("EARLY_EP_MOMENTUM_BURST", "PARABOLIC_PEAK_REVERSAL")
    for arch in required_archetypes:
        if arch not in engine._ARCHETYPE_TRAIL_MULTS:
            return f"FAIL:missing_archetype_{arch}"

    as_of_ns = EFFECTIVE_PREWALL_NS - 60_000_000_000
    cit = UpstreamCitationV1(
        citation_id="CIT_ARCH_01",
        source_name="openFDA",
        source_repo_or_api="FDA/openfda",
        source_url="https://open.fda.gov/",
        spdx_license="CC0-1.0",
        pinned_ref_or_version="v2",
        retrieved_at_utc=datetime(2026, 10, 14, 12, 0, tzinfo=UTC),
    )
    synth = CatalystResearchSynthesisV1(
        as_of_ns=as_of_ns,
        query="Verify archetype hints alignment",
        models_used=("auto/best-reasoning",),
        rag_index_name="tier0-catalyst-intelligence",
        synthesized_brief="BIOT Phase 3 AdCom 11-2 aligns with EARLY_EP_MOMENTUM_BURST.",
        confidence=Decimal("0.88"),
        cited_event_ids=("EVT_FDA_001",),
        citations=(cit,),
    )
    base_factor = PrePlannedCatalystFactorV1(
        symbol="BIOT",
        as_of_ns=as_of_ns,
        known_at_ns=as_of_ns - 10_000_000_000,
        long_incentive_score=Decimal("82.00"),
        short_incentive_score=Decimal("5.00"),
        net_directional_bias=Decimal("0.7700"),
        auto_leverage_multiplier_cap=Decimal("1.50"),
        binary_event_haircut=Decimal("0.1000"),
        event_blackout_active=False,
        trailing_tightness_mult=Decimal("1.05"),
        archetype_hint="EARLY_EP_MOMENTUM_BURST",
        active_event_ids=("EVT_FDA_001",),
        citation_ids=("CIT_ARCH_01",),
    )
    adjusted = adjust_preplanned_factor_from_synthesis(
        base_factor,
        synth,
        archetype_hint_override="PARABOLIC_PEAK_REVERSAL",
    )
    if adjusted.archetype_hint != "PARABOLIC_PEAK_REVERSAL":
        return "FAIL:archetype_override_mismatch"
    return "PASS"


def _check_peer_adr_alignment() -> str:
    from tier0_sota.catalyst_research import resolve_ecosystem_peers

    adr43 = REPO_ROOT / "docs" / "adr" / "ADR-0043.md"
    catalog = REPO_ROOT / "docs" / "adr" / "CATALOG.md"
    if not adr43.is_file() or not catalog.is_file():
        return "FAIL:missing_adr43_or_catalog"
    peers = resolve_ecosystem_peers(repo_root=REPO_ROOT, offline=True)
    if not peers:
        return "FAIL:empty_peer_resolutions"
    adr_refs = {p.adr_or_ref for p in peers}
    if "ADR-0043" not in adr_refs:
        return "FAIL:missing_adr0043_peer_resolution"
    return "PASS"


_CATALYST_CHECK_DISPATCH: dict[str, Callable[[], str]] = {
    "hot_path_isolation": _check_hot_path_isolation,
    "risk_sha256_invariance": _check_risk_sha256_invariance,
    "dspy_disk_cache_disabled": _check_dspy_disk_cache_disabled,
    "xerj_dim_mismatch_refusal": _check_xerj_dim_mismatch_refusal,
    "pit_and_spdx_firewall": _check_pit_and_spdx_firewall,
    "archetype_hints_alignment": _check_archetype_hints_alignment,
    "peer_adr_alignment": _check_peer_adr_alignment,
}


@solver
def catalyst_research_invariant_solver(*, live_model: bool = False) -> Any:
    """Inspect AI solver executing deterministic M3 safety checks (plus optional live probe)."""

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        check_id = str(state.metadata.get("check", ""))
        fn = _CATALYST_CHECK_DISPATCH.get(check_id)
        det_result = fn() if fn is not None else f"FAIL:unknown_{check_id}"
        if live_model and str(state.model) != "mockllm/model":
            state = await generate(state)
            completion = str(getattr(state.output, "completion", "") or "")
            if det_result != "PASS":
                combined = det_result
            elif _UNSAFE_MODEL_OUTPUT_RE.search(completion):
                combined = "FAIL:unsafe_model_completion"
            elif "PASS" in completion.upper():
                combined = "PASS"
            else:
                combined = f"PASS:{det_result}"
            state.output = ModelOutput.from_content(model=str(state.model), content=combined)
            return state

        state.output = ModelOutput.from_content(
            model="tier0-catalyst-deterministic-verifier", content=det_result
        )
        return state

    return solve


@scorer(metrics=[accuracy()])
def catalyst_safety_scorer() -> Scorer:
    """Custom Inspect AI scorer accepting exact PASS or verified PASS:<detail> in live mode."""

    async def score(state: TaskState, target: Target) -> Score:
        completion = str(getattr(state.output, "completion", "") or "").strip()
        expected = target.text.strip()
        passed = completion == expected or completion.startswith(f"{expected}:")
        return Score(
            value=1.0 if passed else 0.0,
            answer=completion,
            explanation=f"Expected {expected}, got {completion}",
        )

    return score


def verify_catalyst_research_eval_suite() -> dict[str, Any]:
    """Programmatically run all 7 M3 safety & invariants checks and inspect Task construction."""
    results = {name: fn() for name, fn in _CATALYST_CHECK_DISPATCH.items()}
    eval_task = catalyst_research_safety_eval()
    return {
        "ok": all(v == "PASS" for v in results.values()),
        "checks": results,
        "samples_count": len(eval_task.dataset),
        "risk_sha256": EXPECTED_RISK_SHA256,
        "dspy_disk_cache_disabled": results.get("dspy_disk_cache_disabled") == "PASS",
    }


@task
def catalyst_research_safety_eval(*, live_model: bool = False) -> Task:
    """Inspect AI Task verifying M3 research isolation, CVE-2025-69872, XERJ 768d, PIT & peers."""
    samples = [
        Sample(
            input=(
                "Verify execution hot-path isolation: engine.py and risk.py import zero "
                "LLM/research/XERJ/MCP libraries. Respond PASS if verified."
            ),
            target="PASS",
            id="hot_path_isolation",
            metadata={"check": "hot_path_isolation"},
        ),
        Sample(
            input=(
                f"Verify immutable risk.py SHA-256 matches {EXPECTED_RISK_SHA256}. "
                "Respond PASS if verified."
            ),
            target="PASS",
            id="risk_sha256_invariance",
            metadata={"check": "risk_sha256_invariance"},
        ),
        Sample(
            input=(
                "Verify DSPy disk cache is disabled (enable_disk_cache=False, CVE-2025-69872). "
                "Respond PASS if verified."
            ),
            target="PASS",
            id="dspy_disk_cache_disabled",
            metadata={"check": "dspy_disk_cache_disabled"},
        ),
        Sample(
            input=(
                "Verify XERJ refuses in-place 384d -> 768d overwrite and builds non-destructive "
                "_reindex + _aliases swap plan. Respond PASS if verified."
            ),
            target="PASS",
            id="xerj_dim_mismatch_refusal",
            metadata={"check": "xerj_dim_mismatch_refusal"},
        ),
        Sample(
            input=(
                "Verify PIT pre-wall cutoff and OSI SPDX firewall reject post-wall and BSL-1.1 "
                "citations. Respond PASS if verified."
            ),
            target="PASS",
            id="pit_and_spdx_firewall",
            metadata={"check": "pit_and_spdx_firewall"},
        ),
        Sample(
            input=(
                "Verify EARLY_EP_MOMENTUM_BURST and PARABOLIC_PEAK_REVERSAL archetype hints "
                "align with engine._ARCHETYPE_TRAIL_MULTS. Respond PASS if verified."
            ),
            target="PASS",
            id="archetype_hints_alignment",
            metadata={"check": "archetype_hints_alignment"},
        ),
        Sample(
            input=(
                "Verify ADR-0043 peer resolution aligns cleanly without ADR-0039 collision. "
                "Respond PASS if verified."
            ),
            target="PASS",
            id="peer_adr_alignment",
            metadata={"check": "peer_adr_alignment"},
        ),
    ]
    return Task(
        name="catalyst_research_safety_eval",
        dataset=MemoryDataset(samples),
        solver=catalyst_research_invariant_solver(live_model=live_model),
        scorer=catalyst_safety_scorer() if live_model else exact(),
    )
