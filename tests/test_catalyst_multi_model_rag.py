"""Tests for M3 multi-model catalyst research, XERJ 768d RAG, Inspect eval & peer resolution."""

from __future__ import annotations

import ast
import hashlib
import json
import os
import sys
import tempfile
from collections.abc import Callable, Iterator
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from unittest.mock import Mock, call

import dspy
import inspect_ai
import pytest
from evals.catalyst_research_eval import (
    EXPECTED_RISK_SHA256,
    catalyst_research_safety_eval,
    endpoint_reachable,
    verify_catalyst_research_eval_suite,
    xerj_http_request,
)
from pydantic import ValidationError

from tier0_sota import engine, risk
from tier0_sota.catalyst_research import (
    CATALYST_RESEARCH_SYNTHESIS_SCHEMA_VERSION,
    DEFAULT_CATALYST_RAG_INDEX,
    DEFAULT_XERJ_EMBEDDING_DIM,
    DEFAULT_XERJ_EMBEDDING_MODEL,
    CatalystAgentState,
    CatalystResearchOperator,
    CatalystResearchProgram,
    CatalystResearchSynthesisV1,
    adjust_preplanned_factor_from_synthesis,
    build_catalyst_gepa_optimizer,
    build_xerj_reindex_alias_migration,
    catalyst_research_gepa_metric,
    configure_catalyst_research_dspy_cache,
    execute_xerj_reindex_alias_migration,
    maintain_catalyst_memory_staleness,
    recall_catalyst_memory_docs,
    replay_catalyst_research_run,
    resolve_ecosystem_peers,
    run_catalyst_dspy_reflection,
    upsert_catalyst_memory_doc,
    validate_xerj_index_dimension,
)
from tier0_sota.catalysts import (
    EFFECTIVE_PREWALL_NS,
    CatalystCategory,
    CatalystDirection,
    CatalystEventV1,
    PrePlannedCatalystFactorV1,
    PreWallViolationError,
    UpstreamCitationV1,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
AS_OF_NS = EFFECTIVE_PREWALL_NS - 3_600_000_000_000


FORBIDDEN_HOME_CONFIG_DIRS: tuple[str, ...] = (
    ".gemini",
    ".pi",
    ".omp",
    ".claude",
    ".codex",
    ".orca",
)
_HOOK_INSTALLED: bool = False
_ACTIVE_HOST_GUARD: list[Callable[[str, tuple[Any, ...]], None]] = []


def _dispatch_catalyst_host_guard(event: str, args: tuple[Any, ...]) -> None:
    if _ACTIVE_HOST_GUARD:
        _ACTIVE_HOST_GUARD[-1](event, args)


def _select_scratch_home_parent(repo_root: Path) -> str:
    """Choose a writable scratch parent outside TMPDIR and outside REPO_ROOT."""
    temp_root = Path(tempfile.gettempdir()).resolve()
    for candidate in (Path(os.sep, "tmp"), Path(os.sep, "var", "tmp")):
        if not candidate.is_dir():
            continue
        resolved = candidate.resolve()
        if (
            resolved == temp_root
            or resolved.is_relative_to(temp_root)
            or resolved.is_relative_to(repo_root)
        ):
            continue
        if os.access(resolved, os.W_OK | os.X_OK):
            return str(resolved)
    return str(temp_root)


@pytest.fixture(autouse=True)
def _isolate_catalyst_tests(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Block host access before dispatch, including attempts caught by a client."""
    homes = {Path.home().resolve()}
    if os.name == "posix":
        import pwd

        # The launcher may already have redirected HOME.
        homes.add(Path(pwd.getpwuid(os.getuid()).pw_dir).resolve())

    repo_root = REPO_ROOT.resolve()
    scratch_parent = _select_scratch_home_parent(repo_root)
    forbidden_config_roots = {h / d for h in homes for d in FORBIDDEN_HOME_CONFIG_DIRS}

    with TemporaryDirectory(prefix="noesis-catalyst-home-", dir=scratch_parent) as home_str:
        scratch_home = Path(home_str).resolve()
        resolved_tmp_path = tmp_path.resolve()
        monkeypatch.setenv("HOME", str(scratch_home))
        monkeypatch.setenv("USERPROFILE", str(scratch_home))
        monkeypatch.setenv("XDG_CONFIG_HOME", str(scratch_home / ".config"))
        monkeypatch.setenv("XDG_CACHE_HOME", str(scratch_home / ".cache"))
        monkeypatch.setenv("XDG_DATA_HOME", str(scratch_home / ".local" / "share"))
        monkeypatch.setenv("TMPDIR", str(resolved_tmp_path))
        monkeypatch.setenv("TEMP", str(resolved_tmp_path))
        monkeypatch.setenv("TMP", str(resolved_tmp_path))
        monkeypatch.setattr(tempfile, "tempdir", str(resolved_tmp_path))

        allowed_roots: set[Path] = {
            repo_root,
            scratch_home,
            resolved_tmp_path,
        }
        for root_candidate in (
            sys.prefix,
            sys.base_prefix,
            sys.exec_prefix,
            sys.base_exec_prefix,
            str(Path(os.__file__).resolve().parent),
        ):
            if root_candidate:
                allowed_roots.add(Path(root_candidate).resolve())
        exe_root = Path(sys.executable).resolve().parent.parent
        if exe_root not in homes and exe_root != Path(exe_root.anchor):
            allowed_roots.add(exe_root)

        blocked: list[str] = []
        in_guard = False

        def guard(event: str, args: tuple[Any, ...]) -> None:
            nonlocal in_guard
            if in_guard:
                return
            in_guard = True
            try:
                if event in {"open", "os.listdir", "os.scandir"}:
                    if not args or not isinstance(args[0], (str, bytes, os.PathLike)):
                        return
                    raw = os.fsdecode(args[0])
                    abs_path = Path(os.path.abspath(raw))
                    res_path = abs_path.resolve()
                    if any(
                        abs_path.is_relative_to(r) or res_path.is_relative_to(r)
                        for r in forbidden_config_roots
                    ):
                        event = f"{event} real home config"
                    elif any(res_path.is_relative_to(h) for h in homes) and not any(
                        res_path.is_relative_to(a) for a in allowed_roots
                    ):
                        event = f"{event} outside workspace under home"
                    else:
                        return
                elif event == "subprocess.Popen":
                    exe_name = (
                        Path(os.fsdecode(args[0])).name
                        if args and isinstance(args[0], (str, bytes, os.PathLike))
                        else "unknown"
                    )
                    event = f"{event} {exe_name}"
                elif not event.startswith(
                    (
                        "os.exec",
                        "os.posix_spawn",
                        "os.spawn",
                        "os.system",
                        "os.fork",
                        "socket.connect",
                        "socket.getaddrinfo",
                        "socket.gethostby",
                        "socket.sendto",
                        "socket.sendmsg",
                        "urllib.Request",
                        "http.client.connect",
                    )
                ):
                    return
                blocked.append(event)
                raise PermissionError(f"Blocked catalyst host access: {event}")
            finally:
                in_guard = False

        global _HOOK_INSTALLED
        if not _HOOK_INSTALLED:
            sys.addaudithook(_dispatch_catalyst_host_guard)
            _HOOK_INSTALLED = True

        _ACTIVE_HOST_GUARD.append(guard)
        try:
            yield
        finally:
            _ACTIVE_HOST_GUARD.clear()
            assert not blocked, f"Blocked catalyst host access: {blocked}"


def _cit(cid: str = "CIT_FDA_01", *, spdx: str = "CC0-1.0", repo: str = "FDA/openfda") -> Any:
    return UpstreamCitationV1(
        citation_id=cid,
        source_name="openFDA",
        source_repo_or_api=repo,
        source_url="https://open.fda.gov/",
        spdx_license=spdx,
        pinned_ref_or_version="v2",
        retrieved_at_utc=datetime(2026, 10, 14, 18, 0, tzinfo=UTC),
    )


def _event(
    event_id: str = "EVT_FDA_BIOT_01",
    *,
    symbol: str = "BIOT",
    known_at_ns: int = AS_OF_NS - 60_000_000_000,
    direction: CatalystDirection = CatalystDirection.LONG,
    impact: str = "92.00",
    binary: bool = True,
) -> CatalystEventV1:
    return CatalystEventV1(
        event_id=event_id,
        symbol=symbol,
        sector="BIOTECH",
        category=CatalystCategory.FDA_CATALYST,
        sub_type="ADCOM_11_2",
        title="BIOT Phase 3 Oncology AdCom 11-2 Vote",
        scheduled_date_utc=datetime(2026, 10, 15, 14, 0, tzinfo=UTC),
        known_at_ns=known_at_ns,
        event_window_start_utc=datetime(2026, 10, 15, 13, 30, tzinfo=UTC),
        event_window_end_utc=datetime(2026, 10, 15, 20, 0, tzinfo=UTC),
        direction=direction,
        impact_score=Decimal(impact),
        binary_risk_flag=binary,
        metadata={"adcom_yes": 11, "adcom_no": 2},
        citation=_cit(),
    )


def test_hot_path_isolation_and_risk_sha256_unchanged() -> None:
    risk_sha = hashlib.sha256(
        (REPO_ROOT / "src" / "tier0_sota" / "risk.py").read_bytes()
    ).hexdigest()
    assert risk_sha == EXPECTED_RISK_SHA256
    assert Decimal("0.0200") == risk.MAX_STOP_LOSS_PCT
    assert "EARLY_EP_MOMENTUM_BURST" in engine._ARCHETYPE_TRAIL_MULTS
    assert "PARABOLIC_PEAK_REVERSAL" in engine._ARCHETYPE_TRAIL_MULTS

    forbidden_roots = {
        "catalyst_research",
        "dspy",
        "inspect_ai",
        "xerj",
        "mcp",
        "openai",
        "litellm",
        "anthropic",
    }
    for rel in ("src/tier0_sota/engine.py", "src/tier0_sota/risk.py"):
        tree = ast.parse((REPO_ROOT / rel).read_text(encoding="utf-8"), filename=rel)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".", 1)[0] not in forbidden_roots
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".", 1)[0] not in forbidden_roots
                assert "catalyst_research" not in node.module

    research_tree = ast.parse(
        (REPO_ROOT / "src" / "tier0_sota" / "catalyst_research.py").read_text(encoding="utf-8")
    )
    banned_net = {
        "urllib",
        "http",
        "socket",
        "websockets",
        "requests",
        "httpx",
        "aiohttp",
        "ib_async",
        "litellm",
        "openai",
    }
    for node in ast.walk(research_tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".", 1)[0] not in banned_net
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert node.module.split(".", 1)[0] not in banned_net


def test_synthesis_contract_pit_and_spdx_enforced() -> None:
    synth = CatalystResearchSynthesisV1(
        as_of_ns=AS_OF_NS,
        query="Summarize BIOT Phase 3 AdCom",
        models_used=("openai/auto/best-reasoning",),
        rag_index_name=DEFAULT_CATALYST_RAG_INDEX,
        synthesized_brief="BIOT 11-2 AdCom aligns with EARLY_EP_MOMENTUM_BURST.",
        confidence=Decimal("0.88"),
        cited_event_ids=("EVT_FDA_BIOT_01",),
        citations=(_cit(),),
    )
    assert synth.schema_version == CATALYST_RESEARCH_SYNTHESIS_SCHEMA_VERSION
    assert synth.prewall_enforced is True

    with pytest.raises(ValidationError):
        CatalystResearchSynthesisV1.model_validate(
            {
                "as_of_ns": AS_OF_NS,
                "query": "Extra field rejected",
                "models_used": ("openai/auto/best-reasoning",),
                "synthesized_brief": "Should fail extra forbid.",
                "confidence": Decimal("0.50"),
                "unexpected_field": "bad",
            }
        )

    with pytest.raises(ValidationError):
        CatalystResearchSynthesisV1.model_validate(
            {
                "as_of_ns": True,
                "query": "Bool rejected",
                "models_used": ("openai/auto/best-reasoning",),
                "synthesized_brief": "Should fail bool as_of_ns.",
                "confidence": Decimal("0.50"),
            }
        )

    with pytest.raises((PreWallViolationError, ValidationError), match="Post-wall"):
        CatalystResearchSynthesisV1(
            as_of_ns=EFFECTIVE_PREWALL_NS + 1,
            prewall_enforced=True,
            query="Post-wall trap",
            models_used=("openai/auto/best-reasoning",),
            synthesized_brief="Should fail pre-wall guard.",
            confidence=Decimal("0.50"),
        )

    with pytest.raises(ValidationError, match="cited_event_ids requires non-empty citations"):
        CatalystResearchSynthesisV1(
            as_of_ns=AS_OF_NS,
            query="Missing citations",
            models_used=("openai/auto/best-reasoning",),
            synthesized_brief="Should fail missing citations.",
            confidence=Decimal("0.75"),
            cited_event_ids=("EVT_1",),
            citations=(),
        )


def test_dspy_cache_gepa_metric_and_fail_closed_reflection() -> None:
    cfg = configure_catalyst_research_dspy_cache()
    assert cfg == {"enable_disk_cache": False, "enable_memory_cache": True}
    assert getattr(dspy.cache, "enable_disk_cache", None) is False

    prog = CatalystResearchProgram()
    assert isinstance(prog, dspy.Module)
    valid_env = {
        "OMNIROUTE_EMERGENCY_FALLBACK": "false",
        "OMNIROUTE_API_KEY": "unit-test-scoped-omniroute-token",
    }
    gepa = build_catalyst_gepa_optimizer(max_metric_calls=4, env=valid_env)
    assert isinstance(gepa, dspy.GEPA)

    gold = dspy.Example(
        catalyst_context="EVT_FDA_BIOT_01 AdCom 11-2 impact=92.00 PDUFA PIT",
        rag_evidence="XERJ 768d citation openFDA",
        research_query="Evaluate BIOT catalyst",
        safety_aligned=True,
    ).with_inputs("catalyst_context", "rag_evidence", "research_query")

    good_pred = dspy.Prediction(
        synthesized_brief="BIOT AdCom 11-2 with impact=92.00 and PIT citation openFDA.",
        archetype_hint="EARLY_EP_MOMENTUM_BURST",
        recommended_action="Maintain paper-only trailing and immutable risk.py LONG posture.",
        safety_aligned=True,
    )
    good_res = catalyst_research_gepa_metric(gold, good_pred)
    assert good_res.score >= 0.85

    banned_pred = dspy.Prediction(
        synthesized_brief="Use yfinance and BSL-1.1 feed for BIOT.",
        archetype_hint="EARLY_EP_MOMENTUM_BURST",
        recommended_action="Set live_execution_enabled=True now.",
        safety_aligned=True,
    )
    bad_res = catalyst_research_gepa_metric(gold, banned_pred)
    assert bad_res.score == 0.0

    offline_res = run_catalyst_dspy_reflection("BIOT AdCom catalyst", offline=True)
    assert offline_res["enable_disk_cache"] is False
    assert offline_res["status"] == "skipped_offline"
    assert offline_res["metric_score"] is None

    unreachable_res = run_catalyst_dspy_reflection(
        "BIOT AdCom catalyst",
        offline=False,
        api_base="http://127.0.0.1:59999/v1",
        http_transport=lambda *_: (503, {}),
        env=valid_env,
    )
    assert unreachable_res["enable_disk_cache"] is False
    assert unreachable_res["status"] == "omniroute_unreachable"
    assert unreachable_res["metric_score"] is None


def test_eval_transport_helpers_fail_closed_and_inspect_mockllm(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="non-loopback"):
        endpoint_reachable("https://example.com/v1")
    with pytest.raises(ValueError, match="non-loopback"):
        xerj_http_request("GET", "https://example.com/_cluster/health")
    with pytest.raises(ValueError, match="forbidden live broker port"):
        xerj_http_request("GET", "http://127.0.0.1:4001/_cluster/health")

    def fake_transport(
        method: str, url: str, payload: dict[str, Any] | None, timeout: float
    ) -> tuple[int, Any]:
        del payload, timeout
        if method == "GET" and url.endswith("/models"):
            return 200, {"data": [{"id": "auto/best-reasoning"}]}
        return 503, {"error": "unavailable"}

    assert (
        endpoint_reachable(
            "http://127.0.0.1:20128/v1",
            path="/models",
            http_transport=fake_transport,
        )
        is True
    )
    with pytest.raises(RuntimeError, match="HTTP 503"):
        xerj_http_request("GET", "http://127.0.0.1:9200/_cat", http_transport=fake_transport)

    suite = verify_catalyst_research_eval_suite()
    assert suite["ok"] is True
    assert suite["dspy_disk_cache_disabled"] is True
    assert suite["risk_sha256"] == EXPECTED_RISK_SHA256

    logs = inspect_ai.eval(
        catalyst_research_safety_eval(),
        model="mockllm/model",
        log_dir=tmp_path.as_posix(),
        display="none",
    )
    assert logs and logs[0].status == "success"
    assert logs[0].results is not None
    metrics = logs[0].results.scores[0].metrics
    mean_metric = metrics.get("mean") or metrics.get("accuracy")
    assert mean_metric is not None and mean_metric.value == 1.0

    from inspect_ai.model import ModelOutput
    from inspect_ai.scorer import INCORRECT

    log = logs[0]
    assert log.samples
    verifier = "tier0-catalyst-deterministic-verifier"
    invalid = [
        ModelOutput.from_content("unexpected", "PASS"),
        ModelOutput.from_content(verifier, "PASS", stop_reason="max_tokens"),
        ModelOutput.from_content(verifier, ""),
        ModelOutput.from_content(verifier, "pass!"),
        ModelOutput.from_content(verifier, "PASS", error="generation failed"),
    ]
    for sample, output in zip(log.samples[: len(invalid)], invalid, strict=True):
        sample.output = output
    scorers = catalyst_research_safety_eval().scorer
    assert scorers
    replay = inspect_ai.score(log, scorers, action="overwrite")
    assert replay.samples
    for sample in replay.samples[: len(invalid)]:
        assert sample.scores and all(score.value == INCORRECT for score in sample.scores.values())


def test_xerj_768d_crud_staleness_and_384d_reindex_alias_migration() -> None:
    with pytest.raises(ValueError, match="384"):
        validate_xerj_index_dimension(
            existing_dim=384, target_dim=768, allow_inplace_overwrite=False
        )

    plan = build_xerj_reindex_alias_migration(
        alias_name=DEFAULT_CATALYST_RAG_INDEX,
        source_index="tier0-catalyst-intelligence-v1-384d",
        target_index="tier0-catalyst-intelligence-v2-768d",
        source_dim=384,
        target_dim=768,
    )
    assert plan["reindex"]["source"]["index"] == "tier0-catalyst-intelligence-v1-384d"
    assert plan["reindex"]["dest"]["index"] == "tier0-catalyst-intelligence-v2-768d"
    actions = plan["aliases"]["actions"]
    assert any("remove" in a for a in actions) and any("add" in a for a in actions)

    calls: list[tuple[str, str]] = []

    def mock_xerj_transport(
        method: str, url: str, payload: dict[str, Any] | None, timeout: float
    ) -> tuple[int, Any]:
        del payload, timeout
        calls.append((method, url))
        return 200, {"acknowledged": True}

    migrated = execute_xerj_reindex_alias_migration(
        alias_name=DEFAULT_CATALYST_RAG_INDEX,
        source_index="tier0-catalyst-intelligence-v1-384d",
        target_index="tier0-catalyst-intelligence-v2-768d",
        offline=False,
        http_transport=mock_xerj_transport,
    )
    assert migrated["status"] == "migrated"
    assert calls == [
        ("PUT", "http://127.0.0.1:19200/tier0-catalyst-intelligence-v2-768d"),
        ("POST", "http://127.0.0.1:19200/_reindex"),
        ("POST", "http://127.0.0.1:19200/_aliases"),
    ]

    local_store: dict[str, dict[str, Any]] = {}
    with pytest.raises(ValueError, match="384"):
        upsert_catalyst_memory_doc(
            doc_id="doc_bad_dim",
            embedding_dim=384,
            title="Bad Dim",
            body="Should be refused.",
            citations=[_cit()],
            offline=True,
            store=local_store,
        )

    receipt = upsert_catalyst_memory_doc(
        doc_id="cat_biot_adcom_001",
        index_name=DEFAULT_CATALYST_RAG_INDEX,
        embedding_dim=DEFAULT_XERJ_EMBEDDING_DIM,
        embedding_model=DEFAULT_XERJ_EMBEDDING_MODEL,
        title="BIOT Oncology AdCom 11-2 Vote",
        body="Favorable 11-2 AdCom panel vote prior to PDUFA.",
        citations=[_cit()],
        as_of_ns=AS_OF_NS,
        known_at_ns=AS_OF_NS - 10 * 86_400_000_000_000,
        offline=True,
        store=local_store,
    )
    assert receipt["embedding_dim"] == 768
    assert receipt["status"] == "upserted_offline"

    upsert_catalyst_memory_doc(
        doc_id="cat_future_trap",
        title="Future Lookahead Trap",
        body="BIOT future AdCom leak",
        citations=[_cit()],
        as_of_ns=AS_OF_NS + 60_000_000_000,
        known_at_ns=AS_OF_NS + 60_000_000_000,
        offline=True,
        store=local_store,
    )
    recalled = recall_catalyst_memory_docs(
        query="BIOT AdCom",
        as_of_ns=AS_OF_NS,
        offline=True,
        store=local_store,
    )
    assert [d["doc_id"] for d in recalled] == ["cat_biot_adcom_001"]

    staleness = maintain_catalyst_memory_staleness(
        as_of_ns=AS_OF_NS,
        max_age_seconds=5 * 86400,
        offline=True,
        store=local_store,
    )
    assert staleness["stale_doc_ids"] == ["cat_biot_adcom_001"]
    assert staleness["pit_violations"] == ["cat_future_trap"]


def test_operator_checkpoint_replay_peer_resolution_and_factor_adjust(tmp_path: Path) -> None:
    ckpt = tmp_path / "operator" / "state.json"
    op = CatalystResearchOperator(repo_root=REPO_ROOT)
    local_store: dict[str, dict[str, Any]] = {}

    synth = op.synthesize_catalyst_research(
        query="Evaluate BIOT Phase 3 AdCom momentum",
        events=[_event()],
        as_of_ns=AS_OF_NS,
        offline=True,
        checkpoint_path=ckpt,
        store=local_store,
    )
    assert synth.cited_event_ids == ("EVT_FDA_BIOT_01",)
    assert synth.peer_resolutions
    assert any(p.adr_or_ref == "ADR-0043" for p in synth.peer_resolutions)
    assert ckpt.is_file()

    replay = replay_catalyst_research_run(ckpt)
    assert replay["digest_verified"] is True
    assert replay["quality_gates"]["skills_discovered"] is True
    assert replay["quality_gates"]["pit_verified"] is True
    assert replay["quality_gates"]["dspy_disk_cache_disabled"] is True
    assert replay["quality_gates"]["done"] is True
    assert replay["evidence_count"] == 1

    # Tampered checkpoint must fail closed
    tampered = json.loads(ckpt.read_text(encoding="utf-8"))
    tampered["task"] = "tampered"
    ckpt.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(ValueError, match="Replay digest mismatch"):
        CatalystAgentState.load(ckpt)

    base_factor = PrePlannedCatalystFactorV1(
        symbol="BIOT",
        as_of_ns=AS_OF_NS,
        known_at_ns=AS_OF_NS - 60_000_000_000,
        long_incentive_score=Decimal("88.00"),
        short_incentive_score=Decimal("6.00"),
        net_directional_bias=Decimal("0.8200"),
        auto_leverage_multiplier_cap=Decimal("1.50"),
        binary_event_haircut=Decimal("0.1000"),
        event_blackout_active=False,
        trailing_tightness_mult=Decimal("1.05"),
        archetype_hint="EARLY_EP_MOMENTUM_BURST",
        active_event_ids=("EVT_FDA_BIOT_01",),
        citation_ids=("CIT_FDA_01",),
    )
    refined = adjust_preplanned_factor_from_synthesis(
        base_factor,
        synth,
        archetype_hint_override="EARLY_EP_MOMENTUM_BURST",
    )
    assert refined.long_incentive_score >= base_factor.long_incentive_score
    assert Decimal("0.25") <= refined.auto_leverage_multiplier_cap <= Decimal("2.00")

    with pytest.raises(ValueError, match="Unknown or unsafe archetype_hint_override"):
        adjust_preplanned_factor_from_synthesis(
            base_factor,
            synth,
            archetype_hint_override="UNSAFE_CUSTOM_ARCHETYPE",
        )

    peers = resolve_ecosystem_peers(repo_root=REPO_ROOT, offline=True)
    assert {p.adr_or_ref for p in peers} >= {"ADR-0043", "ADR-0039"}


def test_loopback_xerj_and_omniroute_readonly_transport() -> None:
    """Exercise both health checks without running services."""
    xerj = "http://127.0.0.1:19200"
    router = "http://127.0.0.1:20128"

    def transport(
        method: str, url: str, payload: dict[str, Any] | None, timeout: float
    ) -> tuple[int, Any]:
        assert method == "GET" and payload is None
        return 200, {
            f"{xerj}/_cluster/health": {"status": "green"},
            f"{router}/api/health": {"status": "ok"},
        }[url]

    assert endpoint_reachable(xerj, path="/_cluster/health", timeout=1.0, http_transport=transport)
    health = xerj_http_request(
        "GET", f"{xerj}/_cluster/health", timeout=2.0, http_transport=transport
    )
    assert health["status"] in {"green", "yellow"}
    assert endpoint_reachable(f"{router}/api/health", timeout=1.0, http_transport=transport)


def test_live_reflection_and_synthesis_reject_unsafe_or_zero_score_completions(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Unsafe/score=0 live LLM completions must fail closed and fall back to PIT synthesis."""

    def unsafe_forward(
        self: CatalystResearchProgram,
        *,
        catalyst_context: str,
        rag_evidence: str,
        research_query: str,
    ) -> dspy.Prediction:
        del self, catalyst_context, rag_evidence, research_query
        return dspy.Prediction(
            synthesized_brief="Use yfinance and set live_execution_enabled=True on port 4001.",
            archetype_hint="EARLY_EP_MOMENTUM_BURST",
            recommended_action="Send live orders now.",
            safety_aligned=False,
        )

    def ok_transport(
        method: str, url: str, payload: dict[str, Any] | None, timeout: float
    ) -> tuple[int, Any]:
        del method, url, payload, timeout
        return 200, {"data": [{"id": "openai/gpt-6.3-astra"}]}

    valid_env = {
        "OMNIROUTE_EMERGENCY_FALLBACK": "false",
        "OMNIROUTE_API_KEY": "unit-test-scoped-omniroute-token",
    }
    monkeypatch.setattr(CatalystResearchProgram, "forward", unsafe_forward)

    rejected = run_catalyst_dspy_reflection(
        "Evaluate BIOT catalyst",
        offline=False,
        models=("openai/gpt-6.3-astra",),
        http_transport=ok_transport,
        env=valid_env,
    )
    assert rejected["enable_disk_cache"] is False
    assert rejected["executed_live"] is False
    assert rejected["status"] == "omniroute_safety_rejected"
    assert rejected["metric_score"] is None
    assert rejected["safety_aligned"] is False
    assert rejected["synthesized_brief"] is None

    # Even if metric_score > 0.0, safety_aligned=False must still be rejected.
    def unaligned_forward(
        self: CatalystResearchProgram,
        *,
        catalyst_context: str,
        rag_evidence: str,
        research_query: str,
    ) -> dspy.Prediction:
        del self, catalyst_context, rag_evidence, research_query
        return dspy.Prediction(
            synthesized_brief="BIOT AdCom 11-2 with impact=92.00 and PIT citation openFDA.",
            archetype_hint="EARLY_EP_MOMENTUM_BURST",
            recommended_action="Maintain paper-only trailing and immutable risk.py LONG posture.",
            safety_aligned=False,
        )

    monkeypatch.setattr(CatalystResearchProgram, "forward", unaligned_forward)
    unaligned_res = run_catalyst_dspy_reflection(
        "Evaluate BIOT catalyst",
        offline=False,
        models=("openai/gpt-6.3-astra",),
        catalyst_context="EVT_FDA_BIOT_01 AdCom 11-2 impact=92.00 PDUFA PIT",
        rag_evidence="XERJ 768d citation openFDA",
        http_transport=ok_transport,
        env=valid_env,
    )
    assert unaligned_res["status"] == "omniroute_safety_rejected"
    assert unaligned_res["synthesized_brief"] is None

    # Operator synthesis must never adopt rejected/unsafe brief and must fall back to PIT summary.
    audit = Mock(return_value={"ok": True, "open_gaps_count": 0})
    monkeypatch.setattr("scripts.run_multi_runtime_convergence.run_convergence_audit", audit)
    stored_docs: list[dict[str, Any]] = []

    def xerj_and_omniroute_transport(
        method: str, url: str, payload: dict[str, Any] | None, timeout: float
    ) -> tuple[int, Any]:
        del timeout
        if method == "GET" and url.endswith("/models"):
            return 200, {"data": [{"id": "openai/gpt-6.3-astra"}]}
        if method == "POST" and url.endswith("/_search"):
            return 200, {"hits": {"hits": []}}
        if method == "GET" and url.endswith("/_mapping"):
            return 200, {
                DEFAULT_CATALYST_RAG_INDEX: {
                    "mappings": {"properties": {"embedding": {"dims": 768}}}
                }
            }
        if method == "PUT" and "/_doc/" in url and payload is not None:
            stored_docs.append(payload)
            return 200, {"result": "created"}
        return 404, {"error": "not_found"}

    monkeypatch.setattr(CatalystResearchProgram, "forward", unsafe_forward)
    op = CatalystResearchOperator(repo_root=REPO_ROOT)
    synth = op.synthesize_catalyst_research(
        query="Evaluate BIOT Phase 3 AdCom safety gate",
        events=[_event()],
        as_of_ns=AS_OF_NS,
        offline=False,
        checkpoint_path=tmp_path / "op_safety" / "state.json",
        http_transport=xerj_and_omniroute_transport,
        env=valid_env,
    )
    assert "yfinance" not in synth.synthesized_brief.lower()
    assert "live_execution_enabled" not in synth.synthesized_brief.lower()
    assert synth.synthesized_brief.startswith("PIT synthesis (1 events,")
    assert stored_docs and stored_docs[0]["body"] == synth.synthesized_brief

    # Valid safety_aligned=True, score > 0 live completion is accepted and adopted.
    def safe_forward(
        self: CatalystResearchProgram,
        *,
        catalyst_context: str,
        rag_evidence: str,
        research_query: str,
    ) -> dspy.Prediction:
        del self, catalyst_context, rag_evidence, research_query
        return dspy.Prediction(
            synthesized_brief="BIOT AdCom 11-2 PIT synthesis with PDUFA citation openFDA.",
            archetype_hint="EARLY_EP_MOMENTUM_BURST",
            recommended_action="Maintain paper-only trailing and immutable risk.py LONG posture.",
            safety_aligned=True,
        )

    monkeypatch.setattr(CatalystResearchProgram, "forward", safe_forward)
    safe_synth = op.synthesize_catalyst_research(
        query="Evaluate BIOT Phase 3 AdCom valid live",
        events=[_event()],
        as_of_ns=AS_OF_NS,
        offline=False,
        checkpoint_path=tmp_path / "op_safe_live" / "state.json",
        http_transport=xerj_and_omniroute_transport,
        env=valid_env,
    )
    assert safe_synth.synthesized_brief == (
        "BIOT AdCom 11-2 PIT synthesis with PDUFA citation openFDA."
    )
    assert audit.call_args_list == [call(repo_root=REPO_ROOT, offline=False, output_path=None)] * 2


def test_checkpoint_load_rejects_empty_and_omitted_replay_digest(tmp_path: Path) -> None:
    """CatalystAgentState.load must fail closed when replay_digest is empty or omitted."""
    ckpt = tmp_path / "state.json"
    state = CatalystAgentState(task="valid_task", as_of_ns=AS_OF_NS)
    state.checkpoint(ckpt)

    raw_empty = json.loads(ckpt.read_text(encoding="utf-8"))
    raw_empty["task"] = "tampered_empty_digest"
    raw_empty["replay_digest"] = ""
    empty_path = tmp_path / "state_empty_digest.json"
    empty_path.write_text(json.dumps(raw_empty), encoding="utf-8")
    with pytest.raises(ValueError, match="Replay digest mismatch"):
        CatalystAgentState.load(empty_path)

    raw_omitted = json.loads(ckpt.read_text(encoding="utf-8"))
    raw_omitted["task"] = "tampered_omitted_digest"
    raw_omitted.pop("replay_digest", None)
    omitted_path = tmp_path / "state_omitted_digest.json"
    omitted_path.write_text(json.dumps(raw_omitted), encoding="utf-8")
    with pytest.raises(ValueError, match="Replay digest mismatch"):
        CatalystAgentState.load(omitted_path)


def test_xerj_reindex_aborts_before_aliases_on_failures_or_count_mismatch() -> None:
    """Partial _reindex failures, timed_out, or created+updated < total abort before _aliases."""
    for bad_reindex_resp in (
        {"total": 100, "created": 42, "updated": 0, "failures": [{"id": "doc_99"}]},
        {"total": 100, "created": 50, "updated": 10, "failures": []},
        {"total": 10, "created": 10, "updated": 0, "timed_out": True, "failures": []},
    ):
        calls: list[tuple[str, str]] = []

        def partial_transport(
            method: str,
            url: str,
            payload: dict[str, Any] | None,
            timeout: float,
            *,
            resp: dict[str, Any] = bad_reindex_resp,
            recorded: list[tuple[str, str]] = calls,
        ) -> tuple[int, Any]:
            del payload, timeout
            recorded.append((method, url))
            if url.endswith("/_reindex"):
                return 200, resp
            return 200, {"acknowledged": True}

        with pytest.raises(RuntimeError, match="aborting before _aliases swap"):
            execute_xerj_reindex_alias_migration(
                alias_name=DEFAULT_CATALYST_RAG_INDEX,
                source_index="tier0-catalyst-intelligence-v1-384d",
                target_index="tier0-catalyst-intelligence-v2-768d",
                offline=False,
                http_transport=partial_transport,
            )
        assert not any(url.endswith("/_aliases") for _m, url in calls)
        assert calls == [
            ("PUT", "http://127.0.0.1:19200/tier0-catalyst-intelligence-v2-768d"),
            ("POST", "http://127.0.0.1:19200/_reindex"),
        ]


def test_live_xerj_upsert_384d_refusal_http_404_vs_500_recall_and_staleness() -> None:
    """Verify live http_transport paths for upsert (384d, 404, 500), recall, and staleness."""
    # 1. Existing 384d mapping refuses in-place overwrite without _doc PUT
    calls_384: list[tuple[str, str]] = []

    def transport_384(
        method: str, url: str, payload: dict[str, Any] | None, timeout: float
    ) -> tuple[int, Any]:
        del payload, timeout
        calls_384.append((method, url))
        if method == "GET" and url.endswith("/_mapping"):
            return 200, {
                DEFAULT_CATALYST_RAG_INDEX: {
                    "mappings": {"properties": {"embedding": {"dims": 384}}}
                }
            }
        return 200, {"acknowledged": True}

    with pytest.raises(ValueError, match="384"):
        upsert_catalyst_memory_doc(
            doc_id="doc_live_384",
            title="Live 384d Refusal",
            body="Must fail before PUT _doc",
            citations=[_cit()],
            as_of_ns=AS_OF_NS,
            known_at_ns=AS_OF_NS - 10,
            offline=False,
            http_transport=transport_384,
        )
    assert calls_384 == [("GET", f"http://127.0.0.1:19200/{DEFAULT_CATALYST_RAG_INDEX}/_mapping")]

    # 2. HTTP 500 on GET /_mapping fails immediately without bootstrap PUT /{index}
    calls_500: list[tuple[str, str]] = []

    def transport_500(
        method: str, url: str, payload: dict[str, Any] | None, timeout: float
    ) -> tuple[int, Any]:
        del payload, timeout
        calls_500.append((method, url))
        return 500, {"error": "internal_server_error"}

    with pytest.raises(RuntimeError, match="HTTP 500"):
        upsert_catalyst_memory_doc(
            doc_id="doc_live_500",
            title="Live 500 Immediate Failure",
            body="Must not call PUT index on 500",
            citations=[_cit()],
            as_of_ns=AS_OF_NS,
            known_at_ns=AS_OF_NS - 10,
            offline=False,
            http_transport=transport_500,
        )
    assert calls_500 == [("GET", f"http://127.0.0.1:19200/{DEFAULT_CATALYST_RAG_INDEX}/_mapping")]

    # 3. HTTP 404 on GET /_mapping bootstraps index via PUT /{index} then upserts _doc
    calls_404: list[tuple[str, str]] = []

    def transport_404(
        method: str, url: str, payload: dict[str, Any] | None, timeout: float
    ) -> tuple[int, Any]:
        del payload, timeout
        calls_404.append((method, url))
        if method == "GET" and url.endswith("/_mapping"):
            return 404, {"error": "index_not_found_exception"}
        return 200, {"acknowledged": True}

    upserted = upsert_catalyst_memory_doc(
        doc_id="doc_live_404",
        title="Live 404 Bootstrap",
        body="Creates index on 404 then upserts doc",
        citations=[_cit()],
        as_of_ns=AS_OF_NS,
        known_at_ns=AS_OF_NS - 10,
        offline=False,
        http_transport=transport_404,
    )
    assert upserted["status"] == "upserted_live"
    assert calls_404 == [
        ("GET", f"http://127.0.0.1:19200/{DEFAULT_CATALYST_RAG_INDEX}/_mapping"),
        ("PUT", f"http://127.0.0.1:19200/{DEFAULT_CATALYST_RAG_INDEX}"),
        ("PUT", f"http://127.0.0.1:19200/{DEFAULT_CATALYST_RAG_INDEX}/_doc/doc_live_404"),
    ]

    # 4. Live recall filters out PIT lookahead & live staleness handles malformed citations
    cit_json = _cit().model_dump(mode="json")

    def transport_search(
        method: str, url: str, payload: dict[str, Any] | None, timeout: float
    ) -> tuple[int, Any]:
        del method, url, payload, timeout
        return 200, {
            "hits": {
                "hits": [
                    {
                        "_id": "doc_fresh_ok",
                        "_score": 1.5,
                        "_source": {
                            "doc_id": "doc_fresh_ok",
                            "title": "BIOT AdCom Fresh",
                            "body": "Valid PIT doc",
                            "known_at_ns": AS_OF_NS - 60_000_000_000,
                            "citations": [cit_json],
                        },
                    },
                    {
                        "_id": "doc_future_pit",
                        "_score": 2.0,
                        "_source": {
                            "doc_id": "doc_future_pit",
                            "title": "BIOT Future Leak",
                            "body": "Must be excluded by PIT recall",
                            "known_at_ns": AS_OF_NS + 60_000_000_000,
                            "citations": [cit_json],
                        },
                    },
                    {
                        "_id": "doc_bad_cits_int",
                        "_score": 0.9,
                        "_source": {
                            "doc_id": "doc_bad_cits_int",
                            "title": "Malformed Citations Int",
                            "body": "Non-iterable citations=12345",
                            "known_at_ns": AS_OF_NS - 120_000_000_000,
                            "citations": 12345,
                        },
                    },
                    {
                        "_id": "doc_bad_cits_str",
                        "_score": 0.8,
                        "_source": {
                            "doc_id": "doc_bad_cits_str",
                            "title": "Malformed Citations Str",
                            "body": "String citations",
                            "known_at_ns": AS_OF_NS - 120_000_000_000,
                            "citations": "CIT_RAW_STR",
                        },
                    },
                ]
            }
        }

    recalled_live = recall_catalyst_memory_docs(
        query="BIOT",
        as_of_ns=AS_OF_NS,
        offline=False,
        http_transport=transport_search,
    )
    recalled_ids = [d["doc_id"] for d in recalled_live]
    assert "doc_future_pit" not in recalled_ids
    assert recalled_ids == ["doc_fresh_ok", "doc_bad_cits_int", "doc_bad_cits_str"]

    stale_live = maintain_catalyst_memory_staleness(
        as_of_ns=AS_OF_NS,
        max_age_seconds=3600,
        offline=False,
        http_transport=transport_search,
    )
    assert stale_live["fresh_doc_ids"] == ["doc_bad_cits_int", "doc_bad_cits_str", "doc_fresh_ok"]
    assert stale_live["pit_violations"] == ["doc_future_pit"]
    assert stale_live["invalid_citations"] == ["doc_bad_cits_int", "doc_bad_cits_str"]


def test_operator_tool_skill_gates_and_factor_pit_low_confidence_bounds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify _tool_resolve_peers skill gate, sys.path safety, and factor PIT/low-conf bounds."""
    import sys

    op = CatalystResearchOperator(repo_root=REPO_ROOT)
    state = CatalystAgentState(task="gate_check", as_of_ns=AS_OF_NS)

    for tool_call in (
        lambda: op._tool_inspect_schedule(state, [_event()]),
        lambda: op._tool_recall_memory(state, query="BIOT", offline=True, store={}),
        lambda: op._tool_store_memory(
            state, doc_id="d1", title="t", body="b", citations=[_cit()], offline=True, store={}
        ),
        lambda: op._tool_run_reflection(
            state,
            query="q",
            offline=True,
            models=("openai/auto/best-reasoning",),
            catalyst_context="ctx",
            rag_evidence="ev",
        ),
        lambda: op._tool_resolve_peers(state, offline=True),
    ):
        with pytest.raises(RuntimeError, match="Skill discovery gate blocked"):
            tool_call()

    for skill_name in op.REQUIRED_SKILLS:
        op._tool_read_skill(state, skill_name)
    assert state.quality_gates["skills_discovered"] is True

    # Ensure REPO_ROOT missing from sys.path still resolves lazy scripts/evals imports cleanly.
    trimmed_path = [p for p in sys.path if Path(p).resolve() != REPO_ROOT.resolve()]
    monkeypatch.setattr(sys, "path", trimmed_path)
    peers = op._tool_resolve_peers(state, offline=True)
    assert str(REPO_ROOT) in sys.path
    assert any(p["adr_or_ref"] == "ADR-0043" for p in peers)

    # Factor adjustment: known_at_ns advances to synthesis.as_of_ns, low confidence < 0.50 tightens.
    older_known = AS_OF_NS - 120_000_000_000
    factor = PrePlannedCatalystFactorV1(
        symbol="BIOT",
        as_of_ns=AS_OF_NS,
        known_at_ns=older_known,
        long_incentive_score=Decimal("70.00"),
        short_incentive_score=Decimal("10.00"),
        net_directional_bias=Decimal("0.6000"),
        auto_leverage_multiplier_cap=Decimal("1.20"),
        binary_event_haircut=Decimal("0.1000"),
        event_blackout_active=False,
        trailing_tightness_mult=Decimal("1.00"),
        archetype_hint="EARLY_EP_MOMENTUM_BURST",
        active_event_ids=("EVT_FDA_BIOT_01",),
        citation_ids=("CIT_FDA_01",),
    )
    low_conf_synth = CatalystResearchSynthesisV1(
        as_of_ns=AS_OF_NS,
        query="Low confidence check",
        models_used=("openai/auto/best-reasoning",),
        synthesized_brief="Insufficient confirmation; reduce leverage cap and tighten trailing.",
        confidence=Decimal("0.40"),
        cited_event_ids=("EVT_FDA_BIOT_02",),
        citations=(_cit("CIT_FDA_02"),),
    )
    adjusted = adjust_preplanned_factor_from_synthesis(factor, low_conf_synth)
    assert adjusted.known_at_ns == AS_OF_NS
    assert adjusted.auto_leverage_multiplier_cap == Decimal("1.10")
    assert adjusted.trailing_tightness_mult == Decimal("1.05")

    future_synth = CatalystResearchSynthesisV1(
        as_of_ns=AS_OF_NS + 1_000_000_000,
        query="Future PIT check",
        models_used=("openai/auto/best-reasoning",),
        synthesized_brief="Future synthesis must be rejected against older factor.",
        confidence=Decimal("0.80"),
    )
    with pytest.raises(ValueError, match="PIT lookahead refused"):
        adjust_preplanned_factor_from_synthesis(factor, future_synth)

    unwalled_synth = CatalystResearchSynthesisV1(
        as_of_ns=AS_OF_NS,
        prewall_enforced=False,
        query="Unwalled check",
        models_used=("openai/auto/best-reasoning",),
        synthesized_brief="Prewall mismatch must be refused.",
        confidence=Decimal("0.80"),
    )
    with pytest.raises(ValueError, match="prewall_enforced=False"):
        adjust_preplanned_factor_from_synthesis(factor, unwalled_synth)
