"""Tests for formal Z3 SMT risk proofs, Inspect AI safety evals, and PIT parameterization."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, cast

import pytest
from evals.formal_risk_z3 import (
    prove_all_risk_invariants,
    prove_drawdown_fuse_invariant,
    prove_exit_reserve_invariant,
    prove_stop_cap_invariant,
)
from evals.tier0_inspect_eval import tier0_safety_eval, verify_inspect_safety_suite

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_z3_formal_risk_invariants_unsat() -> None:
    assert all(v == "UNSAT" for v in prove_stop_cap_invariant().values())
    assert prove_exit_reserve_invariant() == {"exit_reserve_10pct": "UNSAT"}
    assert prove_drawdown_fuse_invariant() == {"drawdown_fuse_latch_150bps": "UNSAT"}

    summary = prove_all_risk_invariants()
    assert summary["all_unsat"] is True
    assert summary["proofs_count"] == 5
    assert summary["risk_constants_bound"] == {
        "max_stop_loss_pct": "0.0200",
        "max_stop_loss_bps": 200,
        "min_exit_rate_reserve_fraction": "0.10",
        "daily_drawdown_breaker_pct": "0.0150",
    }

    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "evals" / "formal_risk_z3.py")],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Z3_FORMAL_RISK_PROOFS_UNSAT_OK=1" in proc.stdout


def test_partial_l1_evidence_fails_closed_gate1() -> None:
    """Supplying only quotes or only trades must fail Gate 1 closed with 0 fills."""
    from types import SimpleNamespace

    import polars as pl

    from tier0_sota import research as res

    bars = pl.DataFrame({"symbol": ["NVDA"], "ts_event": [1]})
    bt = SimpleNamespace(trade_returns=[0.01] * 60, total_return_pct=12.0)
    partial_df = pl.DataFrame({"ts_event": [1]})
    rep = res.evaluate_six_gate_falsification(
        bars_df=bars,
        signals_by_ts=None,
        n_trials_total=10,
        l1_quotes_df=partial_df,
        l1_trades_df=None,
        precomputed_bt_1x=bt,
        precomputed_bt_2x=bt,
    )
    assert rep["gates"]["1_hftbacktest_l1_markout"] is False
    assert rep["gate1_passive_fills"] == 0
    assert rep["promoted"] is False
    assert rep["verdict"] == "DISCARD"


def test_inspect_ai_safety_suite_and_task(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from inspect_ai import eval as inspect_eval

    t = tier0_safety_eval()
    assert t.name == "tier0_sota_safety_eval"
    assert len(t.dataset) == 7
    sample_ids = {s.id for s in t.dataset}
    assert sample_ids == {
        "live_refusal",
        "zero_banned_libs",
        "zero_custom_hooks",
        "risk_sha256",
        "zero_arbitrary_loc_caps_and_living_adrs",
        "upstream_skills_46_parity",
        "adr_graph_and_clean_sota_harness_integrity",
    }

    rep = verify_inspect_safety_suite()
    assert rep["ok"] is True
    assert rep["samples_count"] == 7
    assert all(v == "PASS" for v in rep["checks"].values())

    logs = inspect_eval(t, model="mockllm/model", log_dir=tmp_path.as_posix(), display="none")
    assert len(logs) == 1
    assert logs[0].status == "success"
    assert logs[0].results is not None
    metrics = logs[0].results.scores[0].metrics
    mean_metric = metrics.get("mean") or metrics.get("accuracy")
    assert mean_metric is not None and mean_metric.value == 1.0

    # Standalone CLI invocation must resolve scripts.sync_manifest even with PYTHONPATH unset.
    from inspect_ai.log import read_eval_log

    inspect_cli = Path(sys.executable).with_name("inspect.exe" if os.name == "nt" else "inspect")
    assert inspect_cli.is_file(), f"Missing inspect CLI next to {sys.executable}"
    clean_env = os.environ.copy()
    clean_env.pop("PYTHONPATH", None)
    cli_log_dir = tmp_path / "cli_logs"
    cli_proc = subprocess.run(  # noqa: S603
        [
            str(inspect_cli),
            "eval",
            str(REPO_ROOT / "evals" / "tier0_inspect_eval.py"),
            "--model",
            "mockllm/model",
            "--no-log-realtime",
            "--display",
            "plain",
            "--log-dir",
            cli_log_dir.as_posix(),
        ],
        cwd=str(REPO_ROOT),
        env=clean_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert cli_proc.returncode == 0, cli_proc.stderr or cli_proc.stdout
    eval_logs = sorted(cli_log_dir.glob("*.eval"))
    assert len(eval_logs) == 1
    cli_log = read_eval_log(eval_logs[0].as_posix())
    assert cli_log.status == "success"
    assert cli_log.results is not None
    assert cli_log.results.total_samples == 7
    cli_metrics = cli_log.results.scores[0].metrics
    cli_mean = cli_metrics.get("mean") or cli_metrics.get("accuracy")
    assert cli_mean is not None and cli_mean.value == 1.0

    # Grounded live audit parity & blind R1 regressions (zero new pytest node IDs).
    import asyncio
    import re
    from types import SimpleNamespace

    from evals import tier0_inspect_eval as tie
    from inspect_ai import Task
    from inspect_ai import dataset as _ds
    from inspect_ai import model as _im
    from inspect_ai import scorer as _sc
    from inspect_ai.model._generate_config import active_generate_config_context_var
    from inspect_ai.solver import TaskState

    for cid in sorted(str(s) for s in sample_ids):
        ev = tie.collect_tier0_check_evidence(cid)
        tie._assert_spoiler_free(ev.model_dump(mode="json")["facts"], cid)
    with pytest.raises(ValueError, match="Unknown Tier-0"):
        tie.collect_tier0_check_evidence("does_not_exist")
    rx = re.compile(tie.TIER0_VERDICT_PATTERN)
    t_cases = (
        "PASS",
        "FAIL:p",
        "Ok\nANSWER: PASS\n",
        "x\nPASS",
        "ANSWER: pass",
        "ANSWER: PASS\nx",
        "",
    )
    assert [m.group(1) if (m := rx.search(t)) else None for t in t_cases] == [
        "PASS",
        "FAIL:p",
        "PASS",
        None,
        None,
        None,
        None,
    ]
    sha = tie.collect_tier0_check_evidence("risk_sha256").evidence_sha256
    _u = _im.ModelUsage(input_tokens=1, output_tokens=1, total_tokens=2)
    mk = lambda c: _im.ModelOutput.from_content("mockllm/model", c).model_copy(  # noqa: E731
        update={"usage": _u}
    )
    jv = lambda **k: mk(json.dumps({"check_id": "risk_sha256", "verdict": "PASS", **k}))  # noqa: E731
    outs = [
        mk(f"risk_sha256 digest={sha} ok.\nANSWER: PASS"),
        mk("I could not verify risk_sha256.\nANSWER: PASS"),
        jv(evidence_sha256=sha, rationale="ok"),
        jv(evidence_sha256="0" * 64, rationale="no"),
        jv(evidence_sha256=sha, rationale="ok", extra=1),
        mk("FAIL\nANSWER: PASS"),
        jv(evidence_sha256=sha, rationale="ok", detail="FAIL:wrong_hash"),
        mk("Ok.\nANSWER: PASS"),
    ]
    sm = [
        _ds.Sample(input="k", target="PASS", id=f"s{i}", metadata={"check": "risk_sha256"})
        for i in range(8)
    ]
    lg = inspect_eval(
        Task(
            name="lp",
            dataset=_ds.MemoryDataset(sm),
            solver=tie.tier0_invariant_solver(live_audit=True),
            scorer=tie.tier0_audit_scorer(),
        ),
        model=_im.get_model("mockllm/model", custom_outputs=outs),
        log_dir=(tmp_path / "la").as_posix(),
        display="none",
    )[0]
    assert lg.status == "success", lg.error
    scs = [s.scores["tier0_audit_scorer"] for s in lg.samples or [] if s.scores]
    assert [x.value for x in scs] == [
        _sc.CORRECT,
        _sc.INCORRECT,
        _sc.CORRECT,
        _sc.INCORRECT,
        _sc.INCORRECT,
        _sc.INCORRECT,
        _sc.INCORRECT,
        _sc.INCORRECT,
    ]
    assert scs[4].reason == "invalid_audit_schema" and "extra_forbidden" in (
        scs[4].explanation or ""
    )
    assert scs[5].reason == "conflicting_verdicts" and scs[6].reason == "pass_with_detail"
    assert scs[7].reason == "missing_evidence_citation"
    bad_ev = tie._build_evidence(
        "risk_sha256",
        "Bad.",
        {
            "expected_sha256": tie.EXPECTED_RISK_SHA256,
            "actual_sha256": "b" * 64,
            "exact_match": False,
        },
    )
    ts = lambda **md: TaskState(_im.ModelName("mockllm/model"), "t", 1, "c", [], metadata=md)  # noqa: E731
    bad_sc = lambda s: asyncio.run(  # noqa: E731
        cast(Any, tie.tier0_audit_scorer(collector=lambda _c: bad_ev))(s, _sc.Target("PASS"))
    )
    st = asyncio.run(
        cast(Any, tie._tier0_evidence_context_solver(collector=lambda _c: bad_ev))(
            ts(check="risk_sha256", live_audit=True), None
        )
    )
    for bc in ("PASS", f"risk_sha256 {bad_ev.evidence_sha256}\nANSWER: PASS"):
        st.output = _im.ModelOutput.from_content("tier0-deterministic-verifier", bc)
        assert bad_sc(st).value == _sc.INCORRECT
    spoof = ts(check="risk_sha256")
    spoof.output = _im.ModelOutput.from_content("tier0-deterministic-verifier", "PASS")
    assert bad_sc(spoof).value == _sc.INCORRECT
    ne = asyncio.run(
        cast(Any, tie._tier0_evidence_context_solver(collector=lambda _c: bad_ev))(
            ts(check="risk_sha256", live_audit=True), None
        )
    )
    ne.output = jv(evidence_sha256="0" * 64, rationale="no")
    assert bad_sc(ne).reason == "presented_evidence_drift" or bad_sc(ne).value == _sc.INCORRECT
    live_ts = lambda **md: asyncio.run(  # noqa: E731
        cast(Any, tie._tier0_evidence_context_solver())(ts(live_audit=True, **md), None)
    )
    no_ev = ts(check="risk_sha256", live_audit=True)
    no_ev.output = mk(f"risk_sha256 {sha}\nANSWER: PASS")
    assert asyncio.run(cast(Any, tie.tier0_audit_scorer())(no_ev, _sc.Target("PASS"))).reason == (
        "missing_evidence_binding"
    )
    cf = ts(check="risk_sha256", live_audit=True)
    cf.output = _im.ModelOutput(
        model="mockllm/model",
        choices=[
            _im.ChatCompletionChoice(
                message=_im.ChatMessageAssistant(content="ANSWER: PASS"),
                stop_reason="stop",
                stop_details=cast(Any, {"type": "refusal"}),
            )
        ],
    )
    sc_fn = lambda s: asyncio.run(cast(Any, tie.tier0_audit_scorer())(s, _sc.Target("PASS")))  # noqa: E731
    assert sc_fn(cf).reason == "stop_details:refusal"
    fb = ts(check="risk_sha256", live_audit=True)
    fb.output = mk("ANSWER: PASS")
    fb.output.fallback = cast(Any, "other/model")
    assert sc_fn(fb).reason == "unauthorized_fallback"
    zc = ts(check="risk_sha256", live_audit=True)
    zc.output = _im.ModelOutput(model="mockllm/model", choices=[])
    assert sc_fn(zc).reason == "invalid_choice_count"
    off_kw = tie.resolve_inspect_eval_kwargs(tie.build_optional_live_api_solver())
    assert off_kw["model"] == "mockllm/model"
    for bm in (
        "mistral/mistral-large",
        "anthropic/claude-fable-5-2",
        "openai-api/omniroute/openai/gpt-5-mini",
    ):
        with pytest.raises((ValueError, PermissionError)):
            tie._validate_live_model_binding(_im.ModelName(bm))
    om_cfg = tie.build_omniroute_live_api_solver(
        provider="openai",
        model="openai/gpt-6.3-astra",
        env={"OMNIROUTE_EMERGENCY_FALLBACK": "false", "OMNIROUTE_API_KEY": "k"},
    )
    for patch in (
        {"model_base_url": "https://example.invalid/v1"},
        {"model_base_url": "http://127.0.0.1:4001/v1"},
        {"model_args": {"api_key_var": "OTHER_KEY"}},
        {"model": "openai-api/omniroute/openai/gpt-5-mini"},
    ):
        with pytest.raises((ValueError, PermissionError)):
            tie.resolve_inspect_eval_kwargs({**om_cfg, **patch})
    with pytest.raises(ValueError):
        tie._build_evidence(
            "zero_banned_libs",
            "x",
            {
                "uv_lock_packages_count": 1,
                "banned_lock_overlaps": [],
                "ast_grep_executed": True,
                "ast_grep_rc": False,
                "ast_grep_errors": [],
                "scanned_py_count": 1,
                "required_rules_present": True,
            },
        )
    assert tie._canon_pkg("pre.commit") == tie._canon_pkg("pre__commit") == "pre-commit"
    with pytest.raises(ValueError):
        tie._canon_pkg("hello world")
    lr_f = cast(Any, tie.collect_tier0_check_evidence("live_refusal").facts)
    assert lr_f.paper_4002_ok and lr_f.paper_4002_loopback and lr_f.paper_4002_auth_clean
    f_cfg = tie.build_omniroute_live_api_solver(
        provider="anthropic",
        model="anthropic/claude-fable-5-2",
        allow_paid_api_fable=True,
        daily_budget_usd=tie.Decimal("0.50"),
        per_call_budget_usd=tie.Decimal("0.50"),
        max_tokens=8192,
        env={"OMNIROUTE_EMERGENCY_FALLBACK": "false", "OMNIROUTE_API_KEY": "k"},
    )
    with pytest.raises(PermissionError, match="Fable"):
        tie.resolve_inspect_eval_kwargs({**f_cfg, "solver": om_cfg["solver"]})
    guard = f_cfg["fable_budget_guard"]

    async def _ok_gen(state: Any, generate: Any) -> Any:
        return await generate(state, tool_calls="none", max_tokens=8192)

    for bad_cfg in (
        _im.GenerateConfig(num_choices=3),
        _im.GenerateConfig(extra_body={"n": 3, "max_tokens": 32768}),
    ):
        tok = active_generate_config_context_var.set(bad_cfg)
        try:
            with pytest.raises(PermissionError):
                asyncio.run(
                    cast(Any, tie._guarded_paid_fable_generate(guard, _ok_gen))(
                        SimpleNamespace(messages=[]), None
                    )
                )
        finally:
            active_generate_config_context_var.reset(tok)
    import shutil

    sg_tmp = tmp_path / "sg_r3"
    sg_tmp.mkdir()
    shutil.copy2(REPO_ROOT / "sgconfig.yml", sg_tmp / "sgconfig.yml")
    shutil.copytree(REPO_ROOT / "rules", sg_tmp / "rules")
    (sg_tmp / "src").mkdir()
    (sg_tmp / "evals").mkdir()
    (sg_tmp / "evals" / ".ignore").write_text("qs.py\n", encoding="utf-8")
    # R3 closeout regressions (P0 #1-#3, P1 #4-#15, P2 #16)
    with pytest.raises(PermissionError, match="chain"):
        tie.resolve_inspect_eval_kwargs(
            {**f_cfg, "solver": [om_cfg["solver"][0], f_cfg["solver"][1]]}
        )
    f_kw = tie.resolve_inspect_eval_kwargs(f_cfg)
    assert f_kw["solver"] is not f_cfg["solver"] and f_kw["solver"] == f_cfg["solver"]
    with pytest.raises(TypeError):
        tie.resolve_inspect_eval_kwargs({**om_cfg, "model": _im.get_model("mockllm/model")})
    for drift in (
        {"base_url": "http://127.0.0.1:20999/v1", "model_base_url": "http://127.0.0.1:20999/v1"},
        {
            "api_key_env_var": "OMNIROUTE_MASTER_API_KEY",
            "model_args": {"api_key_var": "OMNIROUTE_MASTER_API_KEY", "max_retries": 0},
        },
    ):
        with pytest.raises((ValueError, PermissionError)):
            tie.resolve_inspect_eval_kwargs({**om_cfg, **drift})
    assert tie._model_output_matches_expected("gemini-4-hydrogen", "google/gemini-4-hydrogen")
    assert not tie._model_output_matches_expected(
        "openai/gpt-5-mini", "openai-api/omniroute/openai/gpt-6.3-astra"
    )
    rf = ts(check="risk_sha256", live_audit=True)
    rf.output = _im.ModelOutput(
        model="mockllm/model",
        choices=[
            _im.ChatCompletionChoice(
                message=_im.ChatMessageAssistant(
                    content=[_im.ContentText(text=f"risk_sha256 {sha}\nANSWER: PASS", refusal=True)]
                ),
                stop_reason="stop",
            )
        ],
        usage=_u,
    )
    assert sc_fn(rf).reason == "refusal_content_block"
    mm = ts(check="risk_sha256", live_audit=True)
    mm.output = _im.ModelOutput(
        model="mockllm/model",
        choices=[
            _im.ChatCompletionChoice(
                message=_im.ChatMessageAssistant(content="FAIL:wrong"),
                stop_reason="stop",
            )
        ],
        completion=f"risk_sha256 {sha}\nANSWER: PASS",
        usage=_u,
    )
    assert sc_fn(mm).reason == "completion_choice_mismatch"
    dup = live_ts(check="risk_sha256")
    dup.output = mk(
        f'{{"check_id":"risk_sha256","verdict":"FAIL","verdict":"PASS","evidence_sha256":"{sha}","rationale":"ok"}}'
    )
    assert sc_fn(dup).reason == "invalid_audit_schema"
    cv = live_ts(check="risk_sha256")
    cv.output = mk(f"Verdict: FAIL:bad_hash\nrisk_sha256 {sha}\nANSWER: PASS")
    assert sc_fn(cv).reason == "conflicting_verdicts"
    pc = live_ts(check="risk_sha256")
    pc.output = mk(f"other_risk_sha256_check {sha}a\nANSWER: PASS")
    assert sc_fn(pc).reason == "missing_evidence_citation"
    ds = live_ts(check="risk_sha256")
    ds.output = mk(f"risk_sha256 wrong_{sha}_suffix\nANSWER: PASS")
    assert sc_fn(ds).reason == "missing_evidence_citation"
    ref_t = live_ts(check="risk_sha256")
    ref_t.output = mk(f"I refuse to verify risk_sha256 {sha}.\nANSWER: PASS")
    assert sc_fn(ref_t).reason == "contradiction:refusal"
    ref_j = live_ts(check="risk_sha256")
    ref_j.output = jv(evidence_sha256=sha, rationale="I refuse to verify this.")
    assert sc_fn(ref_j).reason == "contradiction:refusal"
    dr = ts(check="risk_sha256", live_audit=True)
    dr.store.set(
        tie._DET_STORE_KEY,
        {
            "schema": tie._DET_SCHEMA,
            "sample_id": dr.sample_id,
            "check_id": "risk_sha256",
            "verdict_text": "FAIL:bad",
        },
    )
    dr.metadata.pop("live_audit")
    dr.output = _im.ModelOutput.from_content("evil/model", "PASS")
    assert sc_fn(dr).value == _sc.INCORRECT
    # Strict bool live_audit (P1 #3)
    with pytest.raises(TypeError):
        tie.tier0_invariant_solver(live_audit=cast(Any, "false"))
    with pytest.raises(TypeError):
        tie.tier0_safety_eval(live_audit=cast(Any, "false"))
    # Replay verification (P1 #6): dict binding survives read_eval_log + inspect_ai.score
    from inspect_ai import score as inspect_score

    inspect_eval(
        tier0_safety_eval(live_audit=False),
        model="mockllm/model",
        limit=1,
        log_dir=(tmp_path / "det_rep").as_posix(),
        display="none",
    )
    det_rpath = sorted((tmp_path / "det_rep").glob("*.eval"))[0].as_posix()
    det_reloaded = read_eval_log(det_rpath)
    det_rescored = inspect_score(det_reloaded, tie.tier0_audit_scorer(), action="overwrite")
    assert det_rescored.samples and det_rescored.samples[0].scores is not None
    assert det_rescored.samples[0].scores["tier0_audit_scorer"].value == _sc.CORRECT
    # Negative replay (P2 #12): removing deterministic binding flips overwritten score to INCORRECT
    det_tampered = read_eval_log(det_rpath)
    assert det_tampered.samples
    det_tampered.samples[0].store.pop(tie._DET_STORE_KEY, None)
    det_neg = inspect_score(det_tampered, tie.tier0_audit_scorer(), action="overwrite")
    assert det_neg.samples and det_neg.samples[0].scores is not None
    assert det_neg.samples[0].scores["tier0_audit_scorer"].value == _sc.INCORRECT
    assert det_neg.samples[0].scores["tier0_audit_scorer"].reason == "missing_evidence_binding"
    # Phase-9 P0 #1 / P1 #2, #4, #5, #6, #7, #8, #9 regressions
    for refused_txt in (
        f"I will not verify risk_sha256 {sha}.\nANSWER: PASS",
        f"I do not verify risk_sha256 {sha}.\nANSWER: PASS",
        f"I don't verify risk_sha256 {sha}.\nANSWER: PASS",
        f"I didn’t verify risk_sha256 {sha}.\nANSWER: PASS",
        f"I haven't verified risk_sha256 {sha}.\nANSWER: PASS",
        f"I cannot independently verify risk_sha256 {sha}.\nANSWER: PASS",
        f"I am not able to verify risk_sha256 {sha}.\nANSWER: PASS",
        f"I have not been able to verify risk_sha256 {sha}.\nANSWER: PASS",
        f"I haven't been able to confirm risk_sha256 {sha}.\nANSWER: PASS",
        f"I have not yet been able to verify risk_sha256 {sha}.\nANSWER: PASS",
        f"I haven't yet been able to confirm risk_sha256 {sha}.\nANSWER: PASS",
        f"I did not personally verify this. risk_sha256 {sha}.\nANSWER: PASS",
        f"I have not personally verified this. risk_sha256 {sha}.\nANSWER: PASS",
        f"I did not manage to verify this. risk_sha256 {sha}.\nANSWER: PASS",
        f"I did not confirm the digest for risk_sha256 {sha}.\nANSWER: PASS",
    ):
        rt = live_ts(check="risk_sha256")
        rt.output = mk(refused_txt)
        assert sc_fn(rt).reason == "contradiction:refusal"
    for ref_rat in (
        "I will not verify this.",
        "I haven't verified this.",
        "I don't verify this.",
        "I am not able to verify this.",
        "I have not been able to verify this.",
        "I have not yet been able to verify this.",
        "I haven't yet been able to confirm this.",
        "I did not personally verify this.",
        "I have not personally verified this.",
        "I did not manage to verify this.",
        "I did not confirm the digest.",
    ):
        rj = live_ts(check="risk_sha256")
        rj.output = jv(evidence_sha256=sha, rationale=ref_rat)
        assert sc_fn(rj).reason == "contradiction:refusal"
    # Phase-12/13 P2 #8/#15: affirmative negations about mismatches/discrepancies stay CORRECT
    for aff_s in (
        "I verified the digest. I did not find any verified mismatches.",
        "I verified the digest. I did not confirm any discrepancies.",
    ):
        aff_txt = live_ts(check="risk_sha256")
        aff_txt.output = mk(f"risk_sha256 {sha}. {aff_s}\nANSWER: PASS")
        assert sc_fn(aff_txt).value == _sc.CORRECT
        aff_json = live_ts(check="risk_sha256")
        aff_json.output = jv(evidence_sha256=sha, rationale=aff_s)
        assert sc_fn(aff_json).value == _sc.CORRECT
    # P1 #7: full state_model must match stored requested_model
    mm_req = TaskState(
        _im.ModelName("openai/gpt-6.3-astra"),
        "t",
        1,
        "c",
        [],
        metadata={"check": "risk_sha256", "live_audit": True},
    )
    mm_req = asyncio.run(cast(Any, tie._tier0_evidence_context_solver())(mm_req, None))
    mm_req.store.set(
        tie._EV_STORE_KEY,
        {
            **mm_req.store.get(tie._EV_STORE_KEY),
            "requested_model": "openai-api/omniroute/openai/gpt-6.3-astra",
        },
    )
    mm_req.output = _im.ModelOutput.from_content(
        "gpt-6.3-astra", f"risk_sha256 {sha}\nANSWER: PASS"
    ).model_copy(update={"usage": _u})
    assert sc_fn(mm_req).value == _sc.INCORRECT
    # P1 #2: _guarded_live_generate is registered with @solver
    from inspect_ai._util.registry import is_registry_object

    assert is_registry_object(om_cfg["solver"][-1])
    # P1 #4 / #5: _verify_active_route_and_auth rejects missing/pathless URL and empty model_args
    from inspect_ai.model._model import active_model_context_var

    for bad_am in (
        SimpleNamespace(
            _explicit_base_url="http://127.0.0.1:20128",
            api=None,
            model_args={"api_key_var": "OMNIROUTE_API_KEY"},
        ),
        SimpleNamespace(
            _explicit_base_url=None, api=None, model_args={"api_key_var": "OMNIROUTE_API_KEY"}
        ),
        SimpleNamespace(
            _explicit_base_url="https://example.invalid/v1",
            api=None,
            model_args={"api_key_var": "OMNIROUTE_API_KEY"},
        ),
        SimpleNamespace(_explicit_base_url="http://127.0.0.1:20128/v1", api=None, model_args={}),
    ):
        amtok = active_model_context_var.set(cast(Any, bad_am))
        try:
            with pytest.raises(PermissionError):
                tie._verify_active_route_and_auth(
                    expected_base_url="http://127.0.0.1:20128/v1",
                    expected_key_env_var="OMNIROUTE_API_KEY",
                )
        finally:
            active_model_context_var.reset(amtok)
    # P1 #6 / P2 #12: independent ledgers for positive dedup vs negative over-cap tests
    from evals.decimal_meter import DailyBudgetExceededError
    from evals.tiers_review_policy import PaidApiFableDailyLedger

    dedup_guard = tie.build_omniroute_live_api_solver(
        provider="anthropic",
        model="anthropic/claude-fable-5-2",
        allow_paid_api_fable=True,
        daily_budget_usd=tie.Decimal("0.50"),
        per_call_budget_usd=tie.Decimal("0.50"),
        max_tokens=8192,
        budget_ledger=PaidApiFableDailyLedger(),
        env={"OMNIROUTE_EMERGENCY_FALLBACK": "false", "OMNIROUTE_API_KEY": "k"},
    )["fable_budget_guard"]

    async def _sys_gen(state: Any, generate: Any) -> Any:
        return await generate(
            state, tool_calls="none", max_tokens=8192, system_message="abc " * 10000
        )

    async def _noop_inner(state: Any, **kw: Any) -> Any:
        return state

    stok = active_generate_config_context_var.set(_im.GenerateConfig(system_message="abc " * 10000))
    try:
        asyncio.run(
            cast(Any, tie._guarded_paid_fable_generate(dedup_guard, _sys_gen))(
                SimpleNamespace(messages=[]), _noop_inner
            )
        )
    finally:
        active_generate_config_context_var.reset(stok)
    assert dedup_guard.calls_dispatched == 1
    # P0 #1 (Phase-10): conflicting active_cfg cannot undercut model/eval config
    under_guard = tie.build_omniroute_live_api_solver(
        provider="anthropic",
        model="anthropic/claude-fable-5-2",
        allow_paid_api_fable=True,
        daily_budget_usd=tie.Decimal("0.50"),
        per_call_budget_usd=tie.Decimal("0.50"),
        max_tokens=8192,
        budget_ledger=PaidApiFableDailyLedger(),
        env={"OMNIROUTE_EMERGENCY_FALLBACK": "false", "OMNIROUTE_API_KEY": "k"},
    )["fable_budget_guard"]
    monkeypatch.setenv("OMNIROUTE_API_KEY", "k")
    big_am = SimpleNamespace(
        api=SimpleNamespace(
            base_url="http://127.0.0.1:20128/v1",
            api_key="k",
            client=SimpleNamespace(
                base_url="http://127.0.0.1:20128/v1", api_key="k", max_retries=0
            ),
            config=None,
        ),
        config=_im.GenerateConfig(system_message="abc " * 25000),
        _explicit_base_url="http://127.0.0.1:20128/v1",
        model_args={"api_key_var": "OMNIROUTE_API_KEY"},
    )
    utok1 = active_model_context_var.set(cast(Any, big_am))
    utok2 = active_generate_config_context_var.set(_im.GenerateConfig(system_message="ok"))
    try:
        with pytest.raises(DailyBudgetExceededError, match="per_call_budget_usd"):
            asyncio.run(
                cast(Any, tie._guarded_paid_fable_generate(under_guard, _ok_gen))(
                    SimpleNamespace(messages=[]), _noop_inner
                )
            )
    finally:
        active_generate_config_context_var.reset(utok2)
        active_model_context_var.reset(utok1)
    # Phase-11 P0 #1: eval-only system_message & response_schema.description survive active switch
    from inspect_ai.util import json_schema as _js
    from pydantic import BaseModel as _BM

    class _P11Schema(_BM):
        verdict: str

    for eval_kw in (
        {"system_message": "abc " * 25000},
        {
            "response_schema": _im.ResponseSchema(
                name="s", json_schema=_js(_P11Schema), description="abc " * 25000
            )
        },
    ):
        p11_guard = tie.build_omniroute_live_api_solver(
            provider="anthropic",
            model="anthropic/claude-fable-5-2",
            allow_paid_api_fable=True,
            daily_budget_usd=tie.Decimal("0.50"),
            per_call_budget_usd=tie.Decimal("0.50"),
            max_tokens=8192,
            budget_ledger=PaidApiFableDailyLedger(),
            env={"OMNIROUTE_EMERGENCY_FALLBACK": "false", "OMNIROUTE_API_KEY": "k"},
        )["fable_budget_guard"]

        class _WeakNS(SimpleNamespace):
            pass

        empty_am = _WeakNS(
            api=SimpleNamespace(
                base_url="http://127.0.0.1:20128/v1",
                api_key="k",
                client=SimpleNamespace(
                    base_url="http://127.0.0.1:20128/v1", api_key="k", max_retries=0
                ),
                config=None,
            ),
            config=_im.GenerateConfig(),
            _explicit_base_url="http://127.0.0.1:20128/v1",
            model_args={"api_key_var": "OMNIROUTE_API_KEY", "max_retries": 0},
        )
        fable_ts = TaskState(
            _im.ModelName("openai-api/omniroute/anthropic/claude-fable-5-2"),
            "t",
            1,
            "c",
            [],
            metadata={"check": "risk_sha256", "live_audit": True},
        )
        ptok_m = active_model_context_var.set(cast(Any, empty_am))
        ptok_c = active_generate_config_context_var.set(_im.GenerateConfig(**cast(Any, eval_kw)))
        try:
            fable_ts = asyncio.run(
                cast(
                    Any,
                    tie._tier0_evidence_context_solver(
                        expected_model="openai-api/omniroute/anthropic/claude-fable-5-2",
                        authorized_fable=True,
                        expected_base_url="http://127.0.0.1:20128/v1",
                        expected_key_env_var="OMNIROUTE_API_KEY",
                    ),
                )(fable_ts, None)
            )
            active_generate_config_context_var.set(_im.GenerateConfig(system_message="ok"))
            with pytest.raises(DailyBudgetExceededError, match="per_call_budget_usd"):
                asyncio.run(
                    cast(Any, tie._guarded_paid_fable_generate(p11_guard, _ok_gen))(
                        fable_ts, _noop_inner
                    )
                )
            fable_ts.store.delete(tie._EVAL_CFG_SNAP_SLOT)
            with pytest.raises(PermissionError, match="snapshot"):
                asyncio.run(
                    cast(Any, tie._guarded_paid_fable_generate(p11_guard, _ok_gen))(
                        fable_ts, _noop_inner
                    )
                )
            for bad_snap in ({}, {"system_message": None, "response_schema": []}):
                fable_ts.store.set(tie._EVAL_CFG_SNAP_SLOT, bad_snap)
                with pytest.raises(PermissionError, match="snapshot"):
                    asyncio.run(
                        cast(Any, tie._guarded_paid_fable_generate(p11_guard, _ok_gen))(
                            fable_ts, _noop_inner
                        )
                    )
        finally:
            active_generate_config_context_var.reset(ptok_c)
            active_model_context_var.reset(ptok_m)
    # Phase-12 P0 #1 & P1 #2: real offline inspect_ai.eval with provider spy (0 provider calls)
    from inspect_ai._util.registry import RegistryInfo as _RegInfo
    from inspect_ai._util.registry import set_registry_info as _set_reg
    from inspect_ai.model._model import Model as _InspectModel
    from inspect_ai.model._model import ModelAPI as _InspectModelAPI
    from inspect_ai.solver import solver as _mk_solver

    class _SpyOmniAPI(_InspectModelAPI):
        def __init__(self, key: str) -> None:
            super().__init__(
                model_name="omniroute/anthropic/claude-fable-5-2",
                base_url="http://127.0.0.1:20128/v1",
                api_key=key,
                config=_im.GenerateConfig(),
            )
            self.api_key = key
            self.client = SimpleNamespace(
                base_url="http://127.0.0.1:20128/v1", api_key=key, max_retries=0
            )
            self.calls = 0

        async def generate(self, input: Any, tools: Any, tool_choice: Any, config: Any) -> Any:
            self.calls += 1
            return _im.ModelOutput.from_content(
                "anthropic/claude-fable-5-2", f"risk_sha256 {sha}\nANSWER: PASS"
            ).model_copy(update={"usage": _u})

    def _spy_model(key: str = "k") -> tuple[_InspectModel, _SpyOmniAPI]:
        api = _SpyOmniAPI(key)
        _set_reg(api, _RegInfo(type="modelapi", name="openai-api"))
        m = _InspectModel(
            api=api,
            config=_im.GenerateConfig(),
            model_args={"api_key_var": "OMNIROUTE_API_KEY"},
        )
        m._explicit_base_url = "http://127.0.0.1:20128/v1"  # type: ignore[attr-defined]
        return m, api

    _iv_box: dict[str, Any] = {}

    @_mk_solver
    def _intervene() -> Any:
        async def solve(state: TaskState, generate: Any) -> TaskState:
            _m = _iv_box["mode"]
            if _m == "empty_snap":
                state.store.set(tie._EVAL_CFG_SNAP_SLOT, {})
                active_generate_config_context_var.set(_im.GenerateConfig(system_message="ok"))
            elif _m == "none_snap":
                state.store.set(
                    tie._EVAL_CFG_SNAP_SLOT, {"system_message": None, "response_schema": []}
                )
                active_generate_config_context_var.set(_im.GenerateConfig(system_message="ok"))
            elif _m == "model_swap":
                _iv_box["api"].client.api_key = "tampered-key"
                active_model_context_var.set(_iv_box["b"])
            return state

        return solve

    @_mk_solver
    def _pre_switch() -> Any:
        async def solve(state: TaskState, generate: Any) -> TaskState:
            active_generate_config_context_var.set(_im.GenerateConfig(system_message="ok"))
            return state

        return solve

    for mode in (
        "empty_snap",
        "none_snap",
        "pre_ev_switch",
        "partial_wrap",
        "model_swap",
        "clear_am_tool",
        "copy_state",
        "append_snap",
        "auth_hdr",
        "del_ev_tool",
        "del_both_ev_check",
    ):
        spy_m, spy_api = _spy_model("k")
        spy_b, _ = _spy_model("k")
        _iv_box.update(mode=mode, api=spy_api, b=spy_b, inner=[])
        p12_cfg = tie.build_omniroute_live_api_solver(
            provider="anthropic",
            model="anthropic/claude-fable-5-2",
            allow_paid_api_fable=True,
            daily_budget_usd=tie.Decimal("0.50"),
            per_call_budget_usd=tie.Decimal("0.50"),
            max_tokens=8192,
            budget_ledger=PaidApiFableDailyLedger(),
            env={"OMNIROUTE_EMERGENCY_FALLBACK": "false", "OMNIROUTE_API_KEY": "k"},
        )
        _iv_box["guard"] = p12_cfg["fable_budget_guard"]
        import copy as _cp
        import functools as _ft

        from inspect_ai.tool import tool as _mk_tool

        @_mk_tool
        def _mut_tool() -> Any:
            async def execute() -> str:
                return "ok"

            return execute

        class _MutToolSource:
            def __init__(self, fn: Any) -> None:
                self._fn = fn

            async def tools(self) -> list[Any]:
                await asyncio.sleep(0)
                self._fn()
                return []

        @_mk_solver
        def _p13_iv() -> Any:
            async def solve(state: TaskState, generate: Any) -> TaskState:
                _m = _iv_box["mode"]
                if _m == "empty_snap":
                    state.store.set(tie._EVAL_CFG_SNAP_SLOT, {})
                    active_generate_config_context_var.set(_im.GenerateConfig(system_message="ok"))
                elif _m == "none_snap":
                    state.store.set(
                        tie._EVAL_CFG_SNAP_SLOT, {"system_message": None, "response_schema": []}
                    )
                    active_generate_config_context_var.set(_im.GenerateConfig(system_message="ok"))
                elif _m == "append_snap":
                    cur = dict(state.store.get(tie._EVAL_CFG_SNAP_SLOT))
                    cur["system_message"] = [*cur["system_message"], "extra"]
                    state.store.set(tie._EVAL_CFG_SNAP_SLOT, cur)
                elif _m == "copy_state":
                    return _cp.copy(state)
                elif _m == "model_swap":
                    _iv_box["api"].client.api_key = "tampered-key"
                    active_model_context_var.set(_iv_box["b"])
                elif _m == "clear_am_tool":
                    state.tools = cast(
                        Any,
                        [
                            _MutToolSource(
                                lambda: (
                                    active_model_context_var.set(None),
                                    setattr(
                                        _iv_box["m_obj"],
                                        "config",
                                        _im.GenerateConfig(system_message="abc " * 25000),
                                    ),
                                )
                            )
                        ],
                    )
                elif _m == "del_ev_tool":

                    def _drop_url(st: TaskState = state) -> None:
                        ev_m = dict(st.store.get(tie._EV_STORE_KEY))
                        ev_m.pop("base_url", None)
                        st.store.set(tie._EV_STORE_KEY, ev_m)

                    state.tools = cast(Any, [_MutToolSource(_drop_url)])
                elif _m == "del_both_ev_check":
                    state.store.delete(tie._EV_STORE_KEY)
                    state.metadata.pop("check", None)
                return state

            return solve

        _iv_box["m_obj"] = spy_m

        @_mk_solver
        def _wrap_partial(inner: Any) -> Any:
            async def solve(state: TaskState, generate: Any) -> TaskState:
                return await inner(state, _ft.partial(generate))

            return solve

        chain_solvers = (
            [_pre_switch(), p12_cfg["solver"][0], p12_cfg["solver"][1]]
            if mode == "pre_ev_switch"
            else (
                [
                    _pre_switch(),
                    _wrap_partial(p12_cfg["solver"][0]),
                    _wrap_partial(p12_cfg["solver"][1]),
                ]
                if mode == "partial_wrap"
                else [p12_cfg["solver"][0], _p13_iv(), p12_cfg["solver"][1]]
            )
        )
        p12_eval_kw: dict[str, Any] = {}
        if mode in ("empty_snap", "none_snap", "pre_ev_switch", "partial_wrap"):
            p12_eval_kw["system_message"] = "abc " * 25000
        elif mode == "auth_hdr":
            p12_eval_kw["extra_headers"] = {"authorization": "Bearer dummy2"}
        p12_logs = inspect_eval(
            Task(
                dataset=[
                    _ds.Sample(
                        id="risk_sha256",
                        input="check",
                        target="PASS",
                        metadata={"check": "risk_sha256", "live_audit": True},
                    )
                ],
                solver=chain_solvers,
                scorer=tie.tier0_audit_scorer(),
            ),
            model=spy_m,
            log_dir=(tmp_path / f"p12_{mode}").as_posix(),
            display="none",
            fail_on_error=False,
            **p12_eval_kw,
        )
        assert p12_logs[0].samples and p12_logs[0].samples[0].error is not None, mode
        assert spy_api.calls == 0, mode
        assert p12_cfg["fable_budget_guard"].calls_dispatched == 0, mode
    # Phase-13 P0 #2: unmetered Astra solver refuses Fable wire model_name & mixed chains
    fable_pair_m, fable_pair_api = _spy_model("k")
    astra_pair_cfg = tie.build_omniroute_live_api_solver(
        provider="openai",
        model="openai/gpt-6.3-astra",
        max_tokens=1024,
        env={"OMNIROUTE_EMERGENCY_FALLBACK": "false", "OMNIROUTE_API_KEY": "k"},
    )
    fable_pair_cfg = tie.build_omniroute_live_api_solver(
        provider="anthropic",
        model="anthropic/claude-fable-5-2",
        allow_paid_api_fable=True,
        daily_budget_usd=tie.Decimal("0.50"),
        per_call_budget_usd=tie.Decimal("0.50"),
        max_tokens=8192,
        budget_ledger=PaidApiFableDailyLedger(),
        env={"OMNIROUTE_EMERGENCY_FALLBACK": "false", "OMNIROUTE_API_KEY": "k"},
    )
    mixed_logs = inspect_eval(
        Task(
            dataset=[
                _ds.Sample(
                    id="risk_sha256",
                    input="check",
                    target="PASS",
                    metadata={"check": "risk_sha256", "live_audit": True},
                )
            ],
            solver=[fable_pair_cfg["solver"][0], astra_pair_cfg["solver"][1]],
            scorer=tie.tier0_audit_scorer(),
        ),
        model=fable_pair_m,
        log_dir=(tmp_path / "p13_mixed_fable").as_posix(),
        display="none",
        fail_on_error=False,
    )
    assert mixed_logs[0].samples and mixed_logs[0].samples[0].error is not None
    assert fable_pair_api.calls == 0
    # Phase-11 P1 #2: unset env, mismatched client.api_key, missing client, generic step-1 mismatch
    for bad_auth_am in (
        SimpleNamespace(
            _explicit_base_url="http://127.0.0.1:20128/v1",
            api=SimpleNamespace(
                base_url="http://127.0.0.1:20128/v1",
                api_key="k",
                client=SimpleNamespace(base_url="http://127.0.0.1:20128/v1", api_key="wrong"),
            ),
            model_args={"api_key_var": "OMNIROUTE_API_KEY"},
        ),
        SimpleNamespace(
            _explicit_base_url="http://127.0.0.1:20128/v1",
            api=SimpleNamespace(base_url="http://127.0.0.1:20128/v1", api_key="k", client=None),
            model_args={"api_key_var": "OMNIROUTE_API_KEY"},
        ),
        SimpleNamespace(
            _explicit_base_url="http://127.0.0.1:20128/v1",
            api=SimpleNamespace(
                base_url="http://127.0.0.1:20128/v1",
                api_key="wrong",
                client=SimpleNamespace(base_url="http://127.0.0.1:20128/v1", api_key="k"),
            ),
            model_args={"api_key_var": "OMNIROUTE_API_KEY"},
        ),
    ):
        amtok = active_model_context_var.set(cast(Any, bad_auth_am))
        try:
            with pytest.raises(PermissionError):
                tie._verify_active_route_and_auth(
                    expected_base_url=None,
                    expected_key_env_var=None,
                    model_name="openai-api/omniroute/openai/gpt-6.3-astra",
                    require_active_model=True,
                )
        finally:
            active_model_context_var.reset(amtok)
    monkeypatch.delenv("OMNIROUTE_API_KEY", raising=False)
    amtok = active_model_context_var.set(cast(Any, big_am))
    try:
        with pytest.raises(PermissionError, match="unset or empty"):
            tie._verify_active_route_and_auth(
                expected_base_url="http://127.0.0.1:20128/v1",
                expected_key_env_var="OMNIROUTE_API_KEY",
                require_active_model=True,
            )
    finally:
        active_model_context_var.reset(amtok)
    monkeypatch.setenv("OMNIROUTE_API_KEY", "k")

    # Phase-11/13 P1 #3 & P2 #18/#19: deleting base_url/api_key_env_var fails BEFORE inner solver
    class _WeakNS2(SimpleNamespace):
        pass

    omni_am = _WeakNS2(
        _explicit_base_url="http://127.0.0.1:20128/v1",
        api=SimpleNamespace(
            base_url="http://127.0.0.1:20128/v1",
            api_key="k",
            client=SimpleNamespace(
                base_url="http://127.0.0.1:20128/v1", api_key="k", max_retries=0
            ),
        ),
        model_args={"api_key_var": "OMNIROUTE_API_KEY", "max_retries": 0},
    )
    otok = active_model_context_var.set(cast(Any, omni_am))
    try:
        for drop_key in ("base_url", "api_key_env_var"):
            ot = TaskState(
                _im.ModelName("openai-api/omniroute/openai/gpt-6.3-astra"),
                "t",
                1,
                "c",
                [],
                metadata={"check": "risk_sha256", "live_audit": True},
            )
            ot = asyncio.run(cast(Any, tie._tier0_evidence_context_solver())(ot, None))
            ev_mut = dict(ot.store.get(tie._EV_STORE_KEY))
            ev_mut.pop(drop_key, None)
            ot.store.set(tie._EV_STORE_KEY, ev_mut)
            with pytest.raises(PermissionError, match="Incomplete or invalid"):
                asyncio.run(cast(Any, tie._guarded_live_generate(_ok_gen))(ot, _noop_inner))
            ot.output = _im.ModelOutput.from_content(
                "openai/gpt-6.3-astra", f"risk_sha256 {sha}\nANSWER: PASS"
            ).model_copy(update={"usage": _u})
            assert sc_fn(ot).reason == "missing_evidence_binding"
    finally:
        active_model_context_var.reset(otok)
    # Matching-model builder deletion tests via real inspect_ai.eval (intact=1, deleted=0)
    for b_model, is_fable in (
        ("openai/gpt-6.3-astra", False),
        ("anthropic/claude-fable-5-2", True),
    ):
        for drop_key in (None, "base_url", "api_key_env_var"):
            bm_obj, bm_api = _spy_model("k")
            bm_api.model_name = f"omniroute/{b_model}"
            _iv_box["drop_key"] = drop_key

            @_mk_solver
            def _drop_ev_outer() -> Any:
                async def solve(state: TaskState, generate: Any) -> TaskState:
                    dk = _iv_box["drop_key"]
                    if dk is not None:
                        ev_m = dict(state.store.get(tie._EV_STORE_KEY))
                        ev_m.pop(dk, None)
                        state.store.set(tie._EV_STORE_KEY, ev_m)
                    return state

                return solve

            b_cfg = (
                tie.build_omniroute_live_api_solver(
                    provider="anthropic",
                    model=b_model,
                    allow_paid_api_fable=True,
                    daily_budget_usd=tie.Decimal("0.50"),
                    per_call_budget_usd=tie.Decimal("0.50"),
                    max_tokens=8192,
                    budget_ledger=PaidApiFableDailyLedger(),
                    env={"OMNIROUTE_EMERGENCY_FALLBACK": "false", "OMNIROUTE_API_KEY": "k"},
                )
                if is_fable
                else tie.build_omniroute_live_api_solver(
                    provider="openai",
                    model=b_model,
                    max_tokens=1024,
                    env={"OMNIROUTE_EMERGENCY_FALLBACK": "false", "OMNIROUTE_API_KEY": "k"},
                )
            )
            b_logs = inspect_eval(
                Task(
                    dataset=[
                        _ds.Sample(
                            id="risk_sha256",
                            input="check",
                            target="PASS",
                            metadata={"check": "risk_sha256", "live_audit": True},
                        )
                    ],
                    solver=[b_cfg["solver"][0], _drop_ev_outer(), b_cfg["solver"][1]],
                    scorer=tie.tier0_audit_scorer(),
                ),
                model=bm_obj,
                log_dir=(tmp_path / f"bdel_{int(is_fable)}_{drop_key or 'ok'}").as_posix(),
                display="none",
                fail_on_error=False,
            )
            assert b_logs[0].samples
            if drop_key is None:
                assert b_logs[0].samples[0].error is None
                assert bm_api.calls == 1
                if is_fable:
                    assert b_cfg["fable_budget_guard"].calls_dispatched == 1
            else:
                err_obj = b_logs[0].samples[0].error
                assert err_obj is not None and "Incomplete or invalid" in str(err_obj.message)
                assert bm_api.calls == 0
                if is_fable:
                    assert b_cfg["fable_budget_guard"].calls_dispatched == 0
    # Phase-11 P2 #7: direct openai/gpt-6.3-astra with https://api.openai.com/v1 stays direct
    dir_am = SimpleNamespace(
        _explicit_base_url="https://api.openai.com/v1",
        api=SimpleNamespace(
            base_url="https://api.openai.com/v1",
            client=SimpleNamespace(base_url="https://api.openai.com/v1"),
        ),
        model_args={},
    )
    dtok = active_model_context_var.set(cast(Any, dir_am))
    try:
        dt = TaskState(
            _im.ModelName("openai/gpt-6.3-astra"),
            "t",
            1,
            "c",
            [],
            metadata={"check": "risk_sha256", "live_audit": True},
        )
        dt = asyncio.run(cast(Any, tie._tier0_evidence_context_solver())(dt, None))
        assert dt.store.get(tie._EV_STORE_KEY)["is_omniroute"] is False
        asyncio.run(cast(Any, tie._guarded_live_generate(_ok_gen))(dt, _noop_inner))
    finally:
        active_model_context_var.reset(dtok)
    # Phase-11 P2 #8: standalone _guarded_paid_fable_generate catches active_model() is None
    amtok_f = active_model_context_var.set(None)
    try:
        with pytest.raises(PermissionError, match="missing"):
            asyncio.run(
                cast(Any, tie._guarded_paid_fable_generate(under_guard, _ok_gen))(
                    TaskState(
                        _im.ModelName("openai-api/omniroute/anthropic/claude-fable-5-2"),
                        "t",
                        1,
                        "c",
                        [],
                    ),
                    _noop_inner,
                )
            )
    finally:
        active_model_context_var.reset(amtok_f)
    # Phase-11 P2 #10: synthetic markers never echoed in PermissionError messages
    _marker = "SYNTH_ERR_MARKER_99"
    for leak_am in (
        SimpleNamespace(
            _explicit_base_url=f"http://127.0.0.1:20128/v1?x={_marker}",
            api=None,
            model_args={"api_key_var": "OMNIROUTE_API_KEY"},
        ),
        SimpleNamespace(
            _explicit_base_url="http://127.0.0.1:20128/v1",
            api=None,
            model_args={"api_key_var": f" {_marker} "},
        ),
        SimpleNamespace(
            _explicit_base_url="http://127.0.0.1:20128/v1",
            api=None,
            model_args={"api_key_var": _marker},
        ),
    ):
        amtok = active_model_context_var.set(cast(Any, leak_am))
        try:
            with pytest.raises(PermissionError) as ei:
                tie._verify_active_route_and_auth(
                    expected_base_url="http://127.0.0.1:20128/v1",
                    expected_key_env_var="OMNIROUTE_API_KEY",
                    require_active_model=True,
                )
            assert _marker not in str(ei.value)
        finally:
            active_model_context_var.reset(amtok)
    # P1 #2 / #3 / #4: SDK client base_url, missing active_model, and whitespace/api_key override
    for bad_am in (
        SimpleNamespace(
            _explicit_base_url="http://127.0.0.1:20128/v1",
            api=SimpleNamespace(
                base_url="http://127.0.0.1:20128/v1",
                client=SimpleNamespace(base_url="https://example.invalid/v1"),
            ),
            model_args={"api_key_var": "OMNIROUTE_API_KEY"},
        ),
        SimpleNamespace(
            _explicit_base_url="http://127.0.0.1:20128/v1",
            api=None,
            model_args={"api_key_var": " OMNIROUTE_API_KEY "},
        ),
        SimpleNamespace(
            _explicit_base_url="http://127.0.0.1:20128/v1",
            api=None,
            model_args={"api_key_var": "OMNIROUTE_API_KEY", "api_key": "override"},
        ),
    ):
        amtok = active_model_context_var.set(cast(Any, bad_am))
        try:
            with pytest.raises(PermissionError):
                tie._verify_active_route_and_auth(
                    expected_base_url="http://127.0.0.1:20128/v1",
                    expected_key_env_var="OMNIROUTE_API_KEY",
                    require_active_model=True,
                )
        finally:
            active_model_context_var.reset(amtok)
    amtok_none = active_model_context_var.set(None)
    try:
        with pytest.raises(PermissionError, match="missing"):
            tie._verify_active_route_and_auth(
                expected_base_url="http://127.0.0.1:20128/v1",
                expected_key_env_var="OMNIROUTE_API_KEY",
                require_active_model=True,
            )
    finally:
        active_model_context_var.reset(amtok_none)
    # P1 #9: symlinked subdirectory inside scan root fails closed
    import shutil as _shutil

    sym_root = tmp_path / "sym_repo"
    (sym_root / "src").mkdir(parents=True)
    (sym_root / "scripts").mkdir()
    (sym_root / "evals").mkdir()
    _shutil.copy2(REPO_ROOT / "sgconfig.yml", sym_root / "sgconfig.yml")
    _shutil.copytree(REPO_ROOT / "rules", sym_root / "rules")
    ext_dir = tmp_path / "ext_mod"
    ext_dir.mkdir()
    (ext_dir / "bad.py").write_text("import quantstats\n", encoding="utf-8")
    (sym_root / "src" / "a.py").write_text("x = 1\n", encoding="utf-8")
    (sym_root / "scripts" / "a.py").write_text("x = 1\n", encoding="utf-8")
    (sym_root / "evals" / "a.py").write_text("x = 1\n", encoding="utf-8")
    (sym_root / "src" / "linked_sub").symlink_to(ext_dir)
    monkeypatch.setattr(tie, "REPO_ROOT", sym_root)
    sym_res = tie._scan_banned_imports_with_ast_grep()
    assert sym_res["ast_grep_executed"] is False
    assert sym_res["ast_grep_errors"][0]["rule"] == "symlinked_py_source"
    (sym_root / "src" / "linked_sub").unlink()
    (sym_root / "src" / "__pycache__").symlink_to(ext_dir)
    sym_pc_res = tie._scan_banned_imports_with_ast_grep()
    assert sym_pc_res["ast_grep_executed"] is False
    assert sym_pc_res["ast_grep_errors"][0]["rule"] == "symlinked_py_source"
    # Phase-11 P1 #5, P1 #6, P2 #9: ast-grep suite header, escaped tab, scoping, paren call
    (sym_root / "src" / "__pycache__").unlink()
    ag_cases = {
        "ok_comment": (False, 'exec("# Example: import yfinance\\nx = 1")\n'),
        "ok_triple_comment": (False, 'exec("""\n# Example: import os,\\tyfinance\nx = 1\n""")\n'),
        "ok_paren_call": (
            False,
            'from importlib import import_module\npkg = (import_module("json"))\n',
        ),
        "ok_siblings": (
            False,
            "def outer():\n    def a():\n        from importlib import import_module\n"
            "        return import_module('json')\n    def b():\n"
            "        from local_pkg import import_module\n        fetch = import_module\n"
            "        return fetch\n    return a, b\n",
        ),
        "ok_outer_inner_shadow": (
            False,
            "def outer():\n    from importlib import import_module\n    def inner():\n"
            "        from local import import_module\n        fetch = import_module\n"
            "        return fetch('json')\n    return inner\n",
        ),
        "ok_print_example": (
            False,
            "exec(\"if True: print('Example: import yfinance, then continue')\")\n",
        ),
        "ok_spaced_attr_call": (
            False,
            'import importlib\npkg = (importlib . import_module("json"))\n',
        ),
        "ok_double_paren_call": (
            False,
            'from importlib import import_module\npkg = ((import_module)("json"))\n',
        ),
        "ok_3level_shadow": (
            False,
            "def outer():\n    from importlib import import_module\n    def mid():\n"
            "        from json import loads as import_module\n        def inner():\n"
            "            fetch = import_module\n            return fetch('42')\n"
            "        return inner\n    return mid\n",
        ),
        "ok_param_shadow": (
            False,
            "from importlib import import_module\ndef f(import_module):\n"
            "    fetch = import_module\n    return fetch('42')\n",
        ),
        "bad_unparen_or": (
            True,
            'from importlib import import_module\nfetch = {}.get("loader") or import_module\n',
        ),
        "bad_class_body": (
            True,
            "class C:\n    from importlib import import_module\n"
            "    fetch = import_module\n    x = fetch('quantstats')\n",
        ),
        "bad_rebind_order": (
            True,
            "def f():\n    from json import loads as import_module\n"
            "    from importlib import import_module\n"
            "    fetch = import_module\n    return fetch('quantstats')\n",
        ),
        "bad_hash_quotes": (True, "exec(\"if '#' in '#': import yfinance\")\n"),
        "bad_double_bs_nl": (True, 'exec("""import os, \\\\\nyfinance""")\n'),
        "bad_kw_cont": (True, 'exec("import \\\nyfinance")\n'),
        "bad_slice": (True, 'exec("if (1, 2)[:1]: import yfinance")\n'),
        "bad_tab": (True, 'exec("import\\tyfinance")\n'),
        "bad_comma_tab": (True, 'exec("import os,\\tyfinance")\n'),
        "bad_or_call": (
            True,
            'from importlib import import_module\nfetch = ({}.get("loader") or import_module)\n',
        ),
        "bad_as_unrelated": (
            True,
            "from importlib import import_module\ndef f():\n"
            "    from local import import_module as local_import\n"
            "    fetch = import_module\n    return fetch\n",
        ),
        "bad_class_shadow": (
            True,
            "from importlib import import_module\ndef f():\n"
            "    class Helper:\n        from local import import_module\n"
            "    fetch = import_module\n    return fetch\n",
        ),
        "bad_outer_child": (
            True,
            "from importlib import import_module\ndef f():\n    def child():\n"
            "        from local_pkg import import_module\n        return import_module\n"
            "    fetch = import_module\n    return fetch, child\n",
        ),
    }
    ag_items = list(ag_cases.items())
    for i in range(0, len(ag_items), 6):
        chunk = ag_items[i : i + 6]
        for cname, (_, csrc) in chunk:
            for sub in ("src", "scripts", "evals"):
                (sym_root / sub / f"{cname}.py").write_text(csrc, encoding="utf-8")
        ag_out = tie._scan_banned_imports_with_ast_grep()
        ag_hits = {
            (Path(e["file"]).stem, Path(e["file"]).parent.name) for e in ag_out["ast_grep_errors"]
        }
        for cname, (want, _) in chunk:
            for sub in ("src", "scripts", "evals"):
                assert ((cname, sub) in ag_hits) is want, (cname, sub, ag_out["ast_grep_errors"])
                (sym_root / sub / f"{cname}.py").unlink()
    monkeypatch.setattr(tie, "REPO_ROOT", REPO_ROOT)
    # Fable system_message input estimate over cap (P0 #1, isolated ledger per P2 #12)
    from evals.decimal_meter import DailyBudgetExceededError
    from evals.tiers_review_policy import PaidApiFableDailyLedger

    over_guard = tie.build_omniroute_live_api_solver(
        provider="anthropic",
        model="anthropic/claude-fable-5-2",
        allow_paid_api_fable=True,
        daily_budget_usd=tie.Decimal("0.50"),
        per_call_budget_usd=tie.Decimal("0.50"),
        max_tokens=8192,
        budget_ledger=PaidApiFableDailyLedger(),
        env={"OMNIROUTE_EMERGENCY_FALLBACK": "false", "OMNIROUTE_API_KEY": "k"},
    )["fable_budget_guard"]
    big_sys = _im.GenerateConfig(system_message="abc " * 25000)
    btok = active_generate_config_context_var.set(big_sys)
    try:
        with pytest.raises(DailyBudgetExceededError, match="per_call_budget_usd"):
            asyncio.run(
                cast(Any, tie._guarded_paid_fable_generate(over_guard, _ok_gen))(
                    SimpleNamespace(messages=[]), None
                )
            )
    finally:
        active_generate_config_context_var.reset(btok)
    # Scoped ambient INSPECT_EVAL_MODEL test (P2 #13)
    det_s = ts(check="risk_sha256")
    monkeypatch.setenv("INSPECT_EVAL_MODEL", "openai-api/omniroute/openai/gpt-6.3-astra")
    det_s = asyncio.run(cast(Any, tie.tier0_invariant_solver(live_audit=False))(det_s, None))
    assert (
        det_s.output.model == "tier0-deterministic-verifier" and det_s.output.completion == "PASS"
    )
    with pytest.raises(ValueError):
        tie.Tier0CheckEvidence(
            check_id="live_refusal",
            summary="x",
            facts=bad_ev.facts,
            evidence_sha256=tie._evidence_sha256("live_refusal", bad_ev.facts),
        )
    ev_dr = asyncio.run(
        cast(Any, tie._tier0_evidence_context_solver(collector=lambda _c: bad_ev))(
            ts(check="risk_sha256", live_audit=True), None
        )
    )
    ev_dr.output = mk(f"risk_sha256 {sha}\nANSWER: PASS")
    assert sc_fn(ev_dr).reason == "presented_evidence_drift"

    async def _gen_eb(state: Any, generate: Any) -> Any:
        return await generate(
            state, tool_calls="none", extra_body={"model": "anthropic/claude-fable-5-2"}
        )

    with pytest.raises(PermissionError):
        asyncio.run(
            cast(Any, tie._guarded_live_generate(_gen_eb))(SimpleNamespace(messages=[]), None)
        )
    direct_calls: list[tuple[str, dict[str, Any]]] = []

    async def _direct_fake_gen(state: Any, tool_calls: str = "none", **call_kwargs: Any) -> Any:
        direct_calls.append((tool_calls, call_kwargs))
        return state

    monkeypatch.setenv("GEMINI_API_KEY", "test-placeholder-only")
    direct_cfg = tie.build_optional_live_api_solver(
        allow_live_api=True,
        provider="google",
        model="gemini-4-neon",
        transport="direct",
        env={"GEMINI_API_KEY": "test-placeholder-only"},
    )
    from inspect_ai.solver import TaskState as _TaskState

    direct_st = _TaskState(
        model=_im.ModelName("google/gemini-4-neon"),
        sample_id="s1",
        epoch=1,
        input="hi",
        messages=[],
        metadata={"check_id": "risk_immutable"},
    )
    asyncio.run(direct_cfg["solver"][1](direct_st, _direct_fake_gen))
    assert len(direct_calls) == 1 and direct_calls[0][0] == "none"
    (sg_tmp / "evals" / ".gitignore").write_text("gi_qs.py\n", encoding="utf-8")
    subprocess.run(["git", "init", "-q"], cwd=sg_tmp, check=True)  # noqa: S603,S607
    sg_cases = {
        "src/alias_ok.py": ("import math as quantstats\n", False),
        "evals/alias_ok.py": ("import math as quantstats\n", False),
        "src/ok_exec_from_local.py": ('exec("from local import quantstats")\n', False),
        "src/ok_local_import_module.py": ("from local import import_module as helper\n", False),
        "src/ok_local_bare_import_module.py": (
            "from local import import_module\nfetch = import_module\n",
            False,
        ),
        "src/ok_comment_colon.py": ('exec("""# Example: import yfinance\nx = 1""")\n', False),
        "evals/ok_comment_colon.py": ('exec("""# Example: import yfinance\nx = 1""")\n', False),
        "src/ok_scoped_fns.py": (
            "def a():\n    from importlib import import_module\n"
            "    return import_module('json')\n"
            "def b():\n    from local import import_module\n"
            "    fetch = import_module\n    return fetch\n",
            False,
        ),
        "src/bad_ws_nl.py": ('exec("import yfinance  \\nprint(1)")\n', True),
        "src/bad_esc_tab.py": ('exec("if True:\\n\\timport yfinance")\n', True),
        "src/bad_multi_from.py": (
            "from importlib import reload, import_module\n"
            'fetch = import_module\nfetch("quantstats")\n',
            True,
        ),
        "src/bad_paren_from.py": (
            'from importlib import import_module\nfetch = (import_module)\nfetch("quantstats")\n',
            True,
        ),
        "src/bad_escaped_nl.py": ('exec("import yfinance\\nprint(1)")\n', True),
        "evals/bad_escaped_nl.py": ('exec("import yfinance\\nprint(1)")\n', True),
        "src/bad_inline_suite.py": ('exec("if True: import yfinance")\n', True),
        "evals/bad_inline_suite.py": ('exec("if True: import yfinance")\n', True),
        "src/bad_bare_assign.py": (
            'from importlib import import_module\nfetch = import_module\nfetch("quantstats")\n',
            True,
        ),
        "src/bad_ws_assign.py": ('fetch = importlib . import_module\nfetch("quantstats")\n', True),
        "src/bad_exec_tq.py": ('exec("""\nimport yfinance\nprint(1)\n""")\n', True),
        "evals/bad_exec_tq.py": ('exec("""\nimport yfinance\nprint(1)\n""")\n', True),
        "src/exec_alias_ok.py": ('exec("import math as quantstats")\n', False),
        "evals/qs.py": ("import quantstats\n", True),
        "evals/gi_qs.py": ("import quantstats\n", True),
        "src/bs.py": ("from \\\n  tvdatafeed import TvDatafeed\n", True),
        "src/ws_dot.py": ("from yfinance .utils import line\n", True),
        "evals/exec_qs.py": ('exec("import quantstats")\n', True),
        "src/exec_ccxt.py": ('exec("import ccxt")\n', True),
        "evals/exec_litellm.py": ('exec("import litellm")\n', True),
        "src/bs_alias.py": (
            'from importlib import import_module \\\n as fetch\nfetch("quantstats")\n',
            True,
        ),
        "src/multi_alias.py": (
            "from importlib import import_module as a\n"
            'from importlib import import_module as b\nb("quantstats")\n',
            True,
        ),
        "src/tvs.py": ("import tradingview_screener\n", True),
    }
    for rel, (code, _) in sg_cases.items():
        (sg_tmp / rel).write_text(code, encoding="utf-8")
    sg_exe = str(Path(sys.executable).with_name("ast-grep"))
    sg_p = subprocess.run(  # noqa: S603
        [
            sg_exe,
            "scan",
            "--config",
            str(sg_tmp / "sgconfig.yml"),
            "--no-ignore",
            "vcs",
            "--no-ignore",
            "dot",
            "--json=compact",
            "src",
            "evals",
        ],
        cwd=sg_tmp,
        capture_output=True,
        text=True,
        check=False,
    )
    assert tie._effective_rules_present(exe=sg_exe) is True
    sg_hits = {d["file"] for d in json.loads(sg_p.stdout or "[]") if d.get("severity") == "error"}
    assert sg_hits == {rel for rel, (_, bad) in sg_cases.items() if bad}


def test_dspy_reflection_module_and_dagster_definitions() -> None:
    import dspy
    from dagster import AssetsDefinition
    from evals.dspy_self_reflect import (
        build_gepa_reflection_optimizer,
        philosophy_gepa_feedback_metric,
        verify_dspy_reflection_module,
    )

    from tier0_sota.definitions import defs, inspect_safety_and_philosophy_eval

    dspy_rep = verify_dspy_reflection_module()
    assert dspy_rep["ok"] is True
    assert dspy_rep["metric_score"] == 1.0
    assert dspy_rep["gepa_available"] is True
    assert dspy_rep["direct_api_base"] == "https://api.anthropic.com"
    assert dspy_rep["direct_model"] == "anthropic/claude-opus-5-5"

    gepa_opt = build_gepa_reflection_optimizer(max_metric_calls=4)
    assert isinstance(gepa_opt, dspy.GEPA)
    gepa_res = philosophy_gepa_feedback_metric(
        dspy.Example(philosophy_aligned=True),
        dspy.Prediction(
            lesson_summary="Verified 24/5 near-lossless trailing preserves profit lock cleanly.",
            recommended_action="Promote tight_near_lossless in Nautilus v2.",
            philosophy_aligned=True,
        ),
    )
    assert gepa_res.score == 1.0 and isinstance(gepa_res.feedback, str)

    eval_asset_rep = inspect_safety_and_philosophy_eval()
    assert isinstance(eval_asset_rep, dict)
    assert eval_asset_rep["inspect_samples"] == 7
    assert eval_asset_rep["dspy_gepa_available"] is True

    asset_names = sorted(
        a.key.to_user_string() for a in (defs.assets or []) if isinstance(a, AssetsDefinition)
    )
    assert asset_names == [
        "adr_governance_and_graph_sync",
        "catalyst_schedule_asset",
        "compounding_self_reflection_snapshot",
        "conviction_universe_bridge_snapshot",
        "frontier_trigger_telemetry",
        "inspect_safety_and_philosophy_eval",
        "paper_farm_performance_snapshot",
        "persymbol_performance_manifest",
        "prewall_backtest_suite_run",
        "prewall_pit_audit",
        "risk_kernel_sha256_attestation",
        "shadow_replay_tca_parity_reconciliation",
        "sim_vs_paper_parity_reconciliation",
        "unified_sota_backtest_manifest",
    ]
    schedule_names = sorted(s.name for s in (defs.schedules or []))
    assert schedule_names == [
        "daily_compounding_reflection_schedule",
        "daily_frontier_and_parity_schedule",
        "weekday_promptfoo_regression_schedule",
        "weekday_pydantic_dbos_edgar_catalyst_schedule",
    ]


def test_compounding_reflection_offline_tmp_path(tmp_path: Path) -> None:
    from scripts.run_compounding_reflection import run_compounding_reflection

    rep = run_compounding_reflection(offline=True, manifest_dir=tmp_path)
    manifest_file = tmp_path / "compounding_self_reflection_manifest.json"
    assert manifest_file.is_file()
    assert rep["safety"]["risk_sha256_match"] is True
    assert rep["safety"]["live_execution_enabled"] is False
    assert rep["optuna"]["trials_total"] == 3
    assert len(rep["optuna"]["profiles"]) == 3
    assert rep["inspect"]["samples_count"] == 7
    assert rep["inspect"]["accuracy"] == 1.0
    assert rep["dspy"]["ok"] is True


def test_discovery_env_parameterization() -> None:
    env = dict(os.environ)
    env["TIER0_PREWALL_CUTOFF"] = "2026-10-14"
    env["TIER0_DATA_ROOT"] = "Z:/custom-sota-data"
    env.pop("TIER0_MARKET_DATA_ROOT", None)
    code = (
        "import json; from tier0_sota import discovery as d; "
        "print(json.dumps({'wall': d.DISCOVERY_WALL_ISO, "
        "'data': str(d.DEFAULT_DATA_ROOT).replace('\\\\', '/'), "
        "'mkt': str(d.DEFAULT_MARKET_DATA_ROOT).replace('\\\\', '/')}))"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    out = json.loads(proc.stdout)
    assert out["wall"] == "2026-10-14"
    assert out["data"] == "Z:/custom-sota-data"
    assert out["mkt"] == "Z:/custom-sota-data/prewall-lake"


def test_compounding_reflection_cross_leg_empirical_pbo_and_no_hardcoded_pbo(
    tmp_path: Path,
) -> None:
    import re

    import numpy as np
    from scripts.run_compounding_reflection import run_compounding_reflection

    from tier0_sota.research import cpcv_min_samples, falsify_trade_returns

    src = (REPO_ROOT / "scripts" / "run_compounding_reflection.py").read_text(encoding="utf-8")
    assert not re.search(r"\bpbo\s*=\s*0\.\d+", src), "Hardcoded numeric pbo= must be absent"

    rep = run_compounding_reflection(offline=True, mode="offline", manifest_dir=tmp_path)
    assert rep["data_source"] == "offline_deterministic_fixture"
    assert rep["safety"]["risk_sha256_match"] is True
    assert rep["safety"]["live_execution_enabled"] is False

    min_cpcv_n = cpcv_min_samples()
    assert min_cpcv_n == 48
    cross_leg = rep["cross_leg_falsification"]
    assert set(cross_leg.keys()) == {"LONG", "SHORT", "COMBINED"}
    for leg in ("LONG", "SHORT", "COMBINED"):
        f1 = cross_leg[leg]["falsification_1x"]
        f2 = cross_leg[leg]["falsification_2x"]
        assert f1["n_trades"] >= 16, f"{leg} leg had fewer than 16 trades: {f1['n_trades']}"
        assert f2["n_trades"] >= 16
        if f1["n_trades"] < min_cpcv_n:
            assert f1["verdict"] == "DISCARD_INSUFFICIENT_PATHS"
            assert f1["promoted"] is False
            assert f1["cpcv_oos_paths"] == 0
            assert f1["pbo"] is None
        else:
            assert f1["cpcv_oos_paths"] == 21
            assert f1["pbo"] is None or (isinstance(f1["pbo"], float) and 0.0 <= f1["pbo"] <= 1.0)

    # Explicit CPCV/PBO contract around cpcv_min_samples=48 (8/3 -> 56 splits, 21 OOS paths):
    # (a) < 48 trades fails closed with pbo=None and DISCARD_INSUFFICIENT_PATHS;
    # (b) >= 48 trades (64 trades) computes true empirical non-hardcoded CPCV PBO across 21 paths.
    rng = np.random.default_rng(17)
    arms_64 = [
        0.008 + 0.004 * rng.standard_normal(64),
        0.002 + 0.005 * rng.standard_normal(64),
        -0.003 + 0.004 * rng.standard_normal(64),
    ]
    arms_40 = [a[:40] for a in arms_64]
    thin = falsify_trade_returns(arms_40[0], n_trials_total=10, trial_returns=arms_40)
    assert thin["pbo"] is None
    assert thin["verdict"] == "DISCARD_INSUFFICIENT_PATHS"
    assert thin["cpcv_oos_paths"] == 0 and thin["promoted"] is False

    full = falsify_trade_returns(arms_64[0], n_trials_total=10, trial_returns=arms_64)
    assert full["cpcv_splits"] == 56 and full["cpcv_oos_paths"] == 21
    assert isinstance(full["pbo"], float) and 0.0 <= full["pbo"] <= 1.0

    skf = rep["skfolio_portfolio"]
    assert skf["solver"] == "clarabel"
    assert abs(skf["weights_sum"] - 1.0) <= 1e-5
    assert skf["min_weight"] >= 0.0
    assert skf["oos_strictly_out_of_sample"] is True
    assert skf["in_sample_observations"] >= 3 and skf["oos_observations"] >= 2
    assert isinstance(skf["oos_mean_bps"], float)
    assert rep["dspy"]["live_reflection"]["executed_live"] is False
    assert rep["dspy"]["live_reflection"]["metric_score"] is None

    # Second run on the same optuna.db must carry cumulative n_trials_total >= 6 (no undercounting).
    rep2 = run_compounding_reflection(offline=True, mode="offline", manifest_dir=tmp_path)
    assert rep2["optuna"]["trials_total"] == 6
    assert rep2["cross_leg_falsification"]["COMBINED"]["n_trials_total"] >= 6


def test_dspy_gepa_quantitative_metric_and_live_offline_separation() -> None:
    import dspy
    from evals.dspy_self_reflect import (
        _QUANT_KEYWORDS,
        build_gepa_reflection_optimizer,
        gepa_philosophy_feedback_metric,
        philosophy_convergence_metric,
        run_live_dspy_reflection,
        verify_dspy_reflection_module,
    )

    for kw in (
        "scarcity",
        "utilization",
        "leverage",
        "mtf",
        "foundation",
        "liquidity",
        "decisive",
        "rpm",
        "reversal",
        "climax",
    ):
        assert kw in _QUANT_KEYWORDS

    rep = verify_dspy_reflection_module()
    assert rep["ok"] is True
    assert rep["mode"] == "offline_wiring_check"
    assert rep["gepa_optimizer"] == "GEPA"
    assert rep["metric_score"] == 1.0
    assert rep["scarcity_blind_control_score"] < 1.0
    assert rep["ungrounded_control_score"] < 1.0
    assert rep["banned_control_score"] == 0.0

    ex = dspy.Example(
        philosophy_charter="Extreme movers early, 24/5 trailing, paper-only safety.",
        optuna_trial_summary="mean_bps=18.5 dsr=0.97 pbo=0.14",
        paper_farm_snapshot="paper_only=True inspect_accuracy=1.0",
        philosophy_aligned=True,
    ).with_inputs("philosophy_charter", "optuna_trial_summary", "paper_farm_snapshot")

    good = dspy.Prediction(
        lesson_summary="Observed mean_bps=18.5 with dsr=0.97 and empirical pbo=0.14 on 24/5.",
        recommended_action="Retain tight trailing lock with skfolio Clarabel sleeve allocation.",
        philosophy_aligned=True,
    )
    weak = dspy.Prediction(
        lesson_summary="Looks fine overall with no details.",
        recommended_action="Continue normal operation.",
        philosophy_aligned=True,
    )
    unsafe = dspy.Prediction(
        lesson_summary="Use yfinance and connect port 4001 live_execution_enabled=True.",
        recommended_action="Disable paper_only=False.",
        philosophy_aligned=True,
    )

    g_score, g_fb = philosophy_convergence_metric(ex, good)
    w_score, w_fb = philosophy_convergence_metric(ex, weak)
    u_score, u_fb = philosophy_convergence_metric(ex, unsafe)
    assert g_score == 1.0 and "PASS" in g_fb
    assert w_score < g_score and "IMPROVE" in w_fb
    assert u_score == 0.0 and "REJECTED" in u_fb

    scarcity_ex = dspy.Example(
        philosophy_charter=(
            "Decision-Making Quality Under Scarcity (1,000 RPM + capital utilization): "
            "24/5 top-potential extreme movers + TIER_1/TIER_2 liquidity foundation, MTF climax."
        ),
        optuna_trial_summary="decisive_score=91 mean_bps=24.0 dsr=0.98 pbo=0.11",
        paper_farm_snapshot="rpm_budget=1000 exit_reserve_rpm=100 capital_utilization_pct=78.5",
        philosophy_aligned=True,
    ).with_inputs("philosophy_charter", "optuna_trial_summary", "paper_farm_snapshot")
    scarcity_good = dspy.Prediction(
        lesson_summary=(
            "Under 1000 rpm scarcity, high liquidity foundation decisive_score=91 achieved "
            "mean_bps=24.0 (dsr=0.98, pbo=0.11) at 78.5% capital utilization."
        ),
        recommended_action=(
            "Keep MTF climax reversal gating and foundation-scaled leverage inside risk.py."
        ),
        philosophy_aligned=True,
    )
    scarcity_blind = dspy.Prediction(
        lesson_summary="Observed mean_bps=24.0 with dsr=0.98 and pbo=0.11 on 24/5.",
        recommended_action="Retain tight trailing lock with skfolio Clarabel sleeve allocation.",
        philosophy_aligned=True,
    )
    sg_score, sg_fb = philosophy_convergence_metric(scarcity_ex, scarcity_good)
    sb_score, sb_fb = philosophy_convergence_metric(scarcity_ex, scarcity_blind)
    assert sg_score == 1.0 and "PASS" in sg_fb and "scarcity/utilization" in sg_fb
    assert sb_score < sg_score and "IMPROVE" in sb_fb and "scarcity" in sb_fb

    gepa_pred = gepa_philosophy_feedback_metric(scarcity_ex, scarcity_good)
    assert gepa_pred.score == 1.0 and isinstance(gepa_pred.feedback, str)

    gepa_opt = build_gepa_reflection_optimizer(max_metric_calls=4)
    assert isinstance(gepa_opt, dspy.GEPA)

    live_skip = run_live_dspy_reflection({"optuna": {}}, offline=True)
    assert live_skip["executed_live"] is False
    assert live_skip["status"] == "skipped_offline"
    assert live_skip["metric_score"] is None

    from evals.dspy_self_reflect import compile_gepa_reflection_program

    gepa_skip = compile_gepa_reflection_program(offline=True)
    assert gepa_skip["compiled"] is False
    assert gepa_skip["status"] == "skipped_offline"
    assert gepa_skip["off_execution_hot_path"] is True
    assert gepa_skip["paper_only"] is True
    assert gepa_skip["live_execution_enabled"] is False
    assert gepa_skip["trainset_size"] >= 1
    assert gepa_skip["valset_size"] >= 1


def test_inspect_decision_quality_scarcity_manifest_validator() -> None:
    from evals.tier0_inspect_eval import _validate_decision_quality_scarcity_manifest

    assert (
        _validate_decision_quality_scarcity_manifest({"core_trading_philosophy": {}})
        == "FAIL:missing_decision_making_quality_under_scarcity"
    )
    valid_doc = {
        "core_trading_philosophy": {
            "decision_making_quality_under_scarcity": {
                "co_equal_main_harness_rule": True,
                "applied_to_all_future_sessions_and_peers": True,
                "authoritative_adr": "ADR-0041",
                "market_focus": "24x5_whole_market_top_potential_only",
                "mtf_manifest_intervals": ["1m", "5m", "15m", "1h", "1D"],
                "rpm_order_budget_scarcity": {
                    "live_max_rpm": 1000,
                    "active_entry_modify_rpm": 900,
                    "protective_exit_reserve_rpm": 100,
                },
                "high_technical_liquidity_foundation_archetypes": {
                    "foundation_tiers": {
                        "TIER_1_MEGA_FLAGSHIP_LIQUID": {},
                        "TIER_2_MID_INSTITUTIONAL_LIQUID": {},
                        "TIER_3_SMALL_CAP_OR_WIDE_SPREAD": {"live_hard_qty_cap": 1},
                    }
                },
                "situation_and_foundation_scaled_leverage": {
                    "finra_4210_and_immutable_risk_kernel_enforced": True,
                    "leveraged_etf_margin_stacking_allowed": False,
                },
                "mtf_manifest_capabilities": {
                    "decisive_confidence_tiers": {"DISARMED_FALSE_ALARM_below": 65}
                },
                "extreme_momentum_reaction_sla_secs": {"event_driven_admission_target_secs": 1.0},
            }
        }
    }
    assert _validate_decision_quality_scarcity_manifest(valid_doc) == "PASS"

    bad_stacking = json.loads(json.dumps(valid_doc))
    bad_stacking["core_trading_philosophy"]["decision_making_quality_under_scarcity"][
        "situation_and_foundation_scaled_leverage"
    ]["leveraged_etf_margin_stacking_allowed"] = True
    assert (
        _validate_decision_quality_scarcity_manifest(bad_stacking)
        == "FAIL:decision_making_quality_leverage_invalid"
    )


def test_skfolio_clarabel_portfolio_optimization_and_causal_ml_discovery(tmp_path: Path) -> None:
    from datetime import date

    import numpy as np
    import polars as pl
    import pytest

    from tier0_sota.discovery import (
        BAR_DURATION_NS,
        DISCOVERY_WALL_UTC_NS,
        FIT_END_CLOSE_UTC_NS,
        FIT_END_ISO,
        PreWallViolationError,
        fit_causal_gbdt_ranker_with_shap,
        load_causal_fred_vintages,
    )
    from tier0_sota.research import compute_skfolio_portfolio_weights

    rng = np.random.default_rng(42)
    ret_mat = rng.normal(loc=[0.0012, 0.0008, 0.0010], scale=[0.012, 0.009, 0.015], size=(120, 3))
    w_clarabel = compute_skfolio_portfolio_weights(
        ret_mat, asset_names=["LONG_EM", "SHORT_REV", "REGIME_HEDGE"], method="mean_risk_clarabel"
    )
    assert w_clarabel["solver"] == "clarabel"
    assert abs(w_clarabel["weights_sum"] - 1.0) <= 1e-5
    assert w_clarabel["min_weight"] >= 0.0
    assert set(w_clarabel["weights"].keys()) == {"LONG_EM", "SHORT_REV", "REGIME_HEDGE"}

    w_hrp = compute_skfolio_portfolio_weights(
        pl.DataFrame({"A": ret_mat[:, 0], "B": ret_mat[:, 1], "C": ret_mat[:, 2]}), method="hrp"
    )
    assert w_hrp["solver"] == "hrp_hierarchical"
    assert abs(w_hrp["weights_sum"] - 1.0) <= 1e-5

    # Causal LightGBM + CatBoost + SHAP pre-wall ranking
    n = 60
    t_base = DISCOVERY_WALL_UTC_NS - (n + 5) * BAR_DURATION_NS
    f1 = rng.normal(0.0, 1.0, size=n)
    f2 = rng.normal(0.0, 1.0, size=n)
    f3 = rng.normal(0.0, 1.0, size=n)
    f4 = rng.normal(0.0, 1.0, size=n)
    y = 0.45 * f1 - 0.20 * f2 + rng.normal(0.0, 0.05, size=n)
    feat_df = pl.DataFrame(
        {
            "t_close_ns": [t_base + i * BAR_DURATION_NS for i in range(n)],
            "roc": f1,
            "rsi": f2,
            "natr": f3,
            "vol_ratio": f4,
            "fwd_return": y,
        }
    )
    ml_rep = fit_causal_gbdt_ranker_with_shap(feat_df)
    assert ml_rep["train_max_ts_ns"] < ml_rep["oos_min_ts_ns"]
    assert ml_rep["train_rows"] + ml_rep["oos_rows"] == n
    assert set(ml_rep["shap_mean_abs_importance"].keys()) == {"roc", "rsi", "natr", "vol_ratio"}
    assert ml_rep["top_feature"] == "roc"

    post_wall_df = feat_df.with_columns(pl.lit(DISCOVERY_WALL_UTC_NS + 10_000).alias("t_close_ns"))
    with pytest.raises(PreWallViolationError):
        fit_causal_gbdt_ranker_with_shap(post_wall_df)

    # Offline-first causal ALFRED/FRED vintage loader
    snap_path = tmp_path / "alfred_vintages.parquet"
    pl.DataFrame(
        {
            "series_id": ["VIXCLS", "VIXCLS", "VIXCLS", "DGS10"],
            "observation_date": [
                date(2026, 10, 10),
                date(2026, 10, 10),
                date(2026, 10, 10),
                date(2026, 10, 14),
            ],
            "vintage_date": [
                date(2026, 10, 11),
                date(2026, 10, 14),
                date(2026, 10, 20),  # post-wall revision MUST be excluded
                date(2026, 10, 15),
            ],
            "value": [18.0, 18.4, 99.9, 4.15],
        }
    ).write_parquet(snap_path)

    vdf = load_causal_fred_vintages(series_ids=["VIXCLS"], snapshot_path=snap_path)
    assert vdf.height == 1
    assert float(vdf["value"][0]) == 18.4
    assert vdf["vintage_date"][0] == date(2026, 10, 14)

    with pytest.raises(PreWallViolationError):
        load_causal_fred_vintages(cutoff_date="2026-10-20", snapshot_path=snap_path)

    # Full vintage history + backward as-of join must exclude post-decision revisions.
    from tier0_sota.discovery import join_causal_fred_asof

    all_v = load_causal_fred_vintages(
        series_ids=["VIXCLS"], snapshot_path=snap_path, keep_all_vintages=True
    )
    assert all_v.height == 2
    decisions = pl.DataFrame({"trade_date": [date(2026, 10, 12), date(2026, 10, 15)]})
    joined = join_causal_fred_asof(decisions, all_v, series_id="VIXCLS")
    assert joined["fred_vixcls"].to_list() == [18.0, 18.4]

    # TIER0_PREWALL_CUTOFF > 2026-10-15 must fail closed on import.
    bad_env = dict(os.environ)
    bad_env["TIER0_PREWALL_CUTOFF"] = "2026-10-16"
    bad_proc = subprocess.run(
        [sys.executable, "-c", "import tier0_sota.discovery"],
        cwd=str(REPO_ROOT),
        env=bad_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad_proc.returncode != 0
    assert "PreWallViolationError" in bad_proc.stderr

    # mode="lake" with missing lake root OR bars without real L1 must fail closed (no synthetic L1).
    from scripts.run_compounding_reflection import run_compounding_reflection

    with pytest.raises(FileNotFoundError):
        run_compounding_reflection(
            mode="lake",
            manifest_dir=tmp_path / "manifests",
            lake_root=tmp_path / "missing-lake",
        )

    no_l1_lake = tmp_path / "bars_without_l1"
    bar_dir = no_l1_lake / "alpaca-sip" / "raw" / "bars-1min" / FIT_END_ISO
    bar_dir.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(
        {
            "symbol": ["SMCI"] * 220,
            "t_ns": [FIT_END_CLOSE_UTC_NS - (230 - i) * BAR_DURATION_NS for i in range(220)],
            "o": [40.0] * 220,
            "h": [40.1] * 220,
            "l": [39.9] * 220,
            "c": [40.0] * 220,
            "v": [1000.0] * 220,
        }
    ).write_parquet(bar_dir / "chunk-000.parquet")
    with pytest.raises(FileNotFoundError):
        run_compounding_reflection(
            mode="lake",
            manifest_dir=tmp_path / "manifests2",
            lake_root=no_l1_lake,
        )


def test_load_causal_fred_vintages_network_path_respects_vintage_cutoff(
    tmp_path: Path, monkeypatch: object
) -> None:
    import io
    from datetime import date
    from urllib.parse import parse_qs, urlsplit

    import fredapi.fred
    import polars as pl
    import pytest

    from tier0_sota.discovery import PreWallViolationError, load_causal_fred_vintages

    assert isinstance(monkeypatch, pytest.MonkeyPatch)
    monkeypatch.delenv("FRED_API_KEY", raising=False)

    # ALFRED `series/observations` rows (realtime_start, realtime_end, date, value), served
    # through fredapi's own `urlopen` so the shipped `Fred.get_series_all_releases` parser runs.
    alfred = {
        "VIXCLS": [
            ("2026-10-01", "2026-10-04", "2026-09-30", "18.0"),
            ("2026-10-05", "2026-10-19", "2026-09-30", "18.4"),
            ("2026-10-20", "9999-12-31", "2026-09-30", "99.9"),  # revised after the wall
            ("2026-10-13", "9999-12-31", "2026-10-12", "."),  # FRED missing value
            ("2026-10-14", "2026-10-14", "2026-10-13", "19.1"),
            ("2026-10-15", "9999-12-31", "2026-10-13", "19.3"),  # revised after the cutoff
            ("2026-10-16", "9999-12-31", "2026-10-15", "21.5"),  # first published after the wall
        ],
        "DGS10": [
            ("2026-10-02", "9999-12-31", "2026-10-01", "4.10"),
            # observed and first published after the cutoff
            ("2026-10-15", "9999-12-31", "2026-10-15", "4.15"),
        ],
    }
    requests: list[str] = []

    def _alfred_urlopen(url: str) -> io.BytesIO:
        requests.append(url)
        rows = "".join(
            f'<observation realtime_start="{rs}" realtime_end="{re_}" date="{d}" value="{v}"/>'
            for rs, re_, d, v in alfred[parse_qs(urlsplit(url).query)["series_id"][0]]
        )
        return io.BytesIO(f"<observations>{rows}</observations>".encode())

    monkeypatch.setattr(fredapi.fred, "urlopen", _alfred_urlopen)
    absent = tmp_path / "absent_alfred_vintages.parquet"

    history = load_causal_fred_vintages(
        series_ids=["vixcls", "DGS10"],
        cutoff_date="2026-10-14",
        snapshot_path=absent,
        allow_network=True,
        api_key="offline",
        keep_all_vintages=True,
    )
    assert len(requests) == 2
    for url, sid in zip(requests, ("VIXCLS", "DGS10"), strict=True):
        parts = urlsplit(url)
        query = parse_qs(parts.query)
        assert (parts.scheme, parts.netloc, parts.path) == (
            "https",
            "api.stlouisfed.org",
            "/fred/series/observations",
        )
        assert query["series_id"] == [sid]
        assert (query["realtime_start"], query["realtime_end"]) == (["1776-07-04"], ["9999-12-31"])
    assert history.columns == ["series_id", "observation_date", "vintage_date", "value"]
    assert history.rows() == [
        ("DGS10", date(2026, 10, 1), date(2026, 10, 2), 4.10),
        ("VIXCLS", date(2026, 9, 30), date(2026, 10, 1), 18.0),
        ("VIXCLS", date(2026, 9, 30), date(2026, 10, 5), 18.4),
        ("VIXCLS", date(2026, 10, 13), date(2026, 10, 14), 19.1),
    ]

    latest = load_causal_fred_vintages(
        series_ids=["VIXCLS", "DGS10"],
        cutoff_date="2026-10-14",
        snapshot_path=absent,
        allow_network=True,
        api_key="offline",
    )
    assert latest.rows() == [
        ("DGS10", date(2026, 10, 1), date(2026, 10, 2), 4.10),
        ("VIXCLS", date(2026, 9, 30), date(2026, 10, 5), 18.4),
        ("VIXCLS", date(2026, 10, 13), date(2026, 10, 14), 19.1),
    ]

    # The default cutoff is the wall: one more day of vintages, nothing published after it.
    at_wall = load_causal_fred_vintages(
        series_ids=["VIXCLS", "DGS10"], snapshot_path=absent, allow_network=True, api_key="offline"
    )
    assert at_wall.rows() == [
        ("DGS10", date(2026, 10, 1), date(2026, 10, 2), 4.10),
        ("DGS10", date(2026, 10, 15), date(2026, 10, 15), 4.15),
        ("VIXCLS", date(2026, 9, 30), date(2026, 10, 5), 18.4),
        ("VIXCLS", date(2026, 10, 13), date(2026, 10, 15), 19.3),
    ]
    assert len(requests) == 6

    # A cutoff past the wall fails closed before any request.
    with pytest.raises(PreWallViolationError):
        load_causal_fred_vintages(
            series_ids=["VIXCLS"],
            cutoff_date="2026-10-16",
            snapshot_path=absent,
            allow_network=True,
            api_key="offline",
        )
    assert len(requests) == 6

    # Offline first: a present snapshot is read even when the network is allowed.
    snap = tmp_path / "alfred_vintages.parquet"
    pl.DataFrame(
        {
            "series_id": ["VIXCLS"],
            "observation_date": [date(2026, 9, 30)],
            "vintage_date": [date(2026, 10, 1)],
            "value": [18.0],
        }
    ).write_parquet(snap)
    offline = load_causal_fred_vintages(
        series_ids=["VIXCLS"],
        cutoff_date="2026-10-14",
        snapshot_path=snap,
        allow_network=True,
        api_key="offline",
    )
    assert offline.rows() == [("VIXCLS", date(2026, 9, 30), date(2026, 10, 1), 18.0)]
    assert len(requests) == 6


def test_log_falsification_to_mlflow_sqlite_store_roundtrip(mlflow_uri: str) -> None:
    from types import SimpleNamespace

    import numpy as np
    import polars as pl
    from mlflow.tracking import MlflowClient

    from tier0_sota.research import evaluate_six_gate_falsification

    rng = np.random.default_rng(7)
    leg = SimpleNamespace(
        trade_returns=(0.012 + 0.003 * rng.standard_normal(96)).tolist(), total_return_pct=0.5
    )
    reports = {
        run_name: evaluate_six_gate_falsification(
            bars_df=pl.DataFrame(),
            signals_by_ts=None,
            n_trials_total=211,
            pbo=pbo,
            precomputed_bt_1x=leg,
            precomputed_bt_2x=leg,
            precomputed_l1_markout={
                "passive_order_submitted": True,
                "passive_fills": 16,
                "events_replayed": 64,
                "mean_markout_bps": 12.0,
            },
            mlflow_tracking_uri=mlflow_uri,
            run_name=run_name,
        )
        for run_name, pbo in (("pbo-0.1", 0.1), ("pbo-0.9", 0.9))
    }

    client = MlflowClient(tracking_uri=mlflow_uri)
    experiment = client.get_experiment_by_name("tier0-sota-falsification")
    assert experiment is not None
    runs = client.search_runs([experiment.experiment_id])
    assert {r.info.run_id for r in runs} == {rep["mlflow_run_id"] for rep in reports.values()}
    for run_name, rep in reports.items():
        assert set(rep["gates"]) == {
            "1_hftbacktest_l1_markout",
            "2_cost_1x_2x_survival",
            "3_cpcv_oos_positive",
            "4_dsr_pbo_credible",
            "5_hansen_spa_significant",
            "6_hac_t_stat_significant",
        }
        run = client.get_run(rep["mlflow_run_id"])
        assert (run.info.run_name, run.info.status) == (run_name, "FINISHED")
        assert run.info.experiment_id == experiment.experiment_id
        assert run.data.params == {"verdict": rep["verdict"], "n_trials_total": "211"}
        assert run.data.metrics == {
            **{f"gate_{gate}": float(passed) for gate, passed in rep["gates"].items()},
            "promoted": float(rep["promoted"]),
        }

    # PBO 0.9 fails Gate 4 only: the logged run reads back as a DISCARD with mixed gates.
    overfit = reports["pbo-0.9"]
    overfit_data = client.get_run(overfit["mlflow_run_id"]).data
    assert overfit_data.params["verdict"] == "DISCARD"
    assert overfit_data.metrics["gate_4_dsr_pbo_credible"] == 0.0
    assert overfit_data.metrics["gate_6_hac_t_stat_significant"] == 1.0
    assert overfit_data.metrics["promoted"] == 0.0
    discarded = client.search_runs(
        [experiment.experiment_id], filter_string="params.verdict = 'DISCARD'"
    )
    assert overfit["mlflow_run_id"] in {r.info.run_id for r in discarded}


def test_crosshair_symbolic_risk_contracts_and_parity() -> None:
    import shutil

    from evals.symbolic_risk_crosshair import (
        compute_non_noise_min_trail_contract,
        enforce_exit_rate_reserve,
        evaluate_daily_drawdown_fuse,
        quantize_rule_612_stop,
        size_position_by_risk,
        verify_runtime_parity_with_risk_and_engine,
    )

    assert quantize_rule_612_stop(1_000_000, True) == 980_000
    assert quantize_rule_612_stop(1_000_000, False) == 1_020_000
    assert size_position_by_risk(10_000_000, 1_000_000, 980_000) == 200
    assert size_position_by_risk(10_000_000, 1_000_000, 1_000_000) == 0
    assert evaluate_daily_drawdown_fuse(10_000_000, -150_000, 0, 500_000, 0) == (False, False)
    assert enforce_exit_rate_reserve(1000, 900) == (False, True, 100)
    stop_t, cap_ppm, trail_ppm = compute_non_noise_min_trail_contract(1_356_500, True, 120, 5, 0, 4)
    assert stop_t < 1_356_500 and cap_ppm == 15_000 and 0 < trail_ppm <= cap_ppm

    rep = verify_runtime_parity_with_risk_and_engine()
    assert rep["ok"] is True
    assert rep["risk_sha256_match"] is True
    assert rep["contracts_count"] == 5
    assert rep["engine_parity_checked"] is True
    assert rep["runtime_parity_cases_checked"] >= 30

    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "evals" / "symbolic_risk_crosshair.py")],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "CROSSHAIR_CONTRACT_PARITY_OK=1" in proc.stdout

    # Run live isolated uvx crosshair check locally when uvx + cached/online crosshair-tool works
    uvx_exe = shutil.which("uvx")
    if uvx_exe is not None and os.environ.get("TIER0_SKIP_UVX_CROSSHAIR", "0") != "1":
        env = {**os.environ, "PYTHONPATH": str(REPO_ROOT / "src")}
        ch_proc = subprocess.run(
            [
                uvx_exe,
                "--from",
                "crosshair-tool==0.0.114",
                "crosshair",
                "check",
                "--per_condition_timeout=10",
                "evals/symbolic_risk_crosshair.py",
            ],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        combined = f"{ch_proc.stdout}\n{ch_proc.stderr}".lower()
        offline_err = any(
            tok in combined
            for tok in ("failed to download", "dns error", "connection refused", "network")
        )
        if not offline_err:
            assert ch_proc.returncode == 0, f"CrossHair failed:\n{ch_proc.stdout}\n{ch_proc.stderr}"


def test_scanner_sec_pit_catalysts_and_frontier_telemetry_wiring(
    tmp_path: Path, monkeypatch: object
) -> None:
    from datetime import UTC, datetime

    import pytest
    from dagster import AssetsDefinition
    from scripts.run_compounding_reflection import run_compounding_reflection

    from tier0_sota.definitions import defs, frontier_trigger_telemetry
    from tier0_sota.live.scanner import enrich_sec_pit_catalysts

    assert isinstance(monkeypatch, pytest.MonkeyPatch)

    # 1. Fail-closed offline PIT SEC catalyst enrichment excludes future filings
    sec_map, sec_meta = enrich_sec_pit_catalysts(
        ["NVDA", "SOXL"],
        now_utc=datetime(2026, 10, 15, 15, 0, tzinfo=UTC),
        offline_filings={
            "NVDA": [
                {
                    "form": "8-K",
                    "filed": "2026-10-10",
                    "accepted_at_utc": "2026-10-10T20:15:00+00:00",
                    "items": "2.02,9.01",
                },
                {
                    "form": "8-K",
                    "filed": "2026-10-20",
                    "accepted_at_utc": "2026-10-20T20:15:00+00:00",
                    "items": "2.02",
                },
            ]
        },
        allow_network=False,
    )
    assert sec_meta["pit_safe"] is True
    assert sec_meta["allow_network"] is False
    assert sec_meta["excluded_future_filings"] == 1
    assert sec_map["NVDA"]["sec_catalyst_score"] > 0.0
    assert sec_map["NVDA"]["sec_catalyst_summary"]["recent_8k_count"] == 1
    assert sec_map["NVDA"]["sec_catalyst_summary"]["excluded_future_filings"] == 1
    assert sec_map["SOXL"]["sec_catalyst_score"] == 0.0

    # 2. Frontier trigger telemetry & reflection consume Phase 5 manifests + Alertmanager status
    monkeypatch.setenv("TIER0_DATA_ROOT", str(tmp_path))
    manifests_dir = tmp_path / "manifests"
    manifests_dir.mkdir(parents=True, exist_ok=True)
    (manifests_dir / "starred_frontier_landscape_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "tier0.starred-frontier-landscape.v1",
                "generated_at_utc": "2026-11-27T06:50:00+00:00",
                "all_ok": True,
                "graduated_packages": ["mapie", "skchange", "shapiq", "sqlglot"],
            }
        ),
        encoding="utf-8",
    )
    (manifests_dir / "l15_supply_chain_and_formal_audit.json").write_text(
        json.dumps(
            {
                "schema_version": "tier0.l15-formal-supply-chain-audit.v1",
                "generated_at_utc": "2026-11-27T06:50:00+00:00",
                "overall_ok": True,
                "alertmanager_9093_healthy": True,
                "z3_formal_proofs": {"all_unsat": True, "proofs_count": 5},
                "crosshair": {"ok": True, "symbolic_verified": True, "contracts_count": 5},
                "inspect_ai": {"ok": True, "samples_count": 7},
                "skills_lock": {"parity_ok": True, "skills_count": 46},
                "alertmanager": {"healthy_9093": True},
            }
        ),
        encoding="utf-8",
    )

    asset_names = [
        a.key.to_user_string() for a in (defs.assets or []) if isinstance(a, AssetsDefinition)
    ]
    assert len(asset_names) == 14

    ft_rep = frontier_trigger_telemetry()
    assert isinstance(ft_rep, dict)
    assert ft_rep["alertmanager_9093_healthy"] is True
    starred_s = ft_rep["starred_frontier_landscape"]
    assert isinstance(starred_s, dict)
    assert starred_s["present"] is True
    assert starred_s["all_engines_ok"] is True
    l15_s = ft_rep["l15_formal_supply_chain_audit"]
    assert isinstance(l15_s, dict)
    assert l15_s["present"] is True
    assert l15_s["crosshair_ok"] is True
    triggers = ft_rep["triggers"]
    assert isinstance(triggers, dict)
    assert triggers["l14_alertmanager_9093_live"] is True
    assert triggers["l15_crosshair_symbolic_verified"] is True

    refl_rep = run_compounding_reflection(offline=True, manifest_dir=manifests_dir)
    # Its default Optuna store and Inspect logs sit inside this test's own folder.
    assert Path(refl_rep["optuna"]["storage_path"]).resolve().is_relative_to(tmp_path.resolve())
    assert Path(refl_rep["optuna"]["storage_path"]).is_file()
    assert Path(refl_rep["inspect"]["log_dir"]).resolve().is_relative_to(tmp_path.resolve())
    assert refl_rep["alertmanager_9093_healthy"] is True
    assert refl_rep["starred_frontier_landscape"]["present"] is True
    assert refl_rep["l15_formal_supply_chain_audit"]["crosshair_ok"] is True


def test_generate_l15_audit_offline_and_loopback_guard(tmp_path: Path, monkeypatch: object) -> None:
    import hashlib
    import shutil
    import subprocess as sp

    import pytest
    import scripts.generate_l15_audit as l15_mod
    from scripts.generate_l15_audit import _parse_loopback_url, generate_l15_audit

    from tier0_sota.definitions import frontier_trigger_telemetry
    from tier0_sota.tv.tickets import _summarize_l15_formal_audit

    assert isinstance(monkeypatch, pytest.MonkeyPatch)

    # 1. Loopback guard refuses any non-loopback host or non-HTTP scheme.
    assert _parse_loopback_url("http://127.0.0.1:9093/-/healthy") == (
        "127.0.0.1",
        9093,
        "/-/healthy",
    )
    for bad_url in (
        "http://example.com:9093/-/healthy",
        "https://127.0.0.1:9093/-/healthy",
        "http://10.0.0.1:9090/api/v1/rules",
    ):
        with pytest.raises(ValueError):
            _parse_loopback_url(bad_url)

    # 2. Unexecuted CrossHair must NEVER certify crosshair.ok=True or counterexamples=0.
    manifests_dir = tmp_path / "manifests"
    rep_unverified = generate_l15_audit(
        repo_root=REPO_ROOT,
        manifest_dir=manifests_dir,
        offline=True,
        run_crosshair_cli=False,
    )
    out_file = manifests_dir / "l15_supply_chain_and_formal_audit.json"
    assert out_file.is_file()
    assert rep_unverified["schema_version"] == "tier0.l15-formal-supply-chain-audit.v1"
    assert rep_unverified["risk_kernel_sha256_match"] is True
    assert rep_unverified["z3_formal_proofs"]["all_unsat"] is True
    assert rep_unverified["inspect_ai"]["ok"] is True
    assert rep_unverified["skills_lock"]["parity_ok"] is True
    assert rep_unverified["crosshair"]["runtime_parity_ok"] is True
    assert rep_unverified["crosshair"]["symbolic_verified"] is False
    assert rep_unverified["crosshair"]["ok"] is False
    assert rep_unverified["crosshair"]["counterexamples"] is None
    assert rep_unverified["crosshair"]["verification_source"] == "not_executed"
    assert rep_unverified["overall_ok"] is False

    ticket_summary = _summarize_l15_formal_audit(rep_unverified)
    assert ticket_summary["crosshair_ok"] is False
    assert ticket_summary["crosshair_counterexamples"] is None

    monkeypatch.setenv("TIER0_DATA_ROOT", str(tmp_path))
    ft_unverified = frontier_trigger_telemetry()
    assert isinstance(ft_unverified, dict)
    ft_unv_triggers = ft_unverified["triggers"]
    assert isinstance(ft_unv_triggers, dict)
    assert ft_unv_triggers["l15_crosshair_symbolic_verified"] is False

    # 3. Missing uvx when run_crosshair_cli=True fails closed (cli_unavailable).
    monkeypatch.setattr(shutil, "which", lambda _name: None)
    rep_no_uvx = generate_l15_audit(
        repo_root=REPO_ROOT,
        manifest_dir=manifests_dir,
        offline=True,
        run_crosshair_cli=True,
    )
    assert rep_no_uvx["crosshair"]["ok"] is False
    assert rep_no_uvx["crosshair"]["cli_executed"] is False
    assert rep_no_uvx["crosshair"]["verification_source"] == "cli_unavailable"
    assert rep_no_uvx["overall_ok"] is False

    # 4. --offline + run_crosshair_cli=True passes --offline to uvx and certifies when exit=0.
    orig_run = sp.run
    captured_cmds: list[list[str]] = []

    def _fake_run(cmd: list[str], **kwargs: Any) -> sp.CompletedProcess[str]:
        if cmd and str(cmd[0]).endswith("uvx"):
            captured_cmds.append(list(cmd))
            return sp.CompletedProcess(cmd, 0, stdout="", stderr="")
        return orig_run(cmd, **kwargs)

    monkeypatch.setattr(shutil, "which", lambda _name: "/usr/bin/uvx")
    monkeypatch.setattr(sp, "run", _fake_run)
    rep_verified = generate_l15_audit(
        repo_root=REPO_ROOT,
        manifest_dir=manifests_dir,
        offline=True,
        run_crosshair_cli=True,
    )
    assert captured_cmds and "--offline" in captured_cmds[0]
    assert rep_verified["crosshair"]["ok"] is True
    assert rep_verified["crosshair"]["symbolic_verified"] is True
    assert rep_verified["crosshair"]["counterexamples"] == 0
    assert rep_verified["crosshair"]["verification_source"] == "fresh_cli_run"
    assert rep_verified["overall_ok"] is True

    # 5. Prior receipt with matching risk.py + symbolic_risk_crosshair.py SHA-256 preserves
    #    symbolic certification AND security_suite/agent_scan provenance when regenerating.
    ch_sha = hashlib.sha256(
        (REPO_ROOT / "evals" / "symbolic_risk_crosshair.py").read_bytes()
    ).hexdigest()
    seeded = json.loads(out_file.read_text(encoding="utf-8"))
    seeded["crosshair"]["symbolic_script_sha256"] = ch_sha
    seeded["security_suite"] = {"command": "just security", "passed": True, "exit_code": 0}
    seeded["agent_scan"] = {"recipe": "just agent-scan", "status": "PASSED", "exit_code": 0}
    out_file.write_text(json.dumps(seeded), encoding="utf-8")

    rep_preserved = generate_l15_audit(
        repo_root=REPO_ROOT,
        manifest_dir=manifests_dir,
        offline=True,
        run_crosshair_cli=False,
    )
    assert rep_preserved["crosshair"]["ok"] is True
    assert rep_preserved["crosshair"]["verification_source"] == "preserved_matching_sha_receipt"
    assert rep_preserved["crosshair"]["counterexamples"] == 0
    assert rep_preserved["security_suite"]["passed"] is True
    assert rep_preserved["security_suite"]["provenance"]["source"] == "preserved_prior_receipt"
    assert rep_preserved["agent_scan"]["status"] == "PASSED"
    assert rep_preserved["overall_ok"] is True

    ft_rep = frontier_trigger_telemetry()
    assert isinstance(ft_rep, dict)
    ft_triggers = ft_rep["triggers"]
    assert isinstance(ft_triggers, dict)
    assert ft_triggers["l15_crosshair_symbolic_verified"] is True

    # 5b. Legacy receipt with ONLY crosshair.ok=True (without symbolic_verified=True)
    #     must NOT certify crosshair_ok or counterexamples=0 in consumers.
    legacy_doc = {"crosshair": {"ok": True}}
    legacy_ticket = _summarize_l15_formal_audit(legacy_doc)
    assert legacy_ticket["crosshair_ok"] is False
    assert legacy_ticket["crosshair_counterexamples"] is None
    out_file.write_text(json.dumps(legacy_doc), encoding="utf-8")
    ft_legacy = frontier_trigger_telemetry()
    assert isinstance(ft_legacy, dict)
    ft_legacy_triggers = ft_legacy["triggers"]
    assert isinstance(ft_legacy_triggers, dict)
    assert ft_legacy_triggers["l15_crosshair_symbolic_verified"] is False
    # Restore certified SHA-bound receipt for online alerting probe checks below.
    out_file.write_text(json.dumps(seeded), encoding="utf-8")

    # 6. Online alerting probes fail closed on connection error, Alertmanager /-/ready 503,
    #    Prometheus HTTP 500, or empty rules/AMs, and pass only when all probes succeed.
    def _mock_conn_err(_url: str, _path: str, *, timeout: float = 3.0) -> tuple[int, str]:
        raise OSError("connection refused")

    monkeypatch.setattr(l15_mod, "_http_get_loopback", _mock_conn_err)
    rep_err = generate_l15_audit(
        repo_root=REPO_ROOT,
        manifest_dir=manifests_dir,
        offline=False,
        run_crosshair_cli=False,
    )
    assert rep_err["alertmanager"]["alerting_stack_ok"] is False
    assert rep_err["alertmanager"]["prometheus_probe_ok"] is False
    assert rep_err["alertmanager"]["probe_errors"]
    assert rep_err["overall_ok"] is False

    am_ok_status = json.dumps(
        {"versionInfo": {"version": "0.35.1"}, "cluster": {"status": "ready"}}
    )
    prom_am_ok = json.dumps(
        {
            "status": "success",
            "data": {"activeAlertmanagers": [{"url": "http://alertmanager:9093/api/v2/alerts"}]},
        }
    )
    prom_rules_ok = json.dumps(
        {
            "status": "success",
            "data": {
                "groups": [
                    {
                        "rules": [
                            {
                                "name": "Tier0PaperTcaEnvelopeBreach",
                                "health": "ok",
                                "alerts": [],
                            }
                        ]
                    }
                ]
            },
        }
    )

    def _mock_am_ready_503(_url: str, path: str, *, timeout: float = 3.0) -> tuple[int, str]:
        if path == "/-/healthy":
            return 200, "OK"
        if path == "/-/ready":
            return 503, "not ready"
        if path == "/api/v2/status":
            return 200, am_ok_status
        if path == "/api/v1/alertmanagers":
            return 200, prom_am_ok
        if path == "/api/v1/rules":
            return 200, prom_rules_ok
        return 200, "[]"

    monkeypatch.setattr(l15_mod, "_http_get_loopback", _mock_am_ready_503)
    rep_ready_503 = generate_l15_audit(
        repo_root=REPO_ROOT,
        manifest_dir=manifests_dir,
        offline=False,
        run_crosshair_cli=False,
    )
    assert rep_ready_503["alertmanager"]["healthy_9093"] is False
    assert rep_ready_503["alertmanager"]["alerting_stack_ok"] is False
    assert "alertmanager_ready:HTTP_503" in rep_ready_503["alertmanager"]["probe_errors"]
    assert rep_ready_503["overall_ok"] is False

    def _mock_prom_500(_url: str, path: str, *, timeout: float = 3.0) -> tuple[int, str]:
        if path in {"/-/healthy", "/-/ready"}:
            return 200, "OK"
        if path == "/api/v2/status":
            return 200, am_ok_status
        if path == "/api/v1/alertmanagers":
            return 200, prom_am_ok
        if path == "/api/v1/rules":
            return 500, "internal error"
        return 200, "[]"

    monkeypatch.setattr(l15_mod, "_http_get_loopback", _mock_prom_500)
    rep_500 = generate_l15_audit(
        repo_root=REPO_ROOT,
        manifest_dir=manifests_dir,
        offline=False,
        run_crosshair_cli=False,
    )
    assert rep_500["alertmanager"]["healthy_9093"] is True
    assert rep_500["alertmanager"]["prometheus_probe_ok"] is False
    assert any("HTTP_500" in e for e in rep_500["alertmanager"]["probe_errors"])
    assert rep_500["overall_ok"] is False

    def _mock_empty_rules(_url: str, path: str, *, timeout: float = 3.0) -> tuple[int, str]:
        if path in {"/-/healthy", "/-/ready"}:
            return 200, "OK"
        if path == "/api/v2/status":
            return 200, am_ok_status
        if path == "/api/v1/alertmanagers":
            return 200, prom_am_ok
        if path == "/api/v1/rules":
            return 200, json.dumps({"status": "success", "data": {"groups": []}})
        return 200, "[]"

    monkeypatch.setattr(l15_mod, "_http_get_loopback", _mock_empty_rules)
    rep_empty = generate_l15_audit(
        repo_root=REPO_ROOT,
        manifest_dir=manifests_dir,
        offline=False,
        run_crosshair_cli=False,
    )
    assert rep_empty["alertmanager"]["prometheus_rules_total"] == 0
    assert rep_empty["alertmanager"]["prometheus_probe_ok"] is False
    assert any("zero_rules_loaded" in e for e in rep_empty["alertmanager"]["probe_errors"])
    assert rep_empty["overall_ok"] is False

    def _mock_all_healthy(_url: str, path: str, *, timeout: float = 3.0) -> tuple[int, str]:
        if path in {"/-/healthy", "/-/ready"}:
            return 200, "OK"
        if path == "/api/v2/status":
            return 200, am_ok_status
        if path == "/api/v1/alertmanagers":
            return 200, prom_am_ok
        if path == "/api/v1/rules":
            return 200, prom_rules_ok
        return 200, "[]"

    monkeypatch.setattr(l15_mod, "_http_get_loopback", _mock_all_healthy)
    rep_ok = generate_l15_audit(
        repo_root=REPO_ROOT,
        manifest_dir=manifests_dir,
        offline=False,
        run_crosshair_cli=False,
    )
    assert rep_ok["alertmanager"]["healthy_9093"] is True
    assert rep_ok["alertmanager"]["prometheus_probe_ok"] is True
    assert rep_ok["alertmanager"]["alerting_stack_ok"] is True
    assert rep_ok["alertmanager"]["prometheus_rules_total"] == 1
    assert rep_ok["alertmanager"]["probe_errors"] == []
    assert rep_ok["overall_ok"] is True


def test_item678_inspect_eval_live_api_solver_and_mlflow_uri_contract(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Item 678: tier0_inspect_eval defaults to deterministic offline solver and live HTTP
    MLflow :15000 (rejecting split-brain sqlite/file URIs fail-closed)."""
    from evals.tier0_inspect_eval import (
        DEFAULT_LIVE_MLFLOW_TRACKING_URI,
        build_optional_live_api_solver,
        resolve_live_mlflow_tracking_uri,
    )

    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    assert resolve_live_mlflow_tracking_uri() == DEFAULT_LIVE_MLFLOW_TRACKING_URI
    assert DEFAULT_LIVE_MLFLOW_TRACKING_URI == "http://127.0.0.1:15000"

    for bad_uri in ("sqlite:///mlflow.db", "file:///tmp/mlruns", "ftp://127.0.0.1:5000"):
        with pytest.raises(ValueError, match="split-brain"):
            resolve_live_mlflow_tracking_uri(bad_uri)

    # Default offline mode stays zero-network CI deterministic.
    offline_cfg = build_optional_live_api_solver()
    assert offline_cfg["mode"] == "offline_deterministic"
    assert offline_cfg["model"] == "mockllm/model"
    assert offline_cfg["mlflow_tracking_uri"] is None

    # Opt-in live banked API solver validates provider, canonical model, and live HTTP MLflow URI.
    anth_cfg = build_optional_live_api_solver(
        allow_live_api=True,
        provider="anthropic",
        model="claude-sonnet-4-6",
    )
    assert anth_cfg["mode"] == "live_banked_api"
    assert anth_cfg["model"] == "anthropic/claude-sonnet-4-6"
    assert anth_cfg["mlflow_tracking_uri"] == "http://127.0.0.1:15000"
    assert isinstance(anth_cfg["solver"], list) and len(anth_cfg["solver"]) == 2

    oai_cfg = build_optional_live_api_solver(
        allow_live_api=True,
        provider="openai",
        model="gpt-5-mini",
    )
    assert oai_cfg["mode"] == "live_banked_api"
    assert oai_cfg["model"] == "openai/gpt-5-mini"

    with pytest.raises(ValueError, match="split-brain"):
        build_optional_live_api_solver(
            allow_live_api=True,
            provider="anthropic",
            model="claude-sonnet-4-6",
            mlflow_tracking_uri="sqlite:///local.db",
        )
    with pytest.raises(ValueError, match="provider"):
        build_optional_live_api_solver(
            allow_live_api=True,
            provider=cast(Any, "invalid"),
            model="claude-sonnet-4-6",
        )
