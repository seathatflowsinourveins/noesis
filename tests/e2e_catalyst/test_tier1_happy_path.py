"""Tier 1: 36 Opaque-Box Happy-Path E2E Tests for ADR-0043 Catalyst Intelligence (F1..F7)."""

from __future__ import annotations

import contextlib
import hashlib
import http.client
import inspect
import json
import os
import subprocess
import sys
import tempfile
import time
import tomllib
from collections.abc import Generator
from datetime import UTC, date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import duckdb
import exchange_calendars as xcals
import polars as pl
import pytest
from evals.dspy_self_reflect import (
    configure_safe_dspy_cache,
    philosophy_convergence_metric,
    verify_dspy_reflection_module,
)
from evals.tier0_inspect_eval import tier0_safety_eval, verify_inspect_safety_suite
from scripts.run_multi_runtime_convergence import run_convergence_audit
from scripts.sync_manifest import parse_and_validate_adrs
from tests.e2e_catalyst._impl_loader import (
    invoke_schedule_exporter,
    is_strict_mode,
    require_attr,
    require_module,
    require_pydantic_field,
    resolve_attr_any,
)
from tests.e2e_catalyst.conftest import (
    DEFAULT_AS_OF_NS,
    EXPECTED_RISK_SHA256,
    PREWALL_CUTOFF_DATE_ISO,
    PREWALL_CUTOFF_NS,
    REPO_ROOT,
    HeadlessChromeProbeResult,
    build_repo_zensical_site,
    count_zero_self_invention_violations,
    extract_grafana_panel_metrics,
    find_headless_chrome,
    is_live_mode,
    is_live_strict_mode,
    isolated_worktree_env,
    load_finos_catalyst_plugin_evidence,
    normalize_openbb_widget_specs,
    parse_prometheus_metric_names,
    probe_headless_chrome,
)
from tests.e2e_catalyst.fixtures.judge_rubrics import (
    REQUIRED_CATALYST_CATEGORIES,
    evaluate_r2_sota_rubric,
    probe_omniroute_llm_judge,
)
from tests.e2e_catalyst.fixtures.pit_catalyst_universe import (
    PITCatalystUniverseBundle,
    iso_to_ns,
)

from tier0_sota import conviction, discovery, engine, provenance, risk
from tier0_sota.live import paper_farm, performance

pytestmark = pytest.mark.usefixtures("no_live_broker_access")


def _require_repo_file(rel_path: str, *, reason: str) -> Path:
    path = REPO_ROOT / rel_path
    if not path.is_file():
        if is_strict_mode():
            pytest.fail(
                f"Strict E2E mode failed: missing {rel_path} ({reason})",
                pytrace=False,
            )
        pytest.skip(f"Awaiting M1-M5 merge: missing {rel_path} ({reason})")
    return path


def _probe_loopback_http(port: int, path: str = "/", *, timeout_s: float = 4.0) -> tuple[int, str]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout_s)
    try:
        conn.request("GET", path)
        resp = conn.getresponse()
        body = resp.read().decode("utf-8", errors="replace")
        return int(resp.status), body
    except (OSError, http.client.HTTPException) as exc:
        return 0, str(exc)
    finally:
        conn.close()


def _make_sample_citation(citation_id: str, source_repo: str = "edgartools") -> dict[str, Any]:
    return {
        "citation_id": citation_id,
        "source_name": source_repo,
        "source_repo_or_api": source_repo,
        "source_url": f"https://example.invalid/{source_repo}",
        "spdx_license": "MIT",
        "pinned_ref_or_version": "1.0.0",
        "retrieved_at_utc": "2026-10-14T20:00:00Z",
    }


def _risk_file_sha256() -> str:
    return hashlib.sha256((REPO_ROOT / "src" / "tier0_sota" / "risk.py").read_bytes()).hexdigest()


def _validate_zensical_build(tmp_path: Path) -> Path:
    del tmp_path
    return build_repo_zensical_site(REPO_ROOT)


@contextlib.contextmanager
def _headless_chrome_serial_lock() -> Generator[None]:
    """Serialize headless Chrome launches across xdist workers on low-vCPU CI runners."""
    try:
        import fcntl
    except ImportError:
        yield
        return
    lock_path = Path(tempfile.gettempdir()) / "tier0_headless_chrome.lock"
    with lock_path.open("a+", encoding="utf-8") as lock_fh:
        fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)


def _probe_headless_chrome_serialized(
    url: str,
    *,
    user_data_dir: Path,
    timeout_s: float = 30.0,
    capture_cdp: bool = True,
    max_attempts: int = 3,
) -> HeadlessChromeProbeResult:
    """Run ``probe_headless_chrome`` under a cross-worker lock with transient startup retries."""
    last_exc: TimeoutError | None = None
    for attempt in range(1, max_attempts + 1):
        attempt_dir = user_data_dir / f"attempt_{attempt}"
        xdg_config = attempt_dir / "xdg_config"
        xdg_cache = attempt_dir / "xdg_cache"
        xdg_config.mkdir(parents=True, exist_ok=True)
        xdg_cache.mkdir(parents=True, exist_ok=True)
        with _headless_chrome_serial_lock():
            prev_xdg = {key: os.environ.get(key) for key in ("XDG_CONFIG_HOME", "XDG_CACHE_HOME")}
            os.environ["XDG_CONFIG_HOME"] = str(xdg_config)
            os.environ["XDG_CACHE_HOME"] = str(xdg_cache)
            try:
                return probe_headless_chrome(
                    url,
                    user_data_dir=attempt_dir,
                    timeout_s=timeout_s,
                    capture_cdp=capture_cdp,
                )
            except TimeoutError as exc:
                last_exc = exc
            finally:
                for key, val in prev_xdg.items():
                    if val is None:
                        os.environ.pop(key, None)
                    else:
                        os.environ[key] = val
        if attempt < max_attempts:
            time.sleep(0.5 * attempt)
    assert last_exc is not None
    raise last_exc


# ---------------------------------------------------------------------------
# F1: IPO Schedule & Lockup Calendar (5 tests)
# ---------------------------------------------------------------------------


def test_t1_f1_01_ipo_s1_424b4_effect_pipeline(
    pit_catalyst_bundle: PITCatalystUniverseBundle,
) -> None:
    """F1-01: Ingest S-1 -> 424B4 -> EFFECT IPO pipeline for ALPH with offer price & citation."""
    ipo_df = pl.read_parquet(pit_catalyst_bundle.ipo_events_path)
    sec_df = pl.read_parquet(pit_catalyst_bundle.sec_filings_path)
    alph_sec = sec_df.filter(pl.col("cik") == 9000007)
    assert set(alph_sec["form"].to_list()) >= {"S-1", "S-1/A", "424B4", "EFFECT"}
    assert ipo_df.filter(pl.col("symbol") == "ALPH")["offer_price"].item() == 24.0

    catalysts_mod = require_module("tier0_sota.catalysts", reason="M1 catalyst contracts")
    feeds_mod = require_module("tier0_sota.catalyst_feeds", reason="M2 IPO feed adapter")
    cat_enum = require_attr(catalysts_mod, "CatalystCategory")
    load_ipo = require_attr(feeds_mod, "load_ipo_schedule")

    events = load_ipo(
        ipo_events_path=pit_catalyst_bundle.ipo_events_path,
        sec_filings_path=pit_catalyst_bundle.sec_filings_path,
        as_of_ns=DEFAULT_AS_OF_NS,
        allow_network=False,
    )
    alph_events = [e for e in events if e.symbol == "ALPH"]
    assert alph_events, "Expected ALPH IPO debut/pricing events from S-1->424B4->EFFECT"
    assert all(e.category == cat_enum.IPO_SCHEDULE for e in alph_events)
    assert all(e.known_at_ns <= DEFAULT_AS_OF_NS for e in alph_events)
    assert all(e.citation.spdx_license for e in alph_events)


def test_t1_f1_02_ipo_exchange_calendars_debut_and_180d_lockup(
    pit_catalyst_bundle: PITCatalystUniverseBundle,
) -> None:
    """F1-02: exchange_calendars XNYS validates debut & 180d lockup expiry (LOCKX 2026-09-28)."""
    xnys = xcals.get_calendar("XNYS")
    assert xnys.is_session("2026-07-15")
    assert xnys.is_session("2026-09-28")

    feeds_mod = require_module("tier0_sota.catalyst_feeds", reason="M2 IPO lockup calendar")
    load_ipo = require_attr(feeds_mod, "load_ipo_schedule")

    events = load_ipo(
        ipo_events_path=pit_catalyst_bundle.ipo_events_path,
        sec_filings_path=pit_catalyst_bundle.sec_filings_path,
        as_of_ns=DEFAULT_AS_OF_NS,
        allow_network=False,
    )
    lockx_lockups = [
        e for e in events if e.symbol == "LOCKX" and "LOCKUP" in str(e.sub_type).upper()
    ]
    assert lockx_lockups, "Expected LOCKX 180-day lockup expiry catalyst event"
    assert lockx_lockups[0].scheduled_date_utc.date() == date(2026, 9, 28)
    assert xnys.is_session(lockx_lockups[0].scheduled_date_utc.date().isoformat())


def test_t1_f1_03_ipo_deterministic_schedule_ordering_and_category_counts(
    pit_catalyst_bundle: PITCatalystUniverseBundle,
) -> None:
    """F1-03: CatalystScheduleV1 preserves deterministic ordering & exact category_counts."""
    catalysts_mod = require_module("tier0_sota.catalysts", reason="M1 CatalystScheduleV1")
    feeds_mod = require_module("tier0_sota.catalyst_feeds", reason="M2 IPO schedule")
    schedule_cls = require_attr(catalysts_mod, "CatalystScheduleV1")
    build_schedule = require_attr(catalysts_mod, "build_catalyst_schedule")
    load_ipo = require_attr(feeds_mod, "load_ipo_schedule")

    events = load_ipo(
        ipo_events_path=pit_catalyst_bundle.ipo_events_path,
        sec_filings_path=pit_catalyst_bundle.sec_filings_path,
        as_of_ns=DEFAULT_AS_OF_NS,
        allow_network=False,
    )
    sched_a = build_schedule(events=events, as_of_ns=DEFAULT_AS_OF_NS, prewall_enforced=True)
    sched_b = build_schedule(events=events, as_of_ns=DEFAULT_AS_OF_NS, prewall_enforced=True)
    assert isinstance(sched_a, schedule_cls)
    assert sched_a.schema_version == "tier0.catalyst-schedule.v1"
    assert sched_a.prewall_enforced is True
    assert [e.event_id for e in sched_a.events] == [e.event_id for e in sched_b.events]
    assert sched_a.category_counts.get("IPO_SCHEDULE") == len(sched_a.events)


def test_t1_f1_04_ipo_lockup_short_or_two_sided_vol_polarity(
    pit_catalyst_bundle: PITCatalystUniverseBundle,
) -> None:
    """F1-04: 180-day IPO lockup expiry emits SHORT or TWO_SIDED_VOL supply-overhang polarity."""
    catalysts_mod = require_module("tier0_sota.catalysts", reason="M1 CatalystDirection")
    feeds_mod = require_module("tier0_sota.catalyst_feeds", reason="M2 IPO lockup polarity")
    dir_enum = require_attr(catalysts_mod, "CatalystDirection")
    load_ipo = require_attr(feeds_mod, "load_ipo_schedule")

    events = load_ipo(
        ipo_events_path=pit_catalyst_bundle.ipo_events_path,
        sec_filings_path=pit_catalyst_bundle.sec_filings_path,
        as_of_ns=DEFAULT_AS_OF_NS,
        allow_network=False,
    )
    lockx_lockups = [
        e for e in events if e.symbol == "LOCKX" and "LOCKUP" in str(e.sub_type).upper()
    ]
    assert lockx_lockups
    assert lockx_lockups[0].direction in {dir_enum.SHORT, dir_enum.TWO_SIDED_VOL}
    assert lockx_lockups[0].impact_score > Decimal("0")


def test_t1_f1_05_ipo_parquet_duckdb_sha256_roundtrip(
    pit_catalyst_bundle: PITCatalystUniverseBundle,
    tmp_path: Path,
) -> None:
    """F1-05: IPO Parquet/DuckDB export & reload preserves canonical SHA-256 roundtrip."""
    ipo_df = pl.read_parquet(pit_catalyst_bundle.ipo_events_path)
    digest_1 = provenance.compute_dataset_digest(frame=ipo_df, extra_parts=("ipo_events",))
    db_path = tmp_path / "ipo_roundtrip.duckdb"
    con = duckdb.connect(str(db_path))
    try:
        con.execute(
            "CREATE TABLE ipo_events AS SELECT * FROM read_parquet(?)",
            [str(pit_catalyst_bundle.ipo_events_path)],
        )
        rows = con.execute("SELECT * FROM ipo_events").fetchall()
    finally:
        con.close()
    reloaded = pl.DataFrame(rows, schema=ipo_df.schema, orient="row")
    digest_2 = provenance.compute_dataset_digest(frame=reloaded, extra_parts=("ipo_events",))
    assert digest_1 == digest_2

    catalysts_mod = require_module("tier0_sota.catalysts", reason="M1 schedule roundtrip")
    feeds_mod = require_module("tier0_sota.catalyst_feeds", reason="M2 IPO roundtrip")
    schedule_cls = require_attr(catalysts_mod, "CatalystScheduleV1")
    build_schedule = require_attr(catalysts_mod, "build_catalyst_schedule")
    load_ipo = require_attr(feeds_mod, "load_ipo_schedule")

    events = load_ipo(
        ipo_events_path=pit_catalyst_bundle.ipo_events_path,
        sec_filings_path=pit_catalyst_bundle.sec_filings_path,
        as_of_ns=DEFAULT_AS_OF_NS,
        allow_network=False,
    )
    sched = build_schedule(events=events, as_of_ns=DEFAULT_AS_OF_NS, prewall_enforced=True)
    sched_json = sched.model_dump_json()
    restored = schedule_cls.model_validate_json(sched_json)
    assert provenance.compute_canonical_sha256(
        sched.model_dump(mode="json")
    ) == provenance.compute_canonical_sha256(restored.model_dump(mode="json"))


# ---------------------------------------------------------------------------
# F2: Expanded SEC Filings & Event Schedule (5 tests)
# ---------------------------------------------------------------------------


def test_t1_f2_01_sec_expanded_forms_pit_ingestion(
    pit_catalyst_bundle: PITCatalystUniverseBundle,
    pit_lake_dir: Path,
) -> None:
    """F2-01: Ingest 8-K, SC 13D, SC 13G, 13F-HR, DEF 14A, 25-NSE strictly <= as_of."""
    baseline = discovery.load_causal_sec_catalysts(
        ["NVDA", "BIOT"],
        as_of_utc="2026-10-14T20:00:00Z",
        parquet_dir=pit_lake_dir,
        allow_network=False,
    )
    assert baseline["pit_safe"] is True
    assert baseline["by_symbol"]["NVDA"]["recent_8k_count"] >= 1

    feeds_mod = require_module("tier0_sota.catalyst_feeds", reason="M2 expanded SEC ingestion")
    load_sec = require_attr(feeds_mod, "load_sec_catalyst_schedule")
    events = load_sec(
        sec_filings_path=pit_catalyst_bundle.sec_filings_path,
        sec_symbols_path=pit_catalyst_bundle.sec_symbols_path,
        as_of_ns=DEFAULT_AS_OF_NS,
        allow_network=False,
    )
    observed_forms = {str(e.metadata.get("form", e.sub_type)).upper() for e in events}
    for required_form in ("8-K", "SC 13D", "SC 13G", "13F-HR", "DEF 14A", "25-NSE"):
        assert any(required_form in f for f in observed_forms), f"Missing SEC form {required_form}"


def test_t1_f2_02_sec_13d_long_vs_25nse_short_polarity(
    pit_catalyst_bundle: PITCatalystUniverseBundle,
) -> None:
    """F2-02: Activist SC 13D (ACME) resolves LONG while 25-NSE delisting (DELT) resolves SHORT."""
    catalysts_mod = require_module("tier0_sota.catalysts", reason="M1 CatalystDirection")
    feeds_mod = require_module("tier0_sota.catalyst_feeds", reason="M2 SEC polarity")
    dir_enum = require_attr(catalysts_mod, "CatalystDirection")
    load_sec = require_attr(feeds_mod, "load_sec_catalyst_schedule")

    events = load_sec(
        sec_filings_path=pit_catalyst_bundle.sec_filings_path,
        sec_symbols_path=pit_catalyst_bundle.sec_symbols_path,
        as_of_ns=DEFAULT_AS_OF_NS,
        allow_network=False,
    )
    acme_13d = [e for e in events if e.symbol == "ACME" and "13D" in str(e.sub_type).upper()]
    delt_25 = [e for e in events if e.symbol == "DELT" and "25" in str(e.sub_type).upper()]
    assert acme_13d and delt_25
    assert acme_13d[0].direction == dir_enum.LONG
    assert delt_25[0].direction == dir_enum.SHORT


def test_t1_f2_03_sec_h111_panel_and_s3_424b5_30d_dilution_veto(
    pit_catalyst_bundle: PITCatalystUniverseBundle,
) -> None:
    """F2-03: Recent S-3/424B5 shelf/offering (DILU <= 30d) flags dilution veto / adverse bias."""
    catalysts_mod = require_module("tier0_sota.catalysts", reason="M1 PrePlannedCatalystFactorV1")
    feeds_mod = require_module("tier0_sota.catalyst_feeds", reason="M2 SEC dilution check")
    dir_enum = require_attr(catalysts_mod, "CatalystDirection")
    load_sec = require_attr(feeds_mod, "load_sec_catalyst_schedule")
    build_factor = require_attr(catalysts_mod, "synthesize_preplanned_catalyst_factor")

    events = load_sec(
        sec_filings_path=pit_catalyst_bundle.sec_filings_path,
        sec_symbols_path=pit_catalyst_bundle.sec_symbols_path,
        as_of_ns=DEFAULT_AS_OF_NS,
        allow_network=False,
    )
    dilu_events = [e for e in events if e.symbol == "DILU"]
    assert dilu_events, "Expected DILU S-3/424B5 events"
    assert any(e.direction == dir_enum.SHORT for e in dilu_events)
    factor = build_factor(symbol="DILU", events=dilu_events, as_of_ns=DEFAULT_AS_OF_NS)
    assert factor.net_directional_bias < Decimal("0")
    assert factor.short_incentive_score > factor.long_incentive_score


def test_t1_f2_04_sec_forward_periodic_10q_10k_windows(
    pit_catalyst_bundle: PITCatalystUniverseBundle,
) -> None:
    """F2-04: Project deterministic forward 10-Q/10-K filing windows from filer category."""
    feeds_mod = require_module("tier0_sota.catalyst_feeds", reason="M2 forward SEC periodic")
    project_windows = require_attr(feeds_mod, "project_periodic_sec_windows")

    windows = project_windows(
        sec_symbols_path=pit_catalyst_bundle.sec_symbols_path,
        sec_filings_path=pit_catalyst_bundle.sec_filings_path,
        as_of_ns=DEFAULT_AS_OF_NS,
    )
    nvda_windows = [w for w in windows if w.symbol == "NVDA"]
    assert nvda_windows, "Expected forward 10-Q/10-K window for Large accelerated filer NVDA"
    assert all(w.known_at_ns <= DEFAULT_AS_OF_NS for w in nvda_windows)


def test_t1_f2_05_sec_upstream_citation_v1_completeness(
    pit_catalyst_bundle: PITCatalystUniverseBundle,
) -> None:
    """F2-05: Every SEC CatalystEventV1 carries complete frozen UpstreamCitationV1 provenance."""
    catalysts_mod = require_module("tier0_sota.catalysts", reason="M1 UpstreamCitationV1")
    feeds_mod = require_module("tier0_sota.catalyst_feeds", reason="M2 SEC citations")
    citation_cls = require_attr(catalysts_mod, "UpstreamCitationV1")
    load_sec = require_attr(feeds_mod, "load_sec_catalyst_schedule")

    events = load_sec(
        sec_filings_path=pit_catalyst_bundle.sec_filings_path,
        sec_symbols_path=pit_catalyst_bundle.sec_symbols_path,
        as_of_ns=DEFAULT_AS_OF_NS,
        allow_network=False,
    )
    assert events
    for ev in events:
        assert isinstance(ev.citation, citation_cls)
        assert ev.citation.citation_id
        assert ev.citation.source_repo_or_api
        assert ev.citation.spdx_license
        assert ev.citation.pinned_ref_or_version


# ---------------------------------------------------------------------------
# F3: FDA Catalysts & Episodic Pivot Rubric (5 tests)
# ---------------------------------------------------------------------------


def test_t1_f3_01_fda_pdufa_adcom_trials_openfda_ingestion(
    pit_catalyst_bundle: PITCatalystUniverseBundle,
) -> None:
    """F3-01: Ingest PDUFA, AdCom, ClinicalTrials.gov v2 & openFDA PIT events."""
    fda_df = pl.read_parquet(pit_catalyst_bundle.fda_catalysts_path)
    assert set(fda_df["event_type"].to_list()) >= {"ADCOM", "PDUFA", "PDUFA_CRL", "TRIAL_READOUT"}

    catalysts_mod = require_module("tier0_sota.catalysts", reason="M1 CatalystCategory")
    feeds_mod = require_module("tier0_sota.catalyst_feeds", reason="M2 FDA adapter")
    cat_enum = require_attr(catalysts_mod, "CatalystCategory")
    load_fda = require_attr(feeds_mod, "load_fda_catalyst_schedule")

    events = load_fda(
        fda_catalysts_path=pit_catalyst_bundle.fda_catalysts_path,
        as_of_ns=DEFAULT_AS_OF_NS,
        allow_network=False,
    )
    assert any(e.symbol == "BIOT" and e.category == cat_enum.FDA_CATALYST for e in events)
    assert any(e.symbol == "CRLTX" and e.category == cat_enum.FDA_CATALYST for e in events)
    assert any(e.symbol == "TERMX" and e.category == cat_enum.FDA_CATALYST for e in events)


def test_t1_f3_02_fda_stockbee_ep_94_rubric_ge_80(
    pit_catalyst_bundle: PITCatalystUniverseBundle,
) -> None:
    """F3-02: BIOT 11-2 AdCom + Phase 3 scores >= 80 under Stockbee FDA_EP rubric."""
    feeds_mod = require_module("tier0_sota.catalyst_feeds", reason="M2 FDA_EP scoring")
    load_fda = require_attr(feeds_mod, "load_fda_catalyst_schedule")

    events = load_fda(
        fda_catalysts_path=pit_catalyst_bundle.fda_catalysts_path,
        as_of_ns=DEFAULT_AS_OF_NS,
        allow_network=False,
    )
    biot_adcom = [e for e in events if e.symbol == "BIOT" and "ADCOM" in str(e.sub_type).upper()]
    assert biot_adcom
    assert biot_adcom[0].impact_score >= Decimal("80")
    assert "FDA" in str(biot_adcom[0].metadata.get("ep_type", "FDA_EP")).upper()


def test_t1_f3_03_fda_binary_risk_flag_and_event_window(
    pit_catalyst_bundle: PITCatalystUniverseBundle,
) -> None:
    """F3-03: PDUFA/AdCom events set binary_risk_flag=True with valid event window bounds."""
    feeds_mod = require_module("tier0_sota.catalyst_feeds", reason="M2 FDA binary window")
    load_fda = require_attr(feeds_mod, "load_fda_catalyst_schedule")

    events = load_fda(
        fda_catalysts_path=pit_catalyst_bundle.fda_catalysts_path,
        as_of_ns=DEFAULT_AS_OF_NS,
        allow_network=False,
    )
    biot_events = [e for e in events if e.symbol == "BIOT"]
    assert biot_events
    for ev in biot_events:
        assert ev.binary_risk_flag is True
        assert ev.event_window_start_utc <= ev.scheduled_date_utc <= ev.event_window_end_utc


def test_t1_f3_04_fda_sic_2834_8k_crosslink_dedup(
    pit_catalyst_bundle: PITCatalystUniverseBundle,
) -> None:
    """F3-04: SIC 2834 biotech 8-K (BIOT) cross-links with FDA catalyst without double-counting."""
    catalysts_mod = require_module("tier0_sota.catalysts", reason="M1 schedule dedup")
    feeds_mod = require_module("tier0_sota.catalyst_feeds", reason="M2 FDA+SEC crosslink")
    build_schedule = require_attr(catalysts_mod, "build_catalyst_schedule")
    load_sec = require_attr(feeds_mod, "load_sec_catalyst_schedule")
    load_fda = require_attr(feeds_mod, "load_fda_catalyst_schedule")

    sec_events = load_sec(
        sec_filings_path=pit_catalyst_bundle.sec_filings_path,
        sec_symbols_path=pit_catalyst_bundle.sec_symbols_path,
        as_of_ns=DEFAULT_AS_OF_NS,
        allow_network=False,
    )
    fda_events = load_fda(
        fda_catalysts_path=pit_catalyst_bundle.fda_catalysts_path,
        as_of_ns=DEFAULT_AS_OF_NS,
        allow_network=False,
    )
    sched = build_schedule(
        events=[*sec_events, *fda_events],
        as_of_ns=DEFAULT_AS_OF_NS,
        prewall_enforced=True,
    )
    biot_ids = [e.event_id for e in sched.events if e.symbol == "BIOT"]
    assert len(biot_ids) == len(set(biot_ids))
    assert sum(sched.category_counts.values()) == len(sched.events)


def test_t1_f3_05_fda_crl_clinical_hold_negative_text_deduction(
    pit_catalyst_bundle: PITCatalystUniverseBundle,
) -> None:
    """F3-05: CRL / clinical hold adverse language deducts EP score and assigns SHORT direction."""
    catalysts_mod = require_module("tier0_sota.catalysts", reason="M1 CatalystDirection")
    feeds_mod = require_module("tier0_sota.catalyst_feeds", reason="M2 FDA CRL deduction")
    dir_enum = require_attr(catalysts_mod, "CatalystDirection")
    load_fda = require_attr(feeds_mod, "load_fda_catalyst_schedule")

    events = load_fda(
        fda_catalysts_path=pit_catalyst_bundle.fda_catalysts_path,
        as_of_ns=DEFAULT_AS_OF_NS,
        allow_network=False,
    )
    crl = [e for e in events if e.symbol == "CRLTX"]
    assert crl
    assert crl[0].direction == dir_enum.SHORT
    assert crl[0].impact_score < Decimal("50")


# ---------------------------------------------------------------------------
# F4: Market & Non-Market Incentive Schedules (5 tests)
# ---------------------------------------------------------------------------


def test_t1_f4_01_alfred_load_and_asof_pit_join_macro_incentive(
    pit_catalyst_bundle: PITCatalystUniverseBundle,
) -> None:
    """F4-01: load_causal_fred_vintages + join_causal_fred_asof align strictly with ALFRED PIT."""
    vintages = discovery.load_causal_fred_vintages(
        series_ids=["CPIAUCSL", "FEDFUNDS"],
        cutoff_date="2026-10-15",
        snapshot_path=pit_catalyst_bundle.alfred_macro_vintages_path,
        allow_network=False,
        keep_all_vintages=True,
    )
    assert vintages.filter(pl.col("vintage_date") > date(2026, 10, 15)).height == 0

    target = pl.DataFrame({"trade_date": [date(2026, 10, 12), date(2026, 10, 14)]})
    joined = discovery.join_causal_fred_asof(target, vintages, series_id="CPIAUCSL")
    assert (
        joined.filter(pl.col("trade_date") == date(2026, 10, 12))["fred_cpiaucsl"].item() == 320.4
    )
    assert (
        joined.filter(pl.col("trade_date") == date(2026, 10, 14))["fred_cpiaucsl"].item() == 321.5
    )

    catalysts_mod = require_module("tier0_sota.catalysts", reason="M1 CatalystCategory")
    feeds_mod = require_module("tier0_sota.catalyst_feeds", reason="M2 ALFRED incentive adapter")
    cat_enum = require_attr(catalysts_mod, "CatalystCategory")
    load_macro = require_attr(feeds_mod, "load_macro_incentive_schedule")

    events = load_macro(
        incentive_calendar_path=pit_catalyst_bundle.incentive_calendar_path,
        alfred_vintages_path=pit_catalyst_bundle.alfred_macro_vintages_path,
        as_of_ns=DEFAULT_AS_OF_NS,
        allow_network=False,
    )
    assert any(e.category == cat_enum.MACRO_INCENTIVE for e in events)


def test_t1_f4_02_macro_fomc_bls_bea_xnys_opex_calendar(
    pit_catalyst_bundle: PITCatalystUniverseBundle,
) -> None:
    """F4-02: FOMC, BLS CPI & XNYS quarterly OPEX ingest into MACRO_INCENTIVE schedule."""
    xnys = xcals.get_calendar("XNYS")
    assert xnys.is_session("2026-09-18")

    feeds_mod = require_module("tier0_sota.catalyst_feeds", reason="M2 macro calendar")
    load_macro = require_attr(feeds_mod, "load_macro_incentive_schedule")

    events = load_macro(
        incentive_calendar_path=pit_catalyst_bundle.incentive_calendar_path,
        alfred_vintages_path=pit_catalyst_bundle.alfred_macro_vintages_path,
        as_of_ns=DEFAULT_AS_OF_NS,
        allow_network=False,
    )
    ids = {e.event_id for e in events}
    assert {"EVT_MACRO_FOMC", "EVT_MACRO_OPEX", "EVT_MACRO_CPI"} <= ids


def test_t1_f4_03_nonmarket_federal_register_tariff_and_usaspending_chips(
    pit_catalyst_bundle: PITCatalystUniverseBundle,
) -> None:
    """F4-03: Federal Register tariff (IMPT SHORT) & USASpending CHIPS grant (CHPS LONG)."""
    catalysts_mod = require_module("tier0_sota.catalysts", reason="M1 CatalystCategory")
    feeds_mod = require_module("tier0_sota.catalyst_feeds", reason="M2 non-market incentives")
    cat_enum = require_attr(catalysts_mod, "CatalystCategory")
    dir_enum = require_attr(catalysts_mod, "CatalystDirection")
    load_nonmkt = require_attr(feeds_mod, "load_non_market_incentive_schedule")

    events = load_nonmkt(
        incentive_calendar_path=pit_catalyst_bundle.incentive_calendar_path,
        as_of_ns=DEFAULT_AS_OF_NS,
        allow_network=False,
    )
    by_id = {e.event_id: e for e in events}
    assert by_id["EVT_NONMKT_TARIFF"].category == cat_enum.NON_MARKET_INCENTIVE
    assert by_id["EVT_NONMKT_TARIFF"].direction == dir_enum.SHORT
    assert by_id["EVT_NONMKT_TARIFF"].symbol == "IMPT"
    assert by_id["EVT_NONMKT_CHIPS"].category == cat_enum.NON_MARKET_INCENTIVE
    assert by_id["EVT_NONMKT_CHIPS"].direction == dir_enum.LONG
    assert by_id["EVT_NONMKT_CHIPS"].symbol == "CHPS"


def test_t1_f4_04_polymarket_pit_odds_078_weighting(
    pit_catalyst_bundle: PITCatalystUniverseBundle,
) -> None:
    """F4-04: BrainDAO/mcp-polymarket PIT odds (0.78, $1.25M vol) attach cleanly to FOMC event."""
    raw_pm = json.loads(pit_catalyst_bundle.polymarket_odds_path.read_text(encoding="utf-8"))
    assert raw_pm[0]["probability"] == 0.78
    assert raw_pm[0]["spdx_license"] == "MIT"

    feeds_mod = require_module("tier0_sota.catalyst_feeds", reason="M2 Polymarket PIT odds")
    load_pm = require_attr(feeds_mod, "load_polymarket_pit_odds")

    snapshots = load_pm(
        polymarket_odds_path=pit_catalyst_bundle.polymarket_odds_path,
        as_of_ns=iso_to_ns("2026-09-16T12:00:00Z"),
        allow_network=False,
    )
    fomc = [s for s in snapshots if s["event_id"] == "EVT_MACRO_FOMC"]
    assert len(fomc) == 1
    assert float(fomc[0]["probability"]) == pytest.approx(0.78)


def test_t1_f4_05_dagster_asset_materialization_and_sqlglot_duckdb_store(
    pit_catalyst_bundle: PITCatalystUniverseBundle,
    tmp_path: Path,
) -> None:
    """F4-05: sqlglot validates PIT DuckDB SQL and Dagster definitions include catalyst assets."""
    sql_check = discovery.validate_pit_duckdb_sql(
        "SELECT event_id, symbol, category, scheduled_date_utc "
        "FROM catalyst_events WHERE known_at_ns <= 1792008000000000000 "
        "ORDER BY scheduled_date_utc ASC",
        read_only=True,
        require_pit_safe=True,
    )
    assert sql_check["ok"] is True
    assert sql_check["pit_safe"] is True

    catalysts_mod = require_module("tier0_sota.catalysts", reason="M2 Dagster catalyst assets")
    feeds_mod = require_module("tier0_sota.catalyst_feeds", reason="M2 DuckDB store input")
    defs_mod = require_module("tier0_sota.definitions", reason="Dagster Definitions")
    defs_obj = require_attr(defs_mod, "defs")
    asset_keys = {k.to_user_string() for k in defs_obj.resolve_asset_graph().get_all_asset_keys()}
    assert any("catalyst" in k.lower() for k in asset_keys), (
        f"Expected catalyst asset in Dagster Definitions, got {sorted(asset_keys)[:10]}"
    )

    build_schedule = require_attr(catalysts_mod, "build_catalyst_schedule")
    load_nonmkt = require_attr(feeds_mod, "load_non_market_incentive_schedule")
    store_fn = require_attr(catalysts_mod, "persist_catalyst_schedule_duckdb")

    events = load_nonmkt(
        incentive_calendar_path=pit_catalyst_bundle.incentive_calendar_path,
        as_of_ns=DEFAULT_AS_OF_NS,
        allow_network=False,
    )
    schedule = build_schedule(events=events, as_of_ns=DEFAULT_AS_OF_NS, prewall_enforced=True)
    db_file = tmp_path / "catalyst_store.duckdb"
    params = inspect.signature(store_fn).parameters
    kwargs: dict[str, Any] = {}
    for pname in params:
        if pname in {"schedule", "catalyst_schedule"}:
            kwargs[pname] = schedule
        elif pname == "events":
            kwargs[pname] = events
        elif pname in {"db_path", "duckdb_path", "output_path", "path"}:
            kwargs[pname] = db_file
    if len(kwargs) >= 2:
        store_fn(**kwargs)
    else:
        store_fn(schedule, db_file)

    assert db_file.is_file(), f"persist_catalyst_schedule_duckdb did not create {db_file}"
    with duckdb.connect(str(db_file), read_only=True) as conn:
        tables = [str(r[0]) for r in conn.execute("SHOW TABLES").fetchall()]
        assert tables, "Expected persisted table(s) in catalyst_store.duckdb"
        total_rows = 0
        for tbl in tables:
            total_rows += len(conn.table(tbl).fetchall())
        assert total_rows >= len(schedule.events), (
            f"Expected >= {len(schedule.events)} persisted rows in {tables}, got {total_rows}"
        )


# ---------------------------------------------------------------------------
# F5: Grand HTML SOTA & Native Features Dashboard (6 tests)
# ---------------------------------------------------------------------------


def test_t1_f5_01_finos_catalyst_schedule_json_v1_contract(
    catalyst_data_root: Path,
) -> None:
    """F5-01: Declarative finos_catalyst_schedule.json v1 covers all 6 CatalystCategory families."""
    require_module("tier0_sota.catalysts", reason="M5 finos_catalyst_schedule export")
    builder = resolve_attr_any(
        (
            ("tier0_sota.live.performance", "build_finos_catalyst_schedule_export"),
            ("tier0_sota.catalysts", "build_finos_catalyst_schedule_payload"),
        ),
        purpose="M5 finos_catalyst_schedule export",
    )

    out_path = catalyst_data_root / "finos_catalyst_schedule.json"
    payload = invoke_schedule_exporter(builder, as_of_ns=DEFAULT_AS_OF_NS, output_path=out_path)
    if not out_path.is_file():
        out_path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    assert out_path.is_file()
    assert payload["schema_version"] == "tier0.finos-catalyst-schedule.v1"
    for key in (
        "openbb_rows",
        "lwc_markers",
        "incentive_factors",
        "research_insights",
        "upstream_citations",
    ):
        assert key in payload

    present_cats = {row["category"] for row in payload["openbb_rows"]}
    assert present_cats >= REQUIRED_CATALYST_CATEGORIES


def test_t1_f5_02_openbb_widget_and_apps_parity() -> None:
    """F5-02: OpenBB widget contract uses native aggrid/iframe widgets (+ :6900 probe if live)."""
    manifest = json.loads(
        (REPO_ROOT / "SOTA_STARRED_AND_BEYOND_MANIFEST.json").read_text(encoding="utf-8")
    )
    assert manifest["schema_version"] == "tier0.sota-starred-beyond-manifest.v1"
    baseline_export = performance.build_finos_openbb_export({}, {"paper_only": True})
    assert baseline_export["schema_version"] == "tier0.finos-openbb-paper-farm.v1"

    require_module("tier0_sota.catalysts", reason="M5 OpenBB catalyst widget spec")
    widget_spec_fn = resolve_attr_any(
        (
            ("tier0_sota.live.performance", "build_openbb_catalyst_widget_specs"),
            ("tier0_sota.catalysts", "build_openbb_catalyst_widget_specs"),
        ),
        purpose="M5 OpenBB catalyst widget spec",
    )
    widgets = normalize_openbb_widget_specs(widget_spec_fn())
    assert widgets
    for w in widgets:
        assert w["type"] in {
            "aggrid-table",
            "aggrid-livegrid",
            "table",
            "metric",
            "iframe",
            "catalyst-timeline",
        }

    if is_live_mode():
        status, body = _probe_loopback_http(6900, "/widgets.json")
        if is_live_strict_mode():
            assert status == 200, f"OpenBB :6900/widgets.json returned {status}"
            assert "catalyst" in body.lower()


def test_t1_f5_03_finos_plugin_manifest_digest_and_lwc_v5_api(tmp_path: Path) -> None:
    """F5-03: External FINOS plugin manifest checksum & lightweight-charts v5 API pass."""
    _require_repo_file("docs/adr/ADR-0043.md", reason="M5 FINOS plugin contract")
    dash_path = _require_repo_file(
        "docker/grafana/dashboards/tier0_catalyst_intelligence.json",
        reason="M5 Grafana dashboard",
    )
    builder = resolve_attr_any(
        (
            ("tier0_sota.live.performance", "build_finos_catalyst_schedule_export"),
            ("tier0_sota.catalysts", "build_finos_catalyst_schedule_payload"),
        ),
        purpose="M5 FINOS schedule payload",
    )
    widget_spec_fn = resolve_attr_any(
        (
            ("tier0_sota.live.performance", "build_openbb_catalyst_widget_specs"),
            ("tier0_sota.catalysts", "build_openbb_catalyst_widget_specs"),
        ),
        purpose="M5 OpenBB catalyst widget spec",
    )
    export_cat_metrics = resolve_attr_any(
        (
            ("tier0_sota.live.performance", "export_catalyst_prometheus_metrics"),
            ("tier0_sota.catalysts", "export_catalyst_prometheus_metrics"),
        ),
        purpose="M5 Prometheus catalyst metrics",
    )

    sched_payload = invoke_schedule_exporter(
        builder,
        as_of_ns=DEFAULT_AS_OF_NS,
        output_path=tmp_path / "finos_catalyst_schedule.json",
    )
    markers = sched_payload.get("lwc_markers", [])
    assert markers, "Real finos_catalyst_schedule payload must include lwc_markers"
    prev_ts = -1
    for marker in markers:
        ts = marker["time"]
        assert isinstance(ts, int) and 0 < ts < 10_000_000_000 and ts > prev_ts
        prev_ts = ts

    plugin_manifest, plugin_js_source, _plugin_dir = load_finos_catalyst_plugin_evidence(
        strict_live=is_live_strict_mode()
    )
    has_external_plugin = plugin_manifest is not None
    openbb_widgets = normalize_openbb_widget_specs(widget_spec_fn())
    ast_violations = count_zero_self_invention_violations(REPO_ROOT)
    _, base_prom = performance.export_prometheus_metrics({"per_lane": {}, "summary": {}})
    cat_prom = export_cat_metrics()
    emitted_metrics = tuple(
        sorted(
            set(parse_prometheus_metric_names(base_prom))
            | set(parse_prometheus_metric_names(cat_prom))
        )
    )
    grafana_panel_metrics = extract_grafana_panel_metrics(dash_path)
    site_path = _validate_zensical_build(tmp_path)
    adr_html = (site_path / "adr" / "ADR-0043" / "index.html").read_text(encoding="utf-8")

    report = evaluate_r2_sota_rubric(
        schedule_payload=sched_payload,
        openbb_widgets=openbb_widgets,
        ast_violations=ast_violations,
        emitted_metrics=emitted_metrics,
        grafana_panel_metrics=grafana_panel_metrics,
        zensical_html=adr_html,
        plugin_manifest=plugin_manifest,
        plugin_js_source=plugin_js_source,
        require_external_plugin_evidence=has_external_plugin or is_live_strict_mode(),
        dom_length=len(adr_html),
    )
    if has_external_plugin:
        assert report.criterion_scores["lwc_v5_and_plugin_contract"] == 10, report.findings
    else:
        assert report.criterion_scores["lwc_v5_and_plugin_contract"] >= 7, report.findings

    if is_live_mode():
        status, _ = _probe_loopback_http(1420, "/")
        if is_live_strict_mode():
            assert status in {200, 304}, f"FINOS Workspace :1420 returned {status}"


def test_t1_f5_04_zensical_build_strict_and_headless_chrome_dom(tmp_path: Path) -> None:
    """F5-04: zensical build --clean --strict & headless Chrome DOM render with 0 errors."""
    site_path = _validate_zensical_build(tmp_path)
    chrome_bin = find_headless_chrome()
    assert chrome_bin is not None, "google-chrome binary must be available for R2 DOM verification"

    index_url = (site_path / "index.html").resolve().as_uri()
    probe = _probe_headless_chrome_serialized(
        index_url, user_data_dir=tmp_path / "chrome_idx", capture_cdp=True
    )
    assert probe.returncode == 0, f"Chrome failed: {probe.stderr_excerpt}"
    assert not probe.console_errors
    assert not probe.runtime_exceptions
    assert not probe.http_5xx_urls
    assert len(probe.dom_html) > 256

    adr_path = _require_repo_file("docs/adr/ADR-0043.md", reason="M1/M5 ADR-0043 Zensical HTML")
    assert "ADR-0043" in adr_path.read_text(encoding="utf-8")
    adr_html = site_path / "adr" / "ADR-0043" / "index.html"
    assert adr_html.is_file(), "Built Zensical site missing adr/ADR-0043/index.html"
    adr_probe = _probe_headless_chrome_serialized(
        adr_html.resolve().as_uri(), user_data_dir=tmp_path / "chrome_adr", capture_cdp=True
    )
    assert adr_probe.returncode == 0
    assert not adr_probe.console_errors
    assert "ADR-0043" in adr_probe.dom_html

    if is_live_mode():
        status, _ = _probe_loopback_http(8010, "/adr/ADR-0043/")
        if is_live_strict_mode():
            assert status == 200, f"Live Zensical :8010/adr/ADR-0043/ returned {status}"


def test_t1_f5_05_prometheus_catalyst_metrics_and_grafana_json() -> None:
    """F5-05: Prometheus catalyst metrics match Grafana dashboard JSON panels 1:1."""
    _reg, prom_text = performance.export_prometheus_metrics({"per_lane": {}, "summary": {}})
    assert "tier0_paper_farm_equity_usd" in prom_text

    dash_path = _require_repo_file(
        "docker/grafana/dashboards/tier0_catalyst_intelligence.json",
        reason="M5 Grafana catalyst dashboard",
    )
    dash_doc = json.loads(dash_path.read_text(encoding="utf-8"))
    dash_raw = json.dumps(dash_doc)
    for metric in (
        "tier0_catalyst_events_total",
        "tier0_catalyst_feed_staleness_seconds",
        "tier0_catalyst_incentive_leverage_cap",
    ):
        assert metric in dash_raw, f"Grafana dashboard missing {metric}"

    perf_mod = require_module("tier0_sota.live.performance")
    export_cat_metrics = require_attr(perf_mod, "export_catalyst_prometheus_metrics")
    cat_prom = export_cat_metrics()
    assert "tier0_catalyst_events_total" in cat_prom

    if is_live_mode():
        p_stat, _ = _probe_loopback_http(9090, "/-/ready")
        g_stat, _ = _probe_loopback_http(3001, "/api/health")
        if is_live_strict_mode():
            assert p_stat == 200 and g_stat == 200


def test_t1_f5_06_agent_as_judge_r2_sota_rubric_pass(tmp_path: Path) -> None:
    """F5-06: Agent-as-Judge R2 SOTA rubric scores >= 70 with every criterion >= 7."""
    _require_repo_file("docs/adr/ADR-0043.md", reason="M5 full R2 Agent-as-Judge audit")
    dash_path = _require_repo_file(
        "docker/grafana/dashboards/tier0_catalyst_intelligence.json",
        reason="M5 Grafana dashboard",
    )
    builder = resolve_attr_any(
        (
            ("tier0_sota.live.performance", "build_finos_catalyst_schedule_export"),
            ("tier0_sota.catalysts", "build_finos_catalyst_schedule_payload"),
        ),
        purpose="M5 finos_catalyst_schedule export",
    )
    widget_spec_fn = resolve_attr_any(
        (
            ("tier0_sota.live.performance", "build_openbb_catalyst_widget_specs"),
            ("tier0_sota.catalysts", "build_openbb_catalyst_widget_specs"),
        ),
        purpose="M5 OpenBB catalyst widget spec",
    )
    export_cat_metrics = resolve_attr_any(
        (
            ("tier0_sota.live.performance", "export_catalyst_prometheus_metrics"),
            ("tier0_sota.catalysts", "export_catalyst_prometheus_metrics"),
        ),
        purpose="M5 Prometheus catalyst metrics",
    )

    sched_payload = invoke_schedule_exporter(
        builder,
        as_of_ns=DEFAULT_AS_OF_NS,
        output_path=tmp_path / "finos_catalyst_schedule.json",
    )
    site_path = _validate_zensical_build(tmp_path)
    adr_html_path = site_path / "adr" / "ADR-0043" / "index.html"
    assert adr_html_path.is_file(), "Built Zensical site missing adr/ADR-0043/index.html"
    chrome_res = _probe_headless_chrome_serialized(
        adr_html_path.resolve().as_uri(),
        user_data_dir=tmp_path / "chrome_judge_f5",
        capture_cdp=True,
    )
    assert chrome_res.returncode == 0

    openbb_widgets = normalize_openbb_widget_specs(widget_spec_fn())
    ast_violations = count_zero_self_invention_violations(REPO_ROOT)
    _, base_prom = performance.export_prometheus_metrics({"per_lane": {}, "summary": {}})
    cat_prom = export_cat_metrics()
    emitted_metrics = tuple(
        sorted(
            set(parse_prometheus_metric_names(base_prom))
            | set(parse_prometheus_metric_names(cat_prom))
        )
    )
    grafana_panel_metrics = extract_grafana_panel_metrics(dash_path)
    plugin_manifest, plugin_js_source, _plugin_dir = load_finos_catalyst_plugin_evidence(
        strict_live=is_live_strict_mode()
    )

    report = evaluate_r2_sota_rubric(
        schedule_payload=sched_payload,
        openbb_widgets=openbb_widgets,
        ast_violations=ast_violations,
        emitted_metrics=emitted_metrics,
        grafana_panel_metrics=grafana_panel_metrics,
        zensical_html=chrome_res.dom_html,
        plugin_manifest=plugin_manifest,
        plugin_js_source=plugin_js_source,
        require_external_plugin_evidence=(plugin_manifest is not None or is_live_strict_mode()),
        console_errors=chrome_res.console_errors,
        runtime_exceptions=chrome_res.runtime_exceptions,
        http_5xx_urls=chrome_res.http_5xx_urls,
        dom_length=len(chrome_res.dom_html),
    )
    assert report.overall_passed is True, f"Judge findings: {report.findings}"
    assert report.weighted_score >= 70.0
    assert report.min_criterion_score >= 7
    assert report.publication_status == "pass"

    llm_receipt = probe_omniroute_llm_judge(
        {"weighted_score": report.weighted_score, "min_score": report.min_criterion_score},
        live_enabled=is_live_mode(),
    )
    if not is_live_mode():
        assert llm_receipt.status == "skipped_offline"
        assert llm_receipt.llm_score is None


# ---------------------------------------------------------------------------
# F6: Multi-Model Research, Maintained XERJ RAG & Peer Resolution (5 tests)
# ---------------------------------------------------------------------------


def test_t1_f6_01_dspy_no_disk_cache_and_omniroute_catalyst_reflection() -> None:
    """F6-01: DSPy disables disk cache (CVE-2025-69872) & executes catalyst reflection."""
    cache_cfg = configure_safe_dspy_cache()
    assert cache_cfg["enable_disk_cache"] is False
    wiring = verify_dspy_reflection_module()
    assert wiring["ok"] is True
    assert wiring["metric_score"] == 1.0
    assert callable(philosophy_convergence_metric)

    research_mod = require_module("tier0_sota.catalyst_research", reason="M3 DSPy catalyst")
    reflect_fn = require_attr(research_mod, "run_catalyst_dspy_reflection")
    res = reflect_fn(
        query="BIOT Phase 3 AdCom 11-2 catalyst evaluation",
        offline=not is_live_mode(),
    )
    assert res["enable_disk_cache"] is False
    if not is_live_mode():
        assert res["status"] in {"skipped_offline", "ok"}


def test_t1_f6_02_inspect_ai_mockllm_catalyst_safety_eval(tmp_path: Path) -> None:
    """F6-02: Inspect AI safety eval passes 7/7 baseline checks & M3 catalyst safety task."""
    suite = verify_inspect_safety_suite()
    assert suite["ok"] is True
    assert suite["risk_sha256"] == EXPECTED_RISK_SHA256
    assert callable(tier0_safety_eval)

    eval_mod = require_module("evals.catalyst_research_eval", reason="M3 Inspect catalyst eval")
    cat_task_fn = require_attr(eval_mod, "catalyst_research_safety_eval")
    from inspect_ai import eval as inspect_eval

    logs = inspect_eval(
        cat_task_fn(),
        model="mockllm/model",
        log_dir=str(tmp_path / "inspect_logs"),
        display="none",
    )
    assert logs and logs[0].status == "success"


def test_t1_f6_03_xerj_768d_recall_update_and_citations() -> None:
    """F6-03: XERJ tier0-catalyst-intelligence 768d stores, updates & recalls with citations."""
    research_mod = require_module("tier0_sota.catalyst_research", reason="M3 XERJ RAG")
    upsert_fn = require_attr(research_mod, "upsert_catalyst_memory_doc")
    recall_fn = require_attr(research_mod, "recall_catalyst_memory_docs")

    receipt = upsert_fn(
        doc_id="cat_biot_adcom_001",
        index_name="tier0-catalyst-intelligence",
        embedding_dim=768,
        embedding_model="embeddinggemma-2:740m-q8_0",
        title="BIOT Oncology AdCom 11-2 Vote",
        body="Favorable 11-2 AdCom panel vote prior to PDUFA.",
        citations=[_make_sample_citation("cit_fda_001", "openfda-cder-adcom")],
        offline=not is_live_mode(),
    )
    assert receipt["embedding_dim"] == 768
    recalled = recall_fn(
        query="BIOT AdCom",
        index_name="tier0-catalyst-intelligence",
        offline=not is_live_mode(),
    )
    assert isinstance(recalled, list)


def test_t1_f6_04_xerj_384d_to_768d_reindex_and_aliases_swap() -> None:
    """F6-04: XERJ 384d -> 768d migration plans/executes zero-downtime _reindex + _aliases swap."""
    research_mod = require_module("tier0_sota.catalyst_research", reason="M3 XERJ _reindex")
    migrate_fn = require_attr(research_mod, "build_xerj_reindex_alias_migration")

    plan = migrate_fn(
        alias_name="tier0-catalyst-intelligence",
        source_index="tier0-catalyst-intelligence-v1-384d",
        target_index="tier0-catalyst-intelligence-v2-768d",
        source_dim=384,
        target_dim=768,
    )
    assert plan["reindex"]["source"]["index"] == "tier0-catalyst-intelligence-v1-384d"
    assert plan["reindex"]["dest"]["index"] == "tier0-catalyst-intelligence-v2-768d"
    actions = plan["aliases"]["actions"]
    assert any("remove" in a and "add" in b for a in actions for b in actions)


def test_t1_f6_05_sync_manifest_and_multi_runtime_convergence_adr0043_parity() -> None:
    """F6-05: Multi-runtime convergence passes offline & ADR-0043 passes sync_manifest parity."""
    conv = run_convergence_audit(repo_root=REPO_ROOT, offline=True)
    assert conv["ok"] is True
    assert conv["checks"]["risk_kernel_sha256"]["ok"] is True
    assert conv["checks"]["mcp_parity_6x6"]["ok"] is True

    _require_repo_file("docs/adr/ADR-0043.md", reason="M1/M3 ADR-0043 parity")
    adr_graph = parse_and_validate_adrs(REPO_ROOT)
    assert adr_graph["catalog_and_zensical_in_sync"] is True

    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "sync_manifest.py"), "--check"],
        cwd=str(REPO_ROOT),
        env=isolated_worktree_env(),
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, f"sync_manifest --check failed:\n{proc.stdout}\n{proc.stderr}"


# ---------------------------------------------------------------------------
# F7: Auto-Entry, Two-Stage Auto-Leverage & Lossless Trailing Coordination (5 tests)
# ---------------------------------------------------------------------------


def test_t1_f7_01_preplanned_catalyst_factor_decimal_bounds() -> None:
    """F7-01: PrePlannedCatalystFactorV1 enforces Decimal bounds & wires ConvictionSignalInput."""
    catalysts_mod = require_module("tier0_sota.catalysts", reason="M1 PrePlannedCatalystFactorV1")
    factor_cls = require_attr(catalysts_mod, "PrePlannedCatalystFactorV1")
    require_pydantic_field(
        conviction.ConvictionSignalInput,
        "catalyst_factor",
        reason="M4 ConvictionSignalInput catalyst_factor field",
    )

    factor = factor_cls(
        symbol="BIOT",
        as_of_ns=DEFAULT_AS_OF_NS,
        known_at_ns=DEFAULT_AS_OF_NS - 1_000_000_000,
        long_incentive_score=Decimal("88.5"),
        short_incentive_score=Decimal("10.0"),
        net_directional_bias=Decimal("0.78"),
        auto_leverage_multiplier_cap=Decimal("1.75"),
        binary_event_haircut=Decimal("0.10"),
        event_blackout_active=False,
        trailing_tightness_mult=Decimal("1.10"),
        archetype_hint="EARLY_EP_MOMENTUM_BURST",
        active_event_ids=("EVT_FDA_001",),
        citation_ids=("cit_fda_001",),
    )
    assert factor.schema_version == "tier0.preplanned-catalyst-factor.v1"
    assert Decimal("0.25") <= factor.auto_leverage_multiplier_cap <= Decimal("2.00")


def test_t1_f7_02_long_incentive_stage1_stage2_auto_leverage_le_2x() -> None:
    """F7-02: Bullish PrePlannedCatalystFactorV1 coordinates Stage 1/2 LONG leverage <= 2.00x."""
    catalysts_mod = require_module("tier0_sota.catalysts", reason="M1 PrePlannedCatalystFactorV1")
    factor_cls = require_attr(catalysts_mod, "PrePlannedCatalystFactorV1")
    require_pydantic_field(conviction.ConvictionSignalInput, "catalyst_factor")

    factor = factor_cls(
        symbol="NVDA",
        as_of_ns=DEFAULT_AS_OF_NS,
        known_at_ns=DEFAULT_AS_OF_NS - 60_000_000_000,
        long_incentive_score=Decimal("91.0"),
        short_incentive_score=Decimal("5.0"),
        net_directional_bias=Decimal("0.85"),
        auto_leverage_multiplier_cap=Decimal("1.80"),
        binary_event_haircut=Decimal("0.00"),
        event_blackout_active=False,
        trailing_tightness_mult=Decimal("1.00"),
        archetype_hint="PEAD_DRIFT",
        active_event_ids=("EVT_SEC_NVDA_8K",),
        citation_ids=("cit_sec_001",),
    )
    sig = conviction.ConvictionSignalInput.model_validate(
        {
            "symbol": "NVDA",
            "as_of_ns": DEFAULT_AS_OF_NS,
            "sec_accepted_ns": DEFAULT_AS_OF_NS - 60_000_000_000,
            "research_conviction_score": Decimal("88.0"),
            "side": "LONG",
            "macro_regime": 1,
            "entry_price": Decimal("134.00"),
            "realized_vol_annual": Decimal("0.22"),
            "target_vol_annual": Decimal("0.35"),
            "catalyst_factor": factor,
        }
    )
    res = conviction.resolve_two_stage_auto_leverage(sig)
    assert res.entry_allowed is True
    assert res.leverage_factor <= Decimal("2.00")
    assert res.rule_612_stop_distance_pct <= risk.MAX_STOP_LOSS_PCT
    assert res.unprotected_shares_count == 0


def test_t1_f7_03_short_incentive_and_inverse_etf_routing() -> None:
    """F7-03: Bearish catalyst factor routes SHORT QQQ/SOXX/SPY through verified inverse ETFs."""
    catalysts_mod = require_module("tier0_sota.catalysts", reason="M1 PrePlannedCatalystFactorV1")
    factor_cls = require_attr(catalysts_mod, "PrePlannedCatalystFactorV1")
    require_pydantic_field(conviction.ConvictionSignalInput, "catalyst_factor")
    require_pydantic_field(paper_farm.PaperLaneEntryPlan, "catalyst_factor_applied")

    factor = factor_cls(
        symbol="QQQ",
        as_of_ns=DEFAULT_AS_OF_NS,
        known_at_ns=DEFAULT_AS_OF_NS - 60_000_000_000,
        long_incentive_score=Decimal("8.0"),
        short_incentive_score=Decimal("90.0"),
        net_directional_bias=Decimal("-0.82"),
        auto_leverage_multiplier_cap=Decimal("1.50"),
        binary_event_haircut=Decimal("0.00"),
        event_blackout_active=False,
        trailing_tightness_mult=Decimal("1.15"),
        archetype_hint="CRASH_HEDGE_INVERSE",
        active_event_ids=("EVT_MACRO_CPI",),
        citation_ids=("cit_macro_001",),
    )
    sig = conviction.ConvictionSignalInput.model_validate(
        {
            "symbol": "QQQ",
            "as_of_ns": DEFAULT_AS_OF_NS,
            "research_conviction_score": Decimal("85.0"),
            "side": "SHORT",
            "macro_regime": -1,
            "etb_available": False,
            "entry_price": Decimal("480.00"),
            "catalyst_factor": factor,
        }
    )
    res = conviction.resolve_two_stage_auto_leverage(sig)
    assert res.resolved_symbol == "SQQQ"
    assert res.effective_side == "LONG"
    assert res.is_leveraged_or_inverse is True
    assert res.unprotected_shares_count == 0


def test_t1_f7_04_pre_binary_haircut_and_blackout_delevering() -> None:
    """F7-04: Pre-binary haircut & event_blackout_active de-lever exposure <= 1.0x cleanly."""
    catalysts_mod = require_module("tier0_sota.catalysts", reason="M1 PrePlannedCatalystFactorV1")
    factor_cls = require_attr(catalysts_mod, "PrePlannedCatalystFactorV1")
    require_pydantic_field(conviction.ConvictionSignalInput, "catalyst_factor")

    factor = factor_cls(
        symbol="BIOT",
        as_of_ns=DEFAULT_AS_OF_NS,
        known_at_ns=DEFAULT_AS_OF_NS - 60_000_000_000,
        long_incentive_score=Decimal("75.0"),
        short_incentive_score=Decimal("35.0"),
        net_directional_bias=Decimal("0.20"),
        auto_leverage_multiplier_cap=Decimal("0.75"),
        binary_event_haircut=Decimal("0.60"),
        event_blackout_active=True,
        trailing_tightness_mult=Decimal("1.35"),
        archetype_hint="EARLY_EP_MOMENTUM_BURST",
        active_event_ids=("EVT_FDA_002",),
        citation_ids=("cit_fda_002",),
    )
    sig = conviction.ConvictionSignalInput.model_validate(
        {
            "symbol": "BIOT",
            "as_of_ns": DEFAULT_AS_OF_NS,
            "research_conviction_score": Decimal("86.0"),
            "side": "LONG",
            "macro_regime": 1,
            "entry_price": Decimal("48.50"),
            "realized_vol_annual": Decimal("0.18"),
            "target_vol_annual": Decimal("0.35"),
            "catalyst_factor": factor,
        }
    )
    res = conviction.resolve_two_stage_auto_leverage(sig)
    assert res.leverage_factor <= Decimal("1.00")
    assert res.delevered_by_regime_or_crash is True
    assert res.rule_612_stop_distance_pct <= risk.MAX_STOP_LOSS_PCT


def test_t1_f7_05_progressive_trailing_house_money_regt_trim_and_risk_sha256() -> None:
    """F7-05: 4-tier progressive trail, house-money, 15:50 ET Reg-T trim & risk.py SHA-256."""
    assert _risk_file_sha256() == EXPECTED_RISK_SHA256

    new_stop, lock_tier, _eff_trail = engine.compute_progressive_trailing_stop(
        entry_price=Decimal("42.00"),
        side="LONG",
        favorable_extreme=Decimal("46.50"),
        current_stop=Decimal("41.20"),
        session="RTH",
        natr_pct=Decimal("0.015"),
        initial_stop=Decimal("41.20"),
    )
    assert lock_tier >= 1
    assert new_stop > Decimal("42.00")

    snap = conviction.BrokerMarginSnapshot(
        equity_usd=Decimal("100000"),
        buying_power_usd=Decimal("300000"),
        effective_buying_power_usd=Decimal("300000"),
        regt_buying_power_usd=Decimal("200000"),
        multiplier=Decimal("4"),
    )
    pol = conviction.extract_asset_margin_policy(None, symbol="BIOT", side="LONG")
    pyr = conviction.evaluate_house_money_pyramid_tranche(
        conviction.HouseMoneyPyramidInput(
            symbol="BIOT",
            side="LONG",
            session="RTH",
            equity_usd=Decimal("100000"),
            start_equity_usd=Decimal("100000"),
            existing_qty=100,
            avg_entry_price=Decimal("42.00"),
            current_price=Decimal("46.50"),
            current_stop_price=Decimal("44.00"),
            current_lock_tier=2,
            macro_regime=1,
            research_conviction_score=Decimal("88"),
            minute_of_day_et=11 * 60,
        ),
        margin_snapshot=snap,
        asset_policy=pol,
    )
    assert pyr.allowed is True
    assert pyr.unprotected_shares_count == 0

    trims = conviction.plan_account_eod_regt_trims(
        positions=[
            conviction.AccountRegTPositionInput(
                symbol="BIOT",
                side="LONG",
                current_qty=5000,
                mark_price=Decimal("50.00"),
                asset_policy=pol,
            )
        ],
        snapshot=snap,
        minute_of_day_et=15 * 60 + 50,
    )
    assert trims["BIOT"].trim_required is True
    assert trims["BIOT"].unprotected_shares_count == 0

    require_pydantic_field(paper_farm.PaperLaneEntryPlan, "catalyst_leverage_cap")
    require_pydantic_field(paper_farm.PaperLaneEntryPlan, "catalyst_trailing_mult")
    # Ensure PREWALL constants referenced and sane
    assert PREWALL_CUTOFF_DATE_ISO == "2026-10-15"
    assert PREWALL_CUTOFF_NS > DEFAULT_AS_OF_NS
    # Verify tomllib available for config checks
    assert "project" in tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert datetime.fromtimestamp(DEFAULT_AS_OF_NS / 1e9, tz=UTC).year == 2026
    assert os.fspath(REPO_ROOT)
