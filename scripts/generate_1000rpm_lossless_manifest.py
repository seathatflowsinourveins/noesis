#!/usr/bin/env python3
"""Generate the unified 1000 RPM Lossless Workflow Manifest.

Pure local fail-closed synthesis (``tier0.1000rpm-lossless-workflow.v1``) from Disk-Z
manifests + in-process ``engine.py`` / ``risk.py`` SSOT.
Zero network calls, zero broker calls, zero custom HTTP servers.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from tier0_sota.live.performance import (  # noqa: E402
    atomic_write_json,
    enrich_workflow_compounding_status,
)
from tier0_sota.live.workflow_manifest import (  # noqa: E402
    WorkflowManifestV1,
    write_1000rpm_lossless_workflow_manifest,
)


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate tier0.1000rpm-lossless-workflow.v1 manifest from Disk-Z."
    )
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--output-path", type=Path, default=None)
    parser.add_argument("--max-age-secs", type=float, default=300.0)
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print a compact JSON summary of the generated manifest to stdout.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit non-zero if manifest_health != 'OK' (risk.py SHA mismatch always fails closed).",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    out_path, doc = write_1000rpm_lossless_workflow_manifest(
        data_root=args.data_root,
        output_path=args.output_path,
        max_age_secs=args.max_age_secs,
    )
    enrich_workflow_compounding_status(doc, manifest_dir=out_path.parent)
    WorkflowManifestV1.model_validate(doc)
    atomic_write_json(out_path, doc)
    comp = doc.get("compounding_status") or {}
    summary = {
        "WORKFLOW_MANIFEST_OK": 1,
        "schema_version": doc["schema_version"],
        "output_path": str(out_path),
        "generated_at_utc": doc["generated_at_utc"],
        "manifest_health": doc["manifest_health"],
        "degraded_reasons": doc["degraded_reasons"],
        "active_session": doc["session"]["active_session"],
        "live_max_rpm": doc["venues"]["live_max_rpm"],
        "live_used_rpm_60s": doc["venues"]["live_used_rpm_60s"],
        "paper_combined_max_rpm": doc["venues"]["paper_combined_max_rpm"],
        "paper_alpaca_used_rpm_60s": doc["venues"]["paper_alpaca_used_rpm_60s"],
        "all_shares_protected": doc["lossless_trailing"]["all_shares_protected"],
        "unprotected_shares_count": doc["lossless_trailing"]["unprotected_shares_count"],
        "be_fee_protected_count": doc["lossless_trailing"]["be_fee_protected_count"],
        "feeds_delta_status": doc["feeds"]["delta_status"],
        "rpm_activity_breakdown_60s": comp.get("rpm_activity_breakdown_60s"),
        "multi_interval_sota_decisions": comp.get("multi_interval_sota_decisions"),
        "risk_kernel_sha256": doc["risk_kernel_sha256"],
    }
    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print(
            f"WORKFLOW_MANIFEST_OK=1 path={out_path} health={doc['manifest_health']} "
            f"session={doc['session']['active_session']} "
            f"all_shares_protected={doc['lossless_trailing']['all_shares_protected']}"
        )
    if args.strict and doc["manifest_health"] != "OK":
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
