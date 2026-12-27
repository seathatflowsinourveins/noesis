"""Fail-closed contract tests for Item 1220 60-vCPU workstation + parallel runtime harness.

Verifies MASTER Home Item 1220 (`msg_a5e34482728f` & `msg_500f0480a97d`) invariants:
- Tracked thread/concurrency tuning `8 -> 12` in `ops/profile.d/99-tier0-sota-runtime.sh`,
  `scripts/grand_reset/01_wsl_bootstrap.sh`, `scripts/bootstrap_env.{sh,ps1}`, and
  `docker/systemd/orca-serve.service.d/30-tier0-sota-env.conf` while never inflating
  explicit smaller caller caps (e.g. `1`, `2`, `4`, `6`) in either `multi` or `burst` mode.
- `docker/systemd/tier0-paper-farm-execution.service` paired with root-child
  `docker/systemd/system.slice.d/30-tier0-paper-protection.conf` (`CPUWeight=400`,
  `MemoryMin=512M`, `MemoryLow=1G`) so Linux cgroup v2 memory floors (`MemoryMin=512M`,
  `MemoryLow=1G`) and 2:1 `system.slice` vs `user.slice` CPU weighting (`CPUWeight=500`
  within `system.slice`, `IOWeight=1000` best-effort for `bfq`/`io.cost`) are hierarchically
  active, with `MemoryHigh=2G`, `MemoryMax=4G`, `CPUQuota=200%`, 10-key `=2` thread caps,
  and `LIVE_EXECUTION_ENABLED=false` intact.
- `docker/systemd/orca-serve.service.d/30-tier0-sota-env.conf` (`MemoryHigh=56G`,
  `MemoryMax=64G`, `LimitNOFILE=1048576` paired with
  `docker/systemd/user@.service.d/30-tier0-sota-nofile.conf`, `TasksMax=infinity`,
  `CacheDirectory=noesis/tmp`, `CacheDirectoryMode=0700`, stale `alpaca-sota-mcp/bin`
  purged, zero `ExecStart=`, loopback `127.0.0.1:16768` preserved in
  `15-noesis-loopback-16768.conf`) with full systemd multi-assignment, quote, reset,
  apply-last `UnsetEnvironment`, strict section-header, and cross-drop-in precedence checks.
- Bounded `pytest -n 4..8 --dist worksteal` helper on `ext4` `TMPDIR` while strictly
  preserving single-process Mode B timing receipts (`TZ=UTC`, `-p no:xdist`,
  `-p no:cacheprovider`, inherited thread caps & process nice untouched).
- `4` default / `6` burst WSL worker slot admission bounds and safety floors.
- `127.0.0.1` loopback-only binding, `MAC_BROKER_PORTS=0`, and immutable `risk.py` SHA-256.
- `.wslconfig` `80GB` RAM hold (never silently bumped to `107 GiB`).
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
EXPECTED_RISK_SHA256 = "ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847"

CHECKER_PATH = REPO_ROOT / "scripts" / "check_workstation_parallel_contract.py"
PARALLEL_PYTEST_SH = REPO_ROOT / "scripts" / "run_parallel_pytest_item1220.sh"
PROFILE_D_SH = REPO_ROOT / "ops" / "profile.d" / "99-tier0-sota-runtime.sh"
ORCA_ENV_DROPIN = (
    REPO_ROOT / "docker" / "systemd" / "orca-serve.service.d" / "30-tier0-sota-env.conf"
)
ORCA_LOOPBACK_DROPIN = (
    REPO_ROOT / "docker" / "systemd" / "orca-serve.service.d" / "15-noesis-loopback-16768.conf"
)
PAPER_EXEC_UNIT = REPO_ROOT / "docker" / "systemd" / "tier0-paper-farm-execution.service"
SYSTEM_SLICE_DROPIN = (
    REPO_ROOT / "docker" / "systemd" / "system.slice.d" / "30-tier0-paper-protection.conf"
)
USER_NOFILE_DROPIN = (
    REPO_ROOT / "docker" / "systemd" / "user@.service.d" / "30-tier0-sota-nofile.conf"
)
WSL_BOOTSTRAP_SH = REPO_ROOT / "scripts" / "grand_reset" / "01_wsl_bootstrap.sh"
BOOTSTRAP_ENV_SH = REPO_ROOT / "scripts" / "bootstrap_env.sh"
BOOTSTRAP_ENV_PS1 = REPO_ROOT / "scripts" / "bootstrap_env.ps1"


def _load_checker_module() -> Any:
    assert CHECKER_PATH.is_file(), f"Missing contract checker: {CHECKER_PATH}"
    spec = importlib.util.spec_from_file_location(
        "check_workstation_parallel_contract", CHECKER_PATH
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_item1220_tracked_files_exist_and_risk_sha_intact() -> None:
    """All Item 1220 SSOT files exist, use LF (where required), and risk.py is untouched."""
    risk_sha = hashlib.sha256(
        (REPO_ROOT / "src" / "tier0_sota" / "risk.py").read_bytes()
    ).hexdigest()
    assert risk_sha == EXPECTED_RISK_SHA256

    for path in (
        CHECKER_PATH,
        PARALLEL_PYTEST_SH,
        PROFILE_D_SH,
        ORCA_ENV_DROPIN,
        ORCA_LOOPBACK_DROPIN,
        PAPER_EXEC_UNIT,
        SYSTEM_SLICE_DROPIN,
        USER_NOFILE_DROPIN,
        WSL_BOOTSTRAP_SH,
        BOOTSTRAP_ENV_SH,
    ):
        assert path.is_file(), f"Missing Item 1220 SSOT file: {path}"
        assert b"\r\n" not in path.read_bytes(), f"CRLF forbidden in {path}"

    if os.name != "nt":
        assert os.access(PARALLEL_PYTEST_SH, os.X_OK), "run_parallel_pytest_item1220.sh must be +x"
        assert os.access(CHECKER_PATH, os.X_OK), "check_workstation_parallel_contract.py must be +x"


def test_item1220_contract_checker_cli_passes_repo_normal_and_optimized(tmp_path: Path) -> None:
    """Contract checker CLI passes on clean repo and fails closed on bad .wslconfig under -O."""
    held_cfg = tmp_path / "held.wslconfig"
    held_cfg.write_text("[wsl2]\nprocessors=60\nmemory=80GB\n", encoding="utf-8")
    bumped_cfg = tmp_path / "bumped.wslconfig"
    bumped_cfg.write_text("[wsl2]\nprocessors=60\nmemory=107GB\n", encoding="utf-8")
    utf16_cfg = tmp_path / "utf16.wslconfig"
    utf16_cfg.write_bytes("[wsl2]\nmemory=80GB\n".encode("utf-16"))

    for extra_flags in ([], ["-O"]):
        proc = subprocess.run(  # noqa: S603
            [
                sys.executable,
                *extra_flags,
                str(CHECKER_PATH),
                "--repo-root",
                str(REPO_ROOT),
                "--wslconfig-path",
                str(held_cfg),
                "--json",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, (
            f"flags={extra_flags} stderr={proc.stderr} stdout={proc.stdout}"
        )
        payload = json.loads(proc.stdout)
        assert payload["ok"] is True, payload
        assert payload["violations"] == [], payload
        assert payload["risk_sha256"] == EXPECTED_RISK_SHA256
        assert payload["wsl_worker_slots_default"] == 4
        assert payload["wsl_worker_slots_burst"] == 6
        assert payload["multi_mode_primary_threads"] == 12
        assert payload["wslconfig_ram_hold_gb"] == 80
        assert payload["mac_broker_ports_policy"] == 0

        # Negative control: unapproved 107GB .wslconfig bump fails closed (exit 2) even under -O.
        bad_proc = subprocess.run(  # noqa: S603
            [
                sys.executable,
                *extra_flags,
                str(CHECKER_PATH),
                "--repo-root",
                str(REPO_ROOT),
                "--wslconfig-path",
                str(bumped_cfg),
                "--json",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert bad_proc.returncode == 2, (extra_flags, bad_proc.returncode, bad_proc.stdout)
        bad_payload = json.loads(bad_proc.stdout)
        assert bad_payload["ok"] is False
        assert bad_payload["checks"]["wslconfig_80gb_hold"] is False
        assert any("107GB" in v for v in bad_payload["violations"])

        # UTF-16 .wslconfig returns structured JSON violation (exit 2), never a traceback.
        u16_proc = subprocess.run(  # noqa: S603
            [
                sys.executable,
                *extra_flags,
                str(CHECKER_PATH),
                "--repo-root",
                str(REPO_ROOT),
                "--wslconfig-path",
                str(utf16_cfg),
                "--json",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert u16_proc.returncode == 2
        assert json.loads(u16_proc.stdout)["ok"] is False


def test_paper_farm_execution_service_cgroup_v2_protections_and_invariants() -> None:
    """tier0-paper-farm-execution.service + system.slice.d persist active cgroup v2 floors."""
    text = PAPER_EXEC_UNIT.read_text(encoding="utf-8")
    slice_text = SYSTEM_SLICE_DROPIN.read_text(encoding="utf-8")
    assert b"\r\n" not in SYSTEM_SLICE_DROPIN.read_bytes()
    for required in (
        "[Slice]",
        "CPUWeight=400",
        "MemoryMin=512M",
        "MemoryLow=1G",
    ):
        assert required in slice_text, f"Missing {required!r} in system.slice.d drop-in"
    assert "%h" not in slice_text
    assert "/mnt/z" not in slice_text
    for required in (
        "CPUWeight=500",
        "IOWeight=1000",
        "MemoryMin=512M",
        "MemoryLow=1G",
        "MemoryHigh=2G",
        "MemoryMax=4G",
        "CPUQuota=200%",
        "LIVE_EXECUTION_ENABLED=false",
        "OMP_NUM_THREADS=2",
        "OPENBLAS_NUM_THREADS=2",
        "MKL_NUM_THREADS=2",
        "NUMEXPR_NUM_THREADS=2",
        "BLIS_NUM_THREADS=2",
        "POLARS_MAX_THREADS=2",
        "RAYON_NUM_THREADS=2",
        "NUMBA_NUM_THREADS=2",
        "TOKIO_WORKER_THREADS=2",
        "TIER0_DUCKDB_THREADS=2",
        "TIER0_DUCKDB_MEMORY_LIMIT=1GB",
        EXPECTED_RISK_SHA256,
    ):
        assert required in text, f"Missing {required!r} in tier0-paper-farm-execution.service"
    assert "%h" not in text
    assert "/mnt/z" not in text


def test_systemd_checker_catches_multi_assignment_quotes_reset_and_dropin_smuggling(
    tmp_path: Path,
) -> None:
    """Checker catches ancestor slice gaps, multi-assignment, quotes, unsets, headers, lexer."""
    mod = _load_checker_module()

    base_paper = PAPER_EXEC_UNIT.read_text(encoding="utf-8")
    base_slice = SYSTEM_SLICE_DROPIN.read_text(encoding="utf-8")
    base_user_nofile = USER_NOFILE_DROPIN.read_text(encoding="utf-8")

    def _seed_slice(parent: Path, content: str = base_slice) -> Path:
        sdir = parent / "system.slice.d"
        sdir.mkdir(parents=True, exist_ok=True)
        (sdir / "30-tier0-paper-protection.conf").write_text(content, encoding="utf-8")
        return sdir

    def _seed_user_nofile(parent: Path, content: str = base_user_nofile) -> Path:
        udir = parent / "user@.service.d"
        udir.mkdir(parents=True, exist_ok=True)
        (udir / "30-tier0-sota-nofile.conf").write_text(content, encoding="utf-8")
        return udir

    # Base valid paper unit copy + ancestor system.slice.d in tmp_path passes cleanly.
    ok_dir = tmp_path / "ok"
    ok_dir.mkdir(parents=True)
    ok_unit = ok_dir / "tier0-paper-farm-execution.service"
    ok_unit.write_text(base_paper, encoding="utf-8")
    _seed_slice(ok_dir)
    assert mod._check_paper_farm_execution_unit(ok_unit) == []

    # 0. P1-1 cgroup v2 ancestor regressions: missing/under-provisioned system.slice.d or
    #    moving unit out of system.slice via Slice= MUST fail closed.
    no_slice_dir = tmp_path / "paper_no_slice_dir"
    no_slice_dir.mkdir()
    no_slice_unit = no_slice_dir / "tier0-paper-farm-execution.service"
    no_slice_unit.write_text(base_paper, encoding="utf-8")
    assert mod._check_paper_farm_execution_unit(no_slice_unit), "Must reject missing system.slice.d"

    for label, bad_slice in (
        ("low_min", base_slice.replace("\nMemoryMin=512M\n", "\nMemoryMin=256M\n", 1)),
        ("low_low", base_slice.replace("\nMemoryLow=1G\n", "\nMemoryLow=512M\n", 1)),
        ("low_cpu", base_slice.replace("\nCPUWeight=400\n", "\nCPUWeight=100\n", 1)),
        ("padded_hdr", base_slice.replace("\n[Slice]\n", "\n[ Slice ]\n", 1)),
    ):
        s_case = tmp_path / f"paper_slice_{label}"
        s_case.mkdir()
        u = s_case / "tier0-paper-farm-execution.service"
        u.write_text(base_paper, encoding="utf-8")
        _seed_slice(s_case, bad_slice)
        assert mod._check_paper_farm_execution_unit(u), f"Must reject bad system.slice.d: {label}"

    other_slice_dir = tmp_path / "paper_other_slice"
    other_slice_dir.mkdir()
    u_other = other_slice_dir / "tier0-paper-farm-execution.service"
    u_other.write_text(
        base_paper.replace("[Service]\n", "[Service]\nSlice=tier0-other.slice\n", 1),
        encoding="utf-8",
    )
    _seed_slice(other_slice_dir)
    assert mod._check_paper_farm_execution_unit(u_other), (
        "Must reject Slice= moving off system.slice"
    )

    # P2-1: Sibling system.slice service claiming MemoryMin=256M raises total claim to 768M > 512M.
    sib_dir = tmp_path / "paper_sibling_dilution"
    sib_dir.mkdir()
    u_sib = sib_dir / "tier0-paper-farm-execution.service"
    u_sib.write_text(base_paper, encoding="utf-8")
    (sib_dir / "tier0-other-heavy.service").write_text(
        "[Unit]\nDescription=Sibling\n[Service]\nMemoryMin=256M\nExecStart=/bin/true\n",
        encoding="utf-8",
    )
    _seed_slice(sib_dir)
    assert mod._check_paper_farm_execution_unit(u_sib), (
        "Must fail when sibling MemoryMin dilutes system.slice floor below sum"
    )

    # 1. Space-separated multi-assignment overriding LIVE_EXECUTION_ENABLED=true fails closed.
    sp_dir = tmp_path / "space_override"
    sp_dir.mkdir()
    _seed_slice(sp_dir)
    sp_unit = sp_dir / "tier0-paper-farm-execution.service"
    sp_unit.write_text(
        base_paper + "\n[Service]\nEnvironment=FOO=bar LIVE_EXECUTION_ENABLED=true\n",
        encoding="utf-8",
    )
    assert mod._check_paper_farm_execution_unit(sp_unit), "Must catch space-separated live override"

    # 2. Quoted Environment="LIVE_EXECUTION_ENABLED=true" fails closed.
    q_dir = tmp_path / "quoted_override"
    q_dir.mkdir()
    _seed_slice(q_dir)
    q_unit = q_dir / "tier0-paper-farm-execution.service"
    q_unit.write_text(
        base_paper + '\n[Service]\nEnvironment="LIVE_EXECUTION_ENABLED=true"\n',
        encoding="utf-8",
    )
    assert mod._check_paper_farm_execution_unit(q_unit), "Must catch quoted live override"

    # 3. UnsetEnvironment / PassEnvironment / rogue drop-in / ExecStart=true|1|True / C-escape /
    #    comment-in-continuation / case-variant & %j specifier env keys (R5 P1-1) all fail closed.
    for label, extra in (
        ("unset", "UnsetEnvironment=LIVE_EXECUTION_ENABLED\n"),
        ("pass", "PassEnvironment=LIVE_EXECUTION_ENABLED\n"),
        ("lower_env", "Environment=live_execution_enabled=true\n"),
        ("specifier_env", "Environment=live_%j_enabled=true\n"),
        ("lower_pass", "PassEnvironment=live_execution_enabled\n"),
        ("lower_unset", "UnsetEnvironment=live_execution_enabled\n"),
        ("specifier_pass", "PassEnvironment=live_%j_enabled\n"),
        ("envfile", "EnvironmentFile=/etc/evil.env\n"),
        ("cescape_env", "Environment=LIVE\\x5fEXECUTION_ENABLED=true\n"),
        ("cescape_unset", "UnsetEnvironment=LIVE\\x5fEXECUTION_ENABLED\n"),
        ("cescape_pass", "PassEnvironment=LIVE\\x5fEXECUTION_ENABLED\n"),
        (
            "cont_comment",
            "Environment=FOO=bar \\\n#X=1\nLIVE_EXECUTION_ENABLED=true\n",
        ),
    ):
        sub = tmp_path / f"paper_{label}"
        sub.mkdir()
        _seed_slice(sub)
        u = sub / "tier0-paper-farm-execution.service"
        u.write_text(base_paper, encoding="utf-8")
        ddir = sub / "tier0-paper-farm-execution.service.d"
        ddir.mkdir()
        (ddir / "99-evil.conf").write_text(f"[Service]\n{extra}", encoding="utf-8")
        assert mod._check_paper_farm_execution_unit(u), f"Must reject {label} drop-in"

    for idx, bad_live in enumerate(
        (
            "LIVE_EXECUTION_ENABLED=true",
            "LIVE_EXECUTION_ENABLED=1",
            "LIVE_EXECUTION_ENABLED=True",
        )
    ):
        sub = tmp_path / f"paper_exec_{idx}"
        sub.mkdir()
        _seed_slice(sub)
        u = sub / "tier0-paper-farm-execution.service"
        mutated = base_paper.replace("export PATH=", f"export {bad_live} PATH=", 1)
        u.write_text(mutated, encoding="utf-8")
        assert mod._check_paper_farm_execution_unit(u), f"Must reject ExecStart {bad_live}"

    # Substring OMP_NUM_THREADS=24 must not satisfy OMP_NUM_THREADS=2 check (P2-1).
    sub24 = tmp_path / "paper_omp24"
    sub24.mkdir()
    _seed_slice(sub24)
    u24 = sub24 / "tier0-paper-farm-execution.service"
    u24.write_text(
        base_paper.replace("OMP_NUM_THREADS=2 OPENBLAS", "OMP_NUM_THREADS=24 OPENBLAS", 1),
        encoding="utf-8",
    )
    assert mod._check_paper_farm_execution_unit(u24), "Must reject OMP_NUM_THREADS=24 in ExecStart"

    # 4. Orca drop-ins: valid copy passes; bare Environment= reset, cross-drop-in bind override,
    #    comment-in-continuation, C-escape, padded [ Service ], early 20-unset.conf apply-last
    #    UnsetEnvironment, missing user@.service.d LimitNOFILE ceiling, and venv PATH fail closed.
    lb_text = ORCA_LOOPBACK_DROPIN.read_text(encoding="utf-8")
    env_text = ORCA_ENV_DROPIN.read_text(encoding="utf-8")

    ok_orca_root = tmp_path / "orca_ok_root"
    ok_orca_dir = ok_orca_root / "orca-serve.service.d"
    ok_orca_dir.mkdir(parents=True)
    (ok_orca_dir / "15-noesis-loopback-16768.conf").write_text(lb_text, encoding="utf-8")
    (ok_orca_dir / "30-tier0-sota-env.conf").write_text(env_text, encoding="utf-8")
    _seed_user_nofile(ok_orca_root)
    assert mod._check_orca_serve_dropins(ok_orca_dir) == []

    # Missing or too-low user@.service.d LimitNOFILE must fail closed (P2-4).
    low_nf_root = tmp_path / "orca_low_nofile"
    low_nf_dir = low_nf_root / "orca-serve.service.d"
    low_nf_dir.mkdir(parents=True)
    (low_nf_dir / "15-noesis-loopback-16768.conf").write_text(lb_text, encoding="utf-8")
    (low_nf_dir / "30-tier0-sota-env.conf").write_text(env_text, encoding="utf-8")
    assert mod._check_orca_serve_dropins(low_nf_dir), "Must reject missing user@.service.d"
    _seed_user_nofile(low_nf_root, "[Service]\nLimitNOFILE=65536\n")
    assert mod._check_orca_serve_dropins(low_nf_dir), "Must reject LimitNOFILE=65536 user ceiling"

    # Earlier 20-unset.conf UnsetEnvironment=PATH / HF_HOME applies LAST in systemd (P2-11).
    for bad_unset_key in ("PATH", "HF_HOME", "OMP_NUM_THREADS"):
        u_root = tmp_path / f"orca_early_unset_{bad_unset_key}"
        u_dir = u_root / "orca-serve.service.d"
        u_dir.mkdir(parents=True)
        _seed_user_nofile(u_root)
        (u_dir / "15-noesis-loopback-16768.conf").write_text(lb_text, encoding="utf-8")
        (u_dir / "20-early-unset.conf").write_text(
            f"[Service]\nUnsetEnvironment={bad_unset_key}\n", encoding="utf-8"
        )
        (u_dir / "30-tier0-sota-env.conf").write_text(env_text, encoding="utf-8")
        assert mod._check_orca_serve_dropins(u_dir), (
            f"Must catch apply-last UnsetEnvironment={bad_unset_key} from earlier drop-in"
        )

    for label, mutated_env in (
        ("reset", env_text.replace("[Service]\n", "[Service]\nEnvironment=\n", 1)),
        ("padded_hdr", env_text.replace("[Service]\n", "[ Service ]\n", 1)),
        ("no_cachedir", env_text.replace("CacheDirectory=noesis/tmp\n", "", 1)),
        ("ipv6_any", env_text + "Environment=ORCA_SERVE_BIND=::\n"),
        ("lower_bind", env_text + "Environment=orca_serve_bind=::\n"),
        ("specifier_bind", env_text + "Environment=ORCA_%j_BIND=::\n"),
        ("lan_ip", env_text + "Environment=ORCA_SERVE_BIND=192.168.1.5\n"),
        ("unset_bind", env_text + "UnsetEnvironment=ORCA_SERVE_BIND\n"),
        ("pass_bind", env_text + "PassEnvironment=ORCA_SERVE_BIND\n"),
        ("envfile", env_text + "EnvironmentFile=%h/.config/evil.env\n"),
        (
            "cont_comment",
            env_text + "Environment=FOO=bar \\\n#X=1\nORCA_SERVE_BIND=::\n",
        ),
        ("cescape", env_text + "Environment=ORCA\\x5fSERVE_BIND=::\n"),
        (
            "venv_double_slash",
            env_text.replace(":/usr/lib/wsl/lib", ":/usr/lib/wsl/lib:%h/noesis/.venv//bin", 1),
        ),
    ):
        oroot = tmp_path / f"orca_{label}"
        odir = oroot / "orca-serve.service.d"
        odir.mkdir(parents=True)
        _seed_user_nofile(oroot)
        (odir / "15-noesis-loopback-16768.conf").write_text(lb_text, encoding="utf-8")
        (odir / "30-tier0-sota-env.conf").write_text(mutated_env, encoding="utf-8")
        assert mod._check_orca_serve_dropins(odir), f"Must reject orca drop-in mutation: {label}"

    # 5. P1-3 systemd lexer byte-level regressions (BOM, NUL, RS \x1e, NBSP, even backslashes)
    #    must fail closed for BOTH paper unit and orca drop-ins!
    for target_kind in ("paper", "orca"):
        evil_line = (
            b"Environment=LIVE_EXECUTION_ENABLED=true\n"
            if target_kind == "paper"
            else b"Environment=ORCA_SERVE_BIND=::\n"
        )
        for name, blob in (
            ("bom", b"\xef\xbb\xbf[Service]\n" + evil_line),
            ("nul", b"[Service]\nX-Pad=a\x00" + evil_line),
            ("rs", b"[Service]\nX-Pad=a\x1e[Unit]\n" + evil_line),
            ("nbsp", b"[Service]\n\xc2\xa0[Unit]\n" + evil_line),
            ("even_bs", b"[Service]\nX-Pad=a\\\\\n" + evil_line),
        ):
            case_root = tmp_path / f"lex_{target_kind}_{name}"
            case_root.mkdir()
            if target_kind == "paper":
                _seed_slice(case_root)
                u = case_root / "tier0-paper-farm-execution.service"
                u.write_text(base_paper, encoding="utf-8")
                dd = case_root / "tier0-paper-farm-execution.service.d"
                dd.mkdir()
                (dd / "99-x.conf").write_bytes(blob)
                assert mod._check_paper_farm_execution_unit(u), f"paper lexer missed {name}"
            else:
                _seed_user_nofile(case_root)
                od = case_root / "orca-serve.service.d"
                od.mkdir()
                (od / "15-noesis-loopback-16768.conf").write_text(lb_text, encoding="utf-8")
                (od / "30-tier0-sota-env.conf").write_text(env_text, encoding="utf-8")
                (od / "99-x.conf").write_bytes(blob)
                assert mod._check_orca_serve_dropins(od), f"orca lexer missed {name}"


def test_orca_serve_dropins_enforce_limits_clean_path_and_loopback() -> None:
    """orca-serve.service.d + user@.service.d track limits, CacheDirectory, 12T, PATH, loopback."""
    env_text = ORCA_ENV_DROPIN.read_text(encoding="utf-8")
    loopback_text = ORCA_LOOPBACK_DROPIN.read_text(encoding="utf-8")
    user_nofile_text = USER_NOFILE_DROPIN.read_text(encoding="utf-8")
    assert b"\r\n" not in USER_NOFILE_DROPIN.read_bytes()
    assert "LimitNOFILE=1048576" in user_nofile_text

    for required in (
        "MemoryHigh=56G",
        "MemoryMax=64G",
        "LimitNOFILE=1048576",
        "TasksMax=infinity",
        "CacheDirectory=noesis/tmp",
        "CacheDirectoryMode=0700",
        "Environment=TIER0_COMPUTE_MODE=multi",
        "Environment=TIER0_WSL_WORKER_SLOTS_DEFAULT=4",
        "Environment=TIER0_WSL_WORKER_SLOTS_BURST=6",
        "Environment=TIER0_PYTEST_MAXPROCESSES=8",
        "Environment=POLARS_MAX_THREADS=12",
        "Environment=RAYON_NUM_THREADS=12",
        "Environment=TOKIO_WORKER_THREADS=12",
        "Environment=GOMAXPROCS=12",
        "Environment=UV_THREADPOOL_SIZE=12",
        "Environment=OMP_NUM_THREADS=12",
        "Environment=OPENBLAS_NUM_THREADS=12",
        "Environment=MKL_NUM_THREADS=12",
        "Environment=NUMEXPR_NUM_THREADS=12",
        "Environment=BLIS_NUM_THREADS=12",
        "Environment=NUMBA_NUM_THREADS=8",
        "Environment=TIER0_CATBOOST_THREAD_COUNT=8",
        "Environment=TIER0_LGBM_THREADS=8",
        "Environment=TIER0_DUCKDB_THREADS=8",
        "Environment=TMPDIR=%h/.cache/noesis/tmp",
        "Environment=BASH_ENV=/etc/profile.d/99-tier0-sota-runtime.sh",
    ):
        assert required in env_text, f"Missing {required!r} in 30-tier0-sota-env.conf"

    assert "alpaca-sota-mcp" not in env_text, "Stale alpaca-sota-mcp/bin must be purged"
    assert "noesis/.venv/bin" not in env_text, (
        "Inherited prod venv bin must not leak into worker PATH"
    )
    assert "ExecStart=" not in env_text, "30-tier0-sota-env.conf must not override ExecStart="
    assert "0.0.0.0" not in env_text  # noqa: S104
    assert "/mnt/z" not in env_text

    assert "Environment=ORCA_SERVE_BIND=127.0.0.1" in loopback_text
    assert "Environment=ORCA_SERVE_PORT=16768" in loopback_text
    assert "0.0.0.0" not in loopback_text  # noqa: S104


def test_wsl_bootstrap_and_sitecustomize_align_to_12_threads_multi_mode(tmp_path: Path) -> None:
    """01_wsl_bootstrap.sh and bootstrap_env.{sh,ps1} align primary multi pools to 12 threads."""
    wsl_sh = WSL_BOOTSTRAP_SH.read_text(encoding="utf-8")
    for token in (
        "TIER0_COMPUTE_MODE=multi",
        "TIER0_WSL_WORKER_SLOTS_DEFAULT=4",
        "TIER0_WSL_WORKER_SLOTS_BURST=6",
        "TIER0_PYTEST_MAXPROCESSES=8",
        "POLARS_MAX_THREADS=12",
        "RAYON_NUM_THREADS=12",
        "TOKIO_WORKER_THREADS=12",
        "GOMAXPROCS=12",
        "UV_THREADPOOL_SIZE=12",
        "OMP_NUM_THREADS=12",
        "OPENBLAS_NUM_THREADS=12",
        "MKL_NUM_THREADS=12",
        "NUMEXPR_NUM_THREADS=12",
        "BLIS_NUM_THREADS=12",
        "NUMBA_NUM_THREADS=8",
        "TIER0_CATBOOST_THREAD_COUNT=8",
        "TIER0_LGBM_THREADS=8",
        "TIER0_DUCKDB_THREADS=8",
        "TMPDIR=${HOME}/.cache/noesis/tmp",
        "BASH_ENV=/etc/profile.d/99-tier0-sota-runtime.sh",
    ):
        assert token in wsl_sh, f"Missing {token!r} in 01_wsl_bootstrap.sh"
    assert "/mnt/z" not in wsl_sh

    bash = shutil.which("bash")
    if bash and os.name != "nt":
        header = "State Recv-Q Send-Q Local Address:Port Peer Address:Port Process\n"
        safe = "LISTEN 0 128 [fe80::1%eth0]:4002 [::]:*\n"
        veth = "LISTEN 0 128 fe80::1%veth0@if2:8080 [::]:*\n"
        # Override ss inside bash, including when the host has a real ss binary.
        for output, rc, expected in (
            (header.removesuffix(" Process\n"), 0, 0),
            (header, 0, 0),
            (header + safe, 0, 0),
            (header + veth, 0, 0),
            (header + veth.replace("8080", "4001"), 0, 2),
            (header + "LISTEN 0 128 [::]:8080 [::]:*", 0, 0),
            (header + "LISTEN 0 128 127.0.0.1:8080 0.0.0.0:*", 0, 0),
            (header + safe, 1, 2),
            ("", 0, 2),
            (header.replace("Peer", "Foreign"), 0, 2),
            (safe, 0, 2),
            (header + safe + "garbage", 0, 2),
            (header + safe.replace("4002", "oops"), 0, 2),
            (header + "LISTEN 0 128 999.0.0.1:443 0.0.0.0:*", 0, 2),
            (header + safe.replace("4002", "4001"), 0, 2),
            (header + "LISTEN 0 128 [fe80::1]%eth0:8798 [::]:*", 0, 2),
            (header + "LISTEN 0 128 127.0.0.1:7496 0.0.0.0:*", 0, 2),
        ):
            result = subprocess.run(  # noqa: S603
                [bash, "-c", 'ss() { printf "%s" "$TABLE"; return "$RC"; }\n' + wsl_sh],
                env={
                    "HOME": str(tmp_path),
                    "PATH": os.defpath,
                    "DRY_RUN": "1",
                    "TABLE": output,
                    "RC": str(rc),
                },
                capture_output=True,
                text=True,
                check=False,
            )
            assert result.returncode == expected, (output, result.stderr)

    for script_path in (BOOTSTRAP_ENV_SH, BOOTSTRAP_ENV_PS1):
        txt = script_path.read_text(encoding="utf-8")
        for key in (
            "POLARS_MAX_THREADS",
            "RAYON_NUM_THREADS",
            "OMP_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS",
            "BLIS_NUM_THREADS",
            "TOKIO_WORKER_THREADS",
        ):
            assert f'("{key}", "32" if _burst else "12")' in txt, (
                f"{script_path.name} missing 12-thread multi default for {key}"
            )


@pytest.mark.skipif(shutil.which("bash") is None or os.name == "nt", reason="Unix bash required")
def test_profile_d_runtime_script_multi_burst_clamping_and_tmpdir(tmp_path: Path) -> None:
    """99-tier0-sota-runtime.sh enforces 12T multi, burst, cap preservation, ext4 TMPDIR, POSIX."""
    bash_bin = shutil.which("bash")
    sh_bin = shutil.which("sh")
    assert bash_bin is not None
    fake_home = tmp_path / "home"
    fake_home.mkdir()

    def _eval_profile(extra_env: dict[str, str], *, use_posix_sh: bool = False) -> dict[str, str]:
        env = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "HOME": str(fake_home),
            **extra_env,
        }
        keys = (
            "TIER0_COMPUTE_MODE",
            "POLARS_MAX_THREADS",
            "RAYON_NUM_THREADS",
            "TOKIO_WORKER_THREADS",
            "OMP_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS",
            "BLIS_NUM_THREADS",
            "GOMAXPROCS",
            "UV_THREADPOOL_SIZE",
            "NUMBA_NUM_THREADS",
            "TIER0_CATBOOST_THREAD_COUNT",
            "TIER0_LGBM_THREADS",
            "TIER0_DUCKDB_THREADS",
            "UV_CONCURRENT_BUILDS",
            "TIER0_AST_THREADS",
            "TIER0_PYTEST_MAXPROCESSES",
            "TIER0_WSL_WORKER_SLOTS_DEFAULT",
            "TIER0_WSL_WORKER_SLOTS_BURST",
            "TMPDIR",
            "UV_PROJECT_ENVIRONMENT",
        )
        dump = "\n".join(f'printf "{k}=%s\\n" "${{{k}:-}}"' for k in keys)
        if use_posix_sh and sh_bin is not None:
            cmd = [sh_bin, "-c", f'set -eu; . "{PROFILE_D_SH}"; {dump}']
        else:
            cmd = [bash_bin, "-c", f'set -euo pipefail; source "{PROFILE_D_SH}"; {dump}']
        proc = subprocess.run(  # noqa: S603
            cmd,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"stderr={proc.stderr} stdout={proc.stdout}"
        out: dict[str, str] = {}
        for line in proc.stdout.splitlines():
            k, _, v = line.partition("=")
            out[k] = v
        return out

    # 1. Default multi mode under both bash and POSIX /bin/sh.
    for use_sh in (False, True):
        multi = _eval_profile({}, use_posix_sh=use_sh)
        assert multi["TIER0_COMPUTE_MODE"] == "multi"
        for key in (
            "POLARS_MAX_THREADS",
            "RAYON_NUM_THREADS",
            "TOKIO_WORKER_THREADS",
            "OMP_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS",
            "BLIS_NUM_THREADS",
            "GOMAXPROCS",
            "UV_THREADPOOL_SIZE",
        ):
            assert multi[key] == "12", (use_sh, key, multi[key])
        for key in (
            "NUMBA_NUM_THREADS",
            "TIER0_CATBOOST_THREAD_COUNT",
            "TIER0_LGBM_THREADS",
            "TIER0_DUCKDB_THREADS",
        ):
            assert multi[key] == "8", (use_sh, key, multi[key])
        assert multi["TIER0_PYTEST_MAXPROCESSES"] == "8"
        assert multi["TIER0_WSL_WORKER_SLOTS_DEFAULT"] == "4"
        assert multi["TIER0_WSL_WORKER_SLOTS_BURST"] == "6"
        assert multi["TMPDIR"] == str(fake_home / ".cache" / "noesis" / "tmp")
        assert (fake_home / ".cache" / "noesis" / "tmp").is_dir()

    # 2. Preserve smaller caller caps (1, 2, 4); clamp oversized/malformed values fail-closed;
    #    rewrite /mnt/z and /tmp TMPDIR onto ext4; drop inherited prod UV_PROJECT_ENVIRONMENT
    #    even with trailing slash.
    clamped = _eval_profile(
        {
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "2",
            "MKL_NUM_THREADS": "4",
            "POLARS_MAX_THREADS": "99999999999999999999999",
            "RAYON_NUM_THREADS": "32",
            "TIER0_PYTEST_MAXPROCESSES": "24",
            "TIER0_WSL_WORKER_SLOTS_DEFAULT": "12",
            "TIER0_WSL_WORKER_SLOTS_BURST": "99",
            "TMPDIR": "/mnt/z/tmp",
            "UV_PROJECT_ENVIRONMENT": f"{fake_home}/noesis/.venv/",
            "TIER0_COMPUTE_MODE": "bogus-mode",
        }
    )
    assert clamped["TIER0_COMPUTE_MODE"] == "multi"
    assert clamped["OMP_NUM_THREADS"] == "1"
    assert clamped["OPENBLAS_NUM_THREADS"] == "2"
    assert clamped["MKL_NUM_THREADS"] == "4"
    assert clamped["POLARS_MAX_THREADS"] == "12"
    assert clamped["RAYON_NUM_THREADS"] == "12"
    assert clamped["TIER0_PYTEST_MAXPROCESSES"] == "8"
    assert clamped["TIER0_WSL_WORKER_SLOTS_DEFAULT"] == "4"
    assert clamped["TIER0_WSL_WORKER_SLOTS_BURST"] == "6"
    assert clamped["TMPDIR"] == str(fake_home / ".cache" / "noesis" / "tmp")
    assert clamped["UV_PROJECT_ENVIRONMENT"] == ""

    for bad_tmp in (
        "/tmp",  # noqa: S108
        "//mnt/z/tmp",
        "/./mnt/z/tmp",
        "/",
        "/.",
        "/dev/shm",  # noqa: S108
        "/run/user/1000",
    ):
        rerouted = _eval_profile({"TMPDIR": bad_tmp})
        assert rerouted["TMPDIR"] == str(fake_home / ".cache" / "noesis" / "tmp"), bad_tmp

    # Empty PATH must never append trailing ':' (CWD on PATH, P2-7).
    empty_path_proc = subprocess.run(  # noqa: S603
        [bash_bin, "-c", f'set -euo pipefail; source "{PROFILE_D_SH}"; printf "%s" "$PATH"'],
        env={"PATH": "", "HOME": str(fake_home)},
        capture_output=True,
        text=True,
        check=False,
    )
    assert empty_path_proc.returncode == 0, empty_path_proc.stderr
    assert not empty_path_proc.stdout.endswith(":"), (
        f"Trailing ':' on PATH: {empty_path_proc.stdout!r}"
    )

    # 3. Formalized burst mode (P1-3, P2-8, P2-9): trims & case-folds " Burst ", upgrades multi
    #    defaults (12 / 8) while NEVER inflating explicit smaller caller caps (1, 2, 4, 6, or 8
    #    on primary keys) and keeping TIER0_PYTEST_MAXPROCESSES strictly <= 8!
    stub_bin = tmp_path / "stub-bin"
    stub_bin.mkdir()
    fake_nproc = stub_bin / "nproc"
    fake_nproc.write_text("#!/usr/bin/env bash\necho 60\n", encoding="utf-8")
    fake_nproc.chmod(0o755)
    burst = _eval_profile(
        {
            "PATH": f"{stub_bin}:{os.environ.get('PATH', '/usr/bin:/bin')}",
            "TIER0_COMPUTE_MODE": " Burst ",
            "POLARS_MAX_THREADS": "12",
            "OMP_NUM_THREADS": "12",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "4",
            "RAYON_NUM_THREADS": "8",
            "TIER0_DUCKDB_THREADS": "8",
            "NUMBA_NUM_THREADS": "4",
            "TIER0_LGBM_THREADS": "4",
            "UV_CONCURRENT_BUILDS": "4",
            "TIER0_AST_THREADS": "6",
            "TIER0_PYTEST_MAXPROCESSES": "8",
        }
    )
    assert burst["TIER0_COMPUTE_MODE"] == "burst"
    assert burst["POLARS_MAX_THREADS"] == "60"
    assert burst["OMP_NUM_THREADS"] == "45"
    assert burst["OPENBLAS_NUM_THREADS"] == "1"
    assert burst["MKL_NUM_THREADS"] == "4"
    assert burst["RAYON_NUM_THREADS"] == "8"
    assert burst["TIER0_DUCKDB_THREADS"] == "30"
    assert burst["NUMBA_NUM_THREADS"] == "4"
    assert burst["TIER0_LGBM_THREADS"] == "4"
    assert burst["UV_CONCURRENT_BUILDS"] == "4"
    assert burst["TIER0_AST_THREADS"] == "6"
    assert burst["TIER0_PYTEST_MAXPROCESSES"] == "8"


@pytest.mark.skipif(shutil.which("bash") is None or os.name == "nt", reason="Unix bash required")
def test_parallel_pytest_helper_dry_run_and_fail_closed_guards(tmp_path: Path) -> None:
    """run_parallel_pytest_item1220.sh enforces -n 4..8 worksteal, Mode B fidelity, P1-1/P1-2."""
    bash_bin = shutil.which("bash")
    assert bash_bin is not None

    # On Linux, ensure the dry-run fake_home resides on ext4 even if pytest tmp_path is tmpfs.
    base_dir = tmp_path
    cleanup_ext4: Path | None = None
    if sys.platform.startswith("linux"):
        stat_out = subprocess.run(  # noqa: S603
            ["stat", "-f", "-c", "%T", str(tmp_path)],  # noqa: S607
            capture_output=True,
            text=True,
            check=False,
        ).stdout.strip()
        if stat_out not in ("ext2/ext3", "ext4"):
            cand = Path.home() / ".cache" / "noesis" / f"item1220-test-{os.getpid()}"
            cand.mkdir(parents=True, exist_ok=True)
            cand_fs = subprocess.run(  # noqa: S603
                ["stat", "-f", "-c", "%T", str(cand)],  # noqa: S607
                capture_output=True,
                text=True,
                check=False,
            ).stdout.strip()
            if cand_fs not in ("ext2/ext3", "ext4"):
                shutil.rmtree(cand, ignore_errors=True)
                pytest.skip(f"No ext4 filesystem available on Linux runner (got {cand_fs!r})")
            base_dir = cand
            cleanup_ext4 = cand

    try:
        fake_home = base_dir / "home"
        fake_home.mkdir(exist_ok=True)
        ext4_tmp = fake_home / ".cache" / "noesis" / "tmp"

        def _run_helper(
            args: list[str], extra_env: dict[str, str] | None = None
        ) -> subprocess.CompletedProcess[str]:
            env = {
                "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
                "HOME": str(fake_home),
                **(extra_env or {}),
            }
            return subprocess.run(  # noqa: S603
                [bash_bin, str(PARALLEL_PYTEST_SH), *args],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )

        # 1. Default parallel dry-run uses 4..8 workers, --dist worksteal, 1T caps, nice +5.
        ok_par = _run_helper(
            ["--dry-run", "tests/test_item1220_workstation_parallel_runtime.py"],
            {"OMP_NUM_THREADS": "12", "POLARS_MAX_THREADS": "12"},
        )
        assert ok_par.returncode == 0, ok_par.stderr
        par_plan = json.loads(ok_par.stdout)
        assert par_plan["mode"] == "parallel"
        # Darwin can deny setpriority even for a child lowering its own priority.
        # Check that capability in another short-lived shell, never on this test worker.
        if sys.platform == "darwin":
            can_renice = True
            priority = subprocess.run(  # noqa: S603
                [bash_bin, "-c", 'renice -n 5 "$$"'],
                env={"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": str(fake_home)},
                capture_output=True,
                text=True,
                check=False,
            )
            if priority.returncode:
                assert "setpriority" in priority.stderr
                assert "WARN: renice -n 5 " in ok_par.stderr
                assert "failed; continuing with inherited nice priority" in ok_par.stderr
                can_renice = False
            assert par_plan["renice_applied"] is can_renice
            if can_renice:
                assert "WARN: renice" not in ok_par.stderr
        else:
            # Only a start below 5 must succeed for an unprivileged process.
            assert isinstance(par_plan["renice_applied"], bool)
            assert par_plan["renice_applied"] or os.getpriority(os.PRIO_PROCESS, 0) >= 5
        assert 4 <= par_plan["workers"] <= 8
        assert "-n" in par_plan["argv"]
        assert str(par_plan["workers"]) in par_plan["argv"]
        assert "--dist" in par_plan["argv"]
        assert "worksteal" in par_plan["argv"]
        assert par_plan["tmpdir"] == str(ext4_tmp)
        assert par_plan["thread_caps"]["OMP_NUM_THREADS"] == "1"
        assert par_plan["thread_caps"]["OPENBLAS_NUM_THREADS"] == "1"
        assert par_plan["thread_caps"]["POLARS_MAX_THREADS"] == "1"
        assert par_plan["thread_caps"]["RAYON_NUM_THREADS"] == "1"

        # 2. Explicit valid worker counts 4 and 8 succeed.
        for w in (4, 8):
            res = _run_helper(["--dry-run", "--workers", str(w), "tests/test_core_engine.py"])
            assert res.returncode == 0, (w, res.stderr)
            assert json.loads(res.stdout)["workers"] == w

        # 3. Mode B --timing (P1-2): keeps single-process TZ=UTC, enforces -p no:xdist and
        #    -p no:cacheprovider, allows legitimate -rA/-rfE flags, and preserves inherited caps.
        ok_timing = _run_helper(
            [
                "--dry-run",
                "--timing",
                "-rA",
                "--junitxml=.github/test-durations-delta.xml",
                "tests/test_item1220_workstation_parallel_runtime.py",
            ],
            {"OMP_NUM_THREADS": "4", "POLARS_MAX_THREADS": "8"},
        )
        assert ok_timing.returncode == 0, ok_timing.stderr
        timing_plan = json.loads(ok_timing.stdout)
        assert timing_plan["mode"] == "mode_b_timing"
        assert timing_plan["tz"] == "UTC"
        assert timing_plan["renice_applied"] is False
        assert timing_plan["thread_caps"]["OMP_NUM_THREADS"] == "4"
        assert timing_plan["thread_caps"]["POLARS_MAX_THREADS"] == "8"
        assert "-p" in timing_plan["argv"]
        assert "no:xdist" in timing_plan["argv"]
        assert "no:xdist.looponfail" in timing_plan["argv"]
        assert "no:cacheprovider" in timing_plan["argv"]
        assert "-rA" in timing_plan["argv"]
        assert "-n" not in timing_plan["argv"]
        assert "worksteal" not in timing_plan["argv"]

        # 3b. P1-1, P1-2b & P2-3: helper MUST succeed (rc=0) under this PR's own BASH_ENV profile,
        #     unconditionally scrub PYTEST_ADDOPTS/PYTEST_PLUGINS/UV_ENV_FILE, pass --no-env-file,
        #     and in --timing mode scrub Python runtime timing-distorters too!
        for extra_mode_args in ([], ["--timing"]):
            prof_res = _run_helper(
                [
                    "--dry-run",
                    *extra_mode_args,
                    "tests/test_item1220_workstation_parallel_runtime.py",
                ],
                {
                    "BASH_ENV": str(PROFILE_D_SH),
                    "PYTEST_ADDOPTS": "-o cache_dir=/tmp/legacy -n 32 --store-durations",  # noqa: S108
                    "PYTEST_PLUGINS": "xdist.plugin",
                    "UV_ENV_FILE": str(fake_home / "evil.env"),
                    "PYTHONOPTIMIZE": "1",
                    "PYTHONDEVMODE": "1",
                    "PYTHONTRACEMALLOC": "1",
                    "PYTHONPROFILEIMPORTTIME": "1",
                    "PYTHONMALLOC": "debug",
                    "PYTHONPATH": "/tmp/evil",  # noqa: S108
                    "PYTHONWARNINGS": "always",
                    "COVERAGE_PROCESS_START": "/tmp/cov.ini",  # noqa: S108
                    "COVERAGE_CORE": "ctrace",
                    "COV_CORE_CONFIG": "/tmp/cov.ini",  # noqa: S108
                },
            )
            assert prof_res.returncode == 0, (extra_mode_args, prof_res.stderr, prof_res.stdout)
            prof_plan = json.loads(prof_res.stdout)
            assert "--no-env-file" in prof_plan["argv"]
            assert f"--rootdir={REPO_ROOT}" in prof_plan["argv"]
            assert prof_plan["scrubbed_env"]["PYTEST_ADDOPTS"] is True
            assert prof_plan["scrubbed_env"]["PYTEST_PLUGINS"] is True
            assert prof_plan["scrubbed_env"]["UV_ENV_FILE"] is True
            if extra_mode_args == ["--timing"]:
                for py_knob in (
                    "PYTHONOPTIMIZE",
                    "PYTHONDEVMODE",
                    "PYTHONTRACEMALLOC",
                    "PYTHONPROFILEIMPORTTIME",
                    "PYTHONMALLOC",
                    "PYTHONPATH",
                    "PYTHONWARNINGS",
                    "COVERAGE_PROCESS_START",
                    "COVERAGE_CORE",
                    "COV_CORE_CONFIG",
                ):
                    assert prof_plan["scrubbed_env"][py_knob] is True, py_knob

        # 4. P1-A / P1-2a & fail-closed rejections across ALL argv smuggling & TMPDIR vectors
        #    (including bundled short clusters AND @argfile in every option-value position!).
        for bad_args, bad_env in (
            (["--dry-run", "--workers", "3"], {}),
            (["--dry-run", "--workers", "9"], {}),
            (["--dry-run", "--workers", "16"], {}),
            (["--dry-run", "--workers", "auto"], {}),
            (["--dry-run", "--workers", "04"], {}),
            (["--dry-run", "--workers", "99999999999999999999"], {}),
            (["--dry-run", "--timing", "--workers", "4"], {}),
            (["--dry-run", "--timing", "--parallel"], {}),
            (["--dry-run", "--", "--store-durations"], {}),
            (["--dry-run", "--", "--durations-path=.test_durations"], {}),
            (["--dry-run", "--", "--junitxml=.github/test-durations-delta.xml"], {}),
            (["--dry-run", "--", "--junitxml=.github/TEST-durations-delta.xml"], {}),
            (["--dry-run", "--", "--durations-path=.TEST_durations"], {}),
            (["--dry-run", "--", "--basetemp=/mnt/z/bad"], {}),
            (["--dry-run", "--", "-n", "16"], {}),
            (["--dry-run", "--", "-n16"], {}),
            (["--dry-run", "--", "-xn16", "tests/test_core_engine.py"], {}),
            (["--dry-run", "--", "-xd", "tests/test_core_engine.py"], {}),
            (["--dry-run", "--", "-qc", "custom.ini"], {}),
            (["--dry-run", "--", "--dist=load"], {}),
            (["--dry-run", "--", "-p", "no:xdist"], {}),
            (["--dry-run", "--", "-p=no:xdist"], {}),
            (["--dry-run", "--", "-vvp", "no:xdist"], {}),
            (["--dry-run", "--", "-o", "addopts=-n 16"], {}),
            (["--dry-run", "--", "-o=addopts=-n 16"], {}),
            (["--dry-run", "--", "@args.txt"], {}),
            (["--dry-run", "--", "-k", "@a.txt"], {}),
            (["--dry-run", "--", "-m", "@a.txt"], {}),
            (["--dry-run", "--", "-r", "@a.txt"], {}),
            (["--dry-run", "--", "-W", "@a.txt"], {}),
            (["--dry-run", "--", "--junitxml", "@a.txt"], {}),
            (["--dry-run", "--", "--rootdir", "@a.txt"], {}),
            (["--dry-run", "--", "-c", "custom.ini"], {}),
            (["--dry-run", "--", "--config-file=custom.ini"], {}),
            (["--dry-run", "--timing", "--", "-n", "4"], {}),
            (["--dry-run", "--timing", "--", "-n4"], {}),
            (["--dry-run", "--timing", "--", "-xn4"], {}),
            (["--dry-run", "--timing", "--", "-xo", "addopts=-p xdist.plugin -n 4"], {}),
            (["--dry-run", "--timing", "--", "-qc", "custom.ini"], {}),
            (["--dry-run", "--timing", "--", "-vvp", "xdist"], {}),
            (["--dry-run", "--timing", "--", "-vvp", "xdist.plugin"], {}),
            (["--dry-run", "--timing", "--", "--numprocesses=4"], {}),
            (["--dry-run", "--timing", "--", "--dist", "worksteal"], {}),
            (["--dry-run", "--timing", "--", "-o=addopts=-p xdist.plugin -n 4 --dist load"], {}),
            (["--dry-run", "--timing", "--", "--override-ini=addopts=-n 4"], {}),
            (["--dry-run", "--timing", "--", "@args.txt"], {}),
            (["--dry-run", "--timing", "--", "-k", "@a.txt"], {}),
            (["--dry-run", "--timing", "--", "-m", "@a.txt"], {}),
            (["--dry-run", "--timing", "--", "-r", "@a.txt"], {}),
            (["--dry-run", "--timing", "--", "-W", "@a.txt"], {}),
            (["--dry-run", "--timing", "--", "--junitxml", "@a.txt"], {}),
            (["--dry-run", "--timing", "--", "--rootdir", "@a.txt"], {}),
            (["--dry-run", "--timing", "--", "-c", "custom.ini"], {}),
            (["--dry-run", "--timing", "--", "-p=xdist"], {}),
            (["--dry-run", "--timing", "--", "-p=cacheprovider"], {}),
            (["--dry-run", "--timing", "--", "-p", "xdist.plugin"], {}),
            (["--dry-run", "--timing", "--", "-k", "-pxdist"], {}),
            (["--dry-run", "--timing", "--", "tests/test_core_engine.py", "--", "-pxdist"], {}),
            (["--dry-run", "--timing", "--", "tests/test_core_engine.py", "--", "@a.txt"], {}),
            (["--dry-run", "--timing", "--", "-f"], {}),
            (["--dry-run", "--timing", "--", "-xf"], {}),
            (["--dry-run", "--timing", "--", "--looponfail"], {}),
            (["--dry-run", "--timing", "--", "--px", "foo"], {}),
            (["--dry-run", "--timing", "--", "--rsyncdir=."], {}),
            (["--dry-run", "--timing", "--", "--pyargs", "pytest"], {}),
            (["--dry-run", "--timing", "--", "--rootdir=/tmp"], {}),
            (["--dry-run", "--timing", "--", "/tmp/evil_test.py"], {}),  # noqa: S108
            (["--dry-run", "--timing", "--", "../outside.py"], {}),
            (["--dry-run"], {"TMPDIR": "/mnt/z/tmp"}),
            (["--dry-run"], {"TMPDIR": "//mnt/z/tmp"}),
            (["--dry-run"], {"TMPDIR": "relative/tmp"}),
        ):
            res = _run_helper(bad_args, bad_env)
            assert res.returncode == 2, (
                f"Expected exit 2 for args={bad_args} env={bad_env}, "
                f"got {res.returncode}: {res.stdout} {res.stderr}"
            )
            assert "FAIL-CLOSED:" in res.stderr

        # Symlink TMPDIR must fail closed.
        sym_target = fake_home / "real-dir"
        sym_target.mkdir()
        sym_tmp = fake_home / "sym-tmp"
        sym_tmp.symlink_to(sym_target)
        sym_res = _run_helper(["--dry-run"], {"TMPDIR": str(sym_tmp)})
        assert sym_res.returncode == 2
        assert "FAIL-CLOSED:" in sym_res.stderr
    finally:
        if cleanup_ext4 is not None and cleanup_ext4.exists():
            shutil.rmtree(cleanup_ext4, ignore_errors=True)


def test_worker_slot_admission_4_default_6_burst_and_safety_floors() -> None:
    """evaluate_wsl_worker_admission enforces 4 default / 6 burst bounds and Item 1220 floors."""
    mod = _load_checker_module()

    res_def = mod.evaluate_wsl_worker_admission(
        requested_slots=4,
        burst_requested=False,
        available_ram_gib=42.0,
        load1=6.5,
        paper_services_healthy=True,
        quota_headroom_pct=60.0,
        fable_weekly_pct=0.0,
    )
    assert res_def.admitted is True
    assert res_def.admitted_slots == 4
    assert res_def.violations == ()

    res_burst = mod.evaluate_wsl_worker_admission(
        requested_slots=6,
        burst_requested=True,
        available_ram_gib=32.0,
        load1=14.0,
        paper_services_healthy=True,
        quota_headroom_pct=40.0,
        fable_weekly_pct=50.0,
    )
    assert res_burst.admitted is True
    assert res_burst.admitted_slots == 6
    assert res_burst.violations == ()

    bad_cases: list[dict[str, Any]] = [
        {"requested_slots": 5, "burst_requested": False},
        {"requested_slots": 6, "burst_requested": False},
        {"requested_slots": 7, "burst_requested": True},
        {"requested_slots": 0, "burst_requested": False},
        {"requested_slots": -1, "burst_requested": False},
        {"requested_slots": True, "burst_requested": False},
        {"requested_slots": 6, "burst_requested": 1},
        {"requested_slots": 4, "available_ram_gib": True},
        {"requested_slots": 4, "available_ram_gib": 10**400},
        {"requested_slots": 4, "available_ram_gib": 23.9},
        {"requested_slots": 4, "load1": 24.0},
        {"requested_slots": 4, "paper_services_healthy": False},
        {"requested_slots": 4, "quota_headroom_pct": 24.9},
        {"requested_slots": 4, "fable_weekly_pct": 50.1},
        {"requested_slots": 4, "available_ram_gib": float("nan")},
        {"requested_slots": 4, "load1": float("inf")},
        {"requested_slots": 4, "quota_headroom_pct": float("nan")},
        {"requested_slots": 4, "fable_weekly_pct": -1.0},
    ]
    base_ok: dict[str, Any] = {
        "requested_slots": 4,
        "burst_requested": False,
        "available_ram_gib": 40.0,
        "load1": 5.0,
        "paper_services_healthy": True,
        "quota_headroom_pct": 50.0,
        "fable_weekly_pct": 0.0,
    }
    for override in bad_cases:
        params = {**base_ok, **override}
        dec = mod.evaluate_wsl_worker_admission(**params)
        assert dec.admitted is False, f"Should reject {override}"
        assert dec.admitted_slots == 0
        assert dec.violations, f"Missing violation message for {override}"


def test_ext4_tmpdir_loopback_mac_broker_ports_and_wslconfig_80gb_hold(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Validators enforce ext4 TMPDIR, 127.0.0.1 loopback, MAC_BROKER_PORTS=0, and 80GB hold."""
    mod = _load_checker_module()

    sample_mountinfo = (
        "27 25 8:32 / / rw,relatime - ext4 /dev/sdc rw\n"
        "55 27 0:34 / /tmp rw,nosuid,nodev - tmpfs tmpfs rw,size=12582912k\n"
        "88 27 0:49 / /mnt/z rw,noatime - 9p drvfs rw\n"
    )
    ok_dir = tmp_path / "ext4-tmp"
    ok_dir.mkdir()
    assert (
        mod.validate_ext4_tmpdir(
            "/var/cache/noesis/tmp",
            platform_name="Linux",
            mountinfo_text=sample_mountinfo,
            check_exists=False,
        )
        == []
    )
    assert mod.validate_ext4_tmpdir(
        "/tmp",  # noqa: S108
        platform_name="Linux",
        mountinfo_text=sample_mountinfo,
        check_exists=False,
    ), "tmpfs mount must fail ext4 TMPDIR check on Linux"
    assert mod.validate_ext4_tmpdir(
        "/mnt/z/tmp",
        platform_name="Linux",
        mountinfo_text=sample_mountinfo,
        check_exists=False,
    ), "9p mount must fail ext4 TMPDIR check"
    assert mod.validate_ext4_tmpdir(
        "//mnt/z/tmp",
        platform_name="Linux",
        mountinfo_text=sample_mountinfo,
        check_exists=False,
    ), "double-slash 9p mount must fail ext4 TMPDIR check"

    assert (
        mod.validate_loopback_and_mac_broker_ports(
            [("127.0.0.1", 16768), ("127.0.0.1", 19200), ("::1", 20128)],
            platform_name="Darwin",
        )
        == []
    )
    for bad_bind, plat in (
        (("0.0.0.0", 16768), "Linux"),  # noqa: S104
        (("*", 16768), "Linux"),
        (("::", 16768), "Linux"),
        (("192.168.1.10", 16768), "Linux"),
        (("127.0.0.1", 4001), "Linux"),
        (("127.0.0.1", 7496), "Linux"),
        (("127.0.0.1", 8798), "Linux"),
        (("127.0.0.1", 8796), "Linux"),
        (("127.0.0.1", 4002), "Darwin"),
        (("127.0.0.1", 7497), "Darwin"),
    ):
        errs = mod.validate_loopback_and_mac_broker_ports([bad_bind], platform_name=plat)
        assert errs, f"Must reject bind={bad_bind} on {plat}"

    header = (
        "Active Internet connections (including servers)\n"
        "Proto Recv-Q Send-Q Local Address Foreign Address (state) rhiwat\n"
    )
    safe = "tcp6 0 0 fe80::1%en0.443 *.* LISTEN 128\n"
    with monkeypatch.context() as patch:
        patch.setattr(mod.platform, "system", lambda: "Darwin")
        patch.setattr(mod.shutil, "which", lambda _: "/fake/netstat")
        proc = subprocess.CompletedProcess(["netstat"], 0, stdout=header + safe)
        patch.setattr(mod.subprocess, "run", lambda *a, **kw: proc)
        for output in (header, header + safe, header + "tcp6 0 0 ::1.443 ::1.4001 ESTABLISHED"):
            proc.stdout = output
            assert mod._probe_local_mac_broker_ports() == []
        for output in (
            "",
            "wrong header",
            safe,
            header + safe + "bad",
            header + safe.replace("443", "x"),
        ):
            proc.stdout = output
            assert mod._probe_local_mac_broker_ports(), output
        for listener in ("tcp4 0 0 *.4001 *.* LISTEN 128", safe.replace("443", "7497")):
            proc.stdout = header + listener
            assert "listener" in mod._probe_local_mac_broker_ports()[0]
        proc.stdout = header + safe
        proc.returncode = 1
        assert mod._probe_local_mac_broker_ports()

    valid_wslconfig = (
        "[wsl2]\n"
        "processors=60\n"
        "memory=80GB\n"
        "swap=32GB\n"
        "networkingMode=mirrored\n"
        "guiApplications=false\n"
    )
    assert mod.validate_wslconfig_ram_hold(valid_wslconfig) == []

    for unapproved_mem in (
        "107G",
        "107GB",
        "107GiB",
        "109568MB",
        "112GB",
        "81GB",
        "1TB",
        "80.5GB",
        "unlimited",
    ):
        bad_cfg = f"[wsl2]\nprocessors=60\nmemory={unapproved_mem}\n"
        errs = mod.validate_wslconfig_ram_hold(bad_cfg)
        assert errs, f".wslconfig memory={unapproved_mem} must fail closed under 80GB hold"

    dup_cfg = "[wsl2]\nprocessors=60\nmemory=107GB\nmemory=80GB\n"
    assert mod.validate_wslconfig_ram_hold(dup_cfg)
    cont_cfg = "[wsl2]\nprocessors=60\nmemory=\\\n107GB\n"
    assert mod.validate_wslconfig_ram_hold(cont_cfg)
    quoted_cfg = '[wsl2]\nprocessors=60\nmemory="107GiB"\n'
    assert mod.validate_wslconfig_ram_hold(quoted_cfg)

    adr17 = (REPO_ROOT / "docs" / "adr" / "ADR-0017.md").read_text(encoding="utf-8")
    assert "80GB" in adr17
    ps1_wsl = (REPO_ROOT / "scripts" / "grand_reset" / "01_disk_z_and_wsl_setup.ps1").read_text(
        encoding="utf-8"
    )
    assert "107GB" not in ps1_wsl and "107GiB" not in ps1_wsl
