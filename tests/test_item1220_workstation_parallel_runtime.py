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
  `15-noesis-loopback-16768.conf`).
- Immutable `risk.py` SHA-256. `ADR-0017` names the `80GB` `.wslconfig` RAM hold, and neither it
  nor the Windows setup script names `107 GiB`.
"""

from __future__ import annotations

import configparser
import hashlib
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
EXPECTED_RISK_SHA256 = "ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847"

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


def _settings(text: str, section: str = "Service") -> configparser.SectionProxy:
    """Read one section of a systemd file; configparser refuses a name that is set twice."""
    # systemd reads indented lines, lines after a backslash and invisible characters differently.
    assert not re.search(r"(?m)^[ \t]|\\$|[^\n\t -~]", text)
    assert set(re.findall(r"(?m)^\[.*", text)) <= {"[Unit]", "[Service]", "[Slice]", "[Install]"}
    # Without `Environment=` systemd ignores a variable.
    assert not re.search(r"(?m)^[A-Z][A-Z0-9_]*[ \t]*=", text)
    # A plain variable becomes a setting of its own. Other ways to change one are refused.
    text = re.sub(r"""(?m)^Environment=(?=[A-Z][A-Z0-9_]*=[^\s"'\\]+$)""", "", text)
    parser = configparser.ConfigParser(delimiters="=", interpolation=None)
    parser.optionxform = lambda optionstr: optionstr
    parser.read_string(text)
    assert not {"Environment", "PassEnvironment", "UnsetEnvironment"} & parser[section].keys()
    return parser[section]


def test_item1220_tracked_files_exist_and_risk_sha_intact() -> None:
    """All Item 1220 SSOT files exist, use LF (where required), and risk.py is untouched."""
    risk_sha = hashlib.sha256(
        (REPO_ROOT / "src" / "tier0_sota" / "risk.py").read_bytes()
    ).hexdigest()
    assert risk_sha == EXPECTED_RISK_SHA256

    for path in (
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
        assert b"\r" not in path.read_bytes(), f"CRLF forbidden in {path}"
    assert "alpaca-sota-mcp" not in PROFILE_D_SH.read_text(encoding="utf-8")

    # systemd reads every .conf file in these folders and the last one wins.
    known = {ORCA_ENV_DROPIN, ORCA_LOOPBACK_DROPIN, SYSTEM_SLICE_DROPIN, USER_NOFILE_DROPIN}
    folders = {PAPER_EXEC_UNIT.with_name(f"{PAPER_EXEC_UNIT.name}.d"), *(p.parent for p in known)}
    assert {path for folder in folders for path in folder.glob("*.conf")} == known

    adr17 = (REPO_ROOT / "docs" / "adr" / "ADR-0017.md").read_text(encoding="utf-8")
    setup = REPO_ROOT / "scripts" / "grand_reset" / "01_disk_z_and_wsl_setup.ps1"
    assert "80GB" in adr17
    assert not re.search(r"(?i)\b107\s*G(i?B)?\b", adr17 + setup.read_text(encoding="utf-8"))


def test_paper_farm_execution_service_cgroup_v2_protections_and_invariants() -> None:
    """tier0-paper-farm-execution.service + system.slice.d persist active cgroup v2 floors."""
    text = PAPER_EXEC_UNIT.read_text(encoding="utf-8")
    slice_text = SYSTEM_SLICE_DROPIN.read_text(encoding="utf-8")
    service = _settings(text)
    system_slice = _settings(slice_text, "Slice")
    for required in (
        "CPUWeight=400",
        "MemoryMin=512M",
        "MemoryLow=1G",
    ):
        name, value = required.split("=")
        assert system_slice.get(name) == value, f"Missing {required!r} in system.slice.d drop-in"
    assert "%h" not in slice_text
    assert "/mnt/z" not in slice_text
    for required in (
        "User=sota",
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
    ):
        name, value = required.split("=")
        assert service.get(name) == value, f"Missing {required!r} in {PAPER_EXEC_UNIT.name}"
        if name.endswith("_THREADS"):
            # The login shell could set other limits, so the start command repeats these.
            assert re.findall(rf"(.)\b{name}=(\S+)", service["ExecStart"]) == [(" ", value)], name
    assert EXPECTED_RISK_SHA256 in service["ExecStartPre"]
    assert text.upper().count("LIVE_EXECUTION_ENABLED") == 1
    assert "EnvironmentFile" not in service
    assert "Slice" not in service
    # system.slice guarantees this floor only while no other unit claims one as well.
    assert [
        path
        for unit in PAPER_EXEC_UNIT.parent.glob("*.service")
        for path in (unit, *unit.with_name(f"{unit.name}.d").glob("*.conf"))
        if re.search(r"(?m)^\s*Memory(Min|Low)\s*=", path.read_text(encoding="utf-8"))
    ] == [PAPER_EXEC_UNIT]
    assert "%h" not in text
    assert "/mnt/z" not in text


def test_orca_serve_dropins_enforce_limits_clean_path_and_loopback() -> None:
    """orca-serve.service.d + user@.service.d track limits, CacheDirectory, 12T, PATH, loopback."""
    env_text = ORCA_ENV_DROPIN.read_text(encoding="utf-8")
    loopback_text = ORCA_LOOPBACK_DROPIN.read_text(encoding="utf-8")
    env = _settings(env_text)
    loopback = _settings(loopback_text)
    # systemd merges both files, so the second must not set a name of the first again.
    assert not env.keys() & loopback.keys()
    nofile = _settings(USER_NOFILE_DROPIN.read_text(encoding="utf-8"))
    assert dict(nofile) == {"LimitNOFILE": "1048576"}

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
        name, value = required.removeprefix("Environment=").split("=")
        assert env.get(name) == value, f"Missing {required!r} in 30-tier0-sota-env.conf"

    both = env_text + loopback_text
    assert "alpaca-sota-mcp" not in both, "Stale alpaca-sota-mcp/bin must be purged"
    assert ".venv" not in both, "Inherited prod venv bin must not leak into worker PATH"
    assert "ExecStart" not in env.keys() | loopback.keys(), "drop-ins must not override ExecStart="
    assert "0.0.0.0" not in both  # noqa: S104
    assert "/mnt/z" not in both

    assert loopback.get("ORCA_SERVE_BIND") == "127.0.0.1"
    assert loopback.get("ORCA_SERVE_PORT") == "16768"
    assert loopback.get("ORCA_PAIRING_PORT") == "6768"
    assert loopback.get("EnvironmentFile") == "%h/.config/environment.d/50-tier0-wsl-endpoints.conf"


def test_wsl_bootstrap_and_sitecustomize_align_to_12_threads_multi_mode(tmp_path: Path) -> None:
    """01_wsl_bootstrap.sh and bootstrap_env.{sh,ps1} align primary multi pools to 12 threads."""
    wsl_sh = WSL_BOOTSTRAP_SH.read_text(encoding="utf-8")
    (env_d,) = re.findall(r'(?ms)^cat >"\$ENV_D_TMP" <<EOF\n(.*?\n)EOF$', wsl_sh)
    # systemd skips any other line here, also a section header, and the last assignment wins.
    assert re.fullmatch(r"(#.*\n|[A-Z][A-Z0-9_]*=\S+\n)+", env_d)
    written = _settings("[Service]\n" + re.sub("(?m)^(?=[A-Z])", "Environment=", env_d))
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
        name, value = token.split("=")
        assert written.get(name) == value, f"Missing {token!r} in 01_wsl_bootstrap.sh"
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
    for use_sh, extra in ((False, 1), (True, 2), (True, 3)):
        multi = _eval_profile({}, use_posix_sh=use_sh)
        # A caller that asks for more than the limit gets the limit. The profile also replaces up
        # to two old defaults, so it takes three larger values to see that the limit holds.
        more = {key: str(int(value) + extra) for key, value in multi.items() if value.isdigit()}
        capped = _eval_profile(more, use_posix_sh=use_sh)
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
            assert multi[key] == capped[key] == "12", (use_sh, key, multi[key], capped[key])
        for key in (
            "NUMBA_NUM_THREADS",
            "TIER0_CATBOOST_THREAD_COUNT",
            "TIER0_LGBM_THREADS",
            "TIER0_DUCKDB_THREADS",
        ):
            assert multi[key] == capped[key] == "8", (use_sh, key, multi[key], capped[key])
        for key, limit in (
            ("TIER0_PYTEST_MAXPROCESSES", "8"),
            ("TIER0_WSL_WORKER_SLOTS_DEFAULT", "4"),
            ("TIER0_WSL_WORKER_SLOTS_BURST", "6"),
        ):
            assert multi[key] == capped[key] == limit, (use_sh, key, multi[key], capped[key])
        assert multi["TMPDIR"] == str(fake_home / ".cache" / "noesis" / "tmp")
        assert (fake_home / ".cache" / "noesis" / "tmp").is_dir()
    # Each smaller value stays, also when it is the only variable that the caller sets.
    for key in more:
        for less in map(str, range(1, int(multi[key]))):
            assert _eval_profile({key: less})[key] == less, (key, less)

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
