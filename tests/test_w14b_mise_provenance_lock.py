"""Offline checks for mise lock settings, platform coverage, downloads, and provenance."""

import re
import tomllib
from collections.abc import Iterator
from pathlib import Path
from urllib.parse import urlsplit

REPO_ROOT = Path(__file__).resolve().parents[1]
CHECKSUM = re.compile(r"sha256:[0-9a-fA-F]{64}|sha512:[0-9a-fA-F]{128}")

ALL_SEVEN_PLATFORMS = (
    "linux-arm64",
    "linux-arm64-musl",
    "linux-x64",
    "linux-x64-musl",
    "macos-arm64",
    "macos-x64",
    "windows-x64",
)
MACOS_PLATFORMS = ("macos-arm64", "macos-x64")
SEVEN_PLATFORM_TOOLS = (
    "age",
    "ast-grep",
    "duckdb",
    "fnox",
    "github:abhinav/git-spice",
    "github:quint-co/quint",
    "gitleaks",
    "just",
    "node",
    "opa",
    "pint",
    "prek",
    "python",
    "reviewdog",
    "ruff",
    "syft",
    "trivy",
    "uv",
    "zizmor",
)
REQUIRED_LOCKED_PLATFORMS = frozenset(
    {(tool, platform) for tool in SEVEN_PLATFORM_TOOLS for platform in ALL_SEVEN_PLATFORMS}
    | {("powershell", platform) for platform in MACOS_PLATFORMS}
)

# Each of these tools records the same method on all seven platforms.
REQUIRED_PROVENANCE = frozenset(
    (tool, platform, method)
    for tool, method in {
        "age": "github-attestations",
        "prek": "github-attestations",
        "python": "github-attestations",
        "ruff": "github-attestations",
        "syft": "cosign",
        "trivy": "cosign",
        "uv": "github-attestations",
        "zizmor": "github-attestations",
    }.items()
    for platform in ALL_SEVEN_PLATFORMS
)


def _locked_platforms() -> Iterator[tuple[str, str, dict[str, str]]]:
    with (REPO_ROOT / "mise.lock").open("rb") as stream:
        lock = tomllib.load(stream)
    for tool, versions in lock["tools"].items():
        for version in versions:
            for key, artifact in version.items():
                if key.startswith("platforms."):
                    yield tool, key.removeprefix("platforms."), artifact


def test_mise_locked_provenance_settings() -> None:
    with (REPO_ROOT / "mise.toml").open("rb") as stream:
        settings = tomllib.load(stream)["settings"]
    assert settings["lockfile"] is True
    assert settings["locked_verify_provenance"] is True
    assert settings["minimum_release_age"] == "7d"


def test_mise_lock_retains_all_expected_platforms() -> None:
    present_list = [(tool, platform) for tool, platform, _ in _locked_platforms()]
    assert len(REQUIRED_LOCKED_PLATFORMS) == 135
    assert len(present_list) == len(set(present_list))
    assert set(present_list) >= REQUIRED_LOCKED_PLATFORMS


def test_mise_lock_retains_recorded_provenance() -> None:
    recorded = {
        (tool, platform, artifact["provenance"])
        for tool, platform, artifact in _locked_platforms()
        if "provenance" in artifact
    }
    assert len(REQUIRED_PROVENANCE) == 56
    assert recorded >= REQUIRED_PROVENANCE


def test_mise_lock_platform_downloads() -> None:
    for tool, platform, artifact in _locked_platforms():
        assert CHECKSUM.fullmatch(artifact.get("checksum", "")), (tool, platform)
        url = artifact.get("url", "")
        assert url.startswith("https://") and urlsplit(url).hostname, (tool, platform)
