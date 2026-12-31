"""Offline contract for mise locked installs and their recorded provenance."""

import re
import tomllib
from collections.abc import Iterator
from pathlib import Path
from urllib.parse import urlsplit

REPO_ROOT = Path(__file__).resolve().parents[1]
CHECKSUM = re.compile(r"sha256:[0-9a-fA-F]{64}|sha512:[0-9a-fA-F]{128}")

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
    for platform in (
        "linux-arm64",
        "linux-arm64-musl",
        "linux-x64",
        "linux-x64-musl",
        "macos-arm64",
        "macos-x64",
        "windows-x64",
    )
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
