"""Verification tests for declarative XERJ Ollama embedding & schema-limit config."""

from __future__ import annotations

import tomllib
from pathlib import Path
from urllib.parse import urlparse

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
XERJ_TOML = REPO_ROOT / "docker" / "xerj.toml"
COMPOSE_SOTA = REPO_ROOT / "docker" / "compose.sota.yml"


def test_xerj_toml_declares_local_ollama_proxy_and_field_limit() -> None:
    """docker/xerj.toml parses cleanly, points strictly at local Ollama bridge, and raises limit."""
    assert XERJ_TOML.is_file(), "docker/xerj.toml must exist"
    raw_bytes = XERJ_TOML.read_bytes()
    assert b"\r\n" not in raw_bytes, "docker/xerj.toml must use LF line endings"
    raw_text = raw_bytes.decode("utf-8")
    for secret_marker in ("sk-", "PK", "AKIA", "-----BEGIN", "api_key"):
        assert secret_marker not in raw_text, (
            f"Unexpected secret marker in xerj.toml: {secret_marker}"
        )

    cfg = tomllib.loads(raw_text)
    emb = cfg.get("embedding")
    assert isinstance(emb, dict), "docker/xerj.toml must define [embedding]"
    assert emb.get("mode") == "auto"
    assert emb.get("default_model") == "embeddinggemma-2:740m-q8_0"
    endpoint = str(emb.get("default_endpoint") or "")
    assert endpoint == "http://172.18.0.1:11434/v1/embeddings"
    parsed = urlparse(endpoint)
    assert parsed.scheme == "http"
    assert parsed.hostname in {"172.18.0.1", "127.0.0.1", "localhost"}
    assert parsed.port == 11434
    timeout_ms = emb.get("timeout_ms")
    assert isinstance(timeout_ms, int) and timeout_ms >= 10_000

    limits = cfg.get("limits")
    assert isinstance(limits, dict), "docker/xerj.toml must define [limits]"
    max_fields = limits.get("max_fields_per_index")
    assert isinstance(max_fields, int) and max_fields == 2000


def test_compose_sota_mounts_xerj_toml_readonly_and_preserves_loopback() -> None:
    """docker/compose.sota.yml mounts ./xerj.toml read-only and sets XERJ_CONFIG cleanly."""
    compose = yaml.safe_load(COMPOSE_SOTA.read_text(encoding="utf-8"))
    xerj = compose["services"]["xerj"]

    volumes = [str(v) for v in xerj.get("volumes", [])]
    assert "./xerj.toml:/etc/xerj/xerj.toml:ro" in volumes

    env_list = [str(e) for e in xerj.get("environment", [])]
    assert "XERJ_CONFIG=/etc/xerj/xerj.toml" in env_list
    assert "XERJ_DISABLE_FEEDBACK=true" in env_list
    assert all("XERJ_EMBEDDING_API_KEY" not in e for e in env_list)

    ports = [str(p) for p in xerj.get("ports", [])]
    assert ports == ["127.0.0.1:19200:9200"]
    assert xerj.get("user") == "1000:1000"
