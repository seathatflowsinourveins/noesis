"""Register the frozen champion prompts in the MLflow 3.18 Prompt Registry (off the hot path).

The champion prompt texts are not tracked in this repository. An operator supplies them in a
JSON manifest, each with a pinned SHA-256, and this module registers them through the upstream
`MlflowClient.register_prompt` API (the call `mlflow.genai.register_prompt` itself makes).

What a caller can rely on:
- Both required champions (`CROSSREPO-R2`, `EARLY-CAT-R1`) must be present, each with a pinned
  SHA-256 that equals the digest of the supplied template. Anything else fails before MLflow is
  contacted.
- Registration is idempotent by content: a version whose template has the same digest is reused,
  so a second run creates no new version.
- A champion id names one frozen revision. If the registry already holds that name with a
  different template, registration fails rather than adding a version.
- Registration goes through an `MlflowClient` built for the given URI. MLflow's process-wide
  tracking and registry URIs, and the `MLFLOW_*_URI` environment variables, are left as they were.
- Registration re-verifies every prompt it is handed, whoever built it: the template is digested
  again and must equal `template_sha256`, and the id must be one of the required champions.
- The champion texts stay on this host. Registration accepts only a loopback `http(s)` server or
  a local `sqlite:` / `file:` store, and fails for any other URI before MLflow is contacted.
  MLflow is given an `http(s)` URI rebuilt from its parsed parts, never the caller's own text,
  so the host that was checked is the host that is called.

Manifest shape (`tier0.frozen-champion-prompts.v1`):

    {"schema_version": "tier0.frozen-champion-prompts.v1",
     "prompts": [{"champion_id": "CROSSREPO-R2", "template": "...",
                  "template_sha256": "<64 hex>", "source_run_id": "<optional>"}]}

A text template's digest is the SHA-256 of its UTF-8 bytes, so `sha256sum` on the same text gives
the pinned value. A chat template (a list of `{"role", "content"}` messages) is digested as
canonical JSON.
"""

from __future__ import annotations

import argparse
import hashlib
import ipaddress
import json
import re
import sys
import urllib.parse
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REQUIRED_CHAMPION_IDS: tuple[str, ...] = ("CROSSREPO-R2", "EARLY-CAT-R1")
CHAMPION_MANIFEST_SCHEMA: str = "tier0.frozen-champion-prompts.v1"
CHAMPION_ALIAS: str = "champion"
TAG_TEMPLATE_SHA256: str = "noesis.template_sha256"
TAG_CHAMPION_ID: str = "noesis.champion_id"
TAG_FROZEN: str = "noesis.frozen"
TAG_SOURCE_RUN_ID: str = "noesis.source_run_id"
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
# MLflow accepts alphanumerics, hyphens, underscores and dots in a prompt name.
_PROMPT_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")
_SOURCE_RUN_ID_RE = re.compile(r"^[0-9a-f]{32}$")
_IPV4_LOOPBACK = ipaddress.ip_network("127.0.0.0/8")
_IPV6_LOOPBACK = ipaddress.ip_address("::1")

PromptTemplate = str | list[dict[str, Any]]


class FrozenChampionPromptError(ValueError):
    """A champion manifest or the registry state does not match the frozen champions."""


@dataclass(frozen=True, slots=True)
class FrozenChampionPrompt:
    """One frozen champion prompt, with the verified digest of its template."""

    champion_id: str
    template: PromptTemplate
    template_sha256: str
    source_run_id: str | None = None


def compute_template_sha256(template: Any) -> str:
    """Digest a prompt template: UTF-8 bytes of a text, canonical JSON of a chat template."""
    if isinstance(template, str):
        if not template:
            raise FrozenChampionPromptError("template text must be non-empty")
        return hashlib.sha256(template.encode("utf-8")).hexdigest()
    if isinstance(template, Sequence) and not isinstance(template, (bytes, bytearray)):
        messages = [dict(m) if isinstance(m, Mapping) else m for m in template]
        if not messages or not all(
            isinstance(m, dict)
            and isinstance(m.get("role"), str)
            and isinstance(m.get("content"), str)
            for m in messages
        ):
            raise FrozenChampionPromptError(
                "a chat template must be a non-empty list of {'role', 'content'} messages"
            )
        canonical = json.dumps(messages, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    raise FrozenChampionPromptError("template must be a text or a list of chat messages")


def _normalize_sha(raw: Any, *, label: str) -> str:
    value = raw.strip().lower() if isinstance(raw, str) else ""
    if not _SHA256_RE.fullmatch(value):
        raise FrozenChampionPromptError(f"{label} must be a 64-character hex SHA-256")
    return value


def load_frozen_champion_prompts(
    manifest: Mapping[str, Any] | Path | str,
    *,
    expected_sha256: Mapping[str, str] | None = None,
    required_ids: Sequence[str] = REQUIRED_CHAMPION_IDS,
) -> list[FrozenChampionPrompt]:
    """Load and verify the champion manifest, in `required_ids` order; fail closed otherwise.

    Each prompt needs a pinned digest: `template_sha256` in the manifest, `expected_sha256` from
    the caller, or both (which must then agree). The pin must equal the template's digest.
    """
    if isinstance(manifest, (str, Path)):
        try:
            doc: Any = json.loads(Path(manifest).read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise FrozenChampionPromptError(f"cannot read champion manifest: {exc}") from exc
    else:
        doc = manifest
    if not isinstance(doc, Mapping) or doc.get("schema_version") != CHAMPION_MANIFEST_SCHEMA:
        raise FrozenChampionPromptError(
            f"champion manifest schema_version must be {CHAMPION_MANIFEST_SCHEMA!r}"
        )
    entries = doc.get("prompts")
    if not isinstance(entries, list):
        raise FrozenChampionPromptError("champion manifest 'prompts' must be a list")

    caller_pins = {str(k): v for k, v in (expected_sha256 or {}).items()}
    unknown_pins = sorted(set(caller_pins) - set(required_ids))
    if unknown_pins:
        raise FrozenChampionPromptError(f"expected_sha256 names unknown champions: {unknown_pins}")

    by_id: dict[str, FrozenChampionPrompt] = {}
    for entry in entries:
        if not isinstance(entry, Mapping):
            raise FrozenChampionPromptError("each champion prompt must be an object")
        champion_id = entry.get("champion_id")
        if not isinstance(champion_id, str) or not _PROMPT_NAME_RE.fullmatch(champion_id):
            raise FrozenChampionPromptError(f"invalid champion_id: {champion_id!r}")
        if champion_id not in required_ids:
            raise FrozenChampionPromptError(
                f"unexpected champion {champion_id!r}; this registration covers "
                f"{list(required_ids)}"
            )
        if champion_id in by_id:
            raise FrozenChampionPromptError(f"duplicate champion {champion_id!r}")

        actual = compute_template_sha256(entry.get("template"))
        pins: list[tuple[str, str]] = []
        if entry.get("template_sha256") is not None:
            pins.append(
                (
                    "manifest template_sha256",
                    _normalize_sha(
                        entry["template_sha256"], label=f"{champion_id} template_sha256"
                    ),
                )
            )
        if champion_id in caller_pins:
            pins.append(
                (
                    "caller expected_sha256",
                    _normalize_sha(caller_pins[champion_id], label=f"{champion_id} expected sha"),
                )
            )
        if not pins:
            raise FrozenChampionPromptError(
                f"{champion_id}: no pinned SHA-256; add template_sha256 or pass expected_sha256"
            )
        for label, pinned in pins:
            if pinned != actual:
                raise FrozenChampionPromptError(
                    f"{champion_id}: {label} {pinned} does not match the template digest {actual}"
                )

        source_run_id = entry.get("source_run_id")
        if source_run_id is not None and (
            not isinstance(source_run_id, str) or not _SOURCE_RUN_ID_RE.fullmatch(source_run_id)
        ):
            raise FrozenChampionPromptError(
                f"{champion_id}: source_run_id must be a 32-character hex MLflow run id"
            )
        raw_template = entry["template"]
        by_id[champion_id] = FrozenChampionPrompt(
            champion_id=champion_id,
            template=(
                raw_template if isinstance(raw_template, str) else [dict(m) for m in raw_template]
            ),
            template_sha256=actual,
            source_run_id=source_run_id,
        )

    missing = [cid for cid in required_ids if cid not in by_id]
    if missing:
        raise FrozenChampionPromptError(f"champion manifest is missing required prompts: {missing}")
    return [by_id[cid] for cid in required_ids]


def _canonical_loopback_host(host: str) -> str | None:
    """The host as a rebuilt URI writes it, or None when it is not plainly this machine."""
    if host == "localhost":
        return host
    try:
        address = ipaddress.ip_address(host)
    except ValueError:  # a host name other than localhost
        return None
    if isinstance(address, ipaddress.IPv4Address):
        return str(address) if address in _IPV4_LOOPBACK else None
    # Exactly ::1. A scoped or IPv4-mapped form is a different address and is refused.
    return "[::1]" if address == _IPV6_LOOPBACK else None


def assert_local_registry_uri(uri: str, *, label: str = "registry URI") -> str:
    """Return the URI to give MLflow when `uri` names a store on this host; raise if not.

    The champion texts are kept out of the repository on purpose, so they are not sent to
    another machine either. Accepted: `http(s)` to a loopback address (`127.0.0.0/8`, `::1`) or
    `localhost`, and `sqlite:` or `file:` URIs that name no remote host. Everything else,
    including a bare path, is refused with `FrozenChampionPromptError`.

    Use the returned text, not `uri`. Python's parser and the HTTP client do not always agree
    on where a host ends: for `http://other.example\\@127.0.0.1` Python reads `127.0.0.1` and the
    client calls `other.example`. So an `http(s)` URI is rebuilt from its parsed parts
    (lower-case scheme, canonical host, port, path), and these are refused in any URI:
    - a backslash, whitespace, or a control or other non-printing character, anywhere in it.
      Nothing is trimmed first;
    - user information before the host.
    An `http(s)` URI with a query or a fragment is refused as well, because the rebuilt form
    would drop it without saying so. A `sqlite:` or `file:` URI is returned as it was given.
    No error quotes the URI, which may hold a password. The last one names the host and the
    scheme, and it is reached only when the URI carries no user information.
    """
    if not isinstance(uri, str) or not uri.strip():
        raise FrozenChampionPromptError(f"{label} must be a non-empty string")
    # Checked on the text as given: urlsplit silently drops tabs and newlines before parsing.
    if any(ch in "\\ " or not ch.isprintable() for ch in uri):
        raise FrozenChampionPromptError(
            f"{label} must not contain a backslash, whitespace or a control character"
        )
    try:
        parsed = urllib.parse.urlsplit(uri)
        host = (parsed.hostname or "").rstrip(".").lower()
        port = parsed.port
    except ValueError as exc:
        # The parser's own message can quote the text, so it is not passed on.
        raise FrozenChampionPromptError(f"{label} is not a valid URI") from exc
    if parsed.username is not None or parsed.password is not None:
        raise FrozenChampionPromptError(f"{label} must not carry user information")
    scheme = (parsed.scheme or "").lower()
    if scheme in {"http", "https"}:
        canonical_host = _canonical_loopback_host(host)
        if canonical_host is not None:
            if "?" in uri or "#" in uri:
                raise FrozenChampionPromptError(f"{label} must not have a query or a fragment")
            netloc = canonical_host if port is None else f"{canonical_host}:{port}"
            return f"{scheme}://{netloc}{parsed.path}"
    elif scheme in {"sqlite", "file"} and host in {"", "localhost"}:
        return uri
    raise FrozenChampionPromptError(
        f"{label} must be a loopback http(s) server or a local sqlite:/file: store; "
        f"refusing to send the champion prompts to host {host!r} (scheme {scheme!r})"
    )


def _verify_prompts_for_registration(
    prompts: Sequence[FrozenChampionPrompt], *, required_ids: Sequence[str]
) -> None:
    """Re-verify what `load_frozen_champion_prompts` guarantees, for prompts built elsewhere."""
    seen: set[str] = set()
    for prompt in prompts:
        if not isinstance(prompt, FrozenChampionPrompt):
            raise FrozenChampionPromptError("each prompt must be a FrozenChampionPrompt")
        name = prompt.champion_id
        if not isinstance(name, str) or name not in required_ids:
            raise FrozenChampionPromptError(
                f"unexpected champion {name!r}; this registration covers {list(required_ids)}"
            )
        if name in seen:
            raise FrozenChampionPromptError(f"duplicate champion {name!r}")
        seen.add(name)
        claimed = prompt.template_sha256
        if not isinstance(claimed, str) or not _SHA256_RE.fullmatch(claimed):
            raise FrozenChampionPromptError(
                f"{name}: template_sha256 must be a 64-character lowercase hex SHA-256"
            )
        actual = compute_template_sha256(prompt.template)
        if actual != claimed:
            raise FrozenChampionPromptError(
                f"{name}: template_sha256 {claimed} does not match the template digest {actual}"
            )


def register_frozen_champion_prompts(
    prompts: Sequence[FrozenChampionPrompt],
    *,
    tracking_uri: str,
    registry_uri: str | None = None,
    required_ids: Sequence[str] = REQUIRED_CHAMPION_IDS,
) -> list[dict[str, Any]]:
    """Register each champion once and point the `champion` alias at it.

    Returns one row per prompt with `action` `registered` or `unchanged`. A champion whose name
    already exists with a different template raises `FrozenChampionPromptError`.

    Before MLflow is contacted every prompt is verified again (its template must digest to its
    `template_sha256`, and its id must be in `required_ids`) and both URIs must name a store on
    this host. Either check failing raises `FrozenChampionPromptError` and registers nothing.
    The client is built from the URIs `assert_local_registry_uri` returns, not from the
    arguments as given.
    """
    if not isinstance(tracking_uri, str) or not tracking_uri.strip():
        raise FrozenChampionPromptError("tracking_uri must be a non-empty string")
    _verify_prompts_for_registration(prompts, required_ids=required_ids)
    resolved_tracking = assert_local_registry_uri(tracking_uri, label="tracking_uri")
    if registry_uri is not None:
        registry_uri = assert_local_registry_uri(registry_uri, label="registry_uri")
    from mlflow import MlflowClient

    results: list[dict[str, Any]] = []
    # An explicit client: mlflow.set_tracking_uri / set_registry_uri would change the URIs (and
    # export them to the environment) for everything else in this process.
    client = MlflowClient(
        tracking_uri=resolved_tracking, registry_uri=registry_uri or resolved_tracking
    )
    for prompt in prompts:
        name = prompt.champion_id
        existing_versions: list[Any] = []
        if client.load_prompt(name, allow_missing=True) is not None:
            existing_versions = list(client.search_prompt_versions(name))
        match = next(
            (
                version
                for version in sorted(existing_versions, key=lambda v: int(v.version))
                if compute_template_sha256(version.template) == prompt.template_sha256
            ),
            None,
        )
        if match is None and existing_versions:
            raise FrozenChampionPromptError(
                f"{name} is already registered with a different template; a frozen champion "
                "id names one revision, so register a changed prompt under a new id"
            )
        if match is None:
            tags = {
                TAG_TEMPLATE_SHA256: prompt.template_sha256,
                TAG_CHAMPION_ID: name,
                TAG_FROZEN: "true",
            }
            if prompt.source_run_id is not None:
                tags[TAG_SOURCE_RUN_ID] = prompt.source_run_id
            registered = client.register_prompt(
                name=name,
                template=prompt.template,
                commit_message=f"Frozen champion {name} sha256:{prompt.template_sha256}",
                tags=tags,
            )
            version, action = int(registered.version), "registered"
        else:
            version, action = int(match.version), "unchanged"
        if CHAMPION_ALIAS not in (getattr(match, "aliases", None) or ()):
            client.set_prompt_alias(name, alias=CHAMPION_ALIAS, version=version)
        results.append(
            {
                "champion_id": name,
                "prompt_name": name,
                "version": version,
                "alias": CHAMPION_ALIAS,
                "template_sha256": prompt.template_sha256,
                "action": action,
            }
        )
    return results


def _parse_expectation(raw: str) -> tuple[str, str]:
    champion_id, sep, sha = raw.partition("=")
    if not sep or not champion_id.strip() or not sha.strip():
        raise argparse.ArgumentTypeError(f"expected CHAMPION_ID=SHA256, got {raw!r}")
    return champion_id.strip(), sha.strip()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Register the frozen champion prompts in the MLflow Prompt Registry."
    )
    parser.add_argument("--prompts-json", type=Path, required=True)
    parser.add_argument(
        "--expect",
        type=_parse_expectation,
        action="append",
        default=[],
        metavar="CHAMPION_ID=SHA256",
        help="Pinned SHA-256 for a champion; repeat per champion.",
    )
    parser.add_argument("--mlflow-uri", default=None)
    parser.add_argument(
        "--dry-run", action="store_true", help="Verify the manifest and print the plan only."
    )
    args = parser.parse_args(argv)

    try:
        prompts = load_frozen_champion_prompts(
            args.prompts_json, expected_sha256=dict(args.expect) or None
        )
        if args.dry_run:
            rows: list[dict[str, Any]] = [
                {
                    "champion_id": p.champion_id,
                    "template_sha256": p.template_sha256,
                    "action": "dry_run",
                }
                for p in prompts
            ]
        else:
            # Live registration goes to the HTTP tracking server only, and only on this host
            # (default loopback :15000): a remote MLFLOW_TRACKING_URI or --mlflow-uri is refused.
            # What is passed on is the rebuilt URI, which the library checks once more.
            from evals.edgar_catalyst_workflow import resolve_live_mlflow_tracking_uri

            rows = register_frozen_champion_prompts(
                prompts,
                tracking_uri=assert_local_registry_uri(
                    resolve_live_mlflow_tracking_uri(args.mlflow_uri), label="--mlflow-uri"
                ),
            )
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    print(json.dumps({"schema_version": CHAMPION_MANIFEST_SCHEMA, "prompts": rows}, indent=2))
    return 0


__all__ = [
    "CHAMPION_ALIAS",
    "CHAMPION_MANIFEST_SCHEMA",
    "REQUIRED_CHAMPION_IDS",
    "TAG_CHAMPION_ID",
    "TAG_FROZEN",
    "TAG_SOURCE_RUN_ID",
    "TAG_TEMPLATE_SHA256",
    "FrozenChampionPrompt",
    "FrozenChampionPromptError",
    "assert_local_registry_uri",
    "compute_template_sha256",
    "load_frozen_champion_prompts",
    "register_frozen_champion_prompts",
]

if __name__ == "__main__":
    raise SystemExit(main())
