"""Typed importlib bridge switching cleanly between pre-merge skip and strict fail-closed."""

from __future__ import annotations

import importlib
import importlib.util
import inspect
import os
from pathlib import Path
from types import ModuleType
from typing import Any, NoReturn

import pytest

_MISSING = object()
STRICT_ENV_VAR = "TIER0_CATALYST_E2E_STRICT"


def is_strict_mode() -> bool:
    """Return True when M1-M5 implementations are required fail-closed."""
    return os.environ.get(STRICT_ENV_VAR, "0").strip() == "1"


def _skip_or_fail(detail: str) -> NoReturn:
    if is_strict_mode():
        pytest.fail(f"Strict E2E mode ({STRICT_ENV_VAR}=1) failed: {detail}", pytrace=False)
    pytest.skip(f"Awaiting M1-M5 merge: {detail}")


def require_module(module_name: str, *, reason: str | None = None) -> ModuleType:
    """Import ``module_name`` or skip/fail-closed depending on ``TIER0_CATALYST_E2E_STRICT``."""
    context = f" ({reason})" if reason else ""
    try:
        spec = importlib.util.find_spec(module_name)
    except (ModuleNotFoundError, ValueError) as exc:
        _skip_or_fail(f"module {module_name!r} unresolvable{context}: {exc}")
    if spec is None:
        _skip_or_fail(f"module {module_name!r} not found{context}")
    try:
        return importlib.import_module(module_name)
    except ImportError as exc:
        _skip_or_fail(f"module {module_name!r} import failed{context}: {exc}")


def require_attr(
    module_or_name: ModuleType | str,
    attr_name: str,
    *,
    reason: str | None = None,
) -> Any:
    """Resolve ``attr_name`` from ``module_or_name`` or skip/fail-closed."""
    module = (
        require_module(module_or_name, reason=reason)
        if isinstance(module_or_name, str)
        else module_or_name
    )
    value = getattr(module, attr_name, _MISSING)
    if value is _MISSING:
        context = f" ({reason})" if reason else ""
        _skip_or_fail(f"attribute {attr_name!r} missing on {module.__name__!r}{context}")
    return value


def require_pydantic_field(
    model_cls: type[Any],
    field_name: str,
    *,
    reason: str | None = None,
) -> Any:
    """Verify ``field_name`` exists on Pydantic v2 ``model_cls.model_fields``."""
    model_fields = getattr(model_cls, "model_fields", None)
    if not isinstance(model_fields, dict) or field_name not in model_fields:
        context = f" ({reason})" if reason else ""
        cls_name = getattr(model_cls, "__name__", repr(model_cls))
        _skip_or_fail(f"Pydantic field {field_name!r} missing on {cls_name}{context}")
    return model_fields[field_name]


def resolve_attr_any(
    candidates: tuple[tuple[str, str], ...],
    *,
    purpose: str,
) -> Any:
    """Resolve the first available ``(module_name, attr_name)`` candidate or skip/fail-closed."""
    missing_details: list[str] = []
    for module_name, attr_name in candidates:
        try:
            spec = importlib.util.find_spec(module_name)
        except (ModuleNotFoundError, ValueError) as exc:
            missing_details.append(f"{module_name}.{attr_name} ({exc})")
            continue
        if spec is None:
            missing_details.append(f"{module_name}.{attr_name} (module not found)")
            continue
        try:
            module = importlib.import_module(module_name)
        except ImportError as exc:
            missing_details.append(f"{module_name}.{attr_name} (import failed: {exc})")
            continue
        value = getattr(module, attr_name, _MISSING)
        if value is not _MISSING:
            return value
        missing_details.append(f"{module_name}.{attr_name} (attribute missing)")
    joined = "; ".join(missing_details) if missing_details else "no candidates provided"
    _skip_or_fail(f"no candidate available for {purpose}: {joined}")


def invoke_schedule_exporter(
    exporter: Any,
    *,
    as_of_ns: int,
    output_path: Path | None = None,
) -> dict[str, Any]:
    """Invoke either FINOS catalyst schedule exporter signature cleanly."""
    params = inspect.signature(exporter).parameters
    kwargs: dict[str, Any] = {}
    if "as_of_ns" in params:
        kwargs["as_of_ns"] = as_of_ns
    if output_path is not None and "output_path" in params:
        kwargs["output_path"] = output_path
    result = exporter(**kwargs)
    if not isinstance(result, dict):
        raise TypeError(f"Expected dict from schedule exporter, got {type(result).__name__}")
    return result
