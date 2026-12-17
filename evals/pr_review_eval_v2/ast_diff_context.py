"""Zero-dep stdlib-AST parent-class, sibling & callee diff context expander (W44 Track A).

Fail-closed invariants: stdlib-only (zero runtime deps), zero `assert` statements (`python` ==
`python -O`), read-only repo access rejecting traversal/symlink escapes/binary/oversized files,
cycle-safe bounded depth, exact `<= max_chars` cap, and blinding sanitization.
"""

from __future__ import annotations

import ast
import re
import textwrap
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

AST_CONTEXT_HEADING = "## AST Parent-Class & Callee Context (Read-Only Reference)"
DEFAULT_AST_CONTEXT_MAX_CHARS = 8000
DEFAULT_AST_CONTEXT_MAX_DEPTH = 2
MAX_ALLOWED_AST_DEPTH = 5
DEFAULT_MAX_SNIPPET_CHARS = 4800
DEFAULT_MAX_FILE_BYTES = 2_000_000
DEFAULT_MAX_ITEMS = 24

_TRUNC_MARK = "\n# ... [truncated to char budget]"
_WIN_DRIVE_RE = re.compile(r"^[A-Za-z]:")
_HUNK_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@(?:\s*(.*))?$")
_HINT_SYM_RE = re.compile(r"^(?:async\s+def|def|class)\s+([A-Za-z_][A-Za-z0-9_]*)")
_FN = (ast.FunctionDef, ast.AsyncFunctionDef)

# Mirrored from meter_and_grade.BLINDING_FORBIDDEN_PATTERNS to avoid circular imports.
DEFAULT_BLINDING_PATTERNS: tuple[str, ...] = (
    r"#43[3456789]\b",
    r"9a2588fe496f",
    r"b29421598ec2",
    r"a87344d47f24",
    r"85e466a0f45a",
    r"ed2e244c5d2c",
    r"\bpre-fix\b",
    r"\bpost-fix\b",
    r"\bhistorical_bug\b",
    r"\bclean_control\b",
    r"\bexpected_verdict\b",
    r"\bground_truth_summary\b",
    r"\brepro_counterexample\b",
    r"\bhardening\b",
    r"Hardening/Modification",
)


@dataclass(frozen=True, slots=True)
class ExtractedParentClass:
    child_class: str
    parent_class: str
    source_path: str
    depth: int
    start_line: int
    end_line: int
    included_methods: tuple[str, ...]
    signature_only_methods: tuple[str, ...]
    rendered_code: str


@dataclass(frozen=True, slots=True)
class ExtractedSiblingMethod:
    sibling_class: str
    method_name: str
    shared_base: str
    source_path: str
    start_line: int
    end_line: int
    rendered_code: str


@dataclass(frozen=True, slots=True)
class ExtractedHelperFunction:
    name: str
    source_path: str
    start_line: int
    end_line: int
    rendered_code: str


@dataclass(frozen=True, slots=True)
class AstDiffContextResult:
    touched_files: tuple[str, ...]
    touched_classes: tuple[str, ...]
    touched_functions: tuple[str, ...]
    parent_classes: tuple[ExtractedParentClass, ...]
    sibling_methods: tuple[ExtractedSiblingMethod, ...]
    helper_functions: tuple[ExtractedHelperFunction, ...]
    skipped_diagnostics: tuple[str, ...]
    truncated: bool
    rendered_block: str


@dataclass(slots=True)
class _Hunk:
    old_start: int
    old_count: int
    new_start: int
    new_count: int
    hint: str
    added: list[int]
    post: list[str]


@dataclass(slots=True)
class _Mod:
    rel: str
    lines: list[str]
    tree: ast.Module
    classes: dict[str, ast.ClassDef]
    funcs: dict[str, ast.FunctionDef | ast.AsyncFunctionDef]
    imports: dict[str, tuple[str, int, str | None]]


@dataclass(slots=True)
class _Loader:
    root: Path | None
    sources: dict[str, str]
    max_bytes: int
    diag: list[str]
    cache: dict[str, _Mod | None]

    def read(self, rel: str) -> str | None:
        norm = _rel_path(rel)
        if norm is None:
            self.diag.append(f"rejected_unsafe_path:{rel!r}")
            return None
        if norm in self.sources:
            return self.sources[norm]
        if self.root is None:
            return None
        cand = self.root.joinpath(*norm.split("/"))
        try:
            res = cand.resolve(strict=False)
        except (OSError, RuntimeError):
            self.diag.append(f"unresolvable_path:{norm}")
            return None
        if not res.is_relative_to(self.root) or res == self.root:
            self.diag.append(f"rejected_path_escape:{norm}")
            return None
        cur = self.root
        for seg in norm.split("/"):
            cur = cur / seg
            if cur.is_symlink():
                try:
                    if not cur.resolve(strict=False).is_relative_to(self.root):
                        self.diag.append(f"rejected_symlink_escape:{norm}")
                        return None
                except (OSError, RuntimeError):
                    self.diag.append(f"rejected_unresolvable_symlink:{norm}")
                    return None
        if not res.is_file():
            return None
        try:
            if res.stat().st_size > self.max_bytes:
                self.diag.append(f"skipped_oversized_file:{norm}")
                return None
            raw = res.read_bytes()
        except OSError:
            self.diag.append(f"unreadable_file:{norm}")
            return None
        if b"\x00" in raw:
            self.diag.append(f"skipped_binary_file:{norm}")
            return None
        try:
            return raw.decode("utf-8")
        except UnicodeDecodeError:
            self.diag.append(f"skipped_non_utf8_file:{norm}")
            return None

    def parse(self, rel: str) -> _Mod | None:
        norm = _rel_path(rel)
        if norm is None:
            self.diag.append(f"rejected_unsafe_path:{rel!r}")
            return None
        if norm in self.cache:
            return self.cache[norm]
        src = self.read(norm)
        if src is None:
            self.cache[norm] = None
            return None
        try:
            tree = ast.parse(src, filename=norm)
        except (SyntaxError, ValueError, RecursionError):
            self.diag.append(f"syntax_error:{norm}")
            self.cache[norm] = None
            return None
        imports: dict[str, tuple[str, int, str | None]] = {}

        def _imp(stmts: Sequence[ast.stmt]) -> None:
            for s in stmts:
                if isinstance(s, ast.ImportFrom):
                    for a in s.names:
                        if a.name != "*":
                            imports[a.asname or a.name] = (s.module or "", s.level, a.name)
                elif isinstance(s, ast.Import):
                    for a in s.names:
                        imports[a.asname or a.name] = (a.name, 0, None)
                        if not a.asname:
                            top = a.name.split(".", 1)[0]
                            imports.setdefault(top, (top, 0, None))
                elif isinstance(s, ast.If):
                    _imp(s.body)

        _imp(tree.body)
        mod = _Mod(
            norm,
            src.splitlines(),
            tree,
            {n.name: n for n in tree.body if isinstance(n, ast.ClassDef)},
            {n.name: n for n in tree.body if isinstance(n, _FN)},
            imports,
        )
        self.cache[norm] = mod
        return mod

    def resolve_cls(self, base: str, cur: _Mod, hops: int = 3) -> tuple[_Mod, ast.ClassDef] | None:
        if hops < 0:
            return None
        if "." not in base and base in cur.classes:
            return cur, cur.classes[base]
        if "." not in base:
            if (b := cur.imports.get(base)) is None:
                return None
            t_mod, t_lvl, t_sym = b[0], b[1], b[2] or base
        else:
            qual, t_sym = base.rsplit(".", 1)
            if (b := cur.imports.get(qual)) is not None:
                t_mod = f"{b[0]}.{b[2]}" if (b[2] and b[0]) else (b[2] or b[0])
                t_lvl = b[1]
            else:
                head, _, rem = qual.partition(".")
                tb = cur.imports.get(head)
                if tb is not None and tb[2] is None:
                    t_mod, t_lvl = (f"{tb[0]}.{rem}" if rem else tb[0]), tb[1]
                else:
                    t_mod, t_lvl = qual, 0
        for cand in _cand_paths(cur.rel, t_mod, t_lvl):
            mod = self.parse(cand)
            if mod is None:
                continue
            if t_sym in mod.classes:
                return mod, mod.classes[t_sym]
            if (
                t_sym in mod.imports
                and hops > 0
                and (found := self.resolve_cls(t_sym, mod, hops - 1)) is not None
            ):
                return found
        return None


def _check_int(v: Any, name: str, lo: int = 1, hi: int | None = None) -> int:
    if isinstance(v, bool) or not isinstance(v, int) or v < lo or (hi is not None and v > hi):
        raise ValueError(f"{name} must be a strict int in [{lo}, {hi}], got {v!r}")
    return v


def _check_bool(v: Any, name: str) -> bool:
    if type(v) is not bool:
        raise ValueError(f"{name} must be a strict bool, got {type(v).__name__}")
    return v


def _rel_path(raw: str) -> str | None:
    if not isinstance(raw, str):
        return None
    s = raw.strip()
    if not s or "\x00" in s or "\\" in s or s.startswith("/") or _WIN_DRIVE_RE.match(s):
        return None
    parts = [p for p in s.split("/") if p not in ("", ".")]
    return "/".join(parts) if parts and ".." not in parts else None


def _hdr_path(line: str) -> str:
    body = line[4:].split("\t", 1)[0].strip()
    if len(body) >= 2 and body[0] == '"' and body[-1] == '"':
        body = body[1:-1]
    if body in ("/dev/null", "dev/null"):
        return "/dev/null"
    return body[2:] if body.startswith(("a/", "b/")) else body


def _safe_hunk_int(raw: str | None, default: int) -> int | None:
    if raw is None:
        return default
    if len(raw) > 10:
        return None
    try:
        return int(raw)
    except ValueError:
        return None


def _parse_diff(diff: str, fallback: str | None) -> list[tuple[str, list[_Hunk]]]:
    patches: list[tuple[str, list[_Hunk]]] = []
    hunks: list[_Hunk] | None = None
    cur: _Hunk | None = None
    ln, old_p = 0, None
    for line in diff.splitlines():
        if line.startswith("diff --git "):
            hunks = cur = old_p = None
        elif line.startswith("--- "):
            old_p, cur = _hdr_path(line), None
        elif line.startswith("+++ "):
            np = _hdr_path(line)
            chosen = np if np != "/dev/null" else (old_p or "")
            hunks = None if chosen == "/dev/null" else []
            if hunks is not None:
                patches.append((chosen, hunks))
            cur = old_p = None
        elif m := _HUNK_RE.match(line):
            if hunks is None and fallback:
                hunks = []
                patches.append((fallback, hunks))
            if hunks is None:
                cur = None
                continue
            o_s = _safe_hunk_int(m.group(1), 0)
            o_c = _safe_hunk_int(m.group(2), 1)
            n_s = _safe_hunk_int(m.group(3), 0)
            n_c = _safe_hunk_int(m.group(4), 1)
            if o_s is None or o_c is None or n_s is None or n_c is None:
                cur = None
                continue
            cur = _Hunk(o_s, o_c, n_s, n_c, (m.group(5) or "").strip(), [], [])
            hunks.append(cur)
            ln = cur.new_start
        elif cur is not None:
            if line.startswith("+"):
                cur.added.append(ln)
                cur.post.append(line[1:])
                ln += 1
            elif line.startswith(" ") or line == "":
                cur.post.append(line[1:] if line else "")
                ln += 1
            elif not line.startswith(("-", "\\ No newline")):
                cur = None
    return patches


def _base_name(expr: ast.expr) -> str | None:
    cur = expr
    while isinstance(cur, ast.Subscript):
        cur = cur.value
    parts: list[str] = []
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    return ".".join(reversed([*parts, cur.id])) if isinstance(cur, ast.Name) else None


def _calls(node: ast.AST) -> tuple[set[str], set[str]]:
    self_c, bare_c = set(), set()
    for sub in ast.walk(node):
        if not isinstance(sub, ast.Call):
            continue
        fn = sub.func
        if isinstance(fn, ast.Name):
            bare_c.add(fn.id)
        elif isinstance(fn, ast.Attribute):
            o = fn.value
            if (isinstance(o, ast.Name) and o.id in ("self", "cls")) or (
                isinstance(o, ast.Call) and isinstance(o.func, ast.Name) and o.func.id == "super"
            ):
                self_c.add(fn.attr)
    return self_c, bare_c


def _span(n: ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef) -> tuple[int, int]:
    s = min((n.lineno, *(d.lineno for d in n.decorator_list if hasattr(d, "lineno"))))
    e = getattr(n, "end_lineno", None)
    return s, e if isinstance(e, int) else n.lineno


def _slice(lines: Sequence[str], s: int, e: int, limit: int) -> str:
    txt = "\n".join(lines[max(1, s) - 1 : min(len(lines), e)])
    if len(txt) <= limit:
        return txt
    return txt[: max(0, limit - len(_TRUNC_MARK))].rstrip() + _TRUNC_MARK


def _safe_unparse(node: ast.AST, fallback: str = "...") -> str:
    try:
        return ast.unparse(node)
    except (RecursionError, ValueError):
        return fallback


def _sig(lines: Sequence[str], n: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    s, _ = _span(n)
    ind = " " * getattr(n, "col_offset", 0)
    if n.body and n.body[0].lineno > n.lineno:
        hdr = "\n".join(lines[max(1, s) - 1 : n.body[0].lineno - 1]).rstrip()
        if hdr.endswith(":"):
            return f"{hdr}\n{ind}    ..."
    decs = [f"{ind}@{_safe_unparse(d, 'decorator')}" for d in n.decorator_list]
    kw = "async def" if isinstance(n, ast.AsyncFunctionDef) else "def"
    args_txt = _safe_unparse(n.args, "...")
    ret = f" -> {_safe_unparse(n.returns, 'Any')}" if n.returns is not None else ""
    return "\n".join([*decs, f"{ind}{kw} {n.name}({args_txt}){ret}: ..."])


def _render_parent(
    mod: _Mod, node: ast.ClassDef, prio: set[str], max_snip: int
) -> tuple[str, tuple[str, ...], tuple[str, ...], bool]:
    lines = mod.lines
    meths = {s.name: s for s in node.body if isinstance(s, _FN)}
    order = [s.name for s in node.body if isinstance(s, _FN)]
    attrs = [
        "\n".join(lines[max(1, s.lineno) - 1 : min(len(lines), getattr(s, "end_lineno", s.lineno))])
        for s in node.body
        if isinstance(s, (ast.Assign, ast.AnnAssign))
    ]
    exp = set(prio) | ({"__init__"} if "__init__" in meths else set())
    for m in list(exp):
        if m in meths:
            exp.update(c for c in _calls(meths[m])[0] if c in meths)

    hs, _ = _span(node)
    if node.body:
        first_stmt = node.body[0]
        fln = (
            _span(first_stmt)[0]
            if isinstance(first_stmt, (ast.ClassDef, *_FN))
            else first_stmt.lineno
        )
    else:
        fln = hs + 1
    if fln > node.lineno:
        hdr = "\n".join(lines[max(1, hs) - 1 : fln - 1]).rstrip()
    else:
        bs = ", ".join(_safe_unparse(b, "object") for b in node.bases)
        hdr = f"class {node.name}({bs}):" if bs else f"class {node.name}:"

    parts = [hdr]
    if (doc := ast.get_docstring(node)) and doc.splitlines()[0].strip():
        parts.append(f'    """{doc.splitlines()[0].strip()}"""')
    parts.extend(attrs[:8])

    inc: list[str] = []
    sigs: list[str] = []
    was_truncated = False
    per_m = min(max_snip, max(1200, (max_snip * 3) // 4))
    for m in order:
        if m in exp:
            inc.append(m)
            sliced = _slice(lines, *_span(meths[m]), per_m)
            if sliced.endswith(_TRUNC_MARK):
                was_truncated = True
            parts.append(sliced)
        else:
            sigs.append(m)
            parts.append(_sig(lines, meths[m]))
    if not order and not attrs:
        parts.append("    ...")

    out = "\n\n".join(parts)
    if len(out) > max_snip:
        was_truncated = True
        out = out[: max(0, max_snip - len(_TRUNC_MARK))].rstrip() + _TRUNC_MARK
        inc = [
            m
            for m in inc
            if re.search(rf"(?m)^\s*(?:async\s+)?def\s+{re.escape(m)}\s*\(", out) is not None
        ]
        sigs = [
            m
            for m in sigs
            if re.search(rf"(?m)^\s*(?:async\s+)?def\s+{re.escape(m)}\s*\(", out) is not None
        ]
    return out, tuple(inc), tuple(sigs), was_truncated


def _cand_paths(cur_rel: str, mod_name: str, level: int) -> list[str]:
    mp = [p for p in mod_name.split(".") if p]
    if any(p in (".", "..") or "\x00" in p or "\\" in p for p in mp):
        return []
    raw: list[str] = []
    if level > 0:
        cdir = cur_rel.split("/")[:-1]
        if level - 1 <= len(cdir) and (base := cdir[: len(cdir) - (level - 1)] + mp):
            r = "/".join(base)
            raw = [f"{r}.py", f"{r}/__init__.py"]
    elif mp:
        r = "/".join(mp)
        raw = [f"{r}.py", f"{r}/__init__.py", f"src/{r}.py", f"src/{r}/__init__.py"]
    return list(dict.fromkeys(n for c in raw if (n := _rel_path(c)) is not None))


def _scan_touched(
    hunks: Sequence[_Hunk],
    mod: _Mod | None,
    parseable_source: str | None,
) -> tuple[
    dict[str, tuple[list[str], set[str], set[str], set[str]]],
    dict[str, set[str]],
    set[str],
    set[tuple[str, str]],
]:
    # cls_map[name] = (bases, methods, self_calls, bare_calls)
    cls_map: dict[str, tuple[list[str], set[str], set[str], set[str]]] = {}
    fn_map: dict[str, set[str]] = {}
    in_syms: set[str] = set()
    in_meths: set[tuple[str, str]] = set()

    def _add_cls(name: str, bases: list[str], ms: set[str], sc: set[str], bc: set[str]) -> None:
        if name not in cls_map:
            cls_map[name] = (list(bases), set(ms), set(sc), set(bc))
            return
        eb, em, esc, ebc = cls_map[name]
        eb.extend(b for b in bases if b not in eb)
        em.update(ms)
        esc.update(sc)
        ebc.update(bc)

    def _parse_snip(src: str) -> None:
        if not src.strip():
            return
        try:
            tree = ast.parse(src)
        except (SyntaxError, ValueError, RecursionError):
            return
        for n in tree.body:
            if isinstance(n, ast.ClassDef):
                in_syms.add(n.name)
                ms = {m.name for m in n.body if isinstance(m, _FN)}
                in_meths.update((n.name, m) for m in ms)
                sc, bc = _calls(n)
                _add_cls(n.name, [b for e in n.bases if (b := _base_name(e))], ms, sc, bc)
            elif isinstance(n, _FN):
                in_syms.add(n.name)
                fn_map.setdefault(n.name, set()).update(_calls(n)[1])

    all_post: list[str] = []
    for h in hunks:
        _parse_snip("\n".join(h.post))
        all_post.extend(h.post)
    if not cls_map and not fn_map and all_post:
        _parse_snip("\n".join(all_post))
    if parseable_source and not cls_map and not fn_map:
        _parse_snip(parseable_source)

    if mod is None:
        return cls_map, fn_map, in_syms, in_meths

    spans: list[tuple[int, int, _Hunk]] = []
    hints: list[str] = []
    for h in hunks:
        if h.old_start == 0 and h.old_count == 0:
            continue
        s, e = (
            (min(h.added), max(h.added))
            if h.added
            else (h.new_start, h.new_start + max(h.new_count - 1, 0))
        )
        spans.append((s, e, h))
        if h.hint and (m := _HINT_SYM_RE.match(h.hint)):
            hints.append(m.group(1))

    def _hits(s: int, e: int) -> list[_Hunk]:
        return [h for hs, he, h in spans if not (e < hs or s > he)]

    hcall_cache: dict[int, tuple[set[str], set[str]]] = {}

    def _hcalls(h: _Hunk) -> tuple[set[str], set[str]]:
        hid = id(h)
        if hid in hcall_cache:
            return hcall_cache[hid]
        txt = textwrap.dedent("\n".join(h.post))
        if not txt.strip():
            res: tuple[set[str], set[str]] = (set(), set())
        else:
            try:
                res = _calls(ast.parse(txt))
            except (SyntaxError, ValueError, RecursionError):
                res = (set(), set())
        hcall_cache[hid] = res
        return res

    matched = False
    extra_bare_from_hunks: set[str] = set()
    for n in mod.tree.body:
        if isinstance(n, ast.ClassDef) and (ch := _hits(*_span(n))):
            matched = True
            ms, sc, bc = set(), set(), set()
            for st in n.body:
                if isinstance(st, _FN) and _hits(*_span(st)):
                    ms.add(st.name)
                    in_meths.add((n.name, st.name))
                    msc, mbc = _calls(st)
                    sc.update(msc)
                    bc.update(mbc)
            for h in ch:
                hsc, hbc = _hcalls(h)
                sc.update(hsc)
                extra_bare_from_hunks.update(hbc)
            if not ms:
                nsc, nbc = _calls(n)
                sc.update(nsc)
                bc.update(nbc)
            _add_cls(n.name, [b for e in n.bases if (b := _base_name(e))], ms, sc, bc)
        elif isinstance(n, _FN) and (fh := _hits(*_span(n))):
            matched = True
            in_syms.add(n.name)
            fn_map.setdefault(n.name, set()).update(_calls(n)[1])
            for h in fh:
                extra_bare_from_hunks.update(_hcalls(h)[1])

    if extra_bare_from_hunks:
        if fn_map:
            first_fn = next(iter(fn_map))
            fn_map[first_fn].update(extra_bare_from_hunks)
        elif cls_map:
            first_cls = next(iter(cls_map))
            cls_map[first_cls][3].update(extra_bare_from_hunks)

    if not matched:
        for sym in hints:
            if sym in mod.classes and sym not in cls_map:
                n = mod.classes[sym]
                sc, bc = _calls(n)
                _add_cls(sym, [b for e in n.bases if (b := _base_name(e))], set(), sc, bc)
            elif sym in mod.funcs and sym not in fn_map:
                in_syms.add(sym)
                fn_map[sym] = _calls(mod.funcs[sym])[1]
    return cls_map, fn_map, in_syms, in_meths


def sanitize_blinded_context(text: str, *, forbidden_patterns: Sequence[str] | None = None) -> str:
    """Redact any forbidden blinding/meta-label patterns from extracted AST reference text."""
    pats = DEFAULT_BLINDING_PATTERNS if forbidden_patterns is None else tuple(forbidden_patterns)
    out = str(text)
    for pat in pats:
        out = re.sub(pat, "[REDACTED_META]", out, flags=re.IGNORECASE)
    return out


def _finalize_truncated(text: str, max_chars: int, forbidden: Sequence[str] | None) -> str:
    """Enforce `len <= max_chars` and zero blinding leaks even when slicing creates word edges."""
    pats = DEFAULT_BLINDING_PATTERNS if forbidden is None else tuple(forbidden)
    out = text[:max_chars]
    for _ in range(4):
        changed = False
        for pat in pats:
            # Replace with same-or-shorter safe placeholder so length never grows past `max_chars`.
            replaced = re.sub(
                pat,
                lambda m: "[X]" if len(m.group(0)) >= 3 else "_" * len(m.group(0)),
                out,
                flags=re.IGNORECASE,
            )
            if replaced != out:
                out = replaced
                changed = True
        if not changed:
            break
    return out[:max_chars]


def _assemble(
    parents: Sequence[ExtractedParentClass],
    siblings: Sequence[ExtractedSiblingMethod],
    helpers: Sequence[ExtractedHelperFunction],
    max_chars: int,
    forbidden: Sequence[str] | None,
) -> tuple[str, bool]:
    if not (parents or siblings or helpers):
        return "", False
    secs = [AST_CONTEXT_HEADING]
    for p in parents:
        loc = f"`{p.source_path}:L{p.start_line}-L{p.end_line}`"
        secs.append(
            f"### Parent Class `{p.parent_class}` (base of `{p.child_class}`, "
            f"depth={p.depth}, {loc})\n```python\n{p.rendered_code}\n```"
        )
    for s in siblings:
        loc = f"`{s.source_path}:L{s.start_line}-L{s.end_line}`"
        secs.append(
            f"### Sibling Subclass Override `{s.sibling_class}.{s.method_name}` "
            f"(shared base `{s.shared_base}`, {loc})\n```python\n{s.rendered_code}\n```"
        )
    for h in helpers:
        loc = f"`{h.source_path}:L{h.start_line}-L{h.end_line}`"
        secs.append(
            f"### Referenced Module Helper `{h.name}` ({loc})\n```python\n{h.rendered_code}\n```"
        )

    full = sanitize_blinded_context("\n\n".join(secs), forbidden_patterns=forbidden)
    if len(full) <= max_chars:
        return full, False
    suffix = "\n\n... [AST context truncated to char budget]"
    if max_chars <= len(suffix) + len(AST_CONTEXT_HEADING):
        return _finalize_truncated(full, max_chars, forbidden), True
    budget, kept, used = max_chars - len(suffix), [], 0
    for idx, sec in enumerate(secs):
        clean = sanitize_blinded_context(sec, forbidden_patterns=forbidden)
        sep = 2 if kept else 0
        if used + sep + len(clean) <= budget:
            kept.append(clean)
            used += sep + len(clean)
        else:
            if idx == 1 and len(kept) == 1 and (rem := budget - used - sep) > 40:
                part = clean[: rem - 4].rstrip()
                if part.count("```") % 2 == 1:
                    part += "\n```"
                if len(part) <= rem:
                    kept.append(part)
            break
    rendered = "\n\n".join(kept) + suffix
    return _finalize_truncated(rendered, max_chars, forbidden), True


def extract_ast_diff_context(
    unified_diff: str,
    *,
    repo_root: Path | str | None = None,
    file_sources: Mapping[str, str] | None = None,
    max_chars: int = DEFAULT_AST_CONTEXT_MAX_CHARS,
    max_depth: int = DEFAULT_AST_CONTEXT_MAX_DEPTH,
    max_snippet_chars: int = DEFAULT_MAX_SNIPPET_CHARS,
    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
    max_items: int = DEFAULT_MAX_ITEMS,
    include_helper_callees: bool = True,
    include_sibling_overrides: bool = True,
    fallback_file_path: str | None = None,
    parseable_source: str | None = None,
    forbidden_patterns: Sequence[str] | None = None,
) -> AstDiffContextResult:
    """Extract read-only AST parent-class, sibling-override & callee context for a unified diff."""
    if not isinstance(unified_diff, str):
        raise ValueError("unified_diff must be a str")
    max_chars = _check_int(max_chars, "max_chars")
    max_depth = _check_int(max_depth, "max_depth", hi=MAX_ALLOWED_AST_DEPTH)
    max_snippet_chars = _check_int(max_snippet_chars, "max_snippet_chars", lo=64)
    max_file_bytes = _check_int(max_file_bytes, "max_file_bytes")
    max_items = _check_int(max_items, "max_items")
    include_helper_callees = _check_bool(include_helper_callees, "include_helper_callees")
    include_sibling_overrides = _check_bool(include_sibling_overrides, "include_sibling_overrides")

    diag: list[str] = []
    root: Path | None = None
    if repo_root is not None:
        try:
            r = Path(repo_root).resolve(strict=True)
            root = r if r.is_dir() else None
            if root is None:
                diag.append(f"repo_root_not_directory:{repo_root!s}")
        except (OSError, RuntimeError):
            diag.append(f"invalid_repo_root:{repo_root!s}")

    safe_src: dict[str, str] = {}
    for rk, rv in (file_sources or {}).items():
        nk = _rel_path(str(rk))
        if nk is None:
            diag.append(f"rejected_unsafe_file_source_key:{rk!r}")
        elif not isinstance(rv, str):
            diag.append(f"rejected_non_str_file_source:{nk}")
        elif "\x00" in rv:
            diag.append(f"rejected_binary_file_source:{nk}")
        elif len(rv.encode("utf-8", errors="replace")) > max_file_bytes:
            diag.append(f"rejected_oversized_file_source:{nk}")
        else:
            safe_src[nk] = rv

    loader = _Loader(root, safe_src, max_file_bytes, diag, {})
    t_files, all_cls, all_fn = [], [], []
    parents: list[ExtractedParentClass] = []
    siblings: list[ExtractedSiblingMethod] = []
    helpers: list[ExtractedHelperFunction] = []
    seen_p: set[tuple[str, str]] = set()
    seen_s: set[tuple[str, str, str]] = set()
    seen_h: set[tuple[str, str]] = set()
    any_parent_truncated = False

    def _cap() -> bool:
        return len(parents) + len(siblings) + len(helpers) >= max_items

    for raw_path, hunks in _parse_diff(unified_diff, fallback_file_path):
        rel = _rel_path(raw_path)
        if rel is None:
            diag.append(f"rejected_unsafe_diff_path:{raw_path!r}")
            continue
        if not rel.endswith(".py"):
            diag.append(f"skipped_non_python:{rel}")
            continue
        if rel not in t_files:
            t_files.append(rel)

        mod = loader.parse(rel)
        cls_map, fn_map, in_syms, in_meths = _scan_touched(hunks, mod, parseable_source)
        all_cls.extend(c for c in cls_map if c not in all_cls)
        all_fn.extend(f for f in fn_map if f not in all_fn)
        if mod is None:
            continue

        h_names: list[str] = []
        h_names_seen: set[str] = set()

        def _push_helpers(
            names: set[str], dst: list[str] = h_names, seen: set[str] = h_names_seen
        ) -> None:
            for n in sorted(names):
                if n not in seen:
                    seen.add(n)
                    dst.append(n)

        b_kids: dict[str, list[str]] = {}
        b_prio: dict[str, set[str]] = {}
        for cname, (bases, ms, sc, bc) in cls_map.items():
            _push_helpers(bc)
            for b in bases:
                b_kids.setdefault(b, [])
                if cname not in b_kids[b]:
                    b_kids[b].append(cname)
                b_prio.setdefault(b, set()).update(ms | sc)

        q: list[tuple[str, _Mod, int, str, set[str]]] = [
            (b, mod, 1, ", ".join(kids), set(b_prio[b])) for b, kids in b_kids.items()
        ]
        while q and not _cap():
            b_name, o_mod, depth, clbl, prio = q.pop(0)
            if depth > max_depth or (res := loader.resolve_cls(b_name, o_mod)) is None:
                continue
            p_mod, p_node = res
            if (p_mod.rel == rel and p_node.name in in_syms) or (p_mod.rel, p_node.name) in seen_p:
                continue
            seen_p.add((p_mod.rel, p_node.name))
            code, inc, sigs, p_trunc = _render_parent(p_mod, p_node, prio, max_snippet_chars)
            if p_trunc:
                any_parent_truncated = True
            ps, pe = _span(p_node)
            parents.append(
                ExtractedParentClass(clbl, p_node.name, p_mod.rel, depth, ps, pe, inc, sigs, code)
            )
            nprio = set(prio)
            for st in p_node.body:
                if isinstance(st, _FN) and st.name in inc:
                    p_sc, p_bc = _calls(st)
                    nprio.update(p_sc)
                    if p_mod.rel == rel:
                        _push_helpers(p_bc)
            if depth < max_depth:
                for nb in p_node.bases:
                    if (nb_name := _base_name(nb)) is not None:
                        q.append((nb_name, p_mod, depth + 1, p_node.name, nprio))

        if include_sibling_overrides and b_kids:
            for s_name, s_node in mod.classes.items():
                if _cap():
                    break
                shared = next(
                    (b for e in s_node.bases if (b := _base_name(e)) and b in b_kids), None
                )
                if shared is None:
                    continue
                t_meths = sorted(
                    {
                        m
                        for cn, (bs, ms, _, _) in cls_map.items()
                        if shared in bs and cn != s_name
                        for m in ms
                        if not (m.startswith("__") and m.endswith("__"))
                    }
                )
                s_meths = {st.name: st for st in s_node.body if isinstance(st, _FN)}
                for mn in t_meths:
                    if _cap():
                        break
                    if (
                        (s_name, mn) in in_meths
                        or mn not in s_meths
                        or (mod.rel, s_name, mn) in seen_s
                    ):
                        continue
                    seen_s.add((mod.rel, s_name, mn))
                    ms, me = _span(s_meths[mn])
                    siblings.append(
                        ExtractedSiblingMethod(
                            s_name,
                            mn,
                            shared,
                            mod.rel,
                            ms,
                            me,
                            _slice(mod.lines, ms, me, max_snippet_chars),
                        )
                    )

        for bc in fn_map.values():
            _push_helpers(bc)
        if include_helper_callees:
            for hn in h_names:
                if _cap():
                    break
                if hn in in_syms or hn not in mod.funcs or (mod.rel, hn) in seen_h:
                    continue
                seen_h.add((mod.rel, hn))
                hs, he = _span(mod.funcs[hn])
                helpers.append(
                    ExtractedHelperFunction(
                        hn, mod.rel, hs, he, _slice(mod.lines, hs, he, max_snippet_chars)
                    )
                )

    rendered, truncated = _assemble(parents, siblings, helpers, max_chars, forbidden_patterns)
    truncated = truncated or any_parent_truncated
    return AstDiffContextResult(
        tuple(t_files),
        tuple(all_cls),
        tuple(all_fn),
        tuple(parents),
        tuple(siblings),
        tuple(helpers),
        tuple(diag),
        truncated,
        rendered,
    )


def build_ast_diff_context_block(unified_diff: str, **kwargs: Any) -> str:
    """Convenience helper returning only the formatted blinded Markdown reference block."""
    return extract_ast_diff_context(unified_diff, **kwargs).rendered_block
