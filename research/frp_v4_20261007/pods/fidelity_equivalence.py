#!/usr/bin/env python3
"""FRP-v4 fidelity commit-equivalence (governance: ``governance/fidelity_commit_equivalence.md``).

Superseded by G8 (``governance/G8_fidelity_infrastructure_restart.md``) and REINSTATED unchanged
by G9 (``governance/G9_commit_equivalence_reinstated_fidelity_r2.md``, 2026-10-07), scoped to
results inside the G8 root ``spec.FIDELITY_ROOT`` (``fidelity-r2``) only: a snapshot read from
another root, or a row whose result file lies outside ``fidelity-r2/<check>/``, is never certified
or accepted, and the certificate records ``fidelity_run`` (verification refuses any other).

A fidelity check result produced at commit ``X`` counts at the ratified commit ``Y`` iff

1. ``X`` is an ancestor of ``Y`` and both are on ``frp-v4``;
2. ``git diff --name-only X Y`` touches only :data:`ALLOWED_PREFIXES` / :data:`ALLOWED_FILES` /
   ``research/frp_v4_20261007/governance/*.md``;
3. every function **reachable from the check entry points** (:data:`ENTRY_POINTS` in
   ``fidelity.py`` and their callees across this package, including module-level code of every
   module reached) has byte-identical source at ``X`` and ``Y`` (sha256 per unit, AST extracted),
   and no reachable unit uses dynamic lookups the analysis cannot follow;
4. every other ``src/``, ``configs/``, ``research/`` file is byte-identical (implied by 2);

and, as before, the check's recorded ratification is ``X``'s own, which must equal ``Y``'s in
every field except ``commit``, ``created_utc`` and package hashes of allowed paths.

The pod has no ``.git`` (it runs a git archive), so the git half runs on the Mac: ``write``
builds a create-only certificate ``<ARTIFACT_ROOT>/governance/fidelity_equivalence/<Y>.json``
(uploaded sha-pinned with every train stage; a train launch is blocked without it).
:func:`verify_rows` (called by ``fidelity.fidelity_problems``, hence ``train_driver.preflight``)
fails closed: on every platform it re-checks the certificate against this checkout (commit,
reachable hashes recomputed from the source on disk, the git-blob digest of every protected file
on disk, the ratification fields), and on the Mac it also rebuilds every record with git and
requires equality.

This module lives under ``pods/`` (an allowed path) so that adding it does not itself change a
protected file. Nothing here runs inside a check.

Usage (the loop owner, on the Mac, after ratifying ``Y``)::

    ./venv/bin/python -m research.frp_v4_20261007.pods.fidelity_equivalence show
    ./venv/bin/python -m research.frp_v4_20261007.pods.fidelity_equivalence write --by "<who>"
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from research.frp_v4_20261007 import common, podenv, spec  # noqa: E402

SCHEMA = f"{spec.SCHEMA_PREFIX}/fidelity-commit-equivalence/v1"
RULE_DOC = "research/frp_v4_20261007/governance/fidelity_commit_equivalence.md"
BRANCH = "refs/heads/frp-v4"
PKG = "research.frp_v4_20261007"
PKG_DIR = "research/frp_v4_20261007"
FIDELITY = f"{PKG_DIR}/fidelity.py"
ALLOWED_PREFIXES = (f"{PKG_DIR}/pods/", "tests/", "docs/")
ALLOWED_FILES = (FIDELITY,)
GOVERNANCE_MD_DIR = f"{PKG_DIR}/governance/"
ENTRY_POINTS = (
    "run_f1",
    "run_f2",
    "run_f3",
    "run_f4",
    "run_f5",
    "run_f6",
    "run_hazard",
    "run_b4cap",
    "verdict",
    "main",  # the CLI every check runs through (argument parsing, attempt dir, dispatch)
)
FRAME = "<module>"  # module-level code that runs on import
MAIN = "<main>"  # the ``if __name__ == "__main__":`` blocks (run only as ``python -m``)
MODULE_STRING = re.compile(r"research[./]frp_v4_20261007(?:[./][A-Za-z_][A-Za-z0-9_]*)*")
# Names whose use in reachable code would hide a call target from the static analysis.
DYNAMIC_NAMES = frozenset(
    {
        "globals",
        "locals",
        "vars",
        "eval",
        "exec",
        "compile",
        "__import__",
        "__loader__",
        "__spec__",
        "importlib",
        "runpy",
        "pkgutil",
        "imp",
        "import_module",
        "run_module",
        "run_path",
        "spec_from_file_location",
        "module_from_spec",
        "exec_module",
    }
)
DYNAMIC_ATTRS = frozenset(
    {
        "__import__",
        "import_module",
        "run_module",
        "run_path",
        "spec_from_file_location",
        "module_from_spec",
        "exec_module",
        "attrgetter",
        "methodcaller",
    }
)
# PEP 562 hooks: run on attribute access of the module itself, so they count as reached.
MODULE_HOOKS = ("__getattr__", "__dir__")
LOADER_MODULES = ("importlib", "runpy", "pkgutil", "imp")
# Reviewed protected units whose "pods" strings do not load pod code: ``spec``'s artifact
# directory ``ARTIFACT_ROOT / "pods"`` and ``common.package_hashes`` (sha256 of the pods sources
# recorded in an intent, never imported or executed). Protected = byte-identical X..Y.
PODS_STRING_ALLOWED = frozenset(
    {
        (f"{PKG_DIR}/spec.py", "<module>"),
        (f"{PKG_DIR}/common.py", "package_hashes"),
    }
)
PODS_STRING = re.compile(r"(^|[/\\.])pods([/\\.]|$)")
# Node types an unreachable top-level def may use in its import-time parts (decorators are
# never allowed there): evaluating them cannot run package code.
INERT_NODES = (
    ast.Constant,
    ast.Name,
    ast.Attribute,
    ast.Subscript,
    ast.Tuple,
    ast.List,
    ast.Slice,
    ast.Load,
    ast.UnaryOp,
    ast.USub,
    ast.BinOp,
    ast.BitOr,
)
RATIFICATION_SAME_FIELDS = (
    "schema",
    "study",
    "by",
    "exploration_filter",
    "acknowledgements",
    "protocol_sha256",
    "decision_rule_sha256",
    "time_box_end_utc",
    "note",
)


class EquivalenceError(RuntimeError):
    """The rule cannot be established (fail closed)."""


def certificate_path(commit: str, root: Path = spec.GOVERNANCE_ROOT) -> Path:
    return Path(root) / "fidelity_equivalence" / f"{commit}.json"


def certificate_dest(commit: str) -> str:
    """Destination relative to the study artifact root (governance upload)."""
    return f"governance/fidelity_equivalence/{commit}.json"


def path_allowed(path: str) -> bool:
    p = str(path)
    if p in ALLOWED_FILES or any(p.startswith(a) for a in ALLOWED_PREFIXES):
        return True
    if p.startswith(GOVERNANCE_MD_DIR):
        rest = p[len(GOVERNANCE_MD_DIR) :]
        return "/" not in rest and rest.endswith(".md")
    return False


# ----------------------------------------------------------------- git (Mac only)
def _git(repo: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess:
    done = subprocess.run(
        ["git", "-C", str(repo), *args], capture_output=True, check=False
    )  # bytes: sources are hashed exactly
    if check and done.returncode != 0:
        raise EquivalenceError(
            f"git {' '.join(args)} failed: {done.stderr.decode(errors='replace').strip()}"
        )
    return done


def _full_commit(repo: Path, rev: str) -> str:
    out = _git(repo, "rev-parse", "--verify", f"{rev}^{{commit}}").stdout.decode().strip()
    if len(out) != 40:
        raise EquivalenceError(f"cannot resolve {rev!r}")
    return out


def is_ancestor(repo: Path, x: str, y: str) -> bool:
    done = _git(repo, "merge-base", "--is-ancestor", x, y, check=False)
    if done.returncode not in (0, 1):
        raise EquivalenceError(f"merge-base failed: {done.stderr.decode(errors='replace')}")
    return done.returncode == 0


def diff_names(repo: Path, x: str, y: str) -> List[str]:
    out = _git(repo, "diff", "--name-only", "--no-renames", "-z", x, y).stdout.decode()
    return sorted(n for n in out.split("\0") if n)


def tree_files(repo: Path, commit: str, prefix: Optional[str] = None) -> Dict[str, str]:
    """``path -> git blob id`` of every file at ``commit`` (fails closed on non-regular files)."""
    args = ["ls-tree", "-r", "-z", commit] + ([prefix] if prefix else [])
    out = _git(repo, *args).stdout.decode()
    files = {}
    for entry in out.split("\0"):
        if not entry:
            continue
        meta, path = entry.split("\t", 1)
        mode, kind, blob = meta.split()
        if kind != "blob" or mode not in ("100644", "100755"):
            raise EquivalenceError(f"{path}: unsupported tree entry {mode} {kind}")
        files[path] = blob
    return files


def git_source(repo: Path, commit: str) -> Callable[[str], bytes]:
    """Reader of files at ``commit`` (one ``git cat-file --batch`` for the whole tree)."""
    blobs = tree_files(repo, commit)
    order = sorted(set(blobs.values()))
    done = subprocess.run(
        ["git", "-C", str(repo), "cat-file", "--batch"],
        input="".join(f"{b}\n" for b in order).encode(),
        capture_output=True,
        check=False,
    )
    if done.returncode != 0:
        raise EquivalenceError(f"git cat-file failed: {done.stderr.decode(errors='replace')}")
    data, pos, by_blob = done.stdout, 0, {}
    for blob in order:
        nl = data.index(b"\n", pos)
        head = data[pos:nl].split()
        if len(head) != 3 or head[0].decode() != blob or head[1] != b"blob":
            raise EquivalenceError(f"git cat-file: unexpected header {data[pos:nl]!r}")
        size = int(head[2])
        by_blob[blob] = data[nl + 1 : nl + 1 + size]
        pos = nl + 1 + size + 1
    if any(blob_id(by_blob[b]) != b for b in order):
        raise EquivalenceError("git cat-file returned other content")

    def read(path: str) -> bytes:
        if path not in blobs:
            raise EquivalenceError(f"{path} not in {commit}")
        return by_blob[blobs[path]]

    return read


# ----------------------------------------------------------------- reachability (AST)
def _module_name(rel: str) -> str:
    parts = rel[: -len(".py")].split("/")
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def _segment(lines: Sequence[str], node: ast.stmt) -> str:
    start = min([node.lineno] + [d.lineno for d in getattr(node, "decorator_list", [])])
    return "\n".join(lines[start - 1 : node.end_lineno])


def _is_main_guard(node: ast.stmt) -> bool:
    """``if __name__ == "__main__":`` (either operand order, no ``else``)."""
    if not isinstance(node, ast.If) or node.orelse:
        return False
    t = node.test
    if not (isinstance(t, ast.Compare) and len(t.ops) == 1 and isinstance(t.ops[0], ast.Eq)):
        return False
    sides = [t.left, t.comparators[0]]
    names = [s for s in sides if isinstance(s, ast.Name) and s.id == "__name__"]
    consts = [s for s in sides if isinstance(s, ast.Constant) and s.value == "__main__"]
    return len(names) == 1 and len(consts) == 1


class _Module:
    def __init__(self, rel: str, source: bytes):
        self.rel = rel
        self.name = _module_name(rel)
        text = source.decode("utf-8")
        tree = ast.parse(text, filename=rel)
        lines = text.split("\n")
        self.units: Dict[str, ast.AST] = {}
        self.sources: Dict[str, str] = {}
        frame_nodes, main_nodes, frame_src, main_src = [], [], [], []
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                if node.name in self.units:
                    raise EquivalenceError(f"{rel}: {node.name} defined twice at top level")
                self.units[node.name] = node
                self.sources[node.name] = _segment(lines, node)
            else:
                main = _is_main_guard(node)
                (main_nodes if main else frame_nodes).append(node)
                frame_src.append(_segment(lines, node))  # the frame hash covers both
                if main:
                    main_src.append(_segment(lines, node))
        self.frame = ast.Module(body=frame_nodes, type_ignores=[])
        self.sources[FRAME] = "\n\x00\n".join(frame_src)
        self.units[FRAME] = self.frame
        self.units[MAIN] = ast.Module(body=main_nodes, type_ignores=[])
        self.sources[MAIN] = "\n\x00\n".join(main_src)
        self.docstrings = {
            id(n.body[0].value)
            for n in ast.walk(tree)
            if isinstance(n, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
            and n.body
            and isinstance(n.body[0], ast.Expr)
            and isinstance(n.body[0].value, ast.Constant)
            and isinstance(n.body[0].value.value, str)
        }
        self.imports: Dict[str, Set[Tuple[str, ...]]] = {}
        self.assigned: Set[str] = set()  # every other name bound by module-level code
        for frame in (self.frame, self.units[MAIN]):
            for n in ast.walk(frame):
                if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
                    self.assigned.add(n.id)
                elif isinstance(n, (ast.Import, ast.ImportFrom)):
                    self.assigned |= {a.asname or a.name.split(".")[0] for a in n.names}
                elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    self.assigned.add(n.name)
        clash = self.assigned & set(self.units)
        if clash:
            raise EquivalenceError(f"{rel}: module-level code rebinds {sorted(clash)}")
        self.may_differ = path_allowed(rel)


def _import_time_nodes(node: ast.AST) -> List[ast.AST]:
    """The parts of a top-level def that Python evaluates when the module is imported."""
    if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return []
    a = node.args
    every = [*a.posonlyargs, *a.args, *a.kwonlyargs, *[x for x in (a.vararg, a.kwarg) if x]]
    return [
        *node.decorator_list,
        *a.defaults,
        *[d for d in a.kw_defaults if d is not None],
        *[x.annotation for x in every if x.annotation is not None],
        *([node.returns] if node.returns is not None else []),
    ]


class Package:
    """Every module of this package at one commit, with cross-module import bindings."""

    def __init__(self, files: Mapping[str, bytes]):
        self.modules: Dict[str, _Module] = {}
        for rel, data in sorted(files.items()):
            mod = _Module(rel, data)
            self.modules[mod.name] = mod
        for mod in self.modules.values():
            self._bind_imports(mod)

    def _bind(self, mod: _Module, alias: str, target: Tuple[str, ...]) -> None:
        mod.imports.setdefault(alias, set()).add(target)

    def _bind_imports(self, mod: _Module) -> None:
        for node in ast.walk(ast.Module(body=list(mod.units.values()), type_ignores=[])):
            if isinstance(node, ast.ImportFrom):
                base = node.module or ""
                if node.level:
                    raise EquivalenceError(f"{mod.rel}: relative import (not analysed)")
                if PKG.startswith(base + "."):
                    raise EquivalenceError(f"{mod.rel}: 'from {base} import' (not analysed)")
                if not (base == PKG or base.startswith(PKG + ".")):
                    continue
                for a in node.names:
                    if a.name == "*":
                        raise EquivalenceError(f"{mod.rel}: star import from {base}")
                    full = f"{base}.{a.name}"
                    alias = a.asname or a.name
                    if full in self.modules:
                        self._bind(mod, alias, ("module", full))
                    elif base in self.modules:
                        self._bind(mod, alias, ("member", base, a.name))
                    else:
                        raise EquivalenceError(f"{mod.rel}: cannot resolve {full}")
            elif isinstance(node, ast.Import):
                for a in node.names:
                    if PKG.startswith(a.name + ".") or (
                        a.name.split(".")[0] == PKG.split(".")[0] and not a.asname
                    ):  # binds ``research``: its attribute chains would not be followed
                        raise EquivalenceError(f"{mod.rel}: 'import {a.name}' (not analysed)")
                    if a.name == PKG or a.name.startswith(PKG + "."):
                        if not a.asname or a.name not in self.modules:
                            raise EquivalenceError(f"{mod.rel}: 'import {a.name}' (not analysed)")
                        self._bind(mod, a.asname, ("module", a.name))

    # -- resolution
    def _resolve_attr(self, modname: str, attr: str, depth: int = 0) -> Set[Tuple[str, ...]]:
        mod = self.modules[modname]
        if attr in mod.units and attr not in (FRAME, MAIN):
            return {("unit", modname, attr)}
        if attr in mod.imports:
            return self._expand(mod.imports[attr], depth + 1)
        if attr in mod.assigned:
            return {("frame", modname)}  # a module-level value: the frame covers it
        raise EquivalenceError(f"{modname}.{attr} is not defined")

    def _expand(self, targets: Iterable[Tuple[str, ...]], depth: int = 0) -> Set[Tuple[str, ...]]:
        if depth > 20:
            raise EquivalenceError("import chain too deep")
        out: Set[Tuple[str, ...]] = set()
        for t in targets:
            if t[0] == "member":
                out |= self._resolve_attr(t[1], t[2], depth)
            else:
                out.add(t)
        return out

    def _resolve(self, mod: _Module, expr: ast.AST) -> Set[Tuple[str, ...]]:
        if isinstance(expr, ast.Name):
            if expr.id in mod.units and expr.id not in (FRAME, MAIN):
                return {("unit", mod.name, expr.id)}
            return self._expand(mod.imports.get(expr.id, ()))
        if isinstance(expr, ast.Attribute):
            out: Set[Tuple[str, ...]] = set()
            for t in self._resolve(mod, expr.value):
                if t[0] == "module":
                    out |= self._resolve_attr(t[1], expr.attr)
                else:
                    out.add(t)  # attribute of a unit / frame value: their sources cover it
            return out
        return set()

    def _hazards(self, mod: _Module, node: ast.AST, unit: str) -> List[str]:
        out = []
        for n in ast.walk(node):
            if isinstance(n, ast.Name) and (n.id in DYNAMIC_NAMES or n.id in DYNAMIC_ATTRS):
                out.append(f"{mod.rel}: dynamic name {n.id!r}")
            if isinstance(n, ast.Attribute) and n.attr in DYNAMIC_ATTRS:
                out.append(f"{mod.rel}: dynamic attribute {n.attr!r}")
            if isinstance(n, (ast.Import, ast.ImportFrom)):
                names = [n.module or ""] if isinstance(n, ast.ImportFrom) else []
                names += [a.name for a in n.names]
                for name in names:
                    if (
                        name.split(".")[0] in LOADER_MODULES
                        or name in DYNAMIC_NAMES
                        or name in DYNAMIC_ATTRS
                    ):
                        out.append(f"{mod.rel}: imports {name!r}")
            if (
                isinstance(n, ast.Constant)
                and isinstance(n.value, str)
                and id(n) not in mod.docstrings
                and PODS_STRING.search(n.value)
                and (mod.may_differ or (mod.rel, unit) not in PODS_STRING_ALLOWED)
            ):
                out.append(f"{mod.rel}: string names pods ({n.value[:60]!r})")
            if isinstance(n, ast.Attribute) and n.attr == "modules":
                if isinstance(n.value, ast.Name) and n.value.id == "sys":
                    out.append(f"{mod.rel}: sys.modules")
            if (
                isinstance(n, ast.Call)
                and isinstance(n.func, ast.Name)
                and n.func.id in ("getattr", "setattr", "delattr")
                and n.args
                and any(t[0] == "module" for t in self._resolve(mod, n.args[0]))
            ):
                out.append(f"{mod.rel}: {n.func.id} on a package module")
        return out

    def _string_modules(self, mod: _Module, text: str, hazards: List[str]) -> List[str]:
        """Package modules a string literal names (a subprocess may run them as ``-m``); a
        name the analysis cannot pin to one module (or a ``pods`` module) is a hazard."""
        out = []
        for match in MODULE_STRING.finditer(text):
            dotted = match.group(0).replace("/", ".")
            if dotted.endswith(".py"):
                dotted = dotted[: -len(".py")]
            parts = dotted.split(".")
            found = None
            for k in range(len(parts), 2, -1):  # longest prefix that is a module (not the root)
                if ".".join(parts[:k]) in self.modules:
                    found = ".".join(parts[:k])
                    break
            if found is None or found == f"{PKG}.pods" or found.startswith(f"{PKG}.pods."):
                hazards.append(f"{mod.rel}: string names {match.group(0)!r}")
            else:
                out.append(found)
        return out

    def reachable(self, entry_module: str, entries: Sequence[str]) -> Dict[str, str]:
        """``"<rel>::<unit>" -> sha256(source)`` of every reachable unit (frames included)."""
        if entry_module not in self.modules:
            raise EquivalenceError(f"{entry_module} not in the package")
        missing = [e for e in entries if e not in self.modules[entry_module].units]
        if missing:
            raise EquivalenceError(f"entry points missing: {missing}")
        todo: List[Tuple[str, str]] = [(entry_module, FRAME), (entry_module, MAIN)]
        todo += [(entry_module, e) for e in entries]
        seen: Set[Tuple[str, str]] = set()
        hazards: List[str] = []
        while todo:
            key = todo.pop()
            if key in seen:
                continue
            seen.add(key)
            modname, unit = key
            mod = self.modules[modname]
            if (modname, FRAME) not in seen:
                todo.append((modname, FRAME))  # module-level code runs on import
            node = mod.units[unit]
            walk = [node]
            if unit == FRAME:  # import runs every top-level def's head and every class body
                todo += [
                    (modname, u)
                    for u, n in mod.units.items()
                    if isinstance(n, ast.ClassDef) or u in MODULE_HOOKS
                ]
                walk += [h for n in mod.units.values() for h in _import_time_nodes(n)]
            for part in walk:
                hazards += self._hazards(mod, part, unit)
            for n in (n for part in walk for n in ast.walk(part)):
                if (
                    isinstance(n, ast.Constant)
                    and isinstance(n.value, str)
                    and id(n) not in mod.docstrings
                ):
                    for target in self._string_modules(mod, n.value, hazards):
                        todo += [(target, FRAME), (target, MAIN)]  # e.g. a ``-m`` subprocess
                if isinstance(n, (ast.Name, ast.Attribute)):
                    for t in self._resolve(mod, n):
                        if t[0] == "unit":
                            todo.append((t[1], t[2]))
                        else:  # a module object or a module-level value
                            todo.append((t[1], FRAME))
        for modname in sorted({m for m, _u in seen}):
            mod = self.modules[modname]
            if not mod.may_differ:
                continue  # byte-identical X..Y: its unreached defs' heads are identical too
            for u, n in mod.units.items():
                if (modname, u) in seen:
                    continue
                if getattr(n, "decorator_list", None):
                    hazards.append(f"{mod.rel}: unreached {u} is decorated (runs on import)")
                for h in _import_time_nodes(n):
                    bad = [
                        type(x).__name__
                        for x in ast.walk(h)
                        if not isinstance(x, INERT_NODES)
                        or (isinstance(x, ast.BinOp) and not isinstance(x.op, ast.BitOr))
                    ]
                    if bad:
                        hazards.append(f"{mod.rel}: unreached {u} evaluates {bad} on import")
        if hazards:
            raise EquivalenceError(f"reachable code the analysis cannot follow: {hazards}")
        return {
            f"{self.modules[m].rel}::{u}": hashlib.sha256(
                self.modules[m].sources[u].encode("utf-8")
            ).hexdigest()
            for m, u in sorted(seen)
        }


def package_files(names: Iterable[str], read: Callable[[str], bytes]) -> Dict[str, bytes]:
    return {n: read(n) for n in sorted(names) if n.startswith(PKG_DIR + "/") and n.endswith(".py")}


def reachable_hashes(files: Mapping[str, bytes]) -> Dict[str, str]:
    return Package(files).reachable(_module_name(FIDELITY), ENTRY_POINTS)


def outside_importers(files: Mapping[str, bytes]) -> List[str]:
    """``.py`` files outside the package and ``tests/`` that mention the package (fail closed:
    the reachability analysis only follows this package's own modules)."""
    return sorted(
        p
        for p, data in files.items()
        if p.endswith(".py")
        and not p.startswith(PKG_DIR + "/")
        and not p.startswith("tests/")
        and (b"frp_v4_20261007" in data)
    )


def _code_strings(path: str, data: bytes) -> List[str]:
    """Non-docstring string literals of one ``.py`` file (unparsable: the whole text)."""
    try:
        tree = ast.parse(data.decode("utf-8"), filename=path)
    except (SyntaxError, UnicodeDecodeError, ValueError):
        return [data.decode("utf-8", errors="replace")]
    docs = {
        id(n.body[0].value)
        for n in ast.walk(tree)
        if isinstance(n, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
        and n.body
        and isinstance(n.body[0], ast.Expr)
    }
    return [
        n.value
        for n in ast.walk(tree)
        if isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in docs
    ]


def data_files_named_by_code(changed: Iterable[str], files: Mapping[str, bytes]) -> List[str]:
    """Changed allowed files that are not analysed code (docs, tests, governance markdown,
    non-``.py`` pod files) but whose path or file name a string in study / ``src`` code names
    (``tests/`` and ``pods/`` excluded: neither runs inside a check). Such a file could be read
    at run time, so its change refuses (fail closed)."""
    targets = [
        n
        for n in changed
        if n != FIDELITY and not (n.startswith(f"{PKG_DIR}/pods/") and n.endswith(".py"))
    ]
    if not targets:
        return []
    strings: List[str] = []
    for path, data in files.items():
        if path.endswith(".py") and not (
            path.startswith("tests/") or path.startswith(f"{PKG_DIR}/pods/")
        ):
            strings += _code_strings(path, data)
    out = []
    for n in targets:
        parts = n.split("/")
        base = parts[-1]
        # Its parent directories too (code may glob one), from depth 2 down (``docs/research``,
        # ``research/frp_v4_20261007/governance``; a bare ``docs`` or ``tests`` is too generic).
        dirs = ["/".join(parts[:k]) for k in range(2, len(parts))]
        hit = any(n in v or v == base or v.endswith("/" + base) for v in strings) or any(
            v.rstrip("/") == d or v.rstrip("/").endswith("/" + d) for d in dirs for v in strings
        )
        if hit:
            out.append(n)
    return sorted(out)


def blob_id(data: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()  # noqa: S324 - git's id


def protected_tree_digest(blobs: Mapping[str, str]) -> str:
    """sha256 over ``path \\0 blob`` of every file outside the allowed paths."""
    h = hashlib.sha256()
    for path in sorted(blobs):
        if not path_allowed(path):
            h.update(f"{path}\0{blobs[path]}\n".encode("utf-8"))
    return h.hexdigest()


# ----------------------------------------------------------------- ratification fields
def ratification_problems(x_doc: Mapping[str, Any], y_doc: Mapping[str, Any]) -> List[str]:
    out = []
    for field in RATIFICATION_SAME_FIELDS:
        if x_doc.get(field) != y_doc.get(field):
            out.append(f"ratification field {field!r} differs")
    xp, yp = x_doc.get("package") or {}, y_doc.get("package") or {}
    if not xp or not yp:
        out.append("ratification package hashes missing")
    changed = sorted(k for k in set(xp) | set(yp) if xp.get(k) != yp.get(k))
    bad = [k for k in changed if not path_allowed(k)]
    if bad:
        out.append(f"ratified package files outside the allowed paths changed: {bad}")
    return out


def _x_ratification(intent: Mapping[str, Any], x: str) -> Dict[str, Any]:
    from research.frp_v4_20261007.ratify import ratification_path

    rec = intent.get("ratification") or {}
    if rec.get("commit") != x:
        raise EquivalenceError(f"recorded ratification is for {rec.get('commit')!r}, not {x}")
    path = ratification_path(x)
    if rec.get("path") not in (None, str(path)):
        raise EquivalenceError(f"recorded ratification path {rec.get('path')} is not {path}")
    if not path.is_file():
        raise EquivalenceError(f"ratification of {x} missing: {path}")
    sha = common.sha256_file(path)
    if sha != rec.get("sha256"):
        raise EquivalenceError("the ratification file of X changed since the check ran")
    doc = common.read_json(path)
    if doc.get("commit") != x:
        raise EquivalenceError("ratification file commit mismatch")
    return {
        "path": str(path),
        "sha256": sha,
        "commit": x,
        "fields": {f: doc.get(f) for f in RATIFICATION_SAME_FIELDS},
        "package": doc.get("package"),
    }


# ----------------------------------------------------------------- records
def certify_pair(repo: Path, x: str, y: str, branch: str = BRANCH) -> Dict[str, Any]:
    """Rule (1)-(4) for ``X`` -> ``Y`` with git (raises :class:`EquivalenceError`)."""
    x, y = _full_commit(repo, x), _full_commit(repo, y)
    if x == y:
        raise EquivalenceError("X == Y needs no equivalence")
    if not is_ancestor(repo, x, y):
        raise EquivalenceError(f"{x[:12]} is not an ancestor of {y[:12]}")
    tip = _full_commit(repo, branch)
    if not is_ancestor(repo, y, tip):
        raise EquivalenceError(f"{y[:12]} is not on {branch}")
    names = diff_names(repo, x, y)
    bad = [n for n in names if not path_allowed(n)]
    if bad:
        raise EquivalenceError(f"X..Y changes paths outside the allowed set: {bad}")
    hashes = {}
    for commit in (x, y):
        blobs = tree_files(repo, commit)
        read = git_source(repo, commit)
        py = {p: read(p) for p in blobs if p.endswith(".py")}
        importers = outside_importers(py)
        if importers:
            raise EquivalenceError(f"files outside the package import it: {importers}")
        named = data_files_named_by_code(names, py)
        if named:
            raise EquivalenceError(f"changed files that code names (may be read): {named}")
        hashes[commit] = reachable_hashes(package_files(blobs, read))
    if hashes[x] != hashes[y]:
        diff = sorted(
            k for k in set(hashes[x]) | set(hashes[y]) if hashes[x].get(k) != hashes[y].get(k)
        )
        raise EquivalenceError(f"code reachable from the checks differs X..Y: {diff}")
    return {"x": x, "y": y, "diff_names": names, "reachable_sha256": hashes[y]}


def scope_problem(snapshot: Mapping[str, Any], check: str, row: Mapping[str, Any]) -> Optional[str]:
    """G9: why a row is outside the scope (``spec.FIDELITY_ROOT`` = ``fidelity-r2``), or None."""
    root = Path(spec.FIDELITY_ROOT)
    if str(snapshot.get("root") or "") != str(root):
        return f"snapshot root {snapshot.get('root')!r} is not the G9 scope {root}"
    path = (row.get("result") or {}).get("path")
    if not path:
        return "no result file"
    try:
        Path(path).resolve().relative_to((root / check).resolve())
    except ValueError:
        return f"result {path} lies outside the G9 scope {root / check}"
    return None


def _needed(snapshot: Mapping[str, Any], y: str) -> Dict[str, Mapping[str, Any]]:
    return {
        c: row
        for c, row in (snapshot.get("checks") or {}).items()
        if row.get("status") == "ok"
        and row.get("intent")
        and (row["intent"].get("commit") or "") != y
    }


def build_certificate(
    snapshot: Mapping[str, Any],
    y_ratification: Mapping[str, Any],
    repo: Path = spec.REPO,
    branch: str = BRANCH,
) -> Dict[str, Any]:
    """The certificate for the ratified commit ``Y`` (raises if any ok check at ``X != Y``
    fails the rule: nothing partial is certified)."""
    y = y_ratification["commit"]
    if _full_commit(repo, "HEAD") != y:
        raise EquivalenceError("HEAD is not the ratified commit")
    records, problems = {}, []
    for check, row in sorted(_needed(snapshot, y).items()):
        try:
            scope = scope_problem(snapshot, check, row)
            if scope:
                raise EquivalenceError(scope)
            rec = certify_pair(repo, row["intent"]["commit"], y, branch)
            xr = _x_ratification(row["intent"], rec["x"])
            rat = ratification_problems({**xr["fields"], "package": xr["package"]}, y_ratification)
            if rat:
                raise EquivalenceError("; ".join(rat))
            result = row.get("result") or {}
            if not result.get("sha256") or not result.get("path"):
                raise EquivalenceError("no result file")
            if common.sha256_file(result["path"]) != result["sha256"]:
                raise EquivalenceError("result file changed since the snapshot")
            rec.update(
                check=check,
                result_path=result["path"],
                result_sha256=result["sha256"],
                intent_sha256=common.sha256_file(Path(result["path"]).parent / "intent.json"),
                x_ratification=xr,
            )
            records[check] = rec
        except EquivalenceError as exc:
            problems.append(f"{check}: {exc}")
    if problems:
        raise EquivalenceError("; ".join(problems))
    blobs = tree_files(repo, y)
    return {
        "schema": SCHEMA,
        "study": spec.STUDY_ID,
        "rule": RULE_DOC,
        "fidelity_run": spec.FIDELITY_RUN,
        "y": y,
        "y_ratification_sha256": y_ratification.get("sha256"),
        "reachable_sha256": reachable_hashes(package_files(blobs, git_source(repo, y))),
        "protected_tree_sha256": protected_tree_digest(blobs),
        "records": records,
    }


# ----------------------------------------------------------------- verification (any platform)
def _disk_tree_blobs(repo: Path, cloud: bool) -> Dict[str, str]:
    """``path -> blob id`` of the checkout on disk (pod: the archive manifest's files; Mac:
    ``git ls-files``)."""
    if cloud:
        manifest = Path(os.environ.get(podenv.MANIFEST_ENV) or "")
        if not manifest.name:
            raise EquivalenceError(f"cloud task without {podenv.MANIFEST_ENV}")
        names = list(json.loads(manifest.read_text(encoding="utf-8"))["files"])
    else:
        out = _git(repo, "ls-files", "-z").stdout.decode()
        names = [n for n in out.split("\0") if n]
    return {n: blob_id((Path(repo) / n).read_bytes()) for n in names}


def verify_rows(
    snapshot: Mapping[str, Any],
    ratification: Mapping[str, Any],
    repo: Path = spec.REPO,
    cert_root: Path = spec.GOVERNANCE_ROOT,
    branch: str = BRANCH,
    on_cloud: Optional[bool] = None,
) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, str]]:
    """``(accepted, refused)`` for every ok check that ran at a commit other than the ratified
    one. ``accepted[check]`` is the certificate record; ``refused[check]`` the reason."""
    y = ratification.get("commit") or ""
    needed = _needed(snapshot, y)
    if not needed:
        return {}, {}
    cloud = podenv.on_cloud() if on_cloud is None else on_cloud

    def refuse_all(why: str):
        return {}, {c: why for c in needed}

    try:
        if not y or common.git_state()["commit"] != y:
            return refuse_all("the checkout is not the ratified commit")
        path = certificate_path(y, cert_root)
        if not path.is_file():
            return refuse_all(f"no commit-equivalence certificate {path}")
        cert = common.read_json(path)
        if cert.get("schema") != SCHEMA or cert.get("y") != y:
            return refuse_all("certificate schema / commit mismatch")
        if cert.get("fidelity_run") != spec.FIDELITY_RUN:
            return refuse_all(f"certificate is not for the G9 scope {spec.FIDELITY_RUN}")
        if cert.get("y_ratification_sha256") != ratification.get("sha256"):
            return refuse_all("certificate was built under another ratification file")
        blobs = _disk_tree_blobs(repo, cloud)
        names = list(blobs)
        if protected_tree_digest(blobs) != cert.get("protected_tree_sha256"):
            return refuse_all("protected files on disk differ from the certificate")
        here = reachable_hashes(package_files(names, lambda n: (Path(repo) / n).read_bytes()))
        if here != cert.get("reachable_sha256"):
            return refuse_all("reachable check code on disk differs from the certificate")
    except (EquivalenceError, OSError, ValueError, KeyError, podenv.PlatformError) as exc:
        return refuse_all(f"certificate unverifiable: {exc}")
    accepted, refused = {}, {}
    for check, row in needed.items():
        rec = (cert.get("records") or {}).get(check)
        intent, result = row["intent"], row.get("result") or {}
        try:
            scope = scope_problem(snapshot, check, row)
            if scope:
                raise EquivalenceError(scope)
            if not rec:
                raise EquivalenceError("not in the certificate")
            if rec.get("x") != intent.get("commit") or rec.get("y") != y:
                raise EquivalenceError("certificate record is for another X / Y")
            if not result.get("sha256") or rec.get("result_sha256") != result.get("sha256"):
                raise EquivalenceError("certificate record is for another result file")
            if rec.get("result_path") != result.get("path"):
                raise EquivalenceError("certificate record is for another attempt")
            attempt = Path(result["path"]).parent
            if common.sha256_file(result["path"]) != rec["result_sha256"]:
                raise EquivalenceError("the result file changed since it was certified")
            if common.sha256_file(attempt / "intent.json") != rec.get("intent_sha256"):
                raise EquivalenceError("the intent file changed since it was certified")
            xr = rec.get("x_ratification") or {}
            if xr.get("sha256") != (intent.get("ratification") or {}).get("sha256"):
                raise EquivalenceError("certificate record is for another ratification of X")
            rat = ratification_problems(
                {**(xr.get("fields") or {}), "package": xr.get("package")}, ratification
            )
            if rat:
                raise EquivalenceError("; ".join(rat))
            bad = [n for n in rec.get("diff_names") or [] if not path_allowed(n)]
            if bad:
                raise EquivalenceError(f"recorded diff outside the allowed set: {bad}")
            if rec.get("reachable_sha256") != here:
                raise EquivalenceError("recorded reachable hashes differ from this checkout")
            if not cloud:  # the Mac has git: rebuild the record and require equality
                again = certify_pair(repo, rec["x"], y, branch)
                if again != {k: rec.get(k) for k in again}:
                    raise EquivalenceError("git rebuild differs from the certificate record")
                if _x_ratification(intent, rec["x"]) != xr:
                    raise EquivalenceError("ratification of X differs from the certificate")
            accepted[check] = {
                k: rec.get(k)
                for k in (
                    "x",
                    "y",
                    "diff_names",
                    "reachable_sha256",
                    "result_path",
                    "result_sha256",
                    "intent_sha256",
                )
            }
            accepted[check]["certificate_sha256"] = common.sha256_file(path)
        except (EquivalenceError, OSError, ValueError, KeyError) as exc:
            refused[check] = str(exc)
    return accepted, refused


# ----------------------------------------------------------------- CLI
def _inputs(arm: str):
    from research.frp_v4_20261007.fidelity import verdict_snapshot
    from research.frp_v4_20261007.ratify import load_ratification

    return verdict_snapshot(spec.FIDELITY_ROOT, arm=arm), load_ratification()


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("show", help="build the certificate for HEAD and print it (read-only)")
    write = sub.add_parser("write", help="write HEAD's certificate (create-only)")
    write.add_argument("--by", required=True)
    args = parser.parse_args(argv)
    try:
        snapshot, ratification = _inputs(spec.ARM_B4)  # B4's checks are a superset of R4's
        cert = build_certificate(snapshot, ratification)
    except Exception as exc:  # noqa: BLE001 - any failure refuses
        return common.die(f"refusing: {exc}")
    if args.command == "show":
        print(json.dumps(cert, indent=1, sort_keys=True))
        return 0
    if not str(args.by).strip():
        return common.die("--by must name who writes the certificate")
    path = certificate_path(cert["y"])
    path.parent.mkdir(parents=True, exist_ok=True)
    common.write_new_json(path, {**cert, "by": args.by, "created_utc": common.utc_now()})
    print(f"[frp-v4] commit-equivalence certificate: {path} ({len(cert['records'])} records)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
