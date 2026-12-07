"""Repository rules that used to be prose in AGENTS.md and the implementer checklist.

Run ``python -m tools.repo_lint`` from the repository root. Each rule returns
``Finding`` rows; the command exits 1 when any rule reports one. Only the standard
library and the ``git`` binary are used, so the check runs anywhere in seconds.

Rules that compare against a base commit (``hash-bound``, ``frozen-path``) look at
every file modified, deleted or renamed between the merge base of ``--base`` and
the working tree, so they cover both committed and uncommitted edits.
"""

from __future__ import annotations

import ast
import fnmatch
import hashlib
import json
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Optional, Sequence

BASELINE_PATH = Path(__file__).with_name("baseline.json")

# agy truncates AGENTS.md at 24,000 bytes; the project budget is far below that so
# the file stays a list of judgment rules rather than a copy of code or status.
AGENTS_MAX_BYTES = 10_000
CLAUDE_MAX_BYTES = 600

# Files an edit may not modify, delete or rename without an explicit, reviewed
# statement in a commit message ("Frozen-Path-OK: <glob> <reason>").
FROZEN_GLOBS = (
    "docs/experiments/*",
    "tests/fixtures/*",
    "saved_snakes/*",
    "src/evaluation/safety_veto*.py",
    "src/evaluation/strict_promotion.py",
    "src/scripts/tournament_eval.py",
    "research/watch_replay/engine.py",
    "research/watch_replay/run.py",
    "research/watch6_l1_confirm/*",
    "research/colab_cli/*",
    "tools/ops/*",
)
FROZEN_TRAILER = "Frozen-Path-OK:"

# Held-out, sealed or contaminated seed namespaces. They may be named only in
# seed-disjointness guards; the files that do so today are listed in the baseline.
HELD_OUT_NAMESPACES = (
    "t34-gpu-sitl-selectivity-20261109-v1",
    "t34-gpu-sitl-screen-20261109-v1",
    "t34-openstop-gate-20261104-v1",
    "t34-hero-probe-20261103-v1",
)

# Local-only material that must never reach the public repository.
PRIVATE_TRACKED_PREFIXES = ("docs/agent_notes/",)
PRIVATE_NEEDLES = ("." + "gimpshop" + "-tools",)
REQUIRED_GITIGNORE_LINES = ("docs/agent_notes/",)

COLAB_SUBCOMMANDS = "new|stop|exec|upload|download|auth|drivemount"
COLAB_SHELL_RE = re.compile(rf"(?:^|[^A-Za-z0-9_./-])colab\s+(?:{COLAB_SUBCOMMANDS})\b")
COLAB_ARGV_RE = re.compile(rf"""["']colab["']\s*,\s*["'](?:{COLAB_SUBCOMMANDS})["']""")
COLAB_ALLOWED_PREFIXES = ("research/colab_cli/", "tools/ops/", "tests/", "tools/repo_lint/")

# Documents whose relative Markdown links must resolve.
LINK_CHECKED_DOCS = (
    "AGENTS.md",
    "CLAUDE.md",
    "docs/IMPLEMENTER_CHECKLIST.md",
    "docs/README.md",
    "docs/INDEX.md",
    "docs/STATUS.md",
    "research/INDEX.md",
)
# Documents whose backticked repository paths and ``path::SYMBOL`` references must
# also resolve, so a rule can cite code instead of copying its values.
PATH_CHECKED_DOCS = ("AGENTS.md", "CLAUDE.md", "docs/IMPLEMENTER_CHECKLIST.md")

# Live packages where every function signature must be fully annotated.
TYPED_PACKAGES = ("research/game_v3", "research/v3_ppo")

EMPTY_SHA256 = hashlib.sha256(b"").hexdigest()
HEX64_RE = re.compile(r"(?<![0-9a-fA-F])[0-9a-fA-F]{64}(?![0-9a-fA-F])")
MD_LINK_RE = re.compile(r"\[[^\]]*\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")
BACKTICK_RE = re.compile(r"`([^`\n]+)`")


@dataclass(frozen=True)
class Finding:
    """One broken rule at one place."""

    rule: str
    path: str
    message: str

    def render(self) -> str:
        return f"{self.rule}: {self.path}: {self.message}"


@dataclass(frozen=True)
class Context:
    """Inputs shared by every rule."""

    root: Path
    base: Optional[str]
    baseline: dict
    allow_frozen: tuple[str, ...] = ()


def git(root: Path, *args: str, check: bool = True) -> bytes:
    """Run git in ``root`` and return stdout bytes."""
    result = subprocess.run(["git", "-C", str(root), *args], capture_output=True, check=False)
    if check and result.returncode != 0:
        raise RuntimeError(
            f"git {' '.join(args)} failed: {result.stderr.decode(errors='replace').strip()}"
        )
    return result.stdout


def tracked_files(root: Path) -> list[str]:
    """Tracked paths, plus new files not yet added, that exist in the working tree."""
    listing = git(root, "ls-files", "-z", "--cached", "--others", "--exclude-standard")
    names = sorted(set(listing.decode().split("\0")))
    return [name for name in names if name and (root / name).is_file()]


def load_baseline(path: Path = BASELINE_PATH) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def merge_base(root: Path, base: str) -> Optional[str]:
    out = git(root, "merge-base", base, "HEAD", check=False).decode().strip()
    return out or None


DEFAULT_BASES = ("main", "origin/main")


def resolve_default_base(root: Path) -> tuple[Optional[str], Optional[str]]:
    """Pick the comparison commit when the caller named none: ``(commit, notice)``.

    A fresh or detached clone often has no local ``main``. Try ``main``, then
    ``origin/main``, then ``HEAD`` itself (only uncommitted edits are compared).
    ``notice`` is None when ``main`` was used, and says what was used otherwise.
    A repository without any commit gives ``(None, notice)``.
    """
    for name in DEFAULT_BASES:
        commit = merge_base(root, name)
        if commit:
            notice = None if name == DEFAULT_BASES[0] else f"no local 'main'; comparing with {name}"
            return commit, notice
    head = git(root, "rev-parse", "--verify", "--quiet", "HEAD", check=False).decode().strip()
    tried = ", ".join(DEFAULT_BASES)
    if head:
        return head, (
            f"none of {tried} found; comparing with HEAD, so only uncommitted edits are "
            "checked by the diff rules (pass --base <commit> to check commits too)"
        )
    return None, f"none of {tried} found and no commit yet; the diff rules are skipped"


def changed_existing_files(root: Path, base: str) -> list[str]:
    """Paths that existed at ``base`` and are modified, deleted or renamed since."""
    raw = git(root, "diff", "--name-status", "-z", "--diff-filter=MDRT", base).decode()
    parts = [part for part in raw.split("\0") if part]
    paths: list[str] = []
    index = 0
    while index < len(parts):
        status = parts[index]
        if status.startswith("R"):
            paths.append(parts[index + 1])  # the path that existed at base
            index += 3
        else:
            paths.append(parts[index + 1])
            index += 2
    return paths


def _read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


# --------------------------------------------------------------------------- rules


def rule_hash_bound(ctx: Context) -> list[Finding]:
    """Never edit a file whose content sha256 is recorded anywhere in the repo."""
    if ctx.base is None:
        return []
    changed = changed_existing_files(ctx.root, ctx.base)
    if not changed:
        return []
    recorded = {
        match.lower()
        for match in HEX64_RE.findall(
            git(ctx.root, "grep", "-I", "-h", "-o", "-E", "[0-9a-fA-F]{64}", check=False).decode(
                errors="replace"
            )
        )
    }
    recorded.discard(EMPTY_SHA256)
    findings = []
    for path in changed:
        old = git(ctx.root, "show", f"{ctx.base}:{path}", check=False)
        digest = hashlib.sha256(old).hexdigest()
        if digest in recorded:
            where = git(ctx.root, "grep", "-I", "-l", "-i", digest, check=False).decode()
            first = ", ".join(where.split("\n")[:3]).strip(", ")
            findings.append(
                Finding(
                    "hash-bound",
                    path,
                    f"content sha256 {digest[:12]}… is recorded in {first}; "
                    "add a sibling erratum or status file instead of editing",
                )
            )
    return findings


def _frozen_overrides(ctx: Context) -> tuple[str, ...]:
    globs = list(ctx.allow_frozen)
    if ctx.base is not None:
        log = git(ctx.root, "log", "--format=%B", f"{ctx.base}..HEAD", check=False).decode()
        for line in log.splitlines():
            if line.strip().startswith(FROZEN_TRAILER):
                rest = line.strip()[len(FROZEN_TRAILER) :].split()
                if len(rest) >= 2:  # a glob and at least one word of reason
                    globs.append(rest[0])
    return tuple(globs)


def rule_frozen_path(ctx: Context) -> list[Finding]:
    """Frozen paths change only with a stated, reviewed reason."""
    if ctx.base is None:
        return []
    overrides = _frozen_overrides(ctx)
    findings = []
    for path in changed_existing_files(ctx.root, ctx.base):
        frozen = next((g for g in FROZEN_GLOBS if fnmatch.fnmatchcase(path, g)), None)
        if frozen is None or any(fnmatch.fnmatchcase(path, g) for g in overrides):
            continue
        findings.append(
            Finding(
                "frozen-path",
                path,
                f"matches frozen path {frozen}; if this edit is in scope and reviewed, add "
                f"'{FROZEN_TRAILER} <glob> <reason>' to a commit message",
            )
        )
    return findings


def rule_private_paths(ctx: Context) -> list[Finding]:
    """Local-only notes and private handbook text never enter the public repo."""
    findings = []
    for name in tracked_files(ctx.root):
        if name.startswith(PRIVATE_TRACKED_PREFIXES):
            findings.append(Finding("private-paths", name, "local-only path is tracked"))
    for needle in PRIVATE_NEEDLES:
        hits = git(ctx.root, "grep", "-I", "-l", "-F", needle, check=False).decode()
        for name in filter(None, hits.split("\n")):
            findings.append(
                Finding("private-paths", name, "mentions a private local handbook path")
            )
    ignore = ctx.root / ".gitignore"
    lines = _read_text(ignore).splitlines() if ignore.is_file() else []
    for required in REQUIRED_GITIGNORE_LINES:
        if required not in lines:
            findings.append(Finding("private-paths", ".gitignore", f"must ignore {required}"))
    return findings


def rule_colab_direct(ctx: Context) -> list[Finding]:
    """No committed script drives the colab CLI itself (tools/ops/dispatch.sh does).

    Narrow by design: it catches a shell line that runs ``colab <subcommand>`` and a
    Python argv literal ``["colab", "<subcommand>", ...]``. It cannot see commands an
    agent types into a terminal, so the rule also stays in AGENTS.md.
    """
    allowed = set(ctx.baseline.get("colab_direct_files", []))
    findings = []
    for name in tracked_files(ctx.root):
        if not name.endswith((".py", ".sh")) or name.startswith(COLAB_ALLOWED_PREFIXES):
            continue
        if name in allowed:
            continue
        shell = name.endswith(".sh")
        for number, line in enumerate(_read_text(ctx.root / name).splitlines(), 1):
            if shell:
                code = line.split("#", 1)[0]
                hit = COLAB_SHELL_RE.search(code) and not re.match(r"\s*echo\b", code)
            else:
                hit = COLAB_ARGV_RE.search(line)
            if hit:
                findings.append(
                    Finding(
                        "colab-direct",
                        f"{name}:{number}",
                        "calls the colab CLI directly; dispatch through tools/ops/dispatch.sh",
                    )
                )
    return findings


def rule_heldout_namespace(ctx: Context) -> list[Finding]:
    """Held-out seed namespaces are named only in the known disjointness guards."""
    allowed = set(ctx.baseline.get("heldout_namespace_files", []))
    findings = []
    for name in tracked_files(ctx.root):
        if not name.endswith((".py", ".sh")) or name in allowed:
            continue
        if name.startswith("tools/repo_lint/") or name == "tests/test_repo_lint.py":
            continue
        text = _read_text(ctx.root / name)
        for namespace in HELD_OUT_NAMESPACES:
            if namespace in text:
                findings.append(
                    Finding(
                        "heldout-namespace",
                        name,
                        f"names held-out namespace {namespace}; only seed-disjointness guards "
                        "listed in tools/repo_lint/baseline.json may",
                    )
                )
    return findings


def rule_hermetic_tests(ctx: Context) -> list[Finding]:
    """Tests do not depend on this Mac's absolute paths (existing uses are capped)."""
    allowed: dict[str, int] = ctx.baseline.get("tests_users_path_counts", {})
    findings = []
    for name in tracked_files(ctx.root):
        if not name.endswith(".py"):
            continue
        if not name.startswith(("tests/", "tools/sandbox/tests/")):
            continue
        if name == "tests/test_repo_lint.py":
            continue
        count = _read_text(ctx.root / name).count("/Users/")
        if count > allowed.get(name, 0):
            findings.append(
                Finding(
                    "hermetic-tests",
                    name,
                    f"{count} '/Users/' literal(s), baseline allows {allowed.get(name, 0)}; "
                    "use tmp_path/monkeypatch or skipif on optional local artifacts",
                )
            )
    return findings


def rule_agents_size(ctx: Context) -> list[Finding]:
    """The always-loaded instruction files stay small."""
    findings = []
    for name, limit in (("AGENTS.md", AGENTS_MAX_BYTES), ("CLAUDE.md", CLAUDE_MAX_BYTES)):
        path = ctx.root / name
        if not path.is_file():
            findings.append(Finding("agents-size", name, "file is missing"))
            continue
        size = path.stat().st_size
        if size > limit:
            findings.append(
                Finding(
                    "agents-size",
                    name,
                    f"{size} bytes exceeds the {limit}-byte budget; move facts into code, "
                    "tests or docs/STATUS.md instead of adding prose",
                )
            )
    return findings


def _looks_like_repo_path(token: str, top_level: set[str]) -> bool:
    if any(ch in token for ch in " *{}<>|$~=,;()[]\"'") or token.startswith(("-", "/", ".")):
        return False
    if token.endswith("/") and token.rstrip("/") in top_level:
        return True
    if "/" not in token:
        return False
    return token.split("/", 1)[0] in top_level


def _symbol_defined(text: str, symbol: str) -> bool:
    name = re.escape(symbol.split(".")[-1])
    pattern = rf"^\s*(?:(?:async\s+)?def|class)\s+{name}\b|^\s*{name}\s*(?::[^=\n]+)?="
    return re.search(pattern, text, re.MULTILINE) is not None


def rule_doc_links(ctx: Context) -> list[Finding]:
    """Agent-facing docs only point at files and symbols that exist."""
    top_level = {name.split("/", 1)[0] for name in tracked_files(ctx.root) if "/" in name}
    findings = []
    for doc in LINK_CHECKED_DOCS:
        doc_path = ctx.root / doc
        if not doc_path.is_file():
            continue
        text = _read_text(doc_path)
        for target in MD_LINK_RE.findall(text):
            if re.match(r"[a-zA-Z][a-zA-Z0-9+.-]*:", target) or target.startswith("#"):
                continue
            resolved = (doc_path.parent / target.split("#", 1)[0]).resolve()
            try:
                resolved.relative_to(ctx.root.resolve())
            except ValueError:
                continue  # points outside the repository (artifacts tree)
            if not resolved.exists():
                findings.append(Finding("doc-links", doc, f"broken link: {target}"))
        if doc not in PATH_CHECKED_DOCS:
            continue
        for token in BACKTICK_RE.findall(text):
            path_part, _, symbol = token.partition("::")
            path_part = re.sub(r":\d+(?:-\d+)?$", "", path_part)
            if not _looks_like_repo_path(path_part, top_level):
                continue
            target_path = ctx.root / path_part
            if not target_path.exists():
                findings.append(Finding("doc-links", doc, f"path does not exist: `{token}`"))
            elif symbol and not _symbol_defined(_read_text(target_path), symbol):
                findings.append(Finding("doc-links", doc, f"symbol not defined in file: `{token}`"))
    return findings


def rule_research_index(ctx: Context) -> list[Finding]:
    """research/INDEX.md names every package directory under research/."""
    index_path = ctx.root / "research/INDEX.md"
    if not index_path.is_file():
        return []
    text = _read_text(index_path)
    known_missing = set(ctx.baseline.get("research_index_missing", []))
    packages = sorted(
        {
            name.split("/")[1]
            for name in tracked_files(ctx.root)
            if name.startswith("research/") and name.count("/") >= 2
        }
    )
    findings = []
    for package in packages:
        if package in known_missing:
            continue
        if not re.search(rf"(?<![A-Za-z0-9_]){re.escape(package)}(?![A-Za-z0-9_])", text):
            findings.append(
                Finding(
                    "research-index",
                    f"research/{package}",
                    "package has no entry in research/INDEX.md",
                )
            )
    return findings


def rule_type_hints(ctx: Context) -> list[Finding]:
    """Live packages annotate every function parameter and return value."""
    findings = []
    for name in tracked_files(ctx.root):
        if not name.endswith(".py") or not name.startswith(tuple(p + "/" for p in TYPED_PACKAGES)):
            continue
        try:
            tree = ast.parse(_read_text(ctx.root / name))
        except SyntaxError as error:
            findings.append(Finding("type-hints", name, f"does not parse: {error.msg}"))
            continue
        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            args = node.args
            named = [*args.posonlyargs, *args.args, *args.kwonlyargs]
            extra = [arg for arg in (args.vararg, args.kwarg) if arg is not None]
            missing = [
                arg.arg
                for arg in [*named, *extra]
                if arg.annotation is None and arg.arg not in ("self", "cls")
            ]
            if missing or node.returns is None:
                what = ", ".join(missing) if missing else "return value"
                findings.append(
                    Finding(
                        "type-hints",
                        f"{name}:{node.lineno}",
                        f"{node.name}() is missing a type hint for {what}",
                    )
                )
    return findings


RULES: dict[str, Callable[[Context], list[Finding]]] = {
    "hash-bound": rule_hash_bound,
    "frozen-path": rule_frozen_path,
    "private-paths": rule_private_paths,
    "colab-direct": rule_colab_direct,
    "heldout-namespace": rule_heldout_namespace,
    "hermetic-tests": rule_hermetic_tests,
    "agents-size": rule_agents_size,
    "doc-links": rule_doc_links,
    "research-index": rule_research_index,
    "type-hints": rule_type_hints,
}
DIFF_RULES = ("hash-bound", "frozen-path")


def run(
    root: Path,
    *,
    base: Optional[str] = "main",
    rules: Optional[Sequence[str]] = None,
    baseline: Optional[dict] = None,
    allow_frozen: Iterable[str] = (),
) -> list[Finding]:
    """Run the selected rules (all by default) and return every finding."""
    root = Path(root)
    resolved_base = merge_base(root, base) if base else None
    ctx = Context(
        root=root,
        base=resolved_base,
        baseline=load_baseline() if baseline is None else baseline,
        allow_frozen=tuple(allow_frozen),
    )
    selected = list(RULES) if rules is None else list(rules)
    findings: list[Finding] = []
    for name in selected:
        if name in DIFF_RULES and base and resolved_base is None:
            findings.append(
                Finding(name, ".", f"cannot find a merge base with {base!r}; fetch it first")
            )
            continue
        findings.extend(RULES[name](ctx))
    return findings
