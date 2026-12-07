"""Command line for the repository rules: ``python -m tools.repo_lint``."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from tools.repo_lint.rules import DIFF_RULES, RULES, resolve_default_base, run


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m tools.repo_lint",
        description="Check the repository rules that agents must follow.",
    )
    parser.add_argument(
        "--base",
        default=None,
        help="commit or branch the change is compared against (default: main, then "
        "origin/main, then HEAD with a notice); 'none' skips the rules that need one: "
        + ", ".join(DIFF_RULES),
    )
    parser.add_argument(
        "--rule", action="append", choices=sorted(RULES), help="run only this rule (repeatable)"
    )
    parser.add_argument(
        "--allow-frozen",
        action="append",
        default=[],
        metavar="GLOB",
        help="local stand-in for a 'Frozen-Path-OK: GLOB reason' commit trailer",
    )
    parser.add_argument("--root", default=".", help="repository root (default: current directory)")
    args = parser.parse_args(argv)

    if args.base is None:
        base, notice = resolve_default_base(Path(args.root))
        if notice:
            print(f"repo_lint: note: {notice}", file=sys.stderr)
    else:
        base = None if args.base.lower() == "none" else args.base
    rules = args.rule
    if base is None and rules is None:
        rules = [name for name in RULES if name not in DIFF_RULES]
    findings = run(Path(args.root), base=base, rules=rules, allow_frozen=args.allow_frozen)
    for finding in findings:
        print(finding.render())
    checked = ", ".join(rules or RULES)
    if findings:
        print(f"repo_lint: {len(findings)} finding(s) [{checked}]", file=sys.stderr)
        return 1
    print(f"repo_lint: OK [{checked}]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
