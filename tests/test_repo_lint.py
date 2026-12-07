"""Each repository rule must fail on a broken scratch repository and pass once fixed."""

from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path

import pytest

from tools.repo_lint import rules
from tools.repo_lint.__main__ import main

REPO_ROOT = Path(__file__).resolve().parents[1]
EMPTY_BASELINE: dict = {
    "colab_direct_files": [],
    "heldout_namespace_files": [],
    "research_index_missing": [],
    "tests_users_path_counts": {},
}
ANNOTATED = "def step(x: int) -> int:\n    return x\n"


def _git(root: Path, *args: str) -> str:
    done = subprocess.run(
        ["git", "-C", str(root), *args], capture_output=True, text=True, check=True
    )
    return done.stdout.strip()


def _write(root: Path, name: str, text: str) -> None:
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _commit(root: Path, message: str) -> None:
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", message)


@pytest.fixture
def scratch(tmp_path: Path) -> Path:
    """A small clean repository with a `base` tag that satisfies every rule."""
    root = tmp_path / "repo"
    root.mkdir()
    _git(root, "init", "-q", "-b", "work")
    _git(root, "config", "user.email", "lint@example.invalid")
    _git(root, "config", "user.name", "lint")
    _git(root, "config", "commit.gpgsign", "false")
    _write(root, ".gitignore", "docs/agent_notes/\n")
    _write(root, "AGENTS.md", "Rules. See `research/game_v3/sim.py::step`.\n")
    _write(root, "CLAUDE.md", "Read [AGENTS.md](AGENTS.md).\n")
    _write(root, "research/INDEX.md", "| `game_v3` | the game |\n")
    _write(root, "research/game_v3/sim.py", ANNOTATED)
    _write(root, "docs/research/intent.md", "registered intent\n")
    bound = hashlib.sha256(b"registered intent\n").hexdigest()
    _write(root, "docs/research/receipt.json", f'{{"intent_sha256": "{bound}"}}\n')
    _write(root, "docs/free.md", "not bound\n")
    _write(root, "tests/fixtures/golden.json", "{}\n")
    _write(root, "tests/test_ok.py", "def test_ok() -> None:\n    assert True\n")
    _commit(root, "base")
    _git(root, "tag", "base")
    return root


def _rules_hit(root: Path, **kwargs: object) -> set[str]:
    kwargs.setdefault("base", "base")
    kwargs.setdefault("baseline", EMPTY_BASELINE)
    return {finding.rule for finding in rules.run(root, **kwargs)}  # type: ignore[arg-type]


def test_clean_scratch_repository_passes(scratch: Path) -> None:
    assert rules.run(scratch, base="base", baseline=EMPTY_BASELINE) == []


def test_hash_bound_file_cannot_be_edited_deleted_or_moved(scratch: Path) -> None:
    _write(scratch, "docs/free.md", "edited\n")
    assert _rules_hit(scratch) == set()  # an unbound file may change

    _write(scratch, "docs/research/intent.md", "registered intent, tidied\n")
    assert _rules_hit(scratch) == {"hash-bound"}  # uncommitted edit is caught
    _commit(scratch, "tidy the intent")
    assert _rules_hit(scratch) == {"hash-bound"}  # and so is a committed one

    _git(scratch, "reset", "-q", "--hard", "base")
    _git(scratch, "mv", "docs/research/intent.md", "docs/research/intent_old.md")
    assert _rules_hit(scratch) == {"hash-bound"}

    _git(scratch, "reset", "-q", "--hard", "base")
    _write(scratch, "docs/research/intent.status.md", "sibling status note\n")
    assert _rules_hit(scratch) == set()  # the allowed way to amend a bound doc


def test_frozen_path_needs_a_trailer_with_a_reason(scratch: Path) -> None:
    _write(scratch, "tests/fixtures/new.json", "{}\n")
    assert _rules_hit(scratch) == set()  # adding a fixture is fine

    _write(scratch, "tests/fixtures/golden.json", '{"changed": true}\n')
    assert _rules_hit(scratch) == {"frozen-path"}
    assert _rules_hit(scratch, allow_frozen=["tests/fixtures/golden.json"]) == set()

    _commit(scratch, "regenerate\n\nFrozen-Path-OK: tests/fixtures/golden.json")
    assert _rules_hit(scratch) == {"frozen-path"}  # a trailer without a reason does not count
    _git(
        scratch,
        "commit",
        "-q",
        "--amend",
        "-m",
        "regenerate\n\nFrozen-Path-OK: " "tests/fixtures/golden.json schema v2 reviewed",
    )
    assert _rules_hit(scratch) == set()


def test_private_notes_and_handbook_paths_stay_out(scratch: Path) -> None:
    _write(scratch, "docs/agent_notes/today.md", "local only\n")
    _git(scratch, "add", "-f", "docs/agent_notes/today.md")
    assert _rules_hit(scratch) == {"private-paths"}
    _git(scratch, "rm", "-q", "-f", "--cached", "docs/agent_notes/today.md")
    assert _rules_hit(scratch) == set()

    _write(scratch, "docs/free.md", "see ~/" + rules.PRIVATE_NEEDLES[0] + "/handbook\n")
    assert _rules_hit(scratch) == {"private-paths"}
    _write(scratch, "docs/free.md", "not bound\n")

    _write(scratch, ".gitignore", "")
    assert _rules_hit(scratch) == {"private-paths"}


def test_scripts_do_not_drive_the_colab_cli(scratch: Path) -> None:
    _write(scratch, "research/game_v3/run.sh", "# never colab new here\necho ok\n")
    _git(scratch, "add", "-A")
    assert _rules_hit(scratch) == set()

    _write(scratch, "research/game_v3/run.sh", "colab new -s job --gpu L4\n")
    assert _rules_hit(scratch) == {"colab-direct"}
    _write(scratch, "research/game_v3/run.sh", "echo ok\n")

    _write(
        scratch,
        "research/game_v3/launch.py",
        'import subprocess\n\n\ndef go() -> None:\n    subprocess.run(["colab", "exec", "x"])\n',
    )
    _git(scratch, "add", "-A")
    assert _rules_hit(scratch) == {"colab-direct"}
    baseline = {**EMPTY_BASELINE, "colab_direct_files": ["research/game_v3/launch.py"]}
    assert _rules_hit(scratch, baseline=baseline) == set()


def test_heldout_namespace_only_in_listed_guards(scratch: Path) -> None:
    text = f'SEED_NAMESPACE = "{rules.HELD_OUT_NAMESPACES[0]}"\n'
    _write(scratch, "research/game_v3/train_seeds.py", text)
    _git(scratch, "add", "-A")
    assert _rules_hit(scratch) == {"heldout-namespace"}
    baseline = {**EMPTY_BASELINE, "heldout_namespace_files": ["research/game_v3/train_seeds.py"]}
    assert _rules_hit(scratch, baseline=baseline) == set()


def test_tests_may_not_add_mac_absolute_paths(scratch: Path) -> None:
    body = 'def test_ok() -> None:\n    assert open("/Users/someone/ckpt.pt")\n'
    _write(scratch, "tests/test_ok.py", body)
    assert _rules_hit(scratch) == {"hermetic-tests"}
    baseline = {**EMPTY_BASELINE, "tests_users_path_counts": {"tests/test_ok.py": 1}}
    assert _rules_hit(scratch, baseline=baseline) == set()
    _write(scratch, "tests/test_ok.py", body + body.replace("test_ok", "test_two"))
    assert _rules_hit(scratch, baseline=baseline) == {"hermetic-tests"}  # count is a ceiling


def test_instruction_files_have_a_byte_budget(scratch: Path) -> None:
    _write(scratch, "AGENTS.md", "x" * (rules.AGENTS_MAX_BYTES + 1))
    assert _rules_hit(scratch) == {"agents-size"}
    _write(scratch, "AGENTS.md", "x" * rules.AGENTS_MAX_BYTES)
    assert _rules_hit(scratch) == set()
    _write(scratch, "CLAUDE.md", "x" * (rules.CLAUDE_MAX_BYTES + 1))
    assert _rules_hit(scratch) == {"agents-size"}


@pytest.mark.parametrize(
    "text",
    [
        "See [gone](docs/gone.md).\n",
        "Edit `research/game_v3/gone.py` first.\n",
        "Caps live in `research/game_v3/sim.py::NO_SUCH_SYMBOL`.\n",
    ],
)
def test_agents_file_cannot_cite_missing_paths_or_symbols(scratch: Path, text: str) -> None:
    _write(scratch, "AGENTS.md", text)
    assert _rules_hit(scratch) == {"doc-links"}


def test_agents_file_may_cite_real_paths_symbols_and_outside_links(scratch: Path) -> None:
    _write(
        scratch,
        "AGENTS.md",
        "Run `research/game_v3/sim.py::step` (`research/game_v3/sim.py:1`), see "
        "[free](docs/free.md#top), [artifacts](../elsewhere/INDEX.md), "
        "`research/*/README.md` and [site](https://example.invalid).\n",
    )
    assert _rules_hit(scratch) == set()


def test_every_research_package_is_indexed(scratch: Path) -> None:
    _write(scratch, "research/new_idea/README.md", "new\n")
    _git(scratch, "add", "-A")
    assert _rules_hit(scratch) == {"research-index"}
    _write(scratch, "research/INDEX.md", "| `game_v3` | the game |\n| `new_idea` | new |\n")
    assert _rules_hit(scratch) == set()


def test_live_packages_need_full_type_hints(scratch: Path) -> None:
    _write(scratch, "research/game_v3/sim.py", "def step(x):\n    return x\n")
    assert _rules_hit(scratch) == {"type-hints"}
    _write(scratch, "research/game_v3/sim.py", "def step(x: int):\n    return x\n")
    assert _rules_hit(scratch) == {"type-hints"}
    _write(scratch, "research/game_v3/sim.py", ANNOTATED)
    _write(scratch, "research/other/sim.py", "def step(x):\n    return x\n")
    _write(scratch, "research/INDEX.md", "| `game_v3` | `other` |\n")
    _git(scratch, "add", "-A")
    assert _rules_hit(scratch) == set()  # only the live packages are held to this


def test_command_line_exit_codes(scratch: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["--root", str(scratch), "--base", "base"]) == 0
    _write(scratch, "docs/research/intent.md", "changed\n")
    assert main(["--root", str(scratch), "--base", "base"]) == 1
    assert "hash-bound: docs/research/intent.md" in capsys.readouterr().out
    assert main(["--root", str(scratch), "--base", "none"]) == 0  # diff rules skipped
    assert main(["--root", str(scratch), "--base", "no-such-ref"]) == 1


def test_default_base_works_without_a_local_main(
    scratch: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # No `main` and no remote (the scratch branch is `work`): compare with HEAD, say so.
    assert main(["--root", str(scratch)]) == 0
    assert "comparing with HEAD" in capsys.readouterr().err
    _write(scratch, "docs/research/intent.md", "changed\n")
    assert main(["--root", str(scratch)]) == 1  # uncommitted edits are still checked
    _git(scratch, "checkout", "--", "docs/research/intent.md")

    # A detached clone whose only `main` is the remote one: compare with origin/main,
    # which also covers commits made in the clone.
    _git(scratch, "branch", "main")
    clone = tmp_path / "clone"
    _git(tmp_path, "clone", "-q", str(scratch), str(clone))
    for key, value in (("user.email", "lint@example.invalid"), ("user.name", "lint")):
        _git(clone, "config", key, value)
    _git(clone, "checkout", "-q", "--detach", "origin/main")
    for branch in _git(clone, "branch", "--format=%(refname:short)").splitlines():
        if not branch.startswith("("):
            _git(clone, "branch", "-q", "-D", branch)
    assert _git(clone, "branch", "--list", "main") == ""
    capsys.readouterr()
    assert main(["--root", str(clone)]) == 0
    assert "comparing with origin/main" in capsys.readouterr().err
    _write(clone, "docs/research/intent.md", "changed\n")
    _commit(clone, "edit a bound file")
    assert main(["--root", str(clone)]) == 1
    assert "hash-bound: docs/research/intent.md" in capsys.readouterr().out

    # With a local `main` there is no notice, and a named base that is missing still fails.
    assert main(["--root", str(scratch)]) == 0
    assert capsys.readouterr().err == ""
    assert main(["--root", str(scratch), "--base", "no-such-ref"]) == 1


def test_this_repository_satisfies_the_static_rules() -> None:
    static = [name for name in rules.RULES if name not in rules.DIFF_RULES]
    findings = rules.run(REPO_ROOT, base=None, rules=static)
    assert [finding.render() for finding in findings] == []
