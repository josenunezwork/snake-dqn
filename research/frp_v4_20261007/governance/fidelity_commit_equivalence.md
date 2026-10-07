# G6 -- fidelity commit-equivalence rule

Decided by the research loop owner (with the user's standing decision authority) on 2026-10-07,
before any FRP-v4 training. The rule is prospective: it governs how `train_driver` reads fidelity
results from now on. It does not reinterpret any result that has already been used.

## Context

Pod-runner infrastructure fixes landed partway through the fidelity stage:

| Commit | Checks it ran |
| --- | --- |
| `d2c3dcc7` | f1, f3, f4, f5, f6 and b4cap, all ok. Hazard's first attempt also ran here and failed. |
| `cc91be22` | f2, ok. |
| next ratified commit | hazard `--recovery` |

The fixes between these commits:

- `cc91be2` added the pinned TensorBoard overlay to the pod runtime (`pods/task_agent.py`).
- `fe070a2` made fidelity stages resumable (`pods/` plus `fidelity.next_run_mode`).

`fidelity.fidelity_problems` required every ok check to have run at the ratified commit, so
training would refuse.

## Rule

A fidelity check result produced at commit **X** counts at the ratified commit **Y** if and only
if all of the following hold:

1. **Ancestry.** X is an ancestor of Y, and Y is on `refs/heads/frp-v4`.
2. **Paths.** `git diff --name-only --no-renames X Y` touches only these paths:
   - anything under `research/frp_v4_20261007/pods/`, `tests/` or `docs/`;
   - `research/frp_v4_20261007/fidelity.py`;
   - `research/frp_v4_20261007/governance/*.md`, direct children only. This is markdown that no
     code reads, and a test pins that. It was added so that recording this decision does not
     itself break the rule.

   An allowed file that is not analysed code is refused if any study or `src` code names it,
   because that code might read it at run time. This covers files under `docs/` and `tests/`,
   the governance markdown, and non-`.py` files under `pods/`. "Names it" means a non-docstring
   string literal in a `.py` file outside `tests/` and `pods/`, checked at both X and Y, that
   contains the file's path, equals or ends with its file name, or names one of its parent
   directories at depth two or more (code may glob a directory).
3. **Reachable code.** Any change to `fidelity.py` between X and Y is limited to helpers that do
   not execute inside a check. This is enforced mechanically with an AST pass over every module
   of `research.frp_v4_20261007`, at X and at Y:
   - *Roots.* The entry points are `run_f1` through `run_f6`, `run_hazard`, `run_b4cap`,
     `verdict` and `main` (every check runs through the CLI). Also included are `fidelity.py`'s
     module-level code and its `__main__` block.
   - *Edges.* An edge is any name or attribute reference that resolves to a top-level function or
     class of a package module. Resolution follows this module's own definitions,
     `from research.frp_v4_20261007[.m] import x [as y]` (at any scope) and `alias.attr` chains
     through package-module aliases. Referencing a module, or one of its module-level values,
     reaches that module's module-level code. A string literal (not a docstring) that names a
     package module reaches that module's module-level code and its `__main__` block, as a
     `-m` subprocess would.
   - *Import time.* When a module is reached, so is everything that runs when it is imported:
     - its module-level code;
     - every top-level class (the whole class body), and the module's own `__getattr__` and
       `__dir__` hooks (PEP 562);
     - the decorators, default values and annotations of every top-level function. These are
       walked for edges.

     A top-level function that no check reaches may still be added or changed in `fidelity.py`
     or `pods/`. But it must have no decorators, and its defaults and annotations must be inert:
     only constants, names, attributes, subscripts, tuples, lists, unary minus and `|`.
   - *Units.* Each top-level function or class is one unit, hashed from its first decorator to
     its last line. Each module's module-level code is one unit, including its `__main__` blocks,
     and is hashed whole. So a change to a constant, an import or a guard refuses.
   - *Fail closed.* The rule refuses when:
     - a reachable unit uses dynamic lookups:
       - `globals`, `locals`, `vars`, `eval`, `exec`, `compile`, `__import__`, `sys.modules`;
       - `importlib`, `runpy`, `pkgutil` or `imp`, imported or named;
       - `import_module`, `run_module`, `run_path`, `spec_from_file_location`,
         `module_from_spec`, `exec_module`, `attrgetter` or `methodcaller`;
       - `get`/`set`/`delattr` on a package module;
     - a string names a `pods` module or a name that cannot be resolved;
     - a reachable string has a `pods` path component. Two reviewed protected sites are exempt:
       `spec`'s artifact directory and `common.package_hashes`, which only hashes the pods
       sources;
     - there is a relative import or a star import. Also refused: an unaliased
       `import research.<anything>` (it binds `research`, and attribute chains through that
       name are not followed), and an import of a prefix of the package
       (`from research import frp_v4_20261007`);
     - a top-level name is defined twice, or module-level code rebinds a top-level function;
     - a `.py` file outside the package and `tests/` mentions the package.
   - *Comparison.* The map `"<path>::<unit>" -> sha256` must be identical at X and Y. The same
     map is recorded per result.
4. **Everything else unchanged.** Every other `src/`, `configs/` and `research/` file is
   byte-identical. This follows from (2), and the certificate also pins it as a git-blob digest
   of every file outside the allowed paths.

In addition, each check's recorded ratification must be the ratification file of X itself. On
the Mac, that file must still exist with the recorded sha256. It must equal Y's ratification in
`schema`, `study`, `by`, `exploration_filter`, `acknowledgements`, `protocol_sha256`,
`decision_rule_sha256`, `time_box_end_utc` and `note`. Its package hashes may differ only for
allowed paths.

Nothing else is relaxed. The comparisons of step 0, the training exclusions, the exploration
filter, the roster mode, the arm, the verdict (`PASS` = every check's latest attempt is ok), the
KILL rule and the wall projection all apply unchanged.

## Mechanism

- **Code.** `research/frp_v4_20261007/pods/fidelity_equivalence.py` (under `pods/`, so adding it
  is itself an allowed change). `fidelity.fidelity_problems` calls it, and
  `train_driver.preflight` calls `fidelity_problems`. `train_driver.py` is unchanged, as are
  every check entry point and every unit reachable from one. A test asserts that
  `fidelity_problems` is not reachable from any check.
- **Certificate.** The pods run a git archive with no `.git`, so the git half runs on the Mac.
  After ratifying Y, the loop owner writes the certificate, create-only:

  ```
  ./venv/bin/python -m research.frp_v4_20261007.pods.fidelity_equivalence show    # read-only
  ./venv/bin/python -m research.frp_v4_20261007.pods.fidelity_equivalence write --by "research loop owner"
  ```

  It is written to `<ARTIFACT_ROOT>/governance/fidelity_equivalence/<Y>.json`. It covers every
  ok check of arm B4 (a superset of R4's) whose run commit is not Y. For each accepted result it
  records:
  - X and Y;
  - the diff name list;
  - the reachable-unit hash map;
  - the result file's path and sha256, and the sha256 of the attempt's `intent.json`;
  - X's ratification (path, sha256, the compared fields, package hashes).

  The certificate also records Y's reachable map, the protected-tree digest and the sha256 of
  Y's ratification. If any ok check at X != Y fails the rule, `write` refuses outright, so a
  partial certificate is never written.
- **Transport.** Every train stage uploads the certificate as a sha-pinned governance file. A
  train launch is blocked when the certificate is missing. It is also blocked when the Mac-side
  run of `fidelity_problems` reports any problem
  (`pods/stages.default_train_fidelity_problems`). That run includes the full git
  re-verification of the certificate, so the trust the pod places in the Mac's git is checked
  before every launch.
- **Verification.** It runs at every preflight and fails closed.
  - *On every platform:*
    - HEAD equals the ratified Y.
    - The certificate is for Y and for Y's ratification file.
    - The protected-tree digest is recomputed from disk. On the pod, the file list comes from
      the archive manifest.
    - The reachable map is recomputed from the source on disk.
    - Each record matches its check's X, result path and sha256, and ratification sha256.
    - The result file and `intent.json` on disk still hash to the certified values.
    - The ratification fields are equal, and the diff names are allowed.
  - *On the Mac only:* every record is also rebuilt with git (ancestry, diff, reachable maps at
    X and Y), and X's ratification file is re-read; both must equal the certificate.
- **Record.** `fidelity_problems` adds `{"accepted": ..., "refused": ...}` to the snapshot as
  `commit_equivalence`. Each training run's intent stores that snapshot as `fidelity_verdict`.

## Scope notes (disclosed)

- **Paths the analysis does not cover.** The allowed `pods/` path includes the pod launcher
  (`pods/task_agent.py`), which sets each task's environment and runtime. Changes to it are
  outside the reachable-code analysis by design: the rule treats the pod runtime as
  infrastructure. The numerics environment (`podenv.NUMERICS_ENV`), the platform contract and
  every check's own code are protected paths.
- **TensorBoard overlay (`cc91be2`).** It changed what is importable on the pod. The overlay is
  TensorBoard and its dependency closure, about 12 distributions (pillow, protobuf, setuptools,
  packaging, typing-extensions, werkzeug and others). The f1 and f3-f6 results ran without it.
  The reviewer grepped `src/` and the reachable research packages. None of them imports any of
  these distributions optionally (no `except ImportError` fallback, no `find_spec`). The only
  TensorBoard import is a hard one in `src/training/tensorboard_logger.py`. So the overlay cannot
  change any code path of a check that already completed without it.
- **Residual analysis gap (reviewed).** `getattr` reached through a local alias of a package
  module (`m = fidelity; getattr(m, name)`) is not followed. A direct `getattr` on a package
  module is refused. A hidden helper's change could only get through if the pattern were already
  in reachable code at X. The reviewer grepped the reachable modules at `d2c3dcc7`, `cc91be22`
  and HEAD and found no such pattern.
- **Check arguments.** A check's argv and task environment are set by `pods/` code at the
  commit it ran (X). That code produced the result and is not re-checked at Y.
- **Pod verification trusts the Mac's git.** On the pod, ancestry and the X-side hashes come from
  the certificate, which was mechanically built and re-verified on the Mac. The pod
  independently re-verifies everything it can without git.
