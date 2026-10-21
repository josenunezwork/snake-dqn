# 25 — Repository hygiene audit (READ ONLY)

Date: 2026-10-20. Scope 25 of the org30 reorganisation. **No tracked file was changed.** Every action below is a
*proposal* for the owner or a later scoped agent to take.

Method: `git ls-files` in a fresh worktree of `main` (3,765 tracked files, ~181 MB on disk), `git ls-files -s` blob SHAs
for duplicates, `git grep` for secrets and absolute paths, and a filesystem walk of the main checkout compared against
the tracked list. I could not run `git status --ignored` in the main checkout because the isolated-agent guard blocks it.
The walk and `git check-ignore` in the worktree, which uses the same `.gitignore`, stand in for it.

"Binding" means a ratified study, test or fixture that hashes or names the file. Moving or changing a bound file breaks
that check. Anything under `research/**` counts as bound by default (RULES.md: ratified studies hash files there).

## 1. Large tracked files

The top 40 add up to about 95 MB. Almost all of them are study evidence under `research/**`.

| Size | File | Binding |
| ---: | --- | --- |
| 30.6 MB | `research/t15_mixed_roster_20261017/results/evidence.tar.gz` | yes: cited by `docs/research/t15_mixed_roster_qualification_2026-10-17.md` |
| 10.5 MB | `research/q0q1_20261017/results/q0_mass_audit_receipt.json` | yes: `Q0_MASS_AUDIT.md`, catalog |
| 4.9 MB | `research/t3_screen_20261015/t4c_results/analysis.json` | research/** (assume bound) |
| 4.3 MB | `research/t23_r0_screen_20261017/WORLD_BANK.json` | research/** |
| 3.7 MB | `research/t23_r0_screen_20261017/parity/mac.json.gz` | research/** |
| 2.7 MB | `docs/research/t4a_posthoc_2026-10-16_evidence/posthoc-summary.json` | unclear; evidence for a posthoc doc |
| 2.1 MB each | `research/q0q1_20261017/Q1_WORLD_BANK.json`, `research/redesign_t7_phase_r_20261016/results/plan.json` | research/** |
| 1.4 MB each | `research/t12_b8_serving_20261017/results/evidence.tar.gz`, `research/t12b_check4_20261017/results/evidence.tar.gz` | yes: T12 qualification doc |
| 0.4–0.9 MB | about 250 PNGs under `docs/experiments/**` (learning-curve figures) | referenced by their own experiment READMEs |

No model weights (`*.pth`/`*.pt`), databases or `node_modules` are tracked. Most of the repo's history weight comes from
JSON or tarball evidence that cannot be compressed further.

**Proposals**

- **P1 (low risk, defer):** do not move or rewrite anything already tracked. History rewrites such as
  `git filter-repo` or moving to LFS would change every commit SHA that ratified receipts cite. **Risk: high. Do not do
  this.**
- **P2 (low risk):** add a soft size policy to AGENTS.md (owner's edit, because AGENTS.md is forbidden to agents): new
  evidence > 5 MB goes to `snake-dqn-artifacts/<package>/` with a SHA-256 pointer in the repo, as the checkpoints already
  do. A pre-commit `check-added-large-files --maxkb=5120` hook would enforce it. That hook lives in
  `.pre-commit-config.yaml`, so it is the owner's edit too. **Risk:** it would block a legitimate evidence commit until
  someone overrides it with `SKIP=`.

## 2. Tracked generated / binary / cache files

| Kind | Count | Where | Assessment |
| --- | ---: | --- | --- |
| `*.png` | 252 | 250 in `docs/experiments/**`, 2 in `research/t15_mixed_roster_20261017` | intentional figures |
| `*.log` | 29 | `docs/experiments/pqn_sampler_2026-09-06`, `state_system_audit_2026-09-06`, and research `results/` | intentional run receipts (stdout/stderr of qualified runs) |
| `*.gz` / `*.tar.gz` | 7 | research `results/` | evidence bundles |
| `*.jpg` | 2 | `research/t12_b8_serving_20261017/results/` | evidence screenshots |
| `*.npz` | 2 | `tests/fixtures/raster31v2_golden.npz`, `tests/fixtures/t22/actions_seed741.npz` | golden fixtures, bound by tests |
| `*.exit`, `*.complete` markers | 14 | `research/redesign_t7_phase_r_20261016/results`, `research/t11_screen_20261017`, `research/t33_batched_teacher` | run-state sentinels kept as receipts |
| `__pycache__`, `*.pyc`, `.DS_Store`, `.ipynb_checkpoints`, `*.egg-info`, `dist/` | **0** | none | clean |

**Proposals**

- **P3 (no action):** the tracked logs, tarballs and markers are evidence, not leaks. Leave them where they are
  (all research/**, bound).
- **P4 (low risk):** the `.ipynb` files in `notebooks/` are tracked even though `.gitignore:84` ignores `*.ipynb`, so they
  were force-added. Add `!/notebooks/*.ipynb` to `.gitignore` (owner's edit) so new worker notebooks are not silently
  skipped. **Risk:** low. Unrelated scratch notebooks elsewhere stay ignored.

## 3. Secrets and local paths

**Secrets:** no tracked file has a secret-like name (`.env`, `*.pem`, `*.key`, `credential`, `token`, `oauth`). A
content scan for common key formats (`sk-…`, `rpa_…`, `AKIA…`, `ghp_…`, `ya29.…`, `AIza…`, PEM private keys) found
**nothing**. RunPod and Colab credentials live in the Keychain and in `~/.local/bin/colab` oauth, as documented. They are
not in the repo.

**Absolute local paths:** 1,111 tracked files contain `/Users/josenunez`. Most of them are docs and research receipts:
205 in `docs/experiments`, 171 in `docs/research`, about 400 in `research/**`. Those record where a run happened and are
historical facts. The ones that matter are in code:

| File | What | Binding |
| --- | --- | --- |
| `web/backend/served_checkpoint.py:98,104` | `FRP3_S12_ARTIFACT_PATH`, `B8_S3_ARTIFACT_PATH` hard-coded to `/Users/josenunez/Projects/ml/snake-dqn-artifacts/...` | serving release (B8 s3 RELEASED 2026-10-17). SHA pins sit next to them |
| `web/backend/served_checkpoint_pins.json:11,32` | `"root"` absolute artifact dirs | serving pins |
| 42 files under `tests/**` (for example `tests/t14_fixtures.py:106-107`, `tests/test_ego_raster_bv8.py:30`, `tests/test_phase0_teacher.py:86,129,189`, `tests/fixtures/apex_veto_*_strict/provenance.json`) | artifact paths for Mac-only integration tests | the provenance JSONs are frozen gate fixtures, so they are bound |
| `docs/experiments/state_system_audit_2026-09-06/{config/seed_repro_probe.py,serving/serving_contract_probe.py}` | probe scripts | historical audit, unbound |

Six `docs/research/panel_2026-10-15/*.md` files contain `/home/<user>/`-style paths, which are probably advisor sandbox
paths. They are prose only.

**Proposals**

- **P5 (medium risk, Sol task, needs owner OK because it touches serving):** introduce one `SNAKE_ARTIFACTS_ROOT` env var
  that defaults to the current absolute path. Resolve `served_checkpoint.py` and the pins `root` against it, keep the
  SHA-256 checks unchanged, and use the same root in a shared test helper (`tests/t14_fixtures.py` already centralises
  two of the roots). **Risk:** serving regression if resolution changes, so gate it on the existing served-checkpoint
  tests. Do **not** edit `tests/fixtures/*/provenance.json`, because they are frozen evidence.
- **P6 (no action):** the absolute paths in docs and research are historical facts. Leave them.

## 4. Duplicate files (same blob SHA)

There are 17 duplicate groups, about 2.6 MB of redundant bytes in total. Git stores each blob once, so the repository
itself does not grow. The cost is in checkouts and in readers' confusion.

| Copies | Size | Files | Proposal |
| ---: | ---: | --- | --- |
| 4 | 305 KB | `docs/experiments/controlled_encounter_{first_divergence,native_td_dose_continuation,one_action_rescue,…}_2026-09-21/figures/*learning-curves.png` | **P7:** leave as is. Each experiment folder is self-contained and git already dedups the blob. Optionally note "shared figure" in the READMEs. Risk: none |
| 2 | 825 KB | `solo_food_pqn_h384_confirmation_2026-09-20/historical-co-training-curves.png` = `solo_food_pqn_loss_shape_2026-09-20/training-curves.png` | same as P7. The `historical-` prefix suggests a deliberate copy |
| 2 each | 113–270 KB | `solo_food_pqn_one_opponent` and `…_death_census` figures; `anchor_release` and `fixed_row_drift` figures; `apex_canonical_retention` and `apex_growth_h64` `food-learning-curve.png` | same as P7 |
| 2 | 26 KB | `research/t34_exit_b8/engine.py` = `tests/fixtures/t34_shadow_batching/engine_serial.py` | **bound, keep.** The fixture README calls it a "verbatim" frozen serial oracle checked by SHA-256. This duplicate is intentional and must stay, even if `engine.py` changes later |
| 4 | 4.8 KB | `notebooks/colab_queue_worker{,_a,_b,…}.ipynb` | **P8 (low risk):** identical worker notebooks, one per Colab lane. They are bound by `tests/test_colab_queue_worker.py` and `research/colab_queue/README.md`, and the Drive queue is LEGACY (kept only for Q1). Leave them until Q1 is retired, then retire them together |
| 2 each | 3.8 KB, 4.4 KB | `tests/fixtures/apex_veto_strict/records/{A,B}-frozen-2920083565.json` = `tests/fixtures/simd_parity_h5000/{A,B}-frozen-2920083565.json` | bound fixtures for two separate tests. Keep |
| 2 | 12.8 KB | `state_system_audit_2026-09-06/pqn/objective_contract_probe.py` = `…/verification/objective_contract_probe_recheck.py` | historical audit. Keep (the recheck copy is the evidence of the re-run) |
| 2 | 2.9 KB | `state_system_audit_2026-09-06/prior_audit/audit_reproductions.json` = `…/audit_reproductions.log` | **P9 (low risk, optional):** the same bytes under two extensions. Only remove the `.log` copy after confirming that nothing links it (`git grep audit_reproductions.log`). This is not urgent |
| 2 | 2.2 KB | `research/frp3_strict_20261005/frozen_plan.json` = `research/survival_band_v2_20261006/outputs/design_plan_pooled.json` | bound (research/**, FRP-v3 strict, survival band v2). Keep |
| 33 / 10 / 4 | 0–9 B | empty `__init__.py`, `*.complete` markers, `*.exit` files | trivial. Keep |

## 5. .gitignore gaps and untracked clutter (main checkout)

The main checkout has no untracked-but-not-ignored files. Everything present is already ignored:

| Path | Size | Ignored by |
| --- | ---: | --- |
| `.claude/worktrees/` | **~8.0 GB** | not in `.gitignore`. Git skips it as nested worktrees |
| `venv/` | ~1.1 GB | `.gitignore:8` |
| `snake_memories.db` | 172 MB | `.gitignore:63` |
| `runs/` | 119 MB | `.gitignore:71` |
| `saved_snakes/` | 59 MB | `.gitignore:62` |
| `web/frontend/dist/` | 282 KB | `web/.gitignore` |
| `scores.db` | 32 KB | `*.db` |
| `src/snake_dqn.egg-info/` | small | `*.egg-info/` |
| `.claude/settings.local.json` | 0 KB | only the **user-global** `~/.gitignore_global`, not the repo |
| `.cursorignore`, `logs/`, `.pytest_cache/` | small | `.gitignore` |

**Gaps found**

- **G1:** `*.pth` / `*.pt` are not ignored at the root. `git check-ignore foo.pth` returns no match. Checkpoints are only
  safe while they sit under `saved_snakes/`, `runs/` or `checkpoints/`. A checkpoint dropped anywhere else, such as
  `research/<pkg>/` or the repo root, would be staged by `git add -A`. **P10 (low risk, owner edit of `.gitignore`):**
  add `*.pth`, `*.pt`, `*.ckpt`, `*.safetensors`, and a negation for any deliberately tracked fixture (none exist
  today). Risk: none for tracked files, because ignoring never untracks.
- **G2:** `.claude/settings.local.json` is protected only by the owner's global gitignore. On a fresh machine or in a
  Codex/Colab clone it would show up as untracked. **P11 (low risk):** add `.claude/settings.local.json` and
  `.claude/worktrees/` to the repo `.gitignore`. Risk: none. Note that `.claude/settings.json` and `launch.json` are
  tracked on purpose.
- **G3:** `.claude/worktrees/` takes about 8 GB of disk across many agent worktrees. **P12 (medium risk, owner or Claude
  host action):** after the org30 agents finish, prune merged worktrees (the `clean_up_worktrees` host tool, or
  `git worktree prune` after removal). Never remove a worktree that a live agent is using. This frees disk space and
  does not change the repo.
- **G4:** `snake_memories.db` (172 MB) is a legacy replay DB from the retired PyQt-era stack. **P13 (owner decision):**
  archive it to `snake-dqn-artifacts/` or delete it locally if nothing reads it (`git grep snake_memories` first). It is
  ignored, so this only saves disk.

## Summary of proposed actions (priority order)

| # | Action | Who | Risk | Bound? |
| --- | --- | --- | --- | --- |
| P10 | ignore `*.pth/*.pt/*.ckpt/*.safetensors` repo-wide | owner (`.gitignore`) | none | no |
| P11 | ignore `.claude/settings.local.json`, `.claude/worktrees/` in the repo `.gitignore` | owner | none | no |
| P5 | `SNAKE_ARTIFACTS_ROOT` for serving and tests instead of hard-coded `/Users/josenunez/...` | Sol + owner OK | medium (serving) | serving release. Provenance fixtures stay frozen |
| P2 | 5 MB large-file policy plus pre-commit hook | owner (AGENTS.md, pre-commit) | low | no |
| P12 | prune finished agent worktrees (~8 GB) | host/owner | medium if a worktree is live | no |
| P4 | `!/notebooks/*.ipynb` negation | owner | low | no |
| P13 | archive or delete local `snake_memories.db` | owner | low | no |
| P9 | drop the duplicate `audit_reproductions.log` | later scoped agent | low | check links first |
| P1/P3/P6/P7 | no history rewrite, no evidence moves, keep intentional duplicates | none | n/a | yes (research/**, fixtures) |
