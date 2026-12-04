# Final Submission Implementation Plan

> **For agentic workers:** Use superpowers:executing-plans to implement task-by-task. User delegated routine design, implementation and GitHub publication choices.

**Goal:** Deliver an honest, runnable course repository with B0 controls, no unrun ablation configurations, aggregate results, analysis and consistent branch guidance.

**Architecture:** Add a thin final interface around immutable trained-source packages. Keep original evidence unchanged; derive summaries from it.

**Tech Stack:** Python 3.12, PyTorch 2.5.1, torchvision 0.20.1, Transformers 4.46.3, Git/Git LFS, GitHub.

**Spec:** `docs/superpowers/specs/2026-12-04-final-submission-design.md`

## Global Constraints

- No additional training, no fabricated ablation results, no changed reviewer assignment.
- 100000 fixed training samples; complete 50000 validation samples; 224 input; seed 2026; 90 epochs.
- Preserve checkpoint source provenance and original operator fields.
- Five supported experiment IDs: B0, E1, E2, E3, E4.
- No force pushes or deletion of historical branches.

## Review Focus

- Removing unused configuration must not change frozen source fingerprints.
- Official validation filenames differ from historical Parquet names; explicit label verification is mandatory.
- User-specified output paths must not overwrite historical results or weights by default.
- E4 must load Dropout-compatible classifier state and run in eval mode.
- Branch documentation must distinguish finalized shared submission files from historical branch contributions.

## Task 1: Final interface and configuration cleanup

- [x] Add meaningful tests for allowed experiment routing, rejecting unrun IDs, data safeguards and protected output paths; run to observe failures.
- [x] Implement `run_project.py` and focused helpers under `submission/`; copy only five actual configurations to `configs/`.
- [x] Remove unused ablation JSON and update non-fingerprinted instructions; preserve all fingerprinted training files.
- [x] Verify source fingerprints, CLI help/routing, strict checkpoint loading and real-image sample evaluation without new training.

## Task 2: Evidence-derived report and submission guide

- [x] Implement reproducible summary generation from original result/history/record CSV files.
- [x] Generate `results/experiments.csv`, JSON/Markdown summary, comparison figure and aligned training curves.
- [x] Write root README, final results analysis, B0-reference logic, environment/data/train/eval commands and branch guide.
- [x] Check computed metrics, training times, seed/data consistency and internal links against actual records.

## Task 3: Final review and publication

- [x] Obtain a fresh independent review of the final diff; fix material findings and run relevant verification.
- [x] Publish main plus four experiment-branch updates through authorized GitHub mechanisms.
- [x] Read back remote files/branch heads and verify published artifacts; report exact completion or blockers.

## Execution ledger

- Baseline: isolated managed worktree starts at 0f07dce; raw training packages and records are unchanged.
- Ruling: retain fingerprinted legacy implementation bytes and paths as historical snapshots; delete unused ablation configuration and expose only final five-experiment commands. This preserves trained-checkpoint compatibility while simplifying the supported interface.

- Task 1 complete: 12 final-interface tests passed; five source sets (100 files) verified; five model structure and five real-image migration smokes passed. 47 retained historical implementation tests passed after removing obsolete configuration-file dependencies.
- Task 2 complete: evidence-derived five-row CSV/JSON/Markdown and three plots generated; links and original-record preservation verified.
- Final review: fresh independent reviewer identified five Important issues; all accepted and fixed with regression tests or direct delivery checks. No Critical or deferred Minor findings.
- Final: fixed B0 legacy alias — original metadata regression RED→GREEN.
- Final: fixed complete source/fixed recipe and default checkpoint hash guards — incomplete provenance and independent default-hash regressions RED→GREEN.
- Final: fixed output race — exclusive-create JSON regression RED→GREEN.
- Final: fixed cross-platform manifests — checksums derived from Git index; all 143 entries exactly match Git blob bytes; CRLF/LF regression RED→GREEN.
- Final: fixed E2 stale description — final-guide links and removed-config scan verified.
- Ruling: do not rerun costly formal training or repeat completed full validation for packaging. Existing full 50000-image evidence is preserved, with clearly nonformal migration smokes for the new interface; no claim that a new full run occurred.
- Ruling: publish the same canonical final tree to each experiment branch via ordinary merge commits with that branch's prior head and finalized main as parents. Preserve all original branch histories, avoid force pushes, and verify every remote tree. This intentionally consolidates obsolete branch-root duplicates into the archived per-experiment layout.
- Publication complete (2026-12-04): used the existing signed-in desktop browser session to upload reviewed files, remove obsolete files, and merge PR #5 into main. No new CLI authorization was needed. PRs #6, #7, #8 and #9 synchronized E3, E4, E1 and E2 respectively through ordinary merges. Original branch histories were retained.
- Remote readback before this closing documentation update: main d3d4479, E1 31ba0ff, E2 7c0d115, E3 be28603 and E4 70b4db9 all have the identical Git tree ebff0c099e0b13efd1be9d0dfbe1cce4c14c73e3.
- Downloaded the uploaded branch into a separate worktree: source and delivery verification passed, and all 12 final-interface tests passed. Remote PR checks also passed. Uploaded text matches the reviewed local implementation after LF/CRLF normalization; original training records, weights and model checksums were preserved.
- The closing ledger is synchronized to all five final branches. The temporary browser-upload branch is removed after publication; the merged PR and Git history retain the change evidence.
