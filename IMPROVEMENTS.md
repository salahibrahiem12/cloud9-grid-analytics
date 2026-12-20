# Post-submission hardening pass — measured before/after

The real GRID result is unchanged (accuracy 0.6336, log loss 0.6427 on
1,239 expanding-window eval games; raw GRID data is not in this repo,
so no new real-data number is claimed). What improved, measurably:

## 1. Win-probability training actually converges now
The original per-sample gradient updates under-converged at their epoch
budget. `WinProb.fit` now uses full-batch gradient descent
(500 epochs, lr 1.0, optional L2). Same synthetic pipeline, same
5-fold out-of-fold protocol, 5 seeds (42/1/7/123/2026), n=400 each:

| Synthetic CV (pipeline only) | Before | After |
|---|---|---|
| Mean accuracy | 0.6585 | **0.6735** (+0.0150, up on 5/5 seeds) |
| Mean log loss | 0.6099 | **0.6045** (−0.0054, down on 5/5 seeds) |
| Seed 42 accuracy / log loss | 0.6725 / 0.6142 | 0.6875 / 0.6101 |

Synthetic numbers are pipeline checks, never GRID results.

## 2. Calibration is measured, not assumed
`cv_metrics` now reports accuracy, log loss, Brier score and 10-bin
ECE out-of-fold (seed 42: Brier 0.2094, ECE 0.0739).

## 3. Draft-board input validation
Invalid side/champion, bans of unknown champions and a 6th pick for a
side previously slipped through (any non-"blue" side silently counted
as red). All now raise `ValueError`; sigmoid is overflow-stable.

## 4. Tests 5 → 9, all passing
`python3 -m unittest test_draft_board -v` — 9/9 PASS, covering
duplicate/banned picks, Fearless lockout, validation, pick limit,
sigmoid extremes, monotonicity and CV metrics. (The Junie session log
records the original 5/5 run; it is kept verbatim as evidence.)

## 5. Runnable demo + real-result uncertainty
- `demo.py`: deterministic walkthrough — real aggregates, Cloud9 Kia
  line, real model vs baseline, two-game Fearless demo with lockout
  rejection shown live.
- `real_model_stats.py`: Wilson 95% CI [0.6064, 0.6600] for the real
  0.6336 accuracy and +0.1051 vs baseline (≈7.4σ), recomputed from
  committed aggregates only.

## 6. Docs fixed
README expanded (quickstart, results table, video link); METHODOLOGY
no longer says the real result is "to be computed"; LICENSE completed
to full MIT text.
