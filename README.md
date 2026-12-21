# Cloud9 GRID Analytics — Draft & Win-Probability Board

League of Legends draft/win-probability analytics for the
**Cloud9 x JetBrains "Sky's The Limit" Hackathon**, built on real GRID
data and developed with JetBrains Junie (see `AI_SHOWCASE.md`).

**Demo video:** https://youtu.be/WoBsdpjKKd4

## Headline result (real GRID data)

| | Accuracy | Log loss |
|---|---|---|
| Prior team win-rate logistic model (expanding window, no leakage) | **0.6336** | **0.6427** |
| Blue-side majority baseline | 0.5285 | 0.6915* |

Evaluated on **1,239 games** (785 correct; Wilson 95% CI for accuracy
**[0.6064, 0.6600]** — the whole interval sits above the 0.5285
baseline, +0.1051 accuracy, ≈7.4σ by normal approximation).
\*Baseline log loss assumes the eval blue-win rate equals the overall
0.5285; see `real_model_stats.py`, which recomputes all of the above
from the committed aggregates.

Aggregates behind it (`real_aggregates.json`): 1,739 finished games,
blue-side win rate 0.5285, 155 champions tracked, Xin Zhao most played
(501 games), Cloud9 Kia 0.634 over 142 games.

Raw GRID data is proprietary/hackathon-only and is **never committed** —
only aggregate statistics, code and methodology ship.

## Quickstart (pure stdlib, no installs)

```bash
python3 demo.py                  # real aggregates + Fearless draft walkthrough
python3 real_model_stats.py      # CI / significance for the real result
python3 -m unittest test_draft_board -v   # 13 tests
python3 draft_board.py           # synthetic pipeline CV (labelled synthetic)
```

## What's in here

- `draft_board.py` — Fearless draft board (picks/bans capped at 5 per
  side, series-wide lockout of champions picked in earlier games, input
  validation) + stdlib logistic win-probability model (Newton/IRLS to
  the optimum in ~6 iterations, numerically stable sigmoid) +
  out-of-fold metrics (accuracy / log loss / Brier / calibration ECE).
- `demo.py` — deterministic end-to-end demo printing the real
  aggregates and a two-game Fearless walkthrough.
- `real_aggregates.json`, `real_model.json` — real GRID aggregates and
  the real model result.
- `real_model_stats.py` — uncertainty/significance for the real result.
- `METHODOLOGY.md` — leakage protocol, features, limitations.
- `AI_SHOWCASE.md` + `JUNIE_SESSION.log` — the real JetBrains Junie
  session used to develop this repo (prompt, edit, test loop).
- `IMPROVEMENTS.md` — measured before/after for the post-submission
  hardening pass.

## Honest labelling

`SAMPLE_CHAMPIONS` / `synthetic_dataset()` in `draft_board.py` are
**synthetic**, invented to test the draft-board pipeline and power the
demo walkthrough. Synthetic CV numbers (20 seeds, 5-fold: accuracy
0.677, log loss 0.604; seed 42 alone 0.708 / 0.608) are pipeline checks
only and are never mixed with the real GRID result above.

## Limitations / what's next

Draft-only features ignore player form, side, patch and ban value;
prior-win-rate features are deliberately simple to stay leakage-free.
Next: player-form and patch features, probability calibration on the
real expanding-window predictions, and a live draft UI.
