# Methodology

## Real GRID model (headline result)

- **Data:** GRID starter meta/games, 1,739 finished League of Legends
  games. Raw data is proprietary/hackathon-only: computed locally,
  never committed; only aggregates (`real_aggregates.json`) and the
  model summary (`real_model.json`) ship.
- **Model:** logistic regression on the difference in prior team
  win rates (blue prior win rate − red prior win rate).
- **Leakage protocol (expanding window):** each game is predicted only
  from games that finished before it; team priors update after the
  prediction. No future information, no test-set tuning.
- **Evaluation:** 1,239 evaluation games (after the warm-up needed for
  priors to exist): accuracy **0.6336** (785/1,239), log loss
  **0.6427**, vs blue-side majority baseline 0.5285 (+0.1051).
  Wilson 95% CI [0.6064, 0.6600]; `real_model_stats.py` recomputes
  this and the baseline comparison from the committed aggregates.

## Fearless draft board (pipeline/demo layer)

- Picks/bans with series-wide Fearless lockout: champions picked in an
  earlier game of a series cannot be picked again (`end_game_fearless`).
- Features: mean champion win-rate difference, synergy difference,
  pick-count difference (win-rate/synergy differences scaled ×10).
- Win-probability model: stdlib logistic regression fitted by
  Newton/IRLS (converges to the optimum in ~6 iterations; a tiny
  Hessian jitter keeps constant features, e.g. pick-count difference
  in 5v5 rows, from making the solve singular), stable sigmoid;
  out-of-fold metrics report
  accuracy, log loss, Brier score and 10-bin calibration ECE
  (`cv_metrics`).
- This layer runs on clearly-labelled **synthetic** sample champions
  for tests/demo; its CV scores are pipeline checks, not GRID results.

## Limitations

Draft-only features ignore player form, side, patch and ban value.
Prior-win-rate features are deliberately simple to stay leakage-free;
they cannot capture roster changes or patch shifts. Calibration of the
real expanding-window probabilities and player/patch features are the
next steps.
