"""Uncertainty for the REAL model result, from aggregates only.

Reads real_model.json (accuracy 0.6336 on 1,239 expanding-window eval
games, blue-side baseline 0.5285) and reports a Wilson 95% interval and
a normal-approximation z against the baseline rate. No raw GRID data.
Run: python3 real_model_stats.py
"""
import json, math, pathlib

def main():
    m = json.loads((pathlib.Path(__file__).parent / "real_model.json").read_text())
    n, acc, base = m["eval_games"], m["accuracy"], m["baseline_majority_blue"]
    k = round(acc * n)               # 785 correct of 1,239
    p, z = k / n, 1.96
    den = 1 + z * z / n
    cen = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    z_vs_base = (p - base) / math.sqrt(base * (1 - base) / n)
    # Log loss of always predicting the baseline rate, IF the eval blue
    # win rate equals the overall 0.5285 (assumption stated, not hidden):
    base_ll = -(base * math.log(base) + (1 - base) * math.log(1 - base))
    print(f"Real model: {k}/{n} correct = {p:.4f} accuracy, logloss {m['logloss']:.4f}")
    print(f"Wilson 95% CI for accuracy: [{cen-half:.4f}, {cen+half:.4f}]")
    print(f"Baseline (always blue): {base:.4f} accuracy; "
          f"model is +{p-base:.4f} ({z_vs_base:.1f} sigma, normal approx.)")
    print(f"Baseline-rate logloss (assuming eval blue rate = {base:.4f}): "
          f"{base_ll:.4f} vs model {m['logloss']:.4f}")

if __name__ == "__main__":
    main()
