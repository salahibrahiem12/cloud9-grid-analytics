"""Cloud9 GRID Analytics: LoL draft board + win-probability model.

Two clearly separated layers:
1. REAL GRID aggregates/model results live in real_aggregates.json and
   real_model.json (computed locally from proprietary hackathon data;
   raw data is never committed). See METHODOLOGY.md.
2. This module's SAMPLE_CHAMPIONS / synthetic_dataset are SYNTHETIC,
   invented for pipeline tests and the interactive demo only -- they are
   NOT GRID data and synthetic scores must never be quoted as real.

Pure stdlib so it runs anywhere (no sklearn needed).
"""
import math, random

# --- SYNTHETIC sample aggregates (invented for skeleton/tests/demo) ---
SAMPLE_CHAMPIONS = {  # name: (role, sample_win_rate, sample_games)
    "Ahri": ("mid", 0.52, 120), "Sejuani": ("jungle", 0.51, 98),
    "Jinx": ("adc", 0.53, 140), "Thresh": ("support", 0.50, 110),
    "Aatrox": ("top", 0.49, 105), "Orianna": ("mid", 0.51, 90),
    "Vi": ("jungle", 0.52, 87), "Ashe": ("adc", 0.50, 95),
    "Nautilus": ("support", 0.49, 92), "Renekton": ("top", 0.48, 80),
}
SAMPLE_SYNERGY = {frozenset(("Jinx", "Thresh")): 0.03,
                  frozenset(("Ahri", "Vi")): 0.04}  # synthetic lift
SIDES = ("blue", "red")
MAX_PICKS_PER_SIDE = 5


class DraftBoard:
    """Picks/bans with Fearless lockout across a series."""
    def __init__(self):
        self.blue_picks, self.red_picks = [], []
        self.blue_bans, self.red_bans = [], []
        self.fearless_locked = set()  # picked in earlier games of series

    def _taken(self):
        return set(self.blue_picks + self.red_picks + self.blue_bans
                   + self.red_bans) | self.fearless_locked

    @staticmethod
    def _check_side(side):
        if side not in SIDES:
            raise ValueError(f"side must be one of {SIDES}, got {side!r}")

    @staticmethod
    def _check_champ(champ):
        if champ not in SAMPLE_CHAMPIONS:
            raise ValueError(f"unknown champion {champ!r}")

    def pick(self, side, champ):
        self._check_side(side); self._check_champ(champ)
        picks = self.blue_picks if side == "blue" else self.red_picks
        if len(picks) >= MAX_PICKS_PER_SIDE:
            raise ValueError(f"{side} already has {MAX_PICKS_PER_SIDE} picks")
        if champ in self._taken():
            raise ValueError(f"{champ} unavailable (picked/banned/Fearless-locked)")
        picks.append(champ)

    def ban(self, side, champ):
        self._check_side(side); self._check_champ(champ)
        if champ in self._taken():
            raise ValueError(f"{champ} already taken")
        (self.blue_bans if side == "blue" else self.red_bans).append(champ)

    def end_game_fearless(self):
        """Fearless: champions picked this game are locked for the series."""
        self.fearless_locked |= set(self.blue_picks + self.red_picks)
        self.blue_picks, self.red_picks, self.blue_bans, self.red_bans = [], [], [], []

    def features(self):
        """Return scaled win-rate and synergy differences, plus pick-count edge.

        An empty side has a default sample win rate of 0.5 and no synergy.
        """
        def side(picks):
            if not picks: return 0.5, 0.0
            wr = sum(SAMPLE_CHAMPIONS[c][1] for c in picks) / len(picks)
            syn = sum(v for pair, v in SAMPLE_SYNERGY.items() if pair <= set(picks))
            return wr, syn
        bw, bs = side(self.blue_picks); rw, rs = side(self.red_picks)
        return [(bw - rw) * 10, (bs - rs) * 10, len(self.blue_picks) - len(self.red_picks)]  # x10 scale for GD


def _sigmoid(z):
    """Numerically stable logistic function (no overflow for large |z|)."""
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


class WinProb:
    """Logistic regression, full-batch gradient descent, stdlib only.

    Full-batch updates (gradient averaged over the training set, applied
    once per epoch) converge reliably where the original per-sample
    updates under-converged at the same epoch budget -- see
    IMPROVEMENTS.md for the measured before/after on synthetic CV.
    Optional L2 (`l2`, default 0) penalises weights, not the intercept.
    """
    def __init__(self, dim=3):
        self.w = [0.0] * dim; self.b = 0.0

    def predict(self, x):
        return _sigmoid(sum(wi * xi for wi, xi in zip(self.w, x)) + self.b)

    def fit(self, X, y, epochs=500, lr=1.0, l2=0.0):
        if not X or len(X) != len(y):
            raise ValueError("X and y must be non-empty and equal length")
        n = len(X)
        for _ in range(epochs):
            gw = [0.0] * len(self.w); gb = 0.0
            for xi, yi in zip(X, y):
                e = self.predict(xi) - yi
                for j in range(len(self.w)):
                    gw[j] += e * xi[j] / n
                gb += e / n
            for j in range(len(self.w)):
                self.w[j] -= lr * (gw[j] + l2 * self.w[j] / n)
            self.b -= lr * gb
        return self


def synthetic_dataset(n=400, seed=42):
    """SYNTHETIC labelled rows from sample aggregates — pipeline test only."""
    rng = random.Random(seed); champs = list(SAMPLE_CHAMPIONS); X, y = [], []
    for _ in range(n):
        rng.shuffle(champs)
        b = DraftBoard(); b.blue_picks, b.red_picks = champs[:5], champs[5:10]
        f = b.features(); p = _sigmoid(6.0 * f[0] + 2.0 * f[1])  # synthetic signal strength
        X.append(f); y.append(1 if rng.random() < p else 0)
    return X, y


def _metrics(ps, ys):
    """Accuracy, log loss, Brier score and 10-bin ECE for probabilities ps."""
    n = len(ys)
    acc = sum((p > 0.5) == bool(t) for p, t in zip(ps, ys)) / n
    ll = -sum(t * math.log(max(p, 1e-15)) + (1 - t) * math.log(max(1 - p, 1e-15))
              for p, t in zip(ps, ys)) / n
    brier = sum((p - t) ** 2 for p, t in zip(ps, ys)) / n
    ece = 0.0
    for lo in (i / 10 for i in range(10)):
        idx = [i for i, p in enumerate(ps) if lo <= p < lo + 0.1 or (lo == 0.9 and p == 1.0)]
        if idx:
            ece += len(idx) / n * abs(sum(ps[i] for i in idx) / len(idx)
                                       - sum(ys[i] for i in idx) / len(idx))
    return {"accuracy": acc, "logloss": ll, "brier": brier, "ece": ece, "n": n}


def cv_metrics(X, y, folds=5, **fit_kwargs):
    """Out-of-fold metrics: every row scored by a model that never saw it."""
    ps, ys = [], []
    for k in range(folds):
        tr = [(x, t) for i, (x, t) in enumerate(zip(X, y)) if i % folds != k]
        te = [(x, t) for i, (x, t) in enumerate(zip(X, y)) if i % folds == k]
        m = WinProb(dim=len(X[0])).fit([x for x, _ in tr], [t for _, t in tr], **fit_kwargs)
        ps += [m.predict(x) for x, _ in te]; ys += [t for _, t in te]
    return _metrics(ps, ys)


def cv_accuracy(X, y, folds=5):
    return cv_metrics(X, y, folds=folds)["accuracy"]


if __name__ == "__main__":
    X, y = synthetic_dataset()
    m = cv_metrics(X, y)
    print(f"SYNTHETIC sample only (not GRID): n={m['n']} 5-fold CV "
          f"acc={m['accuracy']:.3f} logloss={m['logloss']:.3f} "
          f"brier={m['brier']:.3f} ece={m['ece']:.3f}")
