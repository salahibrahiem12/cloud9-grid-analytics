"""Cloud9 Cat-2 skeleton: LoL draft board + win-probability.

SYNTHETIC / SAMPLE aggregates only — clearly labelled, NOT GRID data.
No GRID data is committed here; real aggregates will be computed locally
from a sparse clone outside the project repo and only charts/code shipped.
Pure stdlib (sklearn not installed in this VM) so it runs anywhere.
"""
import math, random

# --- SYNTHETIC sample aggregates (invented for skeleton/tests) ---
SAMPLE_CHAMPIONS = {  # name: (role, sample_win_rate, sample_games)
    "Ahri": ("mid", 0.52, 120), "Sejuani": ("jungle", 0.51, 98),
    "Jinx": ("adc", 0.53, 140), "Thresh": ("support", 0.50, 110),
    "Aatrox": ("top", 0.49, 105), "Orianna": ("mid", 0.51, 90),
    "Vi": ("jungle", 0.52, 87), "Ashe": ("adc", 0.50, 95),
    "Nautilus": ("support", 0.49, 92), "Renekton": ("top", 0.48, 80),
}
SAMPLE_SYNERGY = {frozenset(("Jinx", "Thresh")): 0.03,
                  frozenset(("Ahri", "Vi")): 0.04}  # synthetic lift

class DraftBoard:
    """Picks/bans with Fearless lockout across a series."""
    def __init__(self):
        self.blue_picks, self.red_picks = [], []
        self.blue_bans, self.red_bans = [], []
        self.fearless_locked = set()  # picked in earlier games of series

    def _taken(self):
        return set(self.blue_picks + self.red_picks + self.blue_bans
                   + self.red_bans) | self.fearless_locked

    def pick(self, side, champ):
        assert champ in SAMPLE_CHAMPIONS, f"unknown champion {champ}"
        assert champ not in self._taken(), f"{champ} unavailable (picked/banned/Fearless-locked)"
        (self.blue_picks if side == "blue" else self.red_picks).append(champ)

    def ban(self, side, champ):
        assert champ not in self._taken(), f"{champ} already taken"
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

def _sigmoid(z): return 1.0 / (1.0 + math.exp(-z))

class WinProb:
    """Tiny logistic regression (gradient descent, stdlib only)."""
    def __init__(self, dim=3): self.w = [0.0] * dim; self.b = 0.0
    def predict(self, x): return _sigmoid(sum(wi * xi for wi, xi in zip(self.w, x)) + self.b)
    def fit(self, X, y, epochs=300, lr=0.5):
        for _ in range(epochs):
            for xi, yi in zip(X, y):
                e = self.predict(xi) - yi
                for j in range(len(self.w)): self.w[j] -= lr * e * xi[j] / len(X)
                self.b -= lr * e / len(X)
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

def cv_accuracy(X, y, folds=5):
    accs = []
    for k in range(folds):
        tr = [(x, t) for i, (x, t) in enumerate(zip(X, y)) if i % folds != k]
        te = [(x, t) for i, (x, t) in enumerate(zip(X, y)) if i % folds == k]
        m = WinProb().fit([x for x, _ in tr], [t for _, t in tr])
        accs.append(sum((m.predict(x) > 0.5) == bool(t) for x, t in te) / len(te))
    return sum(accs) / len(accs)

if __name__ == "__main__":
    X, y = synthetic_dataset()
    print(f"SYNTHETIC sample only (not GRID): n={len(X)} 5-fold CV acc={cv_accuracy(X,y):.3f}")
