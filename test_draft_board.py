"""Tests for draft_board. Synthetic data only -- never GRID data.
Run: python3 -m unittest test_draft_board -v   (or python3 test_draft_board.py)
"""
import unittest
from draft_board import (DraftBoard, WinProb, synthetic_dataset,
                         cv_accuracy, cv_metrics, _sigmoid)


class TestDraftBoard(unittest.TestCase):
    def test_pick_ban_and_duplicate_rejected(self):
        b = DraftBoard()
        b.ban("blue", "Renekton"); b.pick("blue", "Jinx"); b.pick("blue", "Thresh")
        b.pick("red", "Ashe"); b.pick("red", "Nautilus")
        with self.assertRaises(ValueError): b.pick("red", "Jinx")       # duplicate
        with self.assertRaises(ValueError): b.pick("red", "Renekton")   # banned
        with self.assertRaises(ValueError): b.ban("red", "Jinx")        # already picked

    def test_invalid_side_and_champion_rejected(self):
        b = DraftBoard()
        with self.assertRaises(ValueError): b.pick("green", "Jinx")
        with self.assertRaises(ValueError): b.pick("blue", "NotAChampion")
        with self.assertRaises(ValueError): b.ban("blue", "NotAChampion")

    def test_pick_limit_five_per_side(self):
        b = DraftBoard()
        for c in ["Jinx", "Thresh", "Ahri", "Vi", "Aatrox"]:
            b.pick("blue", c)
        with self.assertRaises(ValueError): b.pick("blue", "Ashe")

    def test_fearless_lockout_across_games(self):
        b = DraftBoard(); b.pick("blue", "Jinx"); b.pick("red", "Ashe")
        b.end_game_fearless()
        self.assertEqual(b.blue_picks, [])
        with self.assertRaises(ValueError): b.pick("red", "Jinx")
        b.pick("red", "Thresh")  # not locked: fine

    def test_ban_limit_five_per_side(self):
        b = DraftBoard()
        for c in ["Jinx", "Thresh", "Ahri", "Vi", "Aatrox"]:
            b.ban("blue", c)
        with self.assertRaises(ValueError): b.ban("blue", "Ashe")
        b.ban("red", "Ashe")  # other side unaffected

    def test_features_synergy_and_empty_defaults(self):
        b = DraftBoard()
        self.assertEqual(b.features(), [0.0, 0.0, 0])  # empty vs empty
        b.pick("blue", "Jinx"); b.pick("blue", "Thresh")  # synthetic synergy pair
        f = b.features(); self.assertEqual(len(f), 3); self.assertGreater(f[1], 0)
        self.assertEqual(f[2], 2)


class TestWinProb(unittest.TestCase):
    def test_sigmoid_stable_at_extremes(self):
        self.assertEqual(_sigmoid(0), 0.5)
        self.assertAlmostEqual(_sigmoid(1000), 1.0)
        self.assertAlmostEqual(_sigmoid(-1000), 0.0)

    def test_predict_range_and_monotonic(self):
        X, y = synthetic_dataset(n=400)
        m = WinProb().fit(X, y)
        self.assertTrue(0.0 < m.predict([0.02, 0.03, 0]) < 1.0)
        self.assertGreater(m.predict([0.05, 0.04, 0]), m.predict([-0.05, -0.04, 0]))

    def test_fit_rejects_bad_input(self):
        with self.assertRaises(ValueError): WinProb().fit([], [])
        with self.assertRaises(ValueError): WinProb().fit([[0, 0, 0]], [1, 0])
        with self.assertRaises(ValueError): WinProb().fit([[0, 0]], [1])       # wrong dim
        with self.assertRaises(ValueError): WinProb().fit([[0, 0, 0]], [2])    # bad label
        with self.assertRaises(ValueError): WinProb().fit([[0, 0, 0]], [1], l2=-1)

    def test_newton_converges_to_optimum_fast(self):
        # Seed-42 synthetic optimum (verified against a numpy IRLS
        # reference): w ~= [5.097, 1.805, 0], b ~= 0.034. The old
        # 500-epoch gradient descent stopped well short of this.
        X, y = synthetic_dataset(n=400)
        m = WinProb().fit(X, y)
        self.assertTrue(m.converged_)
        self.assertLessEqual(m.n_iter_, 20)
        self.assertAlmostEqual(m.w[0], 5.097, places=2)
        self.assertAlmostEqual(m.w[1], 1.805, places=2)
        self.assertAlmostEqual(m.b, 0.034, places=2)

    def test_constant_feature_weight_stays_zero(self):
        # Pick-count difference is 0 in every 5v5 synthetic row; the
        # Hessian is singular in that direction and must not crash.
        X, y = synthetic_dataset(n=400)
        self.assertTrue(all(row[2] == 0 for row in X))
        m = WinProb().fit(X, y)
        self.assertAlmostEqual(m.w[2], 0.0, places=6)

    def test_separable_data_stays_finite(self):
        X = [[2.0, 0.0, 0], [3.0, 0.0, 0], [-2.0, 0.0, 0], [-3.0, 0.0, 0]]
        m = WinProb().fit(X, [1, 1, 0, 0])
        self.assertTrue(all(abs(v) < 1e6 for v in m.w))
        self.assertGreater(m.predict([2.0, 0.0, 0]), 0.9)
        self.assertLess(m.predict([-2.0, 0.0, 0]), 0.1)

    def test_synthetic_cv_beats_chance_all_metrics(self):
        X, y = synthetic_dataset(n=400)
        m = cv_metrics(X, y)
        self.assertEqual(m["n"], 400)
        self.assertGreater(m["accuracy"], 0.55)
        self.assertLess(m["logloss"], 0.693)   # better than coin-flip log loss
        self.assertLess(m["brier"], 0.25)
        self.assertGreaterEqual(m["ece"], 0.0)
        self.assertAlmostEqual(cv_accuracy(X, y), m["accuracy"], places=9)


if __name__ == "__main__":
    unittest.main(verbosity=2)
