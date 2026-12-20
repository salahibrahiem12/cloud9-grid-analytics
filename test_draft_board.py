from draft_board import DraftBoard, WinProb, synthetic_dataset, cv_accuracy
b = DraftBoard()
b.ban("blue", "Renekton"); b.pick("blue", "Jinx"); b.pick("blue", "Thresh")
b.pick("red", "Ashe"); b.pick("red", "Nautilus")
try:
    b.pick("red", "Jinx"); assert False, "duplicate pick allowed"
except AssertionError: pass
f = b.features(); assert len(f) == 3 and f[1] > 0, "synergy feature"  # Jinx+Thresh
b.end_game_fearless()
try:
    b.pick("blue", "Jinx"); assert False, "Fearless lockout broken"
except AssertionError: pass
X, y = synthetic_dataset(n=400)
acc = cv_accuracy(X, y); assert acc > 0.55, f"synthetic CV too low {acc}"
m = WinProb().fit(X, y)
assert 0.0 < m.predict([0.02, 0.03, 0]) < 1.0
assert m.predict([0.05, 0.04, 0]) > m.predict([-0.05, -0.04, 0]), "monotonic in draft edge"
print(f"cloud9 skeleton tests: 5/5 PASS (SYNTHETIC data, CV acc={acc:.3f})")
