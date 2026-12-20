"""Deterministic demo: real GRID aggregates + Fearless draft board.

Run: python3 demo.py
Real numbers come from real_aggregates.json / real_model.json (GRID
aggregates only; raw data never committed). The draft-board walkthrough
uses the clearly-labelled SYNTHETIC sample champions in draft_board.py.
"""
import json, pathlib
from draft_board import DraftBoard, WinProb, synthetic_dataset

HERE = pathlib.Path(__file__).parent

def main():
    agg = json.loads((HERE / "real_aggregates.json").read_text())
    model = json.loads((HERE / "real_model.json").read_text())
    print("== Cloud9 GRID Analytics (real GRID aggregates) ==")
    print(f"Finished LoL games: {agg['lol_games_finished']}  "
          f"blue-side win rate: {agg['blue_side_win_rate']:.4f}  "
          f"champions tracked: {agg['champions']}")
    print(f"Most played: {agg['most_played_champion']['name']} "
          f"({agg['most_played_champion']['games_played']} games)")
    print("\nTop teams (>=30 games):")
    for t in agg["teams_ge30_top10"]:
        mark = "  <-- Cloud9" if t["team"].startswith("Cloud9") else ""
        print(f"  {t['team']:<28} {t['win_rate']:.3f}  ({t['games']} games){mark}")
    print(f"\nReal model: {model['model']}")
    print(f"  accuracy {model['accuracy']:.4f}  logloss {model['logloss']:.4f}  "
          f"on {model['eval_games']} eval games "
          f"(blue-side baseline {model['baseline_majority_blue']:.4f}, "
          f"+{model['accuracy']-model['baseline_majority_blue']:.4f} accuracy)")

    print("\n== Fearless draft board walkthrough (SYNTHETIC sample champions) ==")
    X, y = synthetic_dataset()
    wp = WinProb().fit(X, y)
    b = DraftBoard()
    b.ban("blue", "Renekton"); b.ban("red", "Aatrox")
    b.pick("blue", "Jinx"); b.pick("blue", "Thresh")   # synthetic synergy pair
    b.pick("red", "Ashe"); b.pick("red", "Nautilus")
    print(f"Game 1  blue picks {b.blue_picks}  red picks {b.red_picks}")
    print(f"        draft features {['%.3f' % v for v in b.features()]}  "
          f"P(blue wins) = {wp.predict(b.features()):.3f} (synthetic model)")
    b.end_game_fearless()
    print(f"Game 2  Fearless-locked: {sorted(b.fearless_locked)}")
    try:
        b.pick("red", "Jinx")
    except ValueError as e:
        print(f"        re-picking Jinx correctly rejected: {e}")
    b.pick("blue", "Ahri"); b.pick("blue", "Vi")       # second synergy pair
    b.pick("red", "Orianna"); b.pick("red", "Sejuani")
    print(f"        blue picks {b.blue_picks}  red picks {b.red_picks}  "
          f"P(blue wins) = {wp.predict(b.features()):.3f} (synthetic model)")

if __name__ == "__main__":
    main()
