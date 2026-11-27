"""Tuning data only (no quantum hardware): white-to-move positions from realistic games, with a
Stockfish score for every legal move, so candidate brains can be compared offline."""
import json
import math
import os
import random
import sys

import chess
import chess.engine

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "v3"))
from quantum_brain_v3 import ideal_p  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
SF = os.path.join(HERE, "..", "stockfish", "stockfish-windows-x86-64-universal.exe")


def wp(score):
    """White's win probability (lichess formula) from a PovScore."""
    s = score.white()
    if s.is_mate():
        return 1.0 if s > chess.engine.Cp(0) else 0.0
    return 1 / (1 + math.exp(-0.00368208 * s.score()))


def main():
    rng = random.Random(int(sys.argv[1]) if len(sys.argv) > 1 else 7)
    n_games = int(sys.argv[2]) if len(sys.argv) > 2 else 12
    out_name = sys.argv[3] if len(sys.argv) > 3 else "positions.json"
    eng = chess.engine.SimpleEngine.popen_uci(SF)
    fens = []
    last = None
    for name in (("../v3/game_v3.json", "../v3/game_v3a.json", "../v2/game_v2.json", "game_v4a.json") if out_name == "positions.json" else ("game_v4a.json",)):
        last = None
        for p in json.load(open(os.path.join(HERE, name), encoding="utf-8"))["plies"]:
            if p["player"] == "quantum":
                fens.append((p["fen_before"], last))
            last = p["uci"]
    for g in range(n_games):
        b = chess.Board()
        while not b.is_game_over() and b.ply() < 90:
            if b.turn == chess.WHITE:
                fens.append((b.fen(), b.peek().uci() if b.move_stack else None))
                moves = list(b.legal_moves)
                w = [ideal_p(b, m) ** 4 + 1e-3 for m in moves]
                b.push(rng.choices(moves, w)[0])
            else:
                b.push(eng.play(b, chess.engine.Limit(time=0.05)).move)
        print(f"game {g}: {b.ply()} plies, {len(fens)} positions", flush=True)
    data = []
    for i, (fen, last) in enumerate(fens):
        b = chess.Board(fen)
        n = b.legal_moves.count()
        info = eng.analyse(b, chess.engine.Limit(depth=11), multipv=n)
        scores = {inf["pv"][0].uci(): wp(inf["score"]) for inf in info}
        data.append({"fen": fen, "last": last, "wp": scores})
        if i % 50 == 0:
            print(f"scored {i}/{len(fens)}", flush=True)
    eng.quit()
    json.dump(data, open(os.path.join(HERE, out_name), "w"))
    print(f"saved {len(data)} positions")


if __name__ == "__main__":
    main()
