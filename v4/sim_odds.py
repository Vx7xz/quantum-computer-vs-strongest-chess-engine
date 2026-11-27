"""Offline: brain v5 with emulated noisy chip vs weak Stockfish, with and without odds."""
import json, os, sys
import chess, chess.engine
import numpy as np
import quantum_brain_v5 as B
B.W.update(json.load(open(sys.argv[1])))
SF = os.path.join("..", "stockfish", "stockfish-windows-x86-64-universal.exe")
rng = np.random.default_rng(int(sys.argv[3]) if len(sys.argv) > 3 else 5)
START = {"queen odds": "rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
         "rook odds": "rnbqkbn1/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQq - 0 1"}
def pick(b):
    moves = list(b.legal_moves)
    p = np.array([B.ideal_p(B.move_facts(b, m)) for m in moves])
    counts = rng.binomial(6400, np.clip(0.274 + 0.458 * p + rng.normal(0, 0.0075, len(p)), 0, 1))
    return moves[int(np.argmax(counts))]
eng = chess.engine.SimpleEngine.popen_uci(SF)
n = int(sys.argv[2])
for name, opts, limit in (("skill0 depth1", {"Skill Level": 0}, chess.engine.Limit(depth=1)),
                          ("skill0 0.1s", {"Skill Level": 0}, chess.engine.Limit(time=0.1))):
    eng.configure(opts)
    for odds, fen in START.items():
        res = []
        for _ in range(n):
            b = chess.Board(fen)
            while not b.is_game_over(claim_draw=True) and b.ply() < 300:
                b.push(pick(b) if b.turn else eng.play(b, limit).move)
            res.append((b.result(claim_draw=True), b.ply()))
        print(f"{name} {odds}: {res}", flush=True)
eng.quit()
