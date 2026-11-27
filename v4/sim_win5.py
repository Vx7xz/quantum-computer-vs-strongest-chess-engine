"""Offline only: v4 brain with an emulated noisy chip (real fire-rate mapping measured on
ibm_marrakesh, per-qubit bias, shot noise, most-fired wins) vs weakened Stockfish levels."""
import json, os, sys, random
import chess, chess.engine
import numpy as np
import quantum_brain_v5 as B

SF = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "stockfish", "stockfish-windows-x86-64-universal.exe")
B.W.update(json.load(open(sys.argv[1] if len(sys.argv) > 1 else "weights_v4c.json")))
rng = np.random.default_rng(5)

def chip_pick(b):
    moves = list(b.legal_moves)
    p = np.array([B.ideal_p(B.move_facts(b, m)) for m in moves])
    rate = 0.274 + 0.458 * p + rng.normal(0, 0.03 / 4, len(p))
    counts = rng.binomial(6400, np.clip(rate, 0, 1))
    return moves[int(np.argmax(counts))]

def game(eng, limit):
    b = chess.Board()
    while not b.is_game_over(claim_draw=True) and b.ply() < 300:
        b.push(chip_pick(b) if b.turn else eng.play(b, limit).move)
    return b.result(claim_draw=True), b.ply()

eng = chess.engine.SimpleEngine.popen_uci(SF)
for name, opts, limit in (("skill0 depth1", {"Skill Level": 0}, chess.engine.Limit(depth=1)),
                          ("skill0 0.05s", {"Skill Level": 0}, chess.engine.Limit(time=0.05)),
                          ("nodes1", {"Skill Level": 0}, chess.engine.Limit(nodes=1))):
    eng.configure(opts)
    res = [game(eng, limit) for _ in range(int(sys.argv[2]) if len(sys.argv) > 2 else 6)]
    print(name, [r for r in res], flush=True)
eng.quit()
