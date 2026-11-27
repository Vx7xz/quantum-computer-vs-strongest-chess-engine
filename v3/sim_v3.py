"""Tuning only (no quantum hardware): emulate the chip's shots from the ideal probabilities plus
bit-flip noise, play Stockfish, and score the quantum side with a quick engine review."""
import argparse
import math
import os
import random
import statistics

import chess
import chess.engine

from quantum_brain_v3 import ideal_p

SF = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "stockfish", "stockfish-windows-x86-64-universal.exe")


def pick(board, rng, mode, eps, shots=2000):
    """Emulated chip: each move qubit fires with its ideal p, bent by a per-qubit readout error in
    [eps/2, 2*eps], sampled with real shot noise; the most-fired move is played."""
    moves = list(board.legal_moves)
    if mode == "random":
        return rng.choice(moves)
    counts = []
    for m in moves:
        p = ideal_p(board, m)
        e = rng.uniform(eps / 2, 2 * eps) if eps else 0.0
        p = p * (1 - e) + (1 - p) * e
        counts.append(sum(rng.random() < p for _ in range(shots)))
    return moves[counts.index(max(counts))]


def wp(score, pov):
    s = score.pov(pov)
    if s.is_mate():
        return 1.0 if s > chess.engine.Cp(0) else 0.0
    return 1 / (1 + math.exp(-0.00368208 * s.score()))


def cp(score, pov):
    s = score.pov(pov)
    if s.is_mate():
        return (3000 - 50 * abs(s.mate() or 0)) * (1 if s > chess.engine.Cp(0) else -1)
    return max(-2000, min(2000, s.score()))


def game(eng, ana, rng, mode, eps, think):
    b = chess.Board()
    accs, blunders, moves, live = [], 0, 0, []
    while not b.is_game_over(claim_draw=True) and b.ply() < 200:
        if b.turn == chess.WHITE:
            before = ana.analyse(b, chess.engine.Limit(depth=10))["score"]
            mv = pick(b, rng, mode, eps)
            b.push(mv)
            after = ana.analyse(b, chess.engine.Limit(depth=10))["score"] if not b.is_game_over() else None
            if after is None:
                after = chess.engine.PovScore(chess.engine.MateGiven if b.is_checkmate() else chess.engine.Cp(0), chess.WHITE)
            loss = max(0.0, wp(before, chess.WHITE) - wp(after, chess.WHITE))
            accs.append(max(0, min(100, 103.1668 * math.exp(-0.04354 * loss * 100) - 3.1669)))
            blunders += (cp(before, chess.WHITE) - cp(after, chess.WHITE)) >= 300
            if abs(cp(before, chess.WHITE)) < 400:
                live.append(max(0, min(1000, cp(before, chess.WHITE) - cp(after, chess.WHITE))))
            moves += 1
        else:
            b.push(eng.play(b, chess.engine.Limit(time=think)).move)
    return moves, statistics.mean(accs), blunders, b.result(claim_draw=True), live


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=4)
    ap.add_argument("--think", type=float, default=0.05)
    a = ap.parse_args()
    eng = chess.engine.SimpleEngine.popen_uci(SF)
    ana = chess.engine.SimpleEngine.popen_uci(SF)
    for mode, eps in (("random", 0), ("v3", 0.0), ("v3", 0.03)):
        rng = random.Random(11)
        res = [game(eng, ana, rng, mode, eps, a.think) for _ in range(a.games)]
        print(f"{mode:6s} eps={eps:.2f}: moves {[r[0] for r in res]} mean {statistics.mean(r[0] for r in res):.1f} | "
              f"accuracy {statistics.mean(r[1] for r in res):.1f} | blunders/game {statistics.mean(r[2] for r in res):.1f} | "
              f"cp loss while undecided {statistics.mean(x for r in res for x in r[4]):.0f} "
              f"(over {sum(len(r[4]) for r in res)} moves)", flush=True)
    eng.quit(); ana.quit()


if __name__ == "__main__":
    main()
