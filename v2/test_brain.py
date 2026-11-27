"""Check the full circuit (QROM + board oracle + diffusion) against the textbook Grover formula."""
import random
import sys

import chess
import numpy as np
from qiskit.quantum_info import Statevector

from quantum_brain import answer_key, build_circuit, ideal_probs, move_table

FENS = [
    chess.STARTING_FEN,
    "r1bqkbnr/pppp1ppp/2n5/4p3/3PP3/5N2/PPP2PPP/RNBQKB1R b KQkq - 0 3",     # exd4 / Nxd4 captures
    "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3",       # en passant exf6
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",  # 48 legal moves
]


def marginal(qc, n):
    sv = Statevector(qc.remove_final_measurements(inplace=False))
    p = sv.probabilities()
    out = np.zeros(2 ** n)
    for idx, v in enumerate(p):
        out[idx & (2 ** n - 1)] += v           # move register = lowest n qubits
    return out


def main():
    rng = random.Random(1)
    fens = list(FENS)
    b = chess.Board()
    while len(fens) < 10:                      # plus random positions from random games
        if b.is_game_over() or b.ply() > 60:
            b = chess.Board()
        b.push(rng.choice(list(b.legal_moves)))
        if rng.random() < 0.15:
            fens.append(b.fen())
    worst = 0
    for fen in fens:
        board = chess.Board(fen)
        moves, _ = move_table(board)
        qc = build_circuit(board, 1)
        n = qc.cregs[0].size
        got = marginal(qc, n)
        want = ideal_probs(board, 1)
        err = float(np.abs(got - want).max())
        worst = max(worst, err)
        marked = answer_key(board)
        caps = sorted(board.san(moves[i]) for i in marked)
        truth = sorted(board.san(m) for m in moves if board.is_capture(m))
        assert caps == truth, (fen, caps, truth)
        p_cap = float(want[marked].sum()) if marked else 0.0
        print(f"{len(moves):3d} moves  {len(marked):2d} captures  qubits {qc.num_qubits:2d}  "
              f"P(capture) ideal {p_cap:.2f} vs random {len(marked) / len(want):.2f}  max|sim-formula| {err:.1e}")
    print("worst error", worst)
    sys.exit(0 if worst < 1e-9 else 1)


if __name__ == "__main__":
    main()
