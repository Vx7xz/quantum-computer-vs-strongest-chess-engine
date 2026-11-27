"""Each move cluster, simulated exactly, must fire with probability sin^2(theta/2) of the fixed formula."""
import random
import sys

import chess
import numpy as np
from qiskit import QuantumCircuit, QuantumRegister
from qiskit.quantum_info import Statevector

from quantum_brain_v3 import FACTS, add_cluster, build_circuits, ideal_p


def cluster_p(board, move):
    m, d = QuantumRegister(1, "m"), QuantumRegister(len(FACTS), "d")
    qc = QuantumCircuit(m, d)
    add_cluster(qc, m[0], list(d), board, move)
    return Statevector(qc).probabilities([0])[1]


def main():
    rng = random.Random(7)
    worst, n = 0.0, 0
    b = chess.Board()
    for _ in range(400):
        if b.is_game_over() or b.ply() > 80:
            b = chess.Board()
        moves = list(b.legal_moves)
        for mv in rng.sample(moves, min(4, len(moves))):
            worst = max(worst, abs(cluster_p(b, mv) - ideal_p(b, mv)))
            n += 1
        b.push(rng.choice(moves))
    qcs, moves, _ = build_circuits(chess.Board("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1"))
    print(f"{n} clusters checked, worst |sim - formula| = {worst:.1e}; "
          f"48-move position -> {len(qcs)} circuits, qubits {[q.num_qubits for q in qcs]}")
    sys.exit(0 if worst < 1e-9 else 1)


if __name__ == "__main__":
    main()
