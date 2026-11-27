"""Check that each brain copy, run as a real circuit (exact statevector), fires with exactly the
probability the knowledge table says, for random positions and random angles."""
import random

import chess
import numpy as np
from qiskit.quantum_info import Statevector

import quantum_brain_v5 as B

rng = random.Random(3)
worst = 0.0
for trial in range(300):
    b = chess.Board()
    for _ in range(rng.randrange(0, 40)):
        if b.is_game_over():
            break
        b.push(rng.choice(list(b.legal_moves)))
    if b.is_game_over():
        continue
    m = rng.choice(list(b.legal_moves))
    w = {name: rng.uniform(-1.2, 1.8) * (rng.random() < 0.8) for name, _ in B.TERMS}
    facts = B.move_facts(b, m)
    qc = B.QuantumCircuit(3)
    B.add_brain(qc, 0, 1, 2, facts, w)
    probs = Statevector(qc).probabilities([1])
    worst = max(worst, abs(probs[1] - B.ideal_p(facts, w)))
print(f"max |circuit - table| over 300 random moves: {worst:.2e}")
assert worst < 1e-9
