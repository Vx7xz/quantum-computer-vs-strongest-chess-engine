"""
Quantum brain v2 - the circuit reads the board itself.

What the circuit is given (the same things a chess app gives any player):
  1. the legal moves, as "where does move i land"   -> a quantum lookup table (QROM)
  2. the board: which squares hold an enemy piece   -> the oracle's phase flips

What the circuit is NOT given: which moves are captures, or any score.
Inside the circuit, with every legal move held in superposition at once:
  - QROM:   |i>|king> -> |i>|dest(i)>         (look up where each move lands)
  - oracle: flip the phase if dest(i) holds an enemy piece (read the board)
  - QROM again to un-compute the destination (it is its own inverse)
  - Grover diffusion: interference amplifies the moves whose phase was flipped
Then one measurement on the quantum computer = the move it plays.

The destination register starts on the mover's own king square, so the padding
slots (indices >= number of legal moves) point at a square that can never hold
an enemy piece and are never marked.
"""
import math

import chess
import numpy as np
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister


def move_table(board: chess.Board):
    """Legal moves in a fixed order (python-chess generation order) and where each lands."""
    moves = list(board.legal_moves)
    return moves, [m.to_square for m in moves]


def enemy_squares(board: chess.Board):
    """The board as the circuit sees it: squares holding an enemy piece (+ the en-passant square)."""
    them = not board.turn
    sq = sorted(s for s, p in board.piece_map().items() if p.color == them)
    if board.ep_square is not None and board.has_legal_en_passant():
        sq.append(board.ep_square)
    return sq


def n_index_qubits(n_moves: int) -> int:
    return max(2, math.ceil(math.log2(max(n_moves, 2))))


def build_circuit(board: chess.Board, iterations: int = 1) -> QuantumCircuit:
    moves, dests = move_table(board)
    enemy = enemy_squares(board)
    king = board.king(board.turn)
    n = n_index_qubits(len(moves))

    m = QuantumRegister(n, "move")
    d = QuantumRegister(6, "dest")
    anc = QuantumRegister(1, "anc")
    ph = QuantumRegister(1, "phase")
    c = ClassicalRegister(n, "c")
    qc = QuantumCircuit(m, d, anc, ph, c)
    mq = list(m)

    for b in range(6):                       # dest register starts on own king square
        if (king >> b) & 1:
            qc.x(d[b])
    qc.x(ph[0]); qc.h(ph[0])                 # |->: flipping it = phase kickback
    qc.h(mq)                                 # every legal move at once

    def qrom():                              # |i>|king> <-> |i>|dest(i)>, self-inverse
        for i, to in enumerate(dests):
            flip = to ^ king
            if not flip:
                continue
            qc.mcx(mq, anc[0], ctrl_state=i)
            for b in range(6):
                if (flip >> b) & 1:
                    qc.cx(anc[0], d[b])
            qc.mcx(mq, anc[0], ctrl_state=i)

    def read_board():                        # phase -1 if the destination holds an enemy piece
        for s in enemy:
            qc.mcx(list(d), ph[0], ctrl_state=s)

    def diffusion():
        qc.h(mq); qc.x(mq)
        qc.h(mq[-1]); qc.mcx(mq[:-1], mq[-1]); qc.h(mq[-1])
        qc.x(mq); qc.h(mq)

    for _ in range(iterations):
        qrom(); read_board(); qrom(); diffusion()
    qc.measure(mq, c)
    return qc


def answer_key(board: chess.Board):
    """Which move indices the oracle marks. Used ONLY for logging / the video, never by the player."""
    moves, dests = move_table(board)
    enemy = set(enemy_squares(board))
    return [i for i, t in enumerate(dests) if t in enemy]


def ideal_probs(board: chess.Board, iterations: int = 1):
    """What a perfect (noise-free) quantum computer would measure, per index slot."""
    moves, _ = move_table(board)
    N = 2 ** n_index_qubits(len(moves))
    a = np.full(N, 1 / math.sqrt(N))
    marked = answer_key(board)
    for _ in range(iterations):
        a[marked] *= -1
        a = 2 * a.mean() - a
    return a ** 2
