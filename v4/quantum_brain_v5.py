"""
Quantum brain v4 - the chip judges AND chooses.

Regular computer = referee + camera only.
  It lists the legal moves (the rules) and writes plain observations about each move into
  qubits: who stands on the target square, who can reach which square, which kind of piece is
  moving, from which file/rank. It never weighs, compares or chooses, and every move gets the
  very same circuit - only the observations written into it differ.

Quantum chip = judgement + choice.
  The brain is one fixed circuit per move: a vote qubit between two "fact ports". The ports are
  rewritten with one observation after another (always the same order), and after each write a
  controlled rotation turns the vote toward |1>. The rotation angles are the chip's chess
  knowledge (piece values, don't hang pieces, rescue attacked pieces, opening principles); a
  rotation only acts when the ports allow it, so every piece of judgement is a real two- or
  three-qubit gate executed on the chip.
  16 copies of the brain run on different physical qubits, each measured twice per joint shot
  (32 copies in all). The move is chosen by the chip's own measurements: the first joint shot in
  which all copies of exactly one move fired (strictest agreement the chip produced, see
  pick_cascade).
"""
import math

import chess
import numpy as np
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister

FACTS = ["hit", "threat", "v1", "v3", "v5", "m3", "m5", "m9", "attacker", "recap",
         "castle", "home", "centre", "edge", "early", "promo", "check",
         "mate", "hang1", "hang3", "allows_mate"]

FACT_WORDS = {
    "hit": "an enemy piece can reach the target square",
    "threat": "an enemy piece can reach the square the piece leaves",
    "v1": "an enemy piece stands on the target square",
    "v3": "an enemy knight, bishop, rook or queen stands on the target square",
    "v5": "an enemy rook or queen stands on the target square",
    "m3": "the moving piece is not a pawn",
    "m5": "the moving piece is a rook, queen or king",
    "m9": "the moving piece is a queen or king",
    "attacker": "the enemy piece on the target square attacks one of my pieces",
    "recap": "the target square is where the enemy just moved",
    "castle": "the move is castling",
    "home": "a piece (not a pawn) leaves its own back rank",
    "centre": "the piece starts on the d- or e-file",
    "edge": "the piece starts on the a-, f-, g- or h-file",
    "early": "we are in the first 10 moves",
    "promo": "a pawn becomes a queen",
    "check": "the move gives check",
    "mate": "the move gives checkmate",
    "hang1": "after the move, one of my pieces can be taken for free",
    "hang3": "after the move, one of my knights, bishops, rooks or queen can be taken for free",
    "allows_mate": "after the move, the enemy has a checkmate",
}

# The brain: fixed for every move of every position. Each term = (name, {fact: value it needs}).
# At most two facts per term, so each term is one rotation controlled by the two fact ports.
# All angles are bonuses (>= 0) and no legal move's sum passes pi, so more knowledge = more firing.
# (Game 3 used quantum_brain_v4a.py: it had penalty terms and sums that wrapped past pi.)
TERMS = [
    ("safe_pawn", {"hit": 0, "m3": 0}),
    ("safe_piece", {"hit": 0, "m3": 1}),
    ("cap1_safe", {"v1": 1, "hit": 0}),
    ("cap1_pawn", {"v1": 1, "m3": 0}),
    ("cap3_safe", {"v3": 1, "hit": 0}),
    ("cap3_cheap", {"v3": 1, "m5": 0}),
    ("cap5_safe", {"v5": 1, "hit": 0}),
    ("cap5_cheap", {"v5": 1, "m9": 0}),
    ("recap", {"recap": 1, "m9": 0}),
    ("attacker", {"attacker": 1}),
    ("rescue", {"threat": 1, "hit": 0}),
    ("develop", {"home": 1, "m5": 0}),
    ("castle", {"castle": 1}),
    ("centre", {"centre": 1, "m3": 0}),
    ("promo", {"promo": 1}),
    ("check", {"check": 1, "hit": 0}),
    ("keep1", {"hang1": 0}),
    ("keep3", {"hang3": 0}),
    ("no_mate_against", {"allows_mate": 0}),
    ("mate", {"mate": 1}),
]

# Rotation angles (radians) = the chip's knowledge. Tuned offline (tune_v4.py), never per position.
W = {name: 0.0 for name, _ in TERMS}


def move_facts(board: chess.Board, move: chess.Move, last_to=None) -> dict:
    """Plain observations of the board and the move. No values are added or compared here."""
    us, them = board.turn, not board.turn
    f, t = move.from_square, move.to_square
    mt = board.piece_type_at(f)
    victim = board.piece_at(t)
    ep = board.is_en_passant(move)
    if ep:
        victim = chess.Piece(chess.PAWN, them)
    vt = victim.piece_type if victim and victim.color == them else None
    if last_to is None and board.move_stack:
        last_to = board.peek().to_square
    back = 0 if us == chess.WHITE else 7
    return {
        "hit": board.is_attacked_by(them, t),
        "threat": board.is_attacked_by(them, f),
        "v1": vt is not None,
        "v3": vt in (chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN),
        "v5": vt in (chess.ROOK, chess.QUEEN),
        "m3": mt != chess.PAWN,
        "m5": mt in (chess.ROOK, chess.QUEEN, chess.KING),
        "m9": mt in (chess.QUEEN, chess.KING),
        "attacker": bool(vt and not ep and any(board.piece_type_at(s) != chess.PAWN
                                               for s in board.attacks(t) & board.occupied_co[us])),
        "recap": last_to is not None and t == last_to,
        "castle": board.is_castling(move),
        "home": mt != chess.PAWN and chess.square_rank(f) == back,
        "centre": chess.square_file(f) in (3, 4),
        "edge": chess.square_file(f) in (0, 5, 6, 7),
        "early": board.fullmove_number <= 10,
        "promo": move.promotion == chess.QUEEN,
        "check": board.gives_check(move),
        **after_facts(board, move),
    }


VALUE = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 100}


def after_facts(board, move):
    """Observations of the board one move later (the regular computer plays the move on a scratch
    board and looks; it never scores anything)."""
    us = board.turn
    b = board.copy(stack=False)
    b.push(move)
    hang1 = hang3 = False
    for sq, piece in b.piece_map().items():
        if piece.color != us or piece.piece_type == chess.KING or not b.is_attacked_by(not us, sq):
            continue
        cheapest = min(VALUE[b.piece_type_at(a)] for a in b.attackers(not us, sq))
        if not b.is_attacked_by(us, sq) or cheapest < VALUE[piece.piece_type]:
            hang1 = True
            hang3 |= piece.piece_type != chess.PAWN
    allows = False
    if not b.is_game_over():
        for r in b.legal_moves:
            b.push(r)
            allows = b.is_checkmate()
            b.pop()
            if allows:
                break
    return {"mate": b.is_checkmate(), "hang1": hang1, "hang3": hang3, "allows_mate": allows}


def active_terms(weights=None):
    w = W if weights is None else weights
    return [(name, cond, w[name]) for name, cond in TERMS if abs(w[name]) > 1e-9]


def ideal_theta(facts, weights=None):
    """What the circuit computes, written out (for tests and the video only - never used to play)."""
    return sum(a for _, cond, a in active_terms(weights) if all(int(facts[k]) == v for k, v in cond.items()))


def ideal_p(facts, weights=None):
    return math.sin(ideal_theta(facts, weights) / 2) ** 2


def add_brain(qc, port_a, vote, port_b, facts, weights=None):
    """One copy of the brain for one move. The same gate sequence for every move; only the
    X gates that write the observations into the ports depend on the board."""
    written = {port_a: 0, port_b: 0}

    def write(port, value):                      # camera: put an observation into a port
        if written[port] != value:
            qc.x(port)
            written[port] = value

    for _, cond, angle in active_terms(weights):
        lits = list(cond.items())
        ports = [port_a, port_b][:len(lits)]
        for port, (fact, _) in zip(ports, lits):
            write(port, int(facts[fact]))
        flips = [port for port, (_, need) in zip(ports, lits) if need == 0]
        for port in flips:                       # brain: "needs this to be false" = flip the port
            qc.x(port)
        if len(ports) == 1:                      # controlled-RY, exact
            qc.ry(angle / 2, vote)
            qc.cx(ports[0], vote)
            qc.ry(-angle / 2, vote)
            qc.cx(ports[0], vote)
        else:                                    # doubly-controlled RY (Gray code), exact
            a, b = ports
            for sign, ctrl in ((1, a), (-1, b), (1, a), (-1, b)):
                qc.ry(sign * angle / 4, vote)
                qc.cx(ctrl, vote)
        for port in flips:
            qc.x(port)


def layout_orders(n: int, copies: int):
    """Different packings of the moves, so each copy of a move sits on different physical qubits."""
    idx = list(range(n))
    orders = []
    for c in range(copies):
        step = [1, 3, 5, 7, 11, 13, 17, 19][c % 8]
        while math.gcd(step, n) != 1:
            step += 2
        start = (c * 7) % n
        o = [(start + i * step) % n for i in range(n)]
        orders.append(o[::-1] if c % 2 else o)
    return orders


def build_circuits(board: chess.Board, order, per_circuit: int = 48, weights=None):
    """One copy of the brain for every legal move (in `order`), packed into as few circuits as
    possible (<= per_circuit moves each, split evenly). Returns circuits and, for each, the move
    index behind each measured bit."""
    moves = list(board.legal_moves)
    circuits, owners = [], []
    parts = -(-len(order) // per_circuit)
    size = -(-len(order) // parts)
    for s in range(0, len(order), size):
        chunk = order[s:s + size]
        q = QuantumRegister(3 * len(chunk), "q")
        c = ClassicalRegister(len(chunk), "c")
        qc = QuantumCircuit(q, c)
        for i, j in enumerate(chunk):
            add_brain(qc, q[3 * i], q[3 * i + 1], q[3 * i + 2], move_facts(board, moves[j]), weights)
        qc.measure([q[3 * i + 1] for i in range(len(chunk))], c)
        circuits.append(qc)
        owners.append(chunk)
    return circuits, owners, moves


def pick(unanimous_rows):
    """Read the chip's choice: the first joint shot in which exactly one move fired in every copy.
    unanimous_rows[s][j] = True if move j read 1 in all copies at joint shot s. No scores, no
    comparing - a joint shot either names exactly one move or says nothing."""
    for s, row in enumerate(unanimous_rows):
        named = [j for j, x in enumerate(row) if x]
        if len(named) == 1:
            return s, named[0]
    return None, None


LEVELS = list(range(32, 7, -4))


def pick_cascade(copies, levels=LEVELS):
    """copies[c] = bool array [joint shots, moves] for each copy (in a fixed order).
    Listen for the strictest agreement the chip actually produced: a joint shot where all 32
    copies of exactly one move fired; if the chip never said that, all of the first 28 copies;
    and so on down to 8. The rule never looks at how good a move is - only at the bits."""
    for k in levels:
        if k > len(copies):
            continue
        s, idx = pick(np.logical_and.reduce(copies[:k]))
        if idx is not None:
            return k, s, idx
    return None, None, None


def describe(facts):
    """Plain words for the video: what the chip saw about this move."""
    out = []
    if facts["v1"]:
        out.append("captures")
    if facts["recap"]:
        out.append("hits back where the enemy just moved")
    if facts["attacker"]:
        out.append("removes an attacker")
    out.append("lands on a safe square" if not facts["hit"] else "lands where the enemy reaches")
    if facts["threat"]:
        out.append("piece was under attack")
    if facts["castle"]:
        out.append("castles")
    return out
