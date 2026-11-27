"""
Quantum brain v3 - one qubit per legal move, shallow enough to survive real hardware.

Split of work
  Regular computer = referee + camera only. It lists the legal moves (the rules) and
  copies raw facts about the two squares each move touches into qubits:
      v1 / v3 / v5   an enemy piece sits on the target square worth >= 1 / 3 / 5
      hit            enemy pieces can reach the target square
      threat         enemy pieces can reach the square my piece is leaving
      attacker       the enemy piece on the target square is attacking one of my pieces
  It never adds, weighs, compares or chooses.

  Quantum chip = judgement + choice. Each move qubit starts at |0> and is turned toward |1>
  by controlled rotations: a bonus only turns the qubit when the fact-qubits allow it
  (for example "only if the target square is safe"). The wiring is fixed chess knowledge
  (piece values, don't hang pieces, save attacked pieces, opening principles) and depends
  only on which piece moves where, never on the facts' values. All move qubits are measured
  together, many times; the move whose qubit fired most often is played.
"""
import math

import chess
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister
from qiskit.circuit.library import RYGate

VAL = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 100}
FACTS = ["v1", "v3", "v5", "hit", "threat", "attacker"]

# fixed knowledge, radians of rotation, identical for every position. Every move qubit starts at |0>
# (an unsafe quiet move gets no rotation at all), and the tiers are spread wide so real-hardware
# noise cannot reorder them: weakening ~19%, normal ~42%, developing ~61%, castling ~71%,
# free captures and rescues ~75-97%. Totals stay below pi, so more knowledge = more firing.
THETA0, K = 0.0, 1.0          # (kept so callers can report "points" = radians)
W = {
    "base": 0.0,
    "safe": 0.9,             # target square out of the enemy's reach
    "normal": 0.5,           # ... and the move breaks no basic principle
    "develop": 0.4, "castle": 0.6, "centre2": 0.35, "centre1": 0.15, "check": 0.1, "queen_promo": 1.5,
    "cap1": 0.7, "cap3": 0.5, "cap5": 0.3,                          # capture value, thermometer: 1 / 3 / 5
    "pawn_takes_piece": 0.6,  # a pawn capturing a piece wins material even if recaptured
    "remove_attacker": 0.5,   # capturing a piece that is attacking one of mine
    "rescue": {chess.KNIGHT: 0.8, chess.BISHOP: 0.8, chess.ROOK: 1.0, chess.QUEEN: 1.2},
}


def move_facts(board: chess.Board, move: chess.Move) -> dict:
    """Raw observations of the current board only: who stands on the squares, who can reach them."""
    us, them = board.turn, not board.turn
    f, t = move.from_square, move.to_square
    victim = board.piece_at(t)
    if board.is_en_passant(move):
        victim = chess.Piece(chess.PAWN, them)
    v = VAL[victim.piece_type] if victim and victim.color == them else 0
    return {"v1": v >= 1, "v3": v >= 3, "v5": v >= 5,
            "hit": board.is_attacked_by(them, t),
            "threat": board.is_attacked_by(them, f),
            "attacker": bool(victim and victim.color == them and not board.is_en_passant(move) and
                             any(board.piece_type_at(s) != chess.PAWN
                                 for s in board.attacks(t) & board.occupied_co[us]))}


def principles(board: chess.Board, move: chess.Move) -> float:
    """Opening / king-safety principles read from the move itself (piece and squares), no board facts."""
    p = board.piece_at(move.from_square)
    back = 0 if board.turn == chess.WHITE else 7
    start_pawn = 1 if board.turn == chess.WHITE else 6
    fr, ff = chess.square_rank(move.from_square), chess.square_file(move.from_square)
    tr, tf = chess.square_rank(move.to_square), chess.square_file(move.to_square)
    cap = board.is_capture(move)
    weakening = (p.piece_type == chess.PAWN and ff in (0, 5, 6, 7) and not cap) \
        or (p.piece_type == chess.KING and not board.is_castling(move)) \
        or (p.piece_type == chess.KNIGHT and tf in (0, 7)) \
        or (p.piece_type in (chess.KNIGHT, chess.BISHOP) and tr == back) \
        or (p.piece_type in (chess.ROOK, chess.QUEEN) and board.fullmove_number <= 10 and not cap)
    a = 0.0 if weakening else W["normal"]
    if board.is_castling(move):
        a += W["castle"]
    elif p.piece_type in (chess.KNIGHT, chess.BISHOP) and fr == back and 1 <= tf <= 6:
        a += W["develop"]
    elif p.piece_type == chess.PAWN and ff in (3, 4) and not cap:
        a += W["centre2"] if (fr == start_pawn and abs(move.to_square - move.from_square) == 16) else W["centre1"]
    if board.gives_check(move):
        a += W["check"]
    return a


def terms(board: chess.Board, move: chess.Move):
    """Circuit wiring for one move: list of (angle, {fact: required value}).
    Built from which piece moves where (rules + fixed knowledge), never from the facts' values."""
    pt = board.piece_at(move.from_square).piece_type
    M = VAL[pt]
    out = []
    if move.promotion == chess.QUEEN:
        out.append((W["queen_promo"], {}))
    good = W["safe"] + principles(board, move)
    # the main bonus only counts when the target square is out of the enemy's reach
    out.append((good, {} if pt == chess.KING else {"hit": 0}))   # legal king moves are never attacked
    for c, key in ((1, "cap1"), (3, "cap3"), (5, "cap5")):
        cond = {f"v{c}": 1}
        if c < M and pt != chess.KING:            # taking something cheaper only counts if it can't be taken back
            cond["hit"] = 0
        out.append((W[key], cond))
    if pt == chess.PAWN:
        out.append((W["pawn_takes_piece"], {"v3": 1}))
    out.append((W["remove_attacker"], {"attacker": 1}))
    if pt in W["rescue"]:                          # attacked piece steps to a safe empty square
        out.append((W["rescue"][pt], {"threat": 1, "hit": 0, "v1": 0}))
    return out


def ideal_theta(board, move, facts=None):
    facts = facts or move_facts(board, move)
    return sum(a for a, cond in terms(board, move) if all(int(facts[k]) == v for k, v in cond.items()))


def ideal_p(board, move):
    return math.sin(ideal_theta(board, move) / 2) ** 2


def add_cluster(qc, m, data, board, move):
    """One move: load its facts into the data qubits, then the controlled rotations."""
    facts = move_facts(board, move)
    for k, q in zip(FACTS, data):
        if facts[k]:
            qc.x(q)
    for angle, cond in terms(board, move):
        if abs(angle) < 1e-9:
            continue
        if not cond:
            qc.ry(angle, m)
            continue
        ctrls = [data[FACTS.index(k)] for k in cond]
        state = "".join(str(cond[k]) for k in reversed(list(cond)))   # qiskit: first control = rightmost bit
        qc.append(RYGate(angle).control(len(ctrls), ctrl_state=state), ctrls + [m])
    return facts


def layout_orders(n: int):
    """Four fixed orderings of the moves. Packing the clusters in a different order puts each
    move on different physical qubits, so one bad qubit cannot decide a move."""
    idx = list(range(n))
    return [idx, idx[::-1], idx[0::2] + idx[1::2], (idx[1::2] + idx[0::2])[::-1]]


def build_circuits(board: chess.Board, per_circuit: int = 16, order=None):
    """All legal moves (in `order`, default generation order), packed into circuits of
    <= per_circuit clusters (7 qubits each). Circuit k measures moves[k*per_circuit : ...] into creg 'c'."""
    moves = list(board.legal_moves)
    if order is not None:
        moves = [moves[i] for i in order]
    circuits, facts = [], []
    for s in range(0, len(moves), per_circuit):
        chunk = moves[s:s + per_circuit]
        m = QuantumRegister(len(chunk), "move")
        d = QuantumRegister(len(chunk) * len(FACTS), "fact")
        c = ClassicalRegister(len(chunk), "c")
        qc = QuantumCircuit(m, d, c)
        for i, mv in enumerate(chunk):
            facts.append(add_cluster(qc, m[i], d[i * len(FACTS):(i + 1) * len(FACTS)], board, mv))
        qc.measure(m, c)
        circuits.append(qc)
    return circuits, moves, facts


def decide(fire_counts):
    """The move whose qubit fired most often (ties broken by the lowest index; with real shot
    noise exact ties are rare). This is only reading the chip's answer: no chess knowledge."""
    best = max(fire_counts)
    return fire_counts.index(best)


def describe(facts, board, move):
    """Plain words for the video: what the chip's rotations rewarded for this move."""
    out = []
    if facts["v1"]:
        victim = board.piece_at(move.to_square)
        out.append(f"takes a {chess.piece_name(victim.piece_type) if victim else 'pawn'}")
    if facts["attacker"]:
        out.append("removes an attacker")
    out.append("lands on a safe square" if not facts["hit"] else "lands where the enemy reaches")
    if facts["threat"]:
        out.append("piece was under attack")
    return out
