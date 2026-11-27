#!/usr/bin/env python3
"""
Quantum vs Stockfish — chess game where an IBM quantum computer plays one side
and Stockfish plays the other.

How the quantum player picks a move:
  1. Score EVERY legal move with a cheap 1-ply heuristic
     (material, hanging pieces, checks, mate).
  2. Turn the scores into probabilities (softmax) and load them into a quantum
     state with amplitude encoding: |psi> = sum_i sqrt(p_i) |i>
     on 8 qubits = 256 slots, enough for every legal move (max 218).
     Deep circuit -> on real hardware noise pushes it toward random play.
  3. Measure on the QPU. The first measured shot is the move played.
     The counts are printed so you can see the distribution the QPU produced.

Usage:
  # local ideal simulator (no IBM account needed)
  python quantum_vs_stockfish.py --backend local

  # real IBM hardware (least busy device)
  python quantum_vs_stockfish.py --backend ibm --token YOUR_IBM_API_KEY

  # specific device, quantum plays black, weaker Stockfish
  python quantum_vs_stockfish.py --backend ibm --device ibm_torino --quantum-color black --elo 1350

Requirements:
  pip install qiskit qiskit-ibm-runtime chess
  + a Stockfish binary (https://stockfishchess.org/download/) on PATH or via --stockfish
"""

import argparse
import glob
import json
import math
import os
import shutil
import sys
import time
from datetime import date

import chess
import chess.engine
import chess.pgn
from qiskit import QuantumCircuit
from qiskit.circuit.library import StatePreparation

PIECE_VALUE = {
    chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3,
    chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 0,
}
CENTER = {chess.D4, chess.E4, chess.D5, chess.E5}


# ---------------------------------------------------------------- heuristic
def material(board: chess.Board, color: bool) -> int:
    return sum(PIECE_VALUE[p.piece_type] * (1 if p.color == color else -1)
               for p in board.piece_map().values())


def score_move(board: chess.Board, move: chess.Move) -> float:
    """Cheap 1-ply score from the mover's point of view (higher = better)."""
    me = board.turn
    moving = board.piece_at(move.from_square)
    board.push(move)
    try:
        if board.is_checkmate():
            return 1000.0
        if board.is_stalemate() or board.is_insufficient_material():
            return -5.0
        s = float(material(board, me))
        # penalty if the moved piece now hangs (attacked, not defended)
        to = move.to_square
        if board.is_attacked_by(not me, to) and not board.is_attacked_by(me, to):
            s -= PIECE_VALUE[moving.piece_type]
        # also penalise leaving our biggest other piece hanging
        worst = 0
        for sq, p in board.piece_map().items():
            if p.color == me and sq != to and p.piece_type != chess.KING:
                if board.is_attacked_by(not me, sq) and not board.is_attacked_by(me, sq):
                    worst = max(worst, PIECE_VALUE[p.piece_type])
        s -= worst
        if board.is_check():
            s += 0.5
        if to in CENTER:
            s += 0.2
        if move.promotion:
            s += 1.0
        return s
    finally:
        board.pop()


def candidate_moves(board: chess.Board, k: int, temperature: float):
    scored = sorted(((score_move(board, m), m) for m in board.legal_moves),
                    key=lambda x: x[0], reverse=True)[:k]
    best = scored[0][0]
    weights = [math.exp((s - best) / temperature) for s, _ in scored]
    total = sum(weights)
    probs = [w / total for w in weights]
    return [m for _, m in scored], [s for s, _ in scored], probs


# ---------------------------------------------------------------- quantum
def build_circuit(probs, n):
    amps = [math.sqrt(p) for p in probs] + [0.0] * (2 ** n - len(probs))
    norm = math.sqrt(sum(a * a for a in amps))
    amps = [a / norm for a in amps]
    qc = QuantumCircuit(n, n)
    qc.append(StatePreparation(amps), range(n))
    qc.measure(range(n), range(n))
    return qc


class QuantumSampler:
    def __init__(self, mode, token=None, instance=None, device=None, shots=64):
        self.mode, self.shots = mode, shots
        if mode == "local":
            from qiskit.primitives import StatevectorSampler
            from qiskit.transpiler import generate_preset_pass_manager
            self.sampler, self.name = StatevectorSampler(), "local statevector simulator"
            self.pm = generate_preset_pass_manager(basis_gates=["cx", "rz", "sx", "x"], optimization_level=3)
            return
        from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2
        from qiskit.transpiler import generate_preset_pass_manager
        kw = {"channel": "ibm_quantum_platform"}
        if token:
            kw["token"] = token
        if instance:
            kw["instance"] = instance
        service = QiskitRuntimeService(**kw)
        backend = (service.backend(device) if device
                   else service.least_busy(operational=True, simulator=False))
        self.backend, self.name = backend, backend.name
        self.pm = generate_preset_pass_manager(backend=backend, optimization_level=3)
        self.sampler = SamplerV2(mode=backend)

    def sample(self, qc):
        circ = self.pm.run(qc) if self.pm else qc
        job = self.sampler.run([circ], shots=self.shots)
        job_id = job.job_id() if self.mode == "ibm" else None
        if job_id:
            print(f"    job {job_id} submitted to {self.name}, waiting...", flush=True)
        data = job.result()[0].data
        bits = getattr(data, qc.cregs[0].name)
        cx = sum(v for k, v in circ.count_ops().items() if k in ("cx", "cz", "ecr", "rzz"))
        return bits.get_bitstrings(), bits.get_counts(), circ.depth(), cx, job_id


def quantum_move(board, qs, n_qubits, temperature, show=10, record=None):
    # ALL legal moves go into the quantum state (2^n_qubits slots; 8 qubits = 256 >= 218 max legal moves)
    moves, scores, probs = candidate_moves(board, 2 ** n_qubits, temperature)
    qc = build_circuit(probs, n_qubits)
    shots, counts, depth, cx, job_id = qs.sample(qc)
    # the first valid shot is the decision (noise can land on empty slots with no move)
    valid = [int(b, 2) for b in shots if int(b, 2) < len(moves)]
    idx = valid[0] if valid else 0
    print(f"    {n_qubits} qubits, {len(moves)} legal moves, transpiled depth {depth}, "
          f"2-qubit gates {cx}, valid shots {len(valid)}/{qs.shots}")
    for i, (m, s, p) in enumerate(zip(moves, scores, probs)):
        if i >= show and i != idx:
            continue
        c = counts.get(format(i, f"0{n_qubits}b"), 0)
        mark = "  <== played" if i == idx else ""
        print(f"      #{i:<3d} {board.san(m):8s} score {s:+6.1f}  p={p:.3f}  measured {c:3d}/{qs.shots}{mark}")
    if record is not None:
        record.update({"qubits": n_qubits, "legal": len(moves), "depth": depth, "twoq": cx,
                       "job": job_id, "valid": len(valid), "shots": qs.shots,
                       "candidates": [{"san": board.san(m), "score": s, "p": p,
                                       "count": counts.get(format(i, f"0{n_qubits}b"), 0)}
                                      for i, (m, s, p) in enumerate(zip(moves, scores, probs))],
                       "chosen_index": idx})
    return moves[idx]


# ---------------------------------------------------------------- game loop
class Tee:
    def __init__(self, path):
        self.f, self.out = open(path, "w", encoding="utf-8"), sys.stdout
    def write(self, x):
        self.out.write(x); self.f.write(x); self.f.flush()
    def flush(self):
        self.out.flush(); self.f.flush()


def find_stockfish():
    here = os.path.dirname(os.path.abspath(__file__))
    for pat in ("**/stockfish*.exe", "**/stockfish"):
        hits = [h for h in glob.glob(os.path.join(here, pat), recursive=True) if os.path.isfile(h)]
        if hits:
            return hits[0]
    return shutil.which("stockfish") or "/usr/games/stockfish"


def main():
    ap = argparse.ArgumentParser(description="IBM quantum computer vs Stockfish")
    ap.add_argument("--backend", choices=["local", "ibm"], default="local")
    ap.add_argument("--token", default=os.getenv("IBM_QUANTUM_TOKEN"),
                    help="IBM Quantum Platform API key (or env IBM_QUANTUM_TOKEN, or a saved account)")
    ap.add_argument("--instance", default=os.getenv("IBM_QUANTUM_INSTANCE"), help="IBM instance CRN (optional)")
    ap.add_argument("--device", help="e.g. ibm_torino; default = least busy")
    ap.add_argument("--shots", type=int, default=64)
    ap.add_argument("--qubits", type=int, default=8, help="8 qubits = 256 slots, covers every legal move")
    ap.add_argument("--temperature", type=float, default=0.5, help="lower = quantum player plays greedier")
    ap.add_argument("--quantum-color", choices=["white", "black"], default="white")
    ap.add_argument("--stockfish", default=find_stockfish())
    ap.add_argument("--elo", type=int, default=0, help="limit Stockfish strength (1320-3190); 0 = full strength")
    ap.add_argument("--think", type=float, default=0.1, help="Stockfish seconds per move")
    ap.add_argument("--max-plies", type=int, default=200)
    ap.add_argument("--pgn", default="quantum_vs_stockfish.pgn")
    ap.add_argument("--log", default="game_log.txt")
    ap.add_argument("--json", default="game_moves.json", help="per-move data (used to make the video)")
    a = ap.parse_args()
    if a.log:
        sys.stdout = Tee(a.log)

    if not os.path.exists(a.stockfish):
        sys.exit(f"Stockfish not found at '{a.stockfish}'. Install it or pass --stockfish PATH")

    qs = QuantumSampler(a.backend, a.token, a.instance, a.device, a.shots)
    engine = chess.engine.SimpleEngine.popen_uci(a.stockfish)
    if a.elo:
        engine.configure({"UCI_LimitStrength": True, "UCI_Elo": a.elo})

    q_color = chess.WHITE if a.quantum_color == "white" else chess.BLACK
    board = chess.Board()
    game = chess.pgn.Game()
    q_name, s_name = f"Quantum ({qs.name})", f"Stockfish{' ' + str(a.elo) if a.elo else ''}"
    game.headers.update({"Event": "Quantum vs Stockfish", "Date": date.today().strftime("%Y.%m.%d"),
                         "White": q_name if q_color else s_name,
                         "Black": s_name if q_color else q_name})
    node = game
    log = {"white": game.headers["White"], "black": game.headers["Black"], "backend": qs.name,
           "quantum_color": a.quantum_color, "qubits": a.qubits, "elo": a.elo, "plies": []}

    def save_json():
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump(log, f, indent=1)
    print(f"{game.headers['White']} (white)  vs  {game.headers['Black']} (black)\n")

    try:
        while not board.is_game_over(claim_draw=True) and board.ply() < a.max_plies:
            num = f"{board.fullmove_number}{'.' if board.turn else '...'}"
            rec = {"fen_before": board.fen()}
            t = time.time()
            if board.turn == q_color:
                print(f"{num} quantum thinking")
                move = quantum_move(board, qs, a.qubits, a.temperature, record=rec)
                who = f"Quantum  ({time.time() - t:.1f}s)"
                rec["player"] = "quantum"
            else:
                move = engine.play(board, chess.engine.Limit(time=a.think)).move
                who = "Stockfish"
                rec["player"] = "stockfish"
            san = board.san(move)
            rec.update({"san": san, "uci": move.uci(), "seconds": round(time.time() - t, 2)})
            board.push(move)
            rec["fen_after"] = board.fen()
            log["plies"].append(rec)
            save_json()
            node = node.add_variation(move)
            print(f"{num} {san:8s} [{who}]\n")
    except KeyboardInterrupt:
        print("\nstopped by user")
    finally:
        engine.quit()

    result = board.result(claim_draw=True)
    game.headers["Result"] = result
    oc = board.outcome(claim_draw=True)
    log.update({"result": result, "termination": oc.termination.name if oc else "unfinished"})
    save_json()
    print(board, "\n")
    print("Result:", result, "|", board.outcome(claim_draw=True).termination.name
          if board.outcome(claim_draw=True) else "unfinished")
    with open(a.pgn, "w") as f:
        print(game, file=f)
    print(f"PGN saved to {a.pgn}")


if __name__ == "__main__":
    main()
