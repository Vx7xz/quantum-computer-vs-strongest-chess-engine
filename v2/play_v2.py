#!/usr/bin/env python3
"""
Quantum (IBM hardware) vs Stockfish 19 - every quantum move comes from one measurement
of the board-reading Grover circuit in quantum_brain.py. No classical scoring, no fallback:
if a job fails it is resubmitted; if it keeps failing the game stops and is saved.

  python play_v2.py --backend local              # dry run on the ideal simulator
  python play_v2.py --backend ibm --device ibm_marrakesh
"""
import argparse
import json
import os
import sys
import time
import warnings
from datetime import date

import chess
import chess.engine
import chess.pgn
from qiskit.transpiler import generate_preset_pass_manager

from quantum_brain import answer_key, build_circuit, enemy_squares, ideal_probs, move_table

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
STOCKFISH = os.path.join(HERE, "..", "stockfish", "stockfish-windows-x86-64-universal.exe")


class Quantum:
    def __init__(self, mode, device, shots):
        self.mode, self.shots = mode, shots
        if mode == "local":
            from qiskit.primitives import StatevectorSampler
            self.sampler, self.name, self.pm = StatevectorSampler(), "ideal simulator", None
            return
        from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2
        svc = QiskitRuntimeService()
        self.backend = svc.backend(device) if device else svc.least_busy(operational=True, simulator=False)
        self.name = self.backend.name
        self.pm = generate_preset_pass_manager(backend=self.backend, optimization_level=3)
        self.sampler = SamplerV2(mode=self.backend)
        self.sampler.options.dynamical_decoupling.enable = True

    def run(self, qc):
        isa = self.pm.run(qc) if self.pm else qc
        ops = isa.count_ops()
        twoq = sum(v for g, v in ops.items() if g in ("cz", "ecr", "cx"))
        for attempt in range(1, 6):
            try:
                job = self.sampler.run([isa], shots=self.shots)
                jid = job.job_id() if self.mode == "ibm" else None
                if jid:
                    print(f"    job {jid} on {self.name} (attempt {attempt})", flush=True)
                bits = job.result()[0].data.c
                return bits.get_bitstrings(), bits.get_counts(), twoq, isa.depth(), jid
            except Exception as e:                       # network / job error: resubmit same circuit
                print(f"    job failed: {e!r}; retrying in 20s", flush=True)
                time.sleep(20)
        raise RuntimeError("quantum job kept failing")


def quantum_move(board, q, iterations, rec):
    moves, dests = move_table(board)
    qc = build_circuit(board, iterations)
    shots, counts, twoq, depth, jid = q.run(qc)
    valid = [int(b, 2) for b in shots if int(b, 2) < len(moves)]
    if not valid:
        raise RuntimeError("no shot landed on a legal move")
    idx = valid[0]                                       # the first measurement that is a legal move
    marked = answer_key(board)
    ideal = ideal_probs(board, iterations)
    rec.update({
        "job": jid, "backend": q.name, "qubits": qc.num_qubits, "twoq": twoq, "depth": depth,
        "shots": q.shots, "valid_shots": len(valid), "chosen_index": idx,
        "first_shots": [int(b, 2) for b in shots[:12]],
        "enemy_squares": [chess.square_name(s) for s in enemy_squares(board)],
        "legal": [{"san": board.san(m), "uci": m.uci(), "to": chess.square_name(t),
                   "count": counts.get(format(i, f"0{qc.cregs[0].size}b"), 0),
                   "ideal_p": float(ideal[i]), "marked": i in marked}
                  for i, (m, t) in enumerate(zip(moves, dests))],
        "pad_count": sum(v for k, v in counts.items() if int(k, 2) >= len(moves)),
        "capture_hits": sum(counts.get(format(i, f"0{qc.cregs[0].size}b"), 0) for i in marked),
        "ideal_p_capture": float(ideal[marked].sum()) if marked else 0.0,
    })
    m = moves[idx]
    print(f"    {len(moves)} legal, {len(marked)} captures, {twoq} two-qubit gates, depth {depth}; "
          f"valid {len(valid)}/{q.shots}, capture hits {rec['capture_hits']}, "
          f"ideal P(capture) {rec['ideal_p_capture']:.2f}", flush=True)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["local", "ibm"], default="local")
    ap.add_argument("--device", default=None)
    ap.add_argument("--shots", type=int, default=512)
    ap.add_argument("--iterations", type=int, default=1)
    ap.add_argument("--think", type=float, default=0.5, help="Stockfish seconds per move (full strength)")
    ap.add_argument("--out", default="game_v2.json")
    ap.add_argument("--pgn", default="game_v2.pgn")
    ap.add_argument("--max-plies", type=int, default=400)
    a = ap.parse_args()

    q = Quantum(a.backend, a.device, a.shots)
    engine = chess.engine.SimpleEngine.popen_uci(STOCKFISH)
    sf_name = engine.id.get("name", "Stockfish")
    board = chess.Board()
    log = {"white": f"Quantum computer ({q.name})", "black": f"{sf_name} (full strength)",
           "backend": q.name, "date": date.today().isoformat(), "iterations": a.iterations,
           "shots": a.shots, "stockfish_think_s": a.think, "plies": []}

    def save():
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(log, f, indent=1)

    print(f"{log['white']} (white) vs {log['black']} (black)\n", flush=True)
    try:
        while not board.is_game_over(claim_draw=True) and board.ply() < a.max_plies:
            num = f"{board.fullmove_number}{'.' if board.turn else '...'}"
            rec = {"fen_before": board.fen(), "t_start": time.time()}
            if board.turn == chess.WHITE:
                print(f"{num} quantum thinking", flush=True)
                move = quantum_move(board, q, a.iterations, rec)
                rec["player"] = "quantum"
            else:
                move = engine.play(board, chess.engine.Limit(time=a.think)).move
                rec["player"] = "stockfish"
            rec.update({"san": board.san(move), "uci": move.uci(), "seconds": round(time.time() - rec["t_start"], 2)})
            board.push(move)
            rec["fen_after"] = board.fen()
            log["plies"].append(rec)
            save()
            print(f"{num} {rec['san']}  [{rec['player']}, {rec['seconds']}s]", flush=True)
    finally:
        engine.quit()

    oc = board.outcome(claim_draw=True)
    log.update({"result": board.result(claim_draw=True), "termination": oc.termination.name if oc else "unfinished"})
    save()
    game = chess.pgn.Game.from_board(board)
    game.headers.update({"Event": "Quantum computer vs Stockfish", "Site": q.name,
                         "Date": date.today().strftime("%Y.%m.%d"),
                         "White": log["white"], "Black": log["black"], "Result": log["result"]})
    with open(a.pgn, "w", encoding="utf-8") as f:
        print(game, file=f)
    print(f"\n{board}\n\nResult {log['result']} ({log['termination']})", flush=True)
    sys.exit(0 if oc else 1)


if __name__ == "__main__":
    main()
