#!/usr/bin/env python3
"""
Quantum (IBM hardware, brain v3) vs Stockfish 19 full strength.
Every quantum move = one IBM job: all legal moves evaluated at once by quantum_brain_v3,
on 4 different qubit layouts (384 shots each); the move whose qubits fired most often is played. No classical scoring, no fallback move:
a failed job is resubmitted; if it keeps failing the game stops and is saved (--resume continues).

  python play_v3.py --backend local                 # dry run, ideal simulator (exact cluster probabilities)
  python play_v3.py --backend ibm --device ibm_marrakesh
"""
import argparse
import json
import os
import random
import sys
import time
import warnings
from datetime import date

import chess
import chess.engine
import chess.pgn
from qiskit.transpiler import generate_preset_pass_manager

from quantum_brain_v3 import build_circuits, decide, describe, ideal_p, ideal_theta, K, THETA0, layout_orders

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
STOCKFISH = os.path.join(HERE, "..", "stockfish", "stockfish-windows-x86-64-universal.exe")


class Chip:
    def __init__(self, mode, device, shots):
        self.mode, self.shots = mode, shots
        if mode == "local":
            self.name, self.rng = "ideal simulator", random.Random(1)
            return
        from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2
        self.svc = QiskitRuntimeService()
        self.backend = self.svc.backend(device) if device else self.svc.least_busy(operational=True, simulator=False)
        self.name = self.backend.name
        self.pm = generate_preset_pass_manager(backend=self.backend, optimization_level=2)
        self.sampler = SamplerV2(mode=self.backend)
        self.sampler.options.dynamical_decoupling.enable = True
        # twirling off: probes showed a lower floor for unwanted moves without it

    def fire_counts(self, board, moves):
        """How many of the shots each move qubit read 1, summed over the 4 qubit layouts."""
        if self.mode == "local":                 # exact per-qubit probabilities, sampled
            return [sum(self.rng.random() < ideal_p(board, m) for _ in range(self.shots)) for m in moves], None, 0, 0
        orders = layout_orders(len(moves))
        circuits, owner = [], []                 # owner[k] = original move index of each measured bit
        for order in orders:
            qcs, _, _ = build_circuits(board, order=order)
            for s, qc in zip(range(0, len(order), 16), qcs):
                circuits.append(qc)
                owner.append(order[s:s + 16])
        isas = [self.pm.run(c) for c in circuits]
        twoq = sum(sum(v for g, v in i.count_ops().items() if g in ("cz", "ecr", "cx")) for i in isas) // len(orders)
        depth = max(i.depth() for i in isas)
        per = self.shots // len(orders)
        for attempt in range(1, 6):
            try:
                job = self.sampler.run(isas, shots=per)
                print(f"    job {job.job_id()} on {self.name} ({len(isas)} circuits, attempt {attempt})", flush=True)
                counts = [0] * len(moves)
                for r, own in zip(job.result(), owner):
                    for j, x in zip(own, r.data.c.to_bool_array(order="little").sum(axis=0)):
                        counts[j] += int(x)
                return counts, job.job_id(), twoq, depth
            except Exception as e:
                print(f"    job failed: {e!r}; retrying in 30s", flush=True)
                time.sleep(30)
        raise RuntimeError("quantum job kept failing")


def quantum_move(board, chip, rec):
    circuits, moves, facts = build_circuits(board)
    counts, jid, twoq, depth = chip.fire_counts(board, moves)
    idx = decide(counts)
    rec.update({
        "job": jid, "backend": chip.name, "shots": chip.shots, "layouts": 4, "circuits": len(circuits),
        "qubits": sum(c.num_qubits for c in circuits), "twoq": twoq, "depth": depth, "chosen_index": idx,
        "legal": [{"san": board.san(m), "uci": m.uci(), "count": counts[i], "ideal_p": ideal_p(board, m),
                   "points": round((ideal_theta(board, m, facts[i]) - THETA0) / K, 2),
                   "facts": {k: bool(v) for k, v in facts[i].items()},
                   "words": describe(facts[i], board, m)}
                  for i, m in enumerate(moves)],
    })
    ideal_best = max(range(len(moves)), key=lambda i: rec["legal"][i]["ideal_p"])
    rec["ideal_best_index"] = ideal_best
    rec["matches_ideal"] = abs(rec["legal"][idx]["ideal_p"] - rec["legal"][ideal_best]["ideal_p"]) < 1e-9
    top = sorted(range(len(moves)), key=lambda i: -counts[i])[:3]
    print("    " + ", ".join(f"{rec['legal'][i]['san']} {counts[i]}/{chip.shots} (ideal {rec['legal'][i]['ideal_p']:.2f})"
                          for i in top) + f" | {twoq} two-qubit gates | matches ideal top: {rec['matches_ideal']}", flush=True)
    return moves[idx]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["local", "ibm"], default="local")
    ap.add_argument("--device", default=None)
    ap.add_argument("--shots", type=int, default=1536)
    ap.add_argument("--think", type=float, default=0.5, help="Stockfish seconds per move (full strength)")
    ap.add_argument("--out", default="game_v3.json")
    ap.add_argument("--pgn", default="game_v3.pgn")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--max-plies", type=int, default=400)
    a = ap.parse_args()

    chip = Chip(a.backend, a.device, a.shots)
    engine = chess.engine.SimpleEngine.popen_uci(STOCKFISH)
    board = chess.Board()
    log = {"white": f"Quantum computer ({chip.name})", "black": f"{engine.id.get('name', 'Stockfish')} (full strength)",
           "backend": chip.name, "date": date.today().isoformat(), "brain": "v3", "shots": a.shots,
           "stockfish_think_s": a.think, "plies": []}
    if a.resume and os.path.exists(a.out):
        log = json.load(open(a.out, encoding="utf-8"))
        for p in log["plies"]:
            board.push_uci(p["uci"])
        print(f"resumed after {len(log['plies'])} plies", flush=True)

    def save():
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(log, f, indent=1)

    print(f"{log['white']} (white) vs {log['black']} (black)\n", flush=True)
    try:
        while not board.is_game_over(claim_draw=True) and board.ply() < a.max_plies:
            num = f"{board.fullmove_number}{'.' if board.turn else '...'}"
            rec = {"fen_before": board.fen(), "t_start": time.time()}
            if board.turn == chess.WHITE:
                print(f"{num} quantum thinking ({board.legal_moves.count()} legal moves)", flush=True)
                move = quantum_move(board, chip, rec)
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
    game.headers.update({"Event": "Quantum computer vs Stockfish (brain v3)", "Site": chip.name,
                         "Date": date.today().strftime("%Y.%m.%d"), "White": log["white"], "Black": log["black"],
                         "Result": log["result"]})
    with open(a.pgn, "w", encoding="utf-8") as f:
        print(game, file=f)
    print(f"\n{board}\n\nResult {log['result']} ({log['termination']})", flush=True)
    sys.exit(0 if oc else 1)


if __name__ == "__main__":
    main()
