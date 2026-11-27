#!/usr/bin/env python3
"""
Quantum (IBM hardware, brain v4) vs Stockfish 19 full strength.

Every quantum move = one IBM job: K copies of the brain circuit for every legal move, each copy
packed in a different order so a move sits on different physical qubits in each copy.
The move played is read straight off the chip: the first joint shot (shot s of every copy) in
which all K copies of exactly one move fired. No scores are computed or compared on the regular
computer, and there is no fallback move: if no joint shot names a move, the same circuits are
sent again; if that keeps failing the game stops and is saved (--resume continues).

  python play_v4.py --backend local                 # dry run, ideal simulator
  python play_v4.py --backend ibm --device ibm_marrakesh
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
import numpy as np
from qiskit.transpiler import generate_preset_pass_manager

import quantum_brain_v5 as B

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
STOCKFISH = os.path.join(HERE, "..", "stockfish", "stockfish-windows-x86-64-universal.exe")


class Chip:
    def __init__(self, mode, device, shots, copies):
        self.mode, self.shots, self.copies = mode, shots, copies
        if mode == "local":
            self.name, self.rng = "ideal simulator", np.random.default_rng(1)
            return
        from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2
        self.svc = QiskitRuntimeService()
        self.backend = self.svc.backend(device) if device else self.svc.least_busy(operational=True, simulator=False)
        self.name = self.backend.name
        self.pm = generate_preset_pass_manager(backend=self.backend, optimization_level=2)
        self.sampler = SamplerV2(mode=self.backend)
        self.sampler.options.dynamical_decoupling.enable = True

    def fired(self, board):
        """fires[c] = bool array [shots, n_moves]: did move j's vote read 1 in copy c at shot s."""
        n = board.legal_moves.count()
        orders = B.layout_orders(n, self.copies)
        if self.mode == "local":
            moves = list(board.legal_moves)
            p = np.array([B.ideal_p(B.move_facts(board, m)) for m in moves])
            return [self.rng.random((self.shots, n)) < p for _ in orders], None, 0
        circuits, owners = [], []
        for order in orders:
            qcs, own, _ = B.build_circuits(board, order)
            circuits += qcs
            owners += own
        isas = [self.pm.run(c) for c in circuits]
        twoq = sum(sum(v for g, v in i.count_ops().items() if g in ("cz", "ecr", "cx")) for i in isas)
        job = self.sampler.run(isas, shots=self.shots)
        print(f"    job {job.job_id()} on {self.name} ({len(isas)} circuits, {self.shots} shots)", flush=True)
        res = job.result()
        fires = [np.zeros((self.shots, n), bool) for _ in orders]
        per_copy = len(circuits) // len(orders)
        for k, (r, own) in enumerate(zip(res, owners)):
            fires[k // per_copy][:, own] = r.data.c.to_bool_array(order="little")
        return fires, job.job_id(), twoq / n / len(orders)


READ = "most"


def quantum_move(board, chip, rec):
    moves = list(board.legal_moves)
    facts = [B.move_facts(board, m) for m in moves]
    jobs, read = [], 0
    for attempt in range(1, 7):
        try:
            fires, jid, twoq = chip.fired(board)
        except Exception as e:  # a failed job is resubmitted; it never becomes a move
            print(f"    job failed: {e!r}; retrying in 30s", flush=True)
            time.sleep(30)
            continue
        jobs.append(jid)
        if READ == "most":            # user's choice (2026-11-27): the regular computer may count shots
            counts = np.sum([f.sum(axis=0) for f in fires], axis=0)
            idx = int(np.argmax(counts))
            k = s = None
            read = len(fires) * len(fires[0])
            break
        # each copy is measured twice per joint shot: 16 circuits x 2 = 32 copies
        copies = [f[0::2] for f in fires] + [f[1::2] for f in fires]
        k, s, idx = B.pick_cascade(copies)
        if idx is not None:
            read += s + 1
            break
        read += len(copies[0])
        print(f"    no joint shot named exactly one move ({len(copies[0])} read); asking the chip again", flush=True)
    else:
        raise RuntimeError("the chip gave no answer after 6 jobs")
    unanimous = np.logical_and.reduce(copies[:k]) if READ != "most" else np.zeros((1, len(moves)), bool)
    rate = np.mean([f.mean(axis=0) for f in fires], axis=0)        # for the video only
    agree = unanimous.sum(axis=0)                                   # for the video only
    rec.update({
        "jobs": jobs, "read": READ, "backend": chip.name, "shots": chip.shots, "copies": chip.copies, "twoq_per_move": twoq,
        "chosen_index": idx, "joint_shot": s, "joint_shots_read": read, "agree_copies": k,
        "legal": [{"san": board.san(m), "uci": m.uci(), "ideal_p": B.ideal_p(facts[i]),
                   "fire_rate": float(rate[i]), "unanimous": int(agree[i]),
                   "count": int(sum(f[:, i].sum() for f in fires)),
                   "facts": {k: bool(v) for k, v in facts[i].items()}, "words": B.describe(facts[i])}
                  for i, m in enumerate(moves)],
    })
    ib = max(range(len(moves)), key=lambda i: rec["legal"][i]["ideal_p"])
    rec["ideal_best_index"] = ib
    rec["matches_ideal"] = abs(rec["legal"][idx]["ideal_p"] - rec["legal"][ib]["ideal_p"]) < 1e-9
    top = sorted(range(len(moves)), key=lambda i: -rate[i])[:3]
    print(f"    played {rec['legal'][idx]['san']} ({READ}) | most fired: "
          + ", ".join(f"{rec['legal'][i]['san']} {rate[i]:.3f} (ideal p {rec['legal'][i]['ideal_p']:.2f})" for i in top)
          + f" | {twoq:.0f} two-qubit gates per move copy", flush=True)
    return moves[idx]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["local", "ibm"], default="local")
    ap.add_argument("--device", default=None)
    ap.add_argument("--shots", type=int, default=1200)
    ap.add_argument("--copies", type=int, default=16)
    ap.add_argument("--weights", default="weights_v4c.json")
    ap.add_argument("--read", choices=["most", "cascade"], default="most",
                    help="most = regular computer counts shots, plays the most-fired move; cascade = chip-only pick")
    ap.add_argument("--think", type=float, default=0.5, help="Stockfish seconds per move (full strength)")
    ap.add_argument("--out", default="game_v4.json")
    ap.add_argument("--pgn", default="game_v4.pgn")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--max-plies", type=int, default=400)
    ap.add_argument("--fen", default=chess.STARTING_FEN, help="start position (e.g. queen odds)")
    ap.add_argument("--skill", type=int, default=None, help="Stockfish Skill Level (0 = weakest)")
    ap.add_argument("--depth", type=int, default=None, help="Stockfish search depth limit")
    a = ap.parse_args()
    B.W.update(json.load(open(os.path.join(HERE, a.weights))))
    global READ
    READ = a.read

    chip = Chip(a.backend, a.device, a.shots, a.copies)
    engine = chess.engine.SimpleEngine.popen_uci(STOCKFISH)
    if a.skill is not None:
        engine.configure({"Skill Level": a.skill})
    sf_limit = chess.engine.Limit(depth=a.depth) if a.depth else chess.engine.Limit(time=a.think)
    board = chess.Board(a.fen)
    log = {"white": f"Quantum computer ({chip.name})", "black": f"{engine.id.get('name', 'Stockfish')}" + (f" (skill {a.skill}, depth {a.depth}" + (", queen odds)" if "q" not in a.fen.split()[0] else ")") if a.skill is not None else " (full strength)"),
           "backend": chip.name, "date": date.today().isoformat(), "brain": "v5", "weights": B.W,
           "shots": a.shots, "copies": a.copies, "read": a.read, "stockfish_think_s": a.think, "start_fen": a.fen, "stockfish_skill": a.skill, "stockfish_depth": a.depth, "plies": []}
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
                move = engine.play(board, sf_limit).move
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
    game = chess.pgn.Game.from_board(board)  # keeps the odds start position (FEN header)
    game.headers.update({"Event": "Quantum computer vs Stockfish (brain v5)", "Site": chip.name,
                         "Date": date.today().strftime("%Y.%m.%d"), "White": log["white"], "Black": log["black"],
                         "Result": log["result"]})
    with open(a.pgn, "w", encoding="utf-8") as f:
        print(game, file=f)
    print(f"\n{board}\n\nResult {log['result']} ({log['termination']})", flush=True)
    sys.exit(0 if oc else 1)


if __name__ == "__main__":
    main()
