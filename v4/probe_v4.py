"""Hardware probe: run the real v4 brain (K copies) on two positions from the v3 rematch, compare
each move's real fire rate with its ideal probability, and see which move the chip names."""
import json
import sys

import chess
import numpy as np

import quantum_brain_v4 as B
from play_v4 import Chip

chip = Chip("ibm", "ibm_marrakesh", shots=400, copies=12)
g = json.load(open("../v3/game_v3.json", encoding="utf-8"))
out = []
for ply in (10, 30):
    b = chess.Board()
    for p in g["plies"][:ply]:
        b.push_uci(p["uci"])
    fires, jid, twoq = chip.fired(b)
    moves = list(b.legal_moves)
    ip = [B.ideal_p(B.move_facts(b, m)) for m in moves]
    rate = np.mean([f.mean(axis=0) for f in fires], axis=0)
    s, idx = B.pick(np.logical_and.reduce(fires))
    job = chip.svc.job(jid)
    qs = job.metrics().get("usage", {}).get("quantum_seconds")
    print(f"ply {ply}: {len(moves)} moves, {twoq:.0f} 2q/move, QPU {qs}s, chip named "
          f"{b.san(moves[idx]) if idx is not None else None} at joint shot {s}", flush=True)
    for i in sorted(range(len(moves)), key=lambda i: -ip[i])[:6]:
        print(f"   {b.san(moves[i]):6s} ideal {ip[i]:.2f} real {rate[i]:.3f}")
    out.append({"ply": ply, "job": jid, "qpu_s": qs, "ideal": ip, "rate": rate.tolist(),
                "per_copy": [f.mean(axis=0).tolist() for f in fires], "pick": [s, idx]})
json.dump(out, open("probe_v4.json", "w"), indent=1)
