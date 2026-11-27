"""Offline tuning of the brain's fixed angles (no quantum hardware). For every scored position it
computes what the chip would do under the v4 reading rule (first joint shot where all K copies of
exactly one move fired) with a hardware noise model, and the expected win-probability loss."""
import json
import math
import os
import sys

import chess
import numpy as np

import quantum_brain_v4 as B

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "v3"))
import quantum_brain_v3 as V3  # noqa: E402

NAMES = [n for n, _ in B.TERMS]
# measured on ibm_marrakesh in the v3 rematch (ideal p -> real fire rate), ~55 two-qubit gates/move
V3HW = (np.array([0, .19, .42, .61, .93, 1.0]), np.array([.20, .337, .478, .595, .722, .75]))
NOISE = {
    "v3hw": lambda p: np.interp(p, *V3HW),
    "mid": lambda p: 0.12 + 0.72 * p,
    "clean": lambda p: 0.06 + 0.86 * p,
}


def load():
    pos = []
    for d in json.load(open("positions.json")):
        b = chess.Board(d["fen"])
        last_to = chess.parse_square(d["last"][2:4]) if d["last"] else None
        moves = [m for m in b.legal_moves if m.uci() in d["wp"]]
        M = np.array([[all(int(f[k]) == v for k, v in cond.items()) for _, cond in B.TERMS]
                      for f in (B.move_facts(b, m, last_to) for m in moves)], float)
        wp = np.array([d["wp"][m.uci()] for m in moves])
        p3 = np.array([V3.ideal_p(b, m) for m in moves])
        pos.append((M, wp, p3))
    return pos


def evaluate(pos, w, k, noise, shots=600):
    loss, fail, top = [], [], []
    for M, wp, _ in pos:
        p = np.sin((M @ w) / 2) ** 2
        q = np.clip(noise(p) ** k, 1e-300, 1 - 1e-12)
        odds = q / (1 - q)
        P = odds / odds.sum()
        loss.append(wp.max() - (P * wp).sum())
        A = math.exp(np.log1p(-q).sum()) * odds.sum()
        fail.append((1 - A) ** shots)
        top.append(P[wp.argmax()])
    return float(np.mean(loss)), float(np.mean(fail)), float(np.mean(top))


def baselines(pos):
    v3, rnd = [], []
    for _, wp, p3 in pos:
        best = np.isclose(p3, p3.max())
        v3.append(wp.max() - wp[best].mean())
        rnd.append(wp.max() - wp.mean())
    return float(np.mean(v3)), float(np.mean(rnd))


def tune(pos, w0, k, noise, shots=600, fail_cost=0.3, rounds=5):
    w = w0.copy()
    obj = lambda w: (lambda l, f, _: l + fail_cost * f)(*evaluate(pos, w, k, noise, shots))  # noqa: E731
    best = obj(w)
    for step in (0.4, 0.2, 0.1, 0.05):
        for _ in range(rounds):
            improved = False
            for i in range(len(w)):
                for d in (step, -step):
                    t = w.copy()
                    t[i] = round(t[i] + d, 3)
                    v = obj(t)
                    if v < best - 1e-6:
                        w, best, improved = t, v, True
            if not improved:
                break
    return w


INIT = {"safe": 1.4, "cap1_safe": 0.7, "cap1_pawn": 0.7, "cap3_safe": 0.5, "cap3_cheap": 0.5,
        "cap5_safe": 0.3, "cap5_cheap": 0.3, "recap": 0.5, "attacker": 0.5, "rescue": 0.8,
        "develop": 0.4, "castle": 0.6, "centre": 0.3, "edge": -0.5, "early": -0.5, "promo": 1.5, "check": 0.1}

if __name__ == "__main__":
    pos = load()
    train, test = pos[0::2], pos[1::2]
    v3, rnd = baselines(test)
    print(f"{len(pos)} positions. test-half expected loss: random {rnd:.4f} | v3 ideal argmax {v3:.4f}")
    w0 = np.array([INIT[n] for n in NAMES])
    results = {}
    for noise in sys.argv[1:] or ["mid"]:
        for k in (4, 6, 8, 10, 12):
            w = tune(train, w0, k, NOISE[noise])
            l, f, t = evaluate(test, w, k, NOISE[noise])
            l0, f0, _ = evaluate(test, w0, k, NOISE[noise])
            print(f"noise {noise:5s} K={k:2d}: test loss {l:.4f} (init {l0:.4f}) fail {f:.3f} P(best) {t:.2f} | "
                  + " ".join(f"{n}={x:+.2f}" for n, x in zip(NAMES, w)), flush=True)
            results[f"{noise}_{k}"] = dict(zip(NAMES, map(float, w)))
    json.dump(results, open("tuned.json", "w"), indent=1)
