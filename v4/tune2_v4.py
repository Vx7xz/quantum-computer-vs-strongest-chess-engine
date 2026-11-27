"""Second tuning pass (offline, no hardware). Fixes two things found in game 3:
 - angles may never add past pi (a wrapped sum turned a safe recapture into ~0%);
 - the chip's reading rule is now the cascade (strictest agreement the chip produced, 32 copies
   down to 8), modelled with the real noise measured on ibm_marrakesh in game 3."""
import json
import math
import sys

import chess
import numpy as np

import quantum_brain_v4 as B

NAMES = [n for n, _ in B.TERMS]
REAL = lambda p: 0.274 + 0.458 * p          # measured in game 3: ideal p -> real fire rate  # noqa: E731
LEVELS = list(range(32, 7, -4))
S = 600


def load(files):
    pos = []
    for fn in files:
        for d in json.load(open(fn)):
            b = chess.Board(d["fen"])
            last_to = chess.parse_square(d["last"][2:4]) if d["last"] else None
            moves = [m for m in b.legal_moves if m.uci() in d["wp"]]
            M = np.array([[all(int(f[k]) == v for k, v in cond.items()) for _, cond in B.TERMS]
                          for f in (B.move_facts(b, m, last_to) for m in moves)], float)
            pos.append((M, np.array([d["wp"][m.uci()] for m in moves])))
    return pos


def score(pos, w, wrap_cost=0.05):
    loss, bad = [], 0
    for M, wp in pos:
        th = M @ w
        bad += np.sum((th > math.pi + 0.15) | (th < -0.15))
        h = REAL(np.sin(th / 2) ** 2)
        reach, P = 1.0, np.zeros(len(wp))
        for k in LEVELS:
            q = np.clip(h ** k, 1e-300, 1 - 1e-12)
            odds = q / (1 - q)
            A = math.exp(np.log1p(-q).sum()) * odds.sum()
            ok = 1 - (1 - A) ** S
            P += reach * ok * odds / odds.sum()
            reach *= 1 - ok
        P += reach / len(wp)
        loss.append(wp.max() - (P * wp).sum())
    n_moves = sum(len(wp) for _, wp in pos)
    return float(np.mean(loss)), bad / n_moves, float(np.mean(loss)) + wrap_cost * bad / n_moves


def tune(pos, w, rounds=4):
    best = score(pos, w)[2]
    for step in (0.3, 0.15, 0.08):
        for _ in range(rounds):
            improved = False
            for i in range(len(w)):
                for d in (step, -step):
                    t = w.copy()
                    t[i] = round(min(3.0, max(-1.5, t[i] + d)), 3)
                    v = score(pos, t)[2]
                    if v < best - 1e-6:
                        w, best, improved = t, v, True
            if not improved:
                break
    return w


if __name__ == "__main__":
    files = sys.argv[1:] or ["positions.json"]
    pos = load(files)
    rng = np.random.default_rng(0)
    idx = rng.permutation(len(pos))
    train = [pos[i] for i in idx[: len(pos) * 2 // 3]]
    test = [pos[i] for i in idx[len(pos) * 2 // 3:]]
    old = np.array([json.load(open("weights_v4.json"))[n] for n in NAMES])
    print(f"{len(pos)} positions; game-3 angles: test loss {score(test, old)[0]:.4f}, wrapped moves {score(test, old)[1]:.1%}", flush=True)
    # start: game-3 angles squeezed so no sum wraps, plus a hand-made tiered brain
    hand = {"safe": 1.2, "cap1_safe": 0.6, "cap1_pawn": 0.5, "cap3_safe": 0.6, "cap3_cheap": 0.8, "cap5_safe": 0.3,
            "cap5_cheap": 0.3, "recap": 0.6, "attacker": 0.3, "rescue": 1.5, "develop": 0.5, "castle": 1.0,
            "centre": 0.4, "edge": -0.5, "early": -0.4, "promo": 1.5, "check": 0.1}
    best = None
    for w0 in (np.clip(old * 0.6, -1.5, 3.0), np.array([hand[n] for n in NAMES])):
        w = tune(train, w0)
        tr, te = score(train, w), score(test, w)
        print(f"  tuned: train {tr[0]:.4f} test {te[0]:.4f} wrapped {te[1]:.2%}", flush=True)
        if best is None or tr[2] < best[0]:
            best = (tr[2], w)
    w = best[1]
    print("chosen:", dict(zip(NAMES, map(float, w))))
    json.dump(dict(zip(NAMES, map(float, w))), open("weights_v4b.json", "w"), indent=1)
