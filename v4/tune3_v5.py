"""Third tuning pass (offline): the regular computer may now count shots, so the move played is
the one whose vote qubit fired most (summed over all copies). Tune the chip's fixed angles for
that reading: bonus-only, no sum past pi. Ties in the ideal table are scored as a coin flip."""
import json
import math

import numpy as np

import tune2_v5 as T2


def argmax_loss(pos, w):
    out, wrapped, n = [], 0, 0
    for M, wp in pos:
        th = M @ w
        wrapped += np.sum(th > math.pi + 0.05); n += len(th)
        p = np.sin(th / 2) ** 2
        top = np.isclose(p, p.max(), atol=0.02)          # closer than the chip can tell apart = coin flip
        out.append(wp.max() - wp[top].mean())
    return float(np.mean(out)), wrapped / n


def tune(pos, w):
    f = lambda w: (lambda l, wr: l + 2.0 * wr)(*argmax_loss(pos, w))  # noqa: E731
    best = f(w)
    for step in (0.3, 0.15, 0.08, 0.04):
        for _ in range(5):
            imp = False
            for i in range(len(w)):
                for d in (step, -step):
                    t = w.copy(); t[i] = round(min(3.0, max(0.0, t[i] + d)), 3)
                    v = f(t)
                    if v < best - 1e-7:
                        w, best, imp = t, v, True
            if not imp:
                break
    return w


if __name__ == "__main__":
    pos = T2.load(["positions.json", "positions2.json"])
    rng = np.random.default_rng(0); idx = rng.permutation(len(pos))
    train = [pos[i] for i in idx[: len(pos) * 2 // 3]]; test = [pos[i] for i in idx[len(pos) * 2 // 3:]]
    hand = np.array([json.load(open("weights_v4b.json"))[n] for n in T2.NAMES])
    print("hand tiers: test %.4f" % argmax_loss(test, hand)[0])
    ws = []
    for seed in range(3):
        w0 = hand if seed == 0 else np.clip(hand * np.random.default_rng(seed).uniform(0.6, 1.4, len(hand)), 0, 3)
        w = tune(train, w0)
        tr, te = argmax_loss(train, w), argmax_loss(test, w)
        print(f"start {seed}: train {tr[0]:.4f} test {te[0]:.4f} wrapped {te[1]:.2%}", flush=True)
        ws.append((te[0], w))
    te, w = min(ws, key=lambda x: x[0])
    w = tune(pos, w)                                   # final polish on all data
    print("final (all data) loss %.4f" % argmax_loss(pos, w)[0])
    out = {n: float(x) for n, x in zip(T2.NAMES, w)}
    print(out)
    json.dump(out, open("weights_v4c.json", "w"), indent=1)
