"""Offline tuning of brain v5 for the most-fired reading. Non-mate sums are kept <= 1.55 rad so
the checkmate term (1.7 rad) always fires most and nothing wraps past pi."""
import json, math, time
import numpy as np
import tune2_v5 as T2

NAMES = T2.NAMES
MI = NAMES.index("mate")
CAP = 1.55

def loss(pos, w):
    out, over = [], 0
    for M, wp in pos:
        th = M @ w
        other = th - M[:, MI] * w[MI]
        over += np.sum(np.maximum(0, other - CAP))
        p = np.sin(th / 2) ** 2
        out.append(wp.max() - wp[np.isclose(p, p.max(), atol=0.04)].mean())
    return float(np.mean(out)), over

def tune(pos, w):
    f = lambda w: (lambda l, o: l + 0.05 * o)(*loss(pos, w))
    best = f(w)
    for step in (0.2, 0.1, 0.05, 0.025):
        for _ in range(5):
            imp = False
            for i in range(len(w)):
                if i == MI: continue
                for d in (step, -step):
                    t = w.copy(); t[i] = round(min(1.5, max(0.0, t[i] + d)), 3)
                    v = f(t)
                    if v < best - 1e-7: w, best, imp = t, v, True
            if not imp: break
    return w

t0 = time.time()
pos = T2.load(["positions.json", "positions2.json"])
print(f"loaded {len(pos)} positions in {time.time() - t0:.0f}s", flush=True)
rng = np.random.default_rng(0); idx = rng.permutation(len(pos))
train = [pos[i] for i in idx[: len(pos) * 2 // 3]]; test = [pos[i] for i in idx[len(pos) * 2 // 3:]]
old = json.load(open("weights_v4c.json"))
w0 = np.array([old.get(n, 0.3) for n in NAMES]) * 0.5
w0[MI] = 1.7
w = tune(train, w0)
print("test loss %.4f (v4c brain on same split was ~0.020)" % loss(test, w)[0], "| overflow", round(loss(test, w)[1], 3))
w = tune(pos, w)
out = {n: float(x) for n, x in zip(NAMES, w)}
print(out)
json.dump(out, open("weights_v5.json", "w"), indent=1)
