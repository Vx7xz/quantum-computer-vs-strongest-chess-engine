"""Model of the cascade reading rule: listen for the strictest agreement the chip produced -
all Kmax copies of exactly one move, else all of the first Kmax-step copies, and so on."""
import json, math, numpy as np, tune_v4 as T

def cascade(pos, w, noise, levels, S):
    loss, mean_level = [], []
    for M, wp, _ in pos:
        h = noise(np.sin((M @ w) / 2) ** 2)
        reach, P, lv = 1.0, np.zeros(len(wp)), 0.0
        for k in levels:
            q = np.clip(h ** k, 1e-300, 1 - 1e-12); odds = q / (1 - q)
            A = math.exp(np.log1p(-q).sum()) * odds.sum()
            ok = 1 - (1 - A) ** S
            P += reach * ok * odds / odds.sum(); lv += reach * ok * k
            reach *= 1 - ok
        P += reach * np.ones(len(wp)) / len(wp)          # never answered: counted as random
        loss.append(wp.max() - (P * wp).sum()); mean_level.append(lv)
    return float(np.mean(loss)), float(np.mean(mean_level))

if __name__ == "__main__":
    pos = T.load()
    real = lambda p: 0.274 + 0.458 * p
    cur = np.array([json.load(open("weights_v4.json"))[n] for n in T.NAMES])
    for kmax, step in ((32, 4), (48, 4), (64, 8)):
        levels = list(range(kmax, 7, -step))
        for S in (300, 600):
            l, lv = cascade(pos, cur, real, levels, S)
            print(f"Kmax {kmax} step {step} joint shots {S}: loss {l:.4f} mean copies used {lv:.1f} | circuit-shots/move {16 * S * kmax // 16:,}")
