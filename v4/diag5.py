"""Offline: where does brain v5 (perfect chip, most-fired) lose against Stockfish skill 0 / depth 1?"""
import json, os
import chess, chess.engine
import numpy as np
import quantum_brain_v5 as B
B.W.update(json.load(open("weights_v5.json")))
SF = os.path.join("..", "stockfish", "stockfish-windows-x86-64-universal.exe")
eng = chess.engine.SimpleEngine.popen_uci(SF); ana = chess.engine.SimpleEngine.popen_uci(SF)
eng.configure({"Skill Level": 0})
rng = np.random.default_rng(1)
from collections import Counter
kinds = Counter()
for g in range(4):
    b = chess.Board(); bad = []
    while not b.is_game_over(claim_draw=True) and b.ply() < 200:
        if b.turn:
            moves = list(b.legal_moves)
            f = [B.move_facts(b, m) for m in moves]
            p = np.array([B.ideal_p(x) for x in f]) + rng.normal(0, 1e-6, len(moves))
            i = int(np.argmax(p))
            before = ana.analyse(b, chess.engine.Limit(depth=10))["score"].white().score(mate_score=3000)
            best = ana.analyse(b, chess.engine.Limit(depth=10))["pv"][0]
            b.push(moves[i])
            after = ana.analyse(b, chess.engine.Limit(depth=10))["score"].white().score(mate_score=3000)
            if before - after >= 200:
                b.pop(); fb = B.move_facts(b, best)
                bad.append(f"{b.fullmove_number}.{b.san(moves[i])} (best {b.san(best)}) -{before - after}: chosen hang3={f[i]['hang3']} allows_mate={f[i]['allows_mate']} | best facts v1={fb['v1']} check={fb['check']} mate={fb['mate']}")
                b.push(moves[i])
        else:
            b.push(eng.play(b, chess.engine.Limit(depth=1)).move)
    print(f"game {g}: {b.result(claim_draw=True)} in {b.ply()} plies")
    for x in bad[:6]: print("   ", x)
eng.quit(); ana.quit()
