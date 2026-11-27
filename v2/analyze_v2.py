#!/usr/bin/env python3
"""Game review for the video: Stockfish evaluates every position; each move gets a
chess.com-style label from how much winning chance it threw away (expected points)."""
import argparse
import json
import math
import os

import chess
import chess.engine

HERE = os.path.dirname(os.path.abspath(__file__))
STOCKFISH = os.path.join(HERE, "..", "stockfish", "stockfish-windows-x86-64-universal.exe")
VALUE = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 0}


def win_prob(score: chess.engine.PovScore, pov: bool) -> float:
    s = score.pov(pov)
    if s.is_mate():
        return 1.0 if s > chess.engine.Cp(0) else 0.0
    return 1 / (1 + math.exp(-0.00368208 * s.score()))


def centipawns(score: chess.engine.PovScore, pov: bool) -> int:
    """Clipped centipawns; mates map beyond the clip so a faster mate still counts as worse."""
    s = score.pov(pov)
    if s.is_mate():
        n = abs(s.mate() or 0)
        return (3000 - 50 * n) * (1 if s > chess.engine.Cp(0) else -1)
    return max(-2000, min(2000, s.score()))


def label(score: chess.engine.PovScore) -> str:
    s = score.white()
    if s.is_mate():
        m = s.mate()
        return f"M{abs(m)}" if m != 0 else "M0"
    return f"{s.score() / 100:+.1f}"


def is_sacrifice(board: chess.Board, move: chess.Move) -> bool:
    """Moved piece (knight or bigger) is left where the opponent can win it."""
    piece = board.piece_at(move.from_square)
    if piece is None or VALUE[piece.piece_type] < 3:
        return False
    after = board.copy(); after.push(move)
    if after.is_checkmate():
        return False
    attackers = after.attackers(after.turn, move.to_square)
    if not attackers:
        return False
    cheapest = min(VALUE[after.piece_at(s).piece_type] for s in attackers)
    defended = bool(after.attackers(not after.turn, move.to_square))
    captured = board.piece_at(move.to_square)
    gain = VALUE[captured.piece_type] if captured else 0
    return (cheapest < VALUE[piece.piece_type] or not defended) and gain < VALUE[piece.piece_type]


ORDER = ["best", "excellent", "good", "inaccuracy", "mistake", "blunder"]


def classify(board, move, best_uci, wp_before, wp_after, cp_loss, n_legal):
    """Expected-points loss (chess.com style), floored by classic centipawn-loss bands so that
    throwing away material in an already-lost position is not called 'excellent'."""
    loss = max(0.0, wp_before - wp_after)
    if n_legal == 1:
        return "forced", loss
    if move.uci() == best_uci:
        if is_sacrifice(board, move) and wp_after > 0.5:
            return "brilliant", loss
        return "best", loss
    by_points = next((n for lim, n in ((0.02, "excellent"), (0.05, "good"), (0.10, "inaccuracy"),
                                       (0.20, "mistake")) if loss <= lim), "blunder")
    by_cp = "blunder" if cp_loss >= 300 else "mistake" if cp_loss >= 100 else \
        "inaccuracy" if cp_loss >= 50 else "excellent"
    return max(by_points, by_cp, key=ORDER.index), loss


def lichess_accuracy(win_white, plies):
    """Lichess game accuracy: mean of the volatility-weighted mean and the harmonic mean of move accuracies."""
    out = {}
    wins = [w * 100 for w in win_white]
    win_size = max(2, min(8, len(plies) // 10))
    windows = [wins[max(0, i - win_size + 1): i + 2] for i in range(len(plies))]
    weights = [max(0.5, min(12.0, (sum((x - sum(w) / len(w)) ** 2 for x in w) / len(w)) ** 0.5)) for w in windows]
    for who in ("quantum", "stockfish"):
        accs = [(p["accuracy"], weights[i]) for i, p in enumerate(plies) if p["player"] == who]
        if not accs:
            out[who] = None
            continue
        wmean = sum(a * w for a, w in accs) / sum(w for _, w in accs)
        hmean = len(accs) / sum(1 / max(a, 0.1) for a, _ in accs)
        out[who] = round((wmean + hmean) / 2, 1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("game", nargs="?", default="game_v2.json")
    ap.add_argument("--out", default="review_v2.json")
    ap.add_argument("--depth", type=int, default=20)
    a = ap.parse_args()
    g = json.load(open(a.game, encoding="utf-8"))
    eng = chess.engine.SimpleEngine.popen_uci(STOCKFISH)
    fens = [p["fen_before"] for p in g["plies"]] + [g["plies"][-1]["fen_after"]]
    infos = []
    for fen in fens:
        b = chess.Board(fen)
        if b.is_game_over():
            outcome = b.outcome()
            if outcome.winner is None:
                sc = chess.engine.PovScore(chess.engine.Cp(0), chess.WHITE)
            else:   # side to move is mated
                sc = chess.engine.PovScore(chess.engine.MateGiven, outcome.winner)
            infos.append({"score": sc, "best": None})
            continue
        info = eng.analyse(b, chess.engine.Limit(depth=a.depth))
        infos.append({"score": info["score"], "best": info["pv"][0].uci() if info.get("pv") else None,
                      "best_san": b.san(info["pv"][0]) if info.get("pv") else None})
    eng.quit()

    plies, acc = [], {"quantum": [], "stockfish": []}
    for i, p in enumerate(g["plies"]):
        b = chess.Board(p["fen_before"]); mv = chess.Move.from_uci(p["uci"])
        mover = b.turn
        wb, wa = win_prob(infos[i]["score"], mover), win_prob(infos[i + 1]["score"], mover)
        cp_loss = max(0, centipawns(infos[i]["score"], mover) - centipawns(infos[i + 1]["score"], mover))
        cls, loss = classify(b, mv, infos[i]["best"], wb, wa, cp_loss, b.legal_moves.count())
        move_acc = max(0.0, min(100.0, 103.1668 * math.exp(-0.04354 * loss * 100) - 3.1669))
        acc[p["player"]].append(move_acc)
        plies.append({"ply": i, "player": p["player"], "san": p["san"], "uci": p["uci"], "class": cls,
                      "loss": round(loss, 4), "cp_loss": cp_loss, "accuracy": round(move_acc, 1),
                      "best_san": infos[i].get("best_san"),
                      "eval_after": label(infos[i + 1]["score"]),
                      "white_wp_after": round(win_prob(infos[i + 1]["score"], chess.WHITE), 4)})
    review = {"start_eval": label(infos[0]["score"]),
              "start_white_wp": round(win_prob(infos[0]["score"], chess.WHITE), 4),
              "accuracy": lichess_accuracy([win_prob(x["score"], chess.WHITE) for x in infos], plies),
              "counts": {who: {} for who in ("quantum", "stockfish")}, "plies": plies}
    for p in plies:
        c = review["counts"][p["player"]]
        c[p["class"]] = c.get(p["class"], 0) + 1
    json.dump(review, open(a.out, "w", encoding="utf-8"), indent=1)
    print("accuracy", review["accuracy"]); print("counts", review["counts"])
    for p in plies:
        print(f"{p['ply']:3d} {p['player']:9s} {p['san']:8s} {p['class']:10s} loss {p['loss']:.3f}  eval {p['eval_after']:>6s}  best {p['best_san']}")


if __name__ == "__main__":
    main()
