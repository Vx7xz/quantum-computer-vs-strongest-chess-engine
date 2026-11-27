#!/usr/bin/env python3
"""chess.com-style review video for the v5 game (queen odds, weakest Stockfish) (the chip judges and chooses). Reuses the v2
renderer (board, bars, eval bar, move strip, badges, sounds) and replaces the intro, the quantum
panel, the result card and the summary.

  python render_v4.py                      # -> quantum_vs_stockfish_v4.mp4
  python render_v4.py --stills 4,12,30     # check frames
"""
import argparse
import json
import os
import statistics
import subprocess
import sys
import wave

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "v2"))
import render_v2 as R  # noqa: E402
from render_v2 import (BG, DIM, FPS, GREEN, H, MUTED, PANEL, PANEL2, PANEL_Y, PHRASE, QBLUE, QPURPLE, SQ,  # noqa: E402
                       BOARD_X, BOARD_Y, TOPBAR_Y, W, WHITE, ease, font, paste_badge, rounded, text_w)

import chess  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

R.T_INTRO, R.T_Q, R.T_SF, R.T_END, R.T_SUM = 7.5, 1.5, 0.7, 3.0, 12.0
R.Q_MEASURE = 0.9
LILAC = (196, 160, 255)


class StoryV4:
    def __init__(self, game, review, history):
        self.g, self.r, self.h = game, review, history
        self.plies = game["plies"]
        self.sf_sub = "skill 0 · depth 1 · no queen · black"
        R.START_BOARD = chess.Board(game.get("start_fen", chess.STARTING_FEN))
        self.backend = game["backend"]
        self.t0, t = [], R.T_INTRO
        for p in self.plies:
            self.t0.append(t)
            t += R.T_Q if p["player"] == "quantum" else R.T_SF
        self.t_end, self.t_sum = t, t + R.T_END
        self.total = self.t_sum + R.T_SUM
        self.boards = [chess.Board(p["fen_before"]) for p in self.plies] + [chess.Board(self.plies[-1]["fen_after"])]
        self.moves = [chess.Move.from_uci(p["uci"]) for p in self.plies]
        q = [p for p in self.plies if p["player"] == "quantum"]
        self.q_index, k = {}, 0
        for i, p in enumerate(self.plies):
            if p["player"] == "quantum":
                k += 1
                self.q_index[i] = k
        self.stats = {
            "n_q": len(q), "jobs": sum(len(p["jobs"]) for p in q), "match": sum(bool(p["matches_ideal"]) for p in q),
            "gates_per_move": statistics.mean(p["twoq_per_move"] for p in q),
        }

    def slide_start(self, i):
        return self.t0[i] + (R.Q_MEASURE if self.plies[i]["player"] == "quantum" else 0.15)

    def state(self, t):
        if t < R.T_INTRO:
            return -1
        for i in range(len(self.plies) - 1, -1, -1):
            if t >= self.t0[i]:
                return i
        return -1


def draw_header(img, d):
    d.text((W / 2, R.HEADER_Y + 36), "REAL QUANTUM COMPUTER", font=font("black", 66), fill=LILAC, anchor="mm")
    d.text((W / 2, R.HEADER_Y + 112), "vs STOCKFISH 19", font=font("black", 66), fill=WHITE, anchor="mm")
    d.text((W / 2, R.HEADER_Y + 170), "game 5 · weakest Stockfish, playing without its queen",
           font=font("semi", 30), fill=MUTED, anchor="mm")


def draw_panel(img, d, st, cur, t):
    y = PANEL_Y
    copies = st.g["copies"]
    if cur < 0:
        rounded(d, [16, y, W - 16, H - 20], 14, PANEL)
        d.text((44, y + 30), "WHO DOES WHAT NOW", font=font("black", 34), fill=LILAC)
        lines = ["Every legal move runs the same brain circuit",
                 "Regular computer only writes board facts into it",
                 "Chess knowledge = fixed rotations on the chip",
                 f"{copies} copies × {st.g['shots']} shots = {copies * st.g['shots']:,} readings",
                 "Regular computer counts: most-fired move plays",
                 "Stockfish: skill 0, depth 1, no queen"]
        for k, line in enumerate(lines):
            a = ease((t - 0.5 - k * 0.75) / 0.35)
            if a <= 0:
                continue
            yy = y + 96 + k * 54
            col = tuple(int(c * a + BG[j] * (1 - a)) for j, c in enumerate(WHITE))
            if k < 5:
                rounded(d, [44, yy - 4, 84, yy + 36], 8, tuple(int(c * a + PANEL[j] * (1 - a)) for j, c in enumerate((96, 70, 170))))
                d.text((64, yy + 16), str(k + 1), font=font("black", 26), fill=col, anchor="mm")
            d.text((102, yy + 16), line, font=font("semi", 31), fill=col, anchor="lm")
        return

    p, rv = st.plies[cur], st.r["plies"][cur]
    revealed = t >= st.slide_start(cur) + R.SLIDE
    rounded(d, [16, y, W - 16, y + 112], 14, PANEL)
    if p["player"] == "quantum" and not revealed:
        dots = "." * (1 + int(t * 3) % 3)
        d.text((40, y + 34), f"Quantum computer is measuring{dots}", font=font("bold", 36), fill=LILAC, anchor="lm")
        d.text((40, y + 80), f"IBM job {p['jobs'][-1]} · {len(p['legal'])} moves × {copies} copies · "
                             f"{p['twoq_per_move']:.0f} two-qubit gates each", font=font("semi", 24), fill=MUTED, anchor="lm")
    elif revealed:
        paste_badge(img, rv["class"], 58, y + 40, 24)
        d.text((96, y + 38), f"{p['san']} {PHRASE[rv['class']]}", font=font("bold", 38), fill=WHITE, anchor="lm")
        if p["player"] == "quantum":
            sub = f"Best was {rv['best_san']}" if rv["class"] != "best" else "The engine's top choice"
            sub += f" · picked by {st.backend}"
        else:
            sub = "Checkmate" if p["san"].endswith("#") else "Stockfish 19 · skill 0 · depth 1"
        d.text((96, y + 84), sub, font=font("semi", 26), fill=MUTED, anchor="lm")
        final = st.g["result"] if p["san"].endswith("#") else None
        lbl, wp = rv["eval_after"], rv["white_wp_after"]
        txt = final or ((("" if wp >= 0.5 else "-") + lbl) if lbl.startswith("M") else lbl)
        f = font("bold", 32)
        tw = text_w(txt, f)
        box = [W - 40 - tw - 28, y + 20, W - 40, y + 70]
        rounded(d, box, 8, (240, 240, 238) if wp >= 0.5 else (20, 20, 20))
        d.text(((box[0] + box[2]) / 2, (box[1] + box[3]) / 2), txt, font=f,
               fill=(40, 40, 40) if wp >= 0.5 else WHITE, anchor="mm")
    else:
        d.text((40, y + 56), "Stockfish is thinking…", font=font("bold", 36), fill=MUTED, anchor="lm")

    qi = cur if p["player"] == "quantum" else cur - 1
    q = st.plies[qi]
    yb = y + 126
    rounded(d, [16, yb, W - 16, H - 20], 14, PANEL)
    measuring = qi == cur and not revealed
    grow = ease((t - st.t0[qi]) / (R.Q_MEASURE * 0.9)) if qi == cur else 1.0
    d.text((40, yb + 32), f"QUANTUM MEASUREMENT · MOVE {st.q_index[qi]}", font=font("black", 28), fill=LILAC, anchor="lm")
    d.rounded_rectangle([W - 330, yb + 23, W - 306, yb + 41], 4, fill=QBLUE)
    d.text((W - 298, yb + 32), "chip", font=font("semi", 24), fill=WHITE, anchor="lm")
    d.rounded_rectangle([W - 226, yb + 28, W - 202, yb + 36], 3, fill=QPURPLE)
    d.text((W - 40, yb + 32), "perfect chip", font=font("semi", 24), fill=WHITE, anchor="rm")
    legal, idx = q["legal"], q["chosen_index"]
    rows = sorted(range(len(legal)), key=lambda i: -legal[i]["fire_rate"])[:3]
    if idx not in rows:
        rows[-1] = idx
    top = max(max(legal[i]["fire_rate"], legal[i]["ideal_p"]) for i in rows)
    bx0, bx1 = 196, W - 260
    for k, i in enumerate(rows):
        ry = yb + 56 + k * 44
        L = legal[i]
        d.text((40, ry + 14), L["san"], font=font("bold", 32), fill=WHITE, anchor="lm")
        real = L["fire_rate"] * grow
        wr = (bx1 - bx0) * real / top
        d.rounded_rectangle([bx0, ry, bx0 + max(4, wr), ry + 20], 5, fill=QBLUE)
        wi = (bx1 - bx0) * L["ideal_p"] / top
        d.rounded_rectangle([bx0, ry + 25, bx0 + max(4, wi), ry + 33], 3, fill=QPURPLE)
        d.text((bx0 + wr + 10, ry + 10), f"{real:.0%}", font=font("semi", 24), fill=MUTED, anchor="lm")
        if i == idx and not measuring:
            rounded(d, [W - 168, ry - 4, W - 40, ry + 32], 7, GREEN)
            d.text((W - 104, ry + 14), "PLAYED", font=font("black", 22), fill=WHITE, anchor="mm")
    sy = yb + 206
    n_read = copies * q["shots"]
    if measuring:
        d.text((40, sy), f"Reading {int(n_read * grow):,} measurements…", font=font("bold", 27), fill=WHITE, anchor="lm")
    else:
        d.text((40, sy), f"{legal[idx]['san']} fired {legal[idx]['count']:,} of {n_read:,} times · the most",
               font=font("bold", 27), fill=WHITE, anchor="lm")
        words = " · ".join((["checkmate!"] if legal[idx]["facts"].get("mate") else []) + legal[idx]["words"])
        d.text((40, yb + 248), f"{legal[idx]['san']}: {words}", font=font("semi", 25), fill=MUTED, anchor="lm")


def draw_gameover(img, d, st, t):
    a = ease((t - st.t_end - 0.4) / 0.4)
    if a <= 0:
        return
    img.alpha_composite(Image.new("RGBA", (8 * SQ, 8 * SQ), (0, 0, 0, int(110 * a))), (BOARD_X, BOARD_Y))
    res = st.g["result"]
    title = {"1-0": "Quantum Won", "0-1": "Stockfish Won"}.get(res, "Draw")
    how = {"CHECKMATE": "by checkmate", "STALEMATE": "by stalemate", "THREEFOLD_REPETITION": "by repetition",
           "FIVEFOLD_REPETITION": "by repetition", "INSUFFICIENT_MATERIAL": "insufficient material",
           "FIFTY_MOVES": "by the 50-move rule", "SEVENTYFIVE_MOVES": "by the 75-move rule"}.get(st.g["termination"], "")
    cw, ch = 640, 300
    card = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
    cd = ImageDraw.Draw(card)
    cd.rounded_rectangle([0, 0, cw - 1, ch - 1], 22, fill=(38, 37, 34, int(250 * a)))
    cd.rounded_rectangle([0, 0, cw - 1, 120], 22, fill=(129, 182, 76, int(255 * a)))
    cd.rectangle([0, 100, cw - 1, 120], fill=(129, 182, 76, int(255 * a)))
    cd.text((cw / 2, 62), title, font=font("black", 54), fill=(255, 255, 255, int(255 * a)), anchor="mm")
    cd.text((cw / 2, 168), how, font=font("semi", 34), fill=(200, 200, 198, int(255 * a)), anchor="mm")
    n = st.stats["n_q"]
    cd.text((cw / 2, 236), f"{n} quantum moves · all judged by the chip", font=font("semi", 28),
            fill=(170, 168, 165, int(255 * a)), anchor="mm")
    img.alpha_composite(card, (int(BOARD_X + 4 * SQ - cw / 2), int(BOARD_Y + 4 * SQ - ch / 2)))


def draw_summary(img, d, st, t):
    a = ease((t - st.t_sum) / 0.5)
    y0 = TOPBAR_Y - 8
    img.alpha_composite(Image.new("RGBA", (W, H - y0), BG + (int(255 * a),)), (0, y0))
    if a < 0.3:
        return
    d = ImageDraw.Draw(img)
    rounded(d, [16, y0 + 6, W - 16, H - 20], 16, PANEL)
    d.text((W / 2, y0 + 62), "Game Review", font=font("black", 58), fill=WHITE, anchor="mm")
    acc = st.r["accuracy"]
    img.alpha_composite(R.atom_avatar(110), (180, y0 + 120))
    img.alpha_composite(R.engine_avatar(110), (W - 290, y0 + 120))
    d.text((235, y0 + 250), "Quantum", font=font("bold", 30), fill=WHITE, anchor="mm")
    d.text((W - 235, y0 + 250), "Stockfish 19", font=font("bold", 30), fill=WHITE, anchor="mm")
    d.text((W / 2, y0 + 300), "Accuracy", font=font("semi", 30), fill=MUTED, anchor="mm")
    for x, val, light in ((235, acc["quantum"], True), (W - 235, acc["stockfish"], False)):
        rounded(d, [x - 100, y0 + 330, x + 100, y0 + 410], 10, (240, 240, 238) if light else (20, 20, 20))
        d.text((x, y0 + 370), f"{val:.1f}", font=font("black", 50), fill=(40, 40, 40) if light else WHITE, anchor="mm")
    rows = ["brilliant", "great", "best", "excellent", "good", "book", "inaccuracy", "mistake", "blunder"]
    for k, cls in enumerate(rows):
        ry = y0 + 470 + k * 62
        if ease((t - st.t_sum - 0.5 - k * 0.12) / 0.25) <= 0:
            continue
        col = R.CLS[cls][0]
        d.text((70, ry), cls.capitalize(), font=font("semi", 34), fill=WHITE, anchor="lm")
        cq = st.r["counts"]["quantum"].get(cls, 0)
        cs = st.r["counts"]["stockfish"].get(cls, 0)
        d.text((520, ry), str(cq), font=font("black", 38), fill=col if cq else DIM, anchor="mm")
        paste_badge(img, cls, 660, ry, 22)
        d.text((800, ry), str(cs), font=font("black", 38), fill=col if cs else DIM, anchor="mm")
    s, h = st.stats, st.h
    if ease((t - st.t_sum - 2.2) / 0.4) > 0:
        yb = y0 + 1040
        rounded(d, [40, yb, W - 40, yb + 470], 14, PANEL2)
        d.text((70, yb + 40), "Every game so far", font=font("black", 36), fill=LILAC, anchor="lm")
        lines = [
            ("Games 1-4 vs full-strength Stockfish: all lost", MUTED),
            (f"  best: {h['v4_n']} moves · accuracy {h['v4_acc']:.1f}", MUTED),
            ("Game 5: brain also sees one move ahead", WHITE),
            ("(hanging pieces, mate threats, checkmate)", WHITE),
            (f"vs weakest Stockfish without queen: {s['n_q']} moves", LILAC),
            (f"Same {s['gates_per_move']:.0f}-gate circuit judges every move.", MUTED),
        ]
        for k, (line, col) in enumerate(lines):
            d.text((70, yb + 96 + k * 46), line, font=font("semi", 29), fill=col, anchor="lm")
        d.text((70, yb + 400), f"Stockfish 19: skill 0, depth 1, no queen · {s['jobs']} IBM jobs",
               font=font("semi", 26), fill=MUTED, anchor="lm")


R.draw_header, R.draw_panel, R.draw_gameover, R.draw_summary = draw_header, draw_panel, draw_gameover, draw_summary


def history():
    up = os.path.join(HERE, "..")
    g2 = json.load(open(os.path.join(up, "v2", "game_v2.json"), encoding="utf-8"))
    r2 = json.load(open(os.path.join(up, "v2", "review_v2.json"), encoding="utf-8"))
    g3 = json.load(open(os.path.join(up, "v3", "game_v3.json"), encoding="utf-8"))
    r3 = json.load(open(os.path.join(up, "v3", "review_v3.json"), encoding="utf-8"))
    q2 = [p for p in g2["plies"] if p["player"] == "quantum"]
    q3 = [p for p in g3["plies"] if p["player"] == "quantum"]
    g5 = json.load(open(os.path.join(HERE, "game_v4.json"), encoding="utf-8"))
    r5 = json.load(open(os.path.join(HERE, "review_v4.json"), encoding="utf-8"))
    g4 = json.load(open(os.path.join(HERE, "game_v4a.json"), encoding="utf-8"))
    r4 = json.load(open(os.path.join(HERE, "review_v4a.json"), encoding="utf-8"))
    return {"v2_n": len(q2), "v2_acc": r2["accuracy"]["quantum"], "v2_gates": sum(p["twoq"] for p in q2) / len(q2),
            "v3_n": len(q3), "v3_acc": r3["accuracy"]["quantum"],
            "v4a_n": sum(p["player"] == "quantum" for p in g4["plies"]), "v4a_acc": r4["accuracy"]["quantum"],
            "v4_n": sum(p["player"] == "quantum" for p in g5["plies"]), "v4_acc": r5["accuracy"]["quantum"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--game", default="game_v5.json")
    ap.add_argument("--review", default="review_v5.json")
    ap.add_argument("--out", default="quantum_vs_stockfish_v5.mp4")
    ap.add_argument("--stills", default=None)
    a = ap.parse_args()
    st = StoryV4(json.load(open(a.game, encoding="utf-8")), json.load(open(a.review, encoding="utf-8")), history())
    print(f"video length {st.total:.1f}s, {int(st.total * FPS)} frames")
    if a.stills:
        os.makedirs("stills", exist_ok=True)
        for s in a.stills.split(","):
            R.render_frame(st, float(s)).save(f"stills/t{float(s):06.2f}.png")
        return
    wav = os.path.splitext(a.out)[0] + ".wav"
    with wave.open(wav, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(R.SR)
        w.writeframes(R.build_audio(st, st.total).tobytes())
    n = int(round(st.total * FPS))
    ff = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                           "-r", str(FPS), "-i", "-", "-i", wav, "-c:v", "libx264", "-preset", "medium", "-crf", "18",
                           "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart",
                           a.out], stdin=subprocess.PIPE)
    for f in range(n):
        ff.stdin.write(R.render_frame(st, f / FPS).tobytes())
        if f % 300 == 0:
            print(f"frame {f}/{n}", flush=True)
    ff.stdin.close()
    ff.wait()
    os.remove(wav)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
