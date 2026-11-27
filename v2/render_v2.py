#!/usr/bin/env python3
"""Render the game as a chess.com-style game-review video (1080x1920, 30 fps) with synthesized sounds.

  python render_v2.py                       # full video -> quantum_vs_stockfish_v2.mp4
  python render_v2.py --stills 3,20,40      # just save a few frames (seconds) for checking
"""
import argparse
import math
import os
import subprocess
import wave
from functools import lru_cache

import chess
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from scipy.signal import butter, lfilter

import json

HERE = os.path.dirname(os.path.abspath(__file__))
W, H, FPS, SR = 1080, 1920, 30, 48000

# ----------------------------------------------------------------- look
BG, PANEL, PANEL2, PANEL3 = (49, 46, 43), (38, 37, 34), (60, 58, 55), (72, 70, 67)
WHITE, MUTED, DIM = (255, 255, 255), (172, 170, 167), (120, 118, 115)
LIGHT, DARK = (235, 236, 208), (115, 149, 82)
HL_LIGHT, HL_DARK = (245, 246, 130), (185, 202, 67)
QBLUE, QPURPLE, GREEN = (77, 152, 255), (176, 120, 255), (129, 182, 76)
CLS = {  # colour, symbol
    "brilliant": ((38, 194, 163), "!!"), "great": ((116, 155, 191), "!"), "best": ((129, 182, 76), "star"),
    "excellent": ((150, 188, 75), "check2"), "good": ((149, 175, 139), "check"), "book": ((168, 136, 101), "B"),
    "inaccuracy": ((247, 192, 69), "?!"), "mistake": ((255, 164, 89), "?"), "blunder": ((250, 65, 45), "??"),
    "forced": ((150, 175, 139), "arrow"),
}
PHRASE = {"brilliant": "is brilliant", "great": "is a great move", "best": "is best", "excellent": "is excellent",
          "good": "is good", "book": "is a book move", "inaccuracy": "is an inaccuracy", "mistake": "is a mistake",
          "blunder": "is a blunder", "forced": "is forced"}

HEADER_Y, STRIP_Y, TOPBAR_Y, BOARD_Y, BOTBAR_Y, PANEL_Y = 34, 228, 300, 395, 1405, 1505
BOARD_X, SQ = 68, 125
EVAL_X, EVAL_W = 12, 44

T_INTRO, T_Q, T_SF, T_END, T_SUM = 5.0, 2.6, 1.3, 2.8, 9.0
Q_MEASURE, SLIDE = 1.0, 0.25


@lru_cache(None)
def font(kind, size):
    name = {"black": "seguibl.ttf", "bold": "segoeuib.ttf", "semi": "seguisb.ttf", "reg": "segoeui.ttf",
            "sym": "seguisym.ttf"}[kind]
    return ImageFont.truetype(os.path.join("C:/Windows/Fonts", name), size)


@lru_cache(None)
def piece_img(symbol, size):
    name = ("w" if symbol.isupper() else "b") + symbol.upper()
    return Image.open(os.path.join(HERE, "assets", name + ".png")).convert("RGBA").resize((size, size), Image.LANCZOS)


def ease(t):
    t = max(0.0, min(1.0, t))
    return t * t * (3 - 2 * t)


def rounded(d, box, r, fill):
    d.rounded_rectangle(box, r, fill=fill)


@lru_cache(None)
def badge(cls, r):
    """chess.com-like move-classification icon, drawn 4x and downsampled for smooth edges."""
    s = 4
    size = (2 * r + 8) * s
    im = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    c = size / 2
    d.ellipse([c - r * s, c - r * s + 2 * s, c + r * s, c + r * s + 2 * s], fill=(0, 0, 0, 90))   # shadow
    col, sym = CLS[cls]
    d.ellipse([c - r * s, c - r * s, c + r * s, c + r * s], fill=col + (255,))
    R = r * s
    if sym == "star":
        pts = []
        for k in range(10):
            a = -math.pi / 2 + k * math.pi / 5
            rr = R * (0.62 if k % 2 == 0 else 0.26)
            pts.append((c + rr * math.cos(a), c + rr * math.sin(a) + R * 0.04))
        d.polygon(pts, fill=WHITE)
    elif sym in ("check", "check2"):
        w = int(R * (0.2 if sym == "check2" else 0.16))
        d.line([(c - R * 0.42, c + R * 0.02), (c - R * 0.12, c + R * 0.32), (c + R * 0.45, c - R * 0.3)],
               fill=WHITE, width=w, joint="curve")
    elif sym == "arrow":
        d.line([(c - R * 0.4, c), (c + R * 0.35, c)], fill=WHITE, width=int(R * 0.18))
        d.polygon([(c + R * 0.5, c), (c + R * 0.12, c - R * 0.32), (c + R * 0.12, c + R * 0.32)], fill=WHITE)
    else:
        f = font("black", int(R * (1.0 if len(sym) == 1 else 0.82)))
        d.text((c, c + R * 0.02), sym, font=f, fill=WHITE, anchor="mm")
    return im.resize((size // s, size // s), Image.LANCZOS)


def paste_badge(img, cls, cx, cy, r, scale=1.0):
    if scale <= 0.01:
        return
    b = badge(cls, r)
    if abs(scale - 1) > 0.01:
        n = max(2, int(b.width * scale))
        b = b.resize((n, n), Image.LANCZOS)
    img.alpha_composite(b, (int(cx - b.width / 2), int(cy - b.height / 2)))


@lru_cache(None)
def check_glow():
    y, x = np.mgrid[0:SQ, 0:SQ]
    dist = np.hypot(x - SQ / 2, y - SQ / 2) / (SQ / 2)
    a = np.clip(1 - dist, 0, 1) ** 0.9 * 235
    arr = np.zeros((SQ, SQ, 4), np.uint8)
    arr[..., 0] = 255; arr[..., 1] = 30; arr[..., 2] = 30; arr[..., 3] = a.astype(np.uint8)
    return Image.fromarray(arr)


def sq_xy(sq):
    return BOARD_X + chess.square_file(sq) * SQ, BOARD_Y + (7 - chess.square_rank(sq)) * SQ


@lru_cache(None)
def board_base(hl):
    """Squares + coordinates; hl = (from, to) squares to highlight or None."""
    im = Image.new("RGBA", (8 * SQ, 8 * SQ))
    d = ImageDraw.Draw(im)
    hls = set(hl) if hl else set()
    for sq in chess.SQUARES:
        f, r = chess.square_file(sq), chess.square_rank(sq)
        light = (f + r) % 2 == 1
        col = (HL_LIGHT if light else HL_DARK) if sq in hls else (LIGHT if light else DARK)
        x, y = f * SQ, (7 - r) * SQ
        d.rectangle([x, y, x + SQ - 1, y + SQ - 1], fill=col)
        tc = DARK if light else LIGHT
        if f == 0:
            d.text((x + 7, y + 4), str(r + 1), font=font("bold", 24), fill=tc)
        if r == 0:
            d.text((x + SQ - 7, y + SQ - 4), "abcdefgh"[f], font=font("bold", 24), fill=tc, anchor="rd")
    return im


@lru_cache(None)
def arrow_overlay(frm, to):
    s = 2
    im = Image.new("RGBA", (8 * SQ * s, 8 * SQ * s), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    x0, y0 = [(v - o + SQ / 2) * s for v, o in zip(sq_xy(frm), (BOARD_X, BOARD_Y))]
    x1, y1 = [(v - o + SQ / 2) * s for v, o in zip(sq_xy(to), (BOARD_X, BOARD_Y))]
    ang = math.atan2(y1 - y0, x1 - x0)
    head, wid = 44 * s, 22 * s
    bx, by = x1 - head * math.cos(ang), y1 - head * math.sin(ang)
    sx, sy = x0 + 30 * s * math.cos(ang), y0 + 30 * s * math.sin(ang)
    px, py = -math.sin(ang), math.cos(ang)
    col = (150, 190, 70, 205)
    d.polygon([(sx + px * wid / 2, sy + py * wid / 2), (bx + px * wid / 2, by + py * wid / 2),
               (bx + px * wid * 1.15, by + py * wid * 1.15), (x1, y1),
               (bx - px * wid * 1.15, by - py * wid * 1.15), (bx - px * wid / 2, by - py * wid / 2),
               (sx - px * wid / 2, sy - py * wid / 2)], fill=col)
    return im.resize((8 * SQ, 8 * SQ), Image.LANCZOS)


@lru_cache(None)
def atom_avatar(size):
    s = 4
    n = size * s
    im = Image.new("RGBA", (n, n), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle([0, 0, n - 1, n - 1], 12 * s, fill=(46, 34, 92, 255))
    orbit = Image.new("RGBA", (n, n), (0, 0, 0, 0))
    od = ImageDraw.Draw(orbit)
    od.ellipse([n * 0.12, n * 0.36, n * 0.88, n * 0.64], outline=(180, 150, 255, 255), width=int(2.6 * s))
    for a in (0, 60, 120):
        im.alpha_composite(orbit.rotate(a, resample=Image.BICUBIC, center=(n / 2, n / 2)))
    d.ellipse([n * 0.43, n * 0.43, n * 0.57, n * 0.57], fill=(255, 255, 255, 255))
    return im.resize((size, size), Image.LANCZOS)


@lru_cache(None)
def engine_avatar(size):
    s = 4
    n = size * s
    im = Image.new("RGBA", (n, n), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle([0, 0, n - 1, n - 1], 12 * s, fill=(225, 225, 222, 255))
    im = im.resize((size, size), Image.LANCZOS)
    p = piece_img("n", int(size * 0.84))
    im.alpha_composite(p, ((size - p.width) // 2, (size - p.height) // 2))
    return im


def text_w(txt, f):
    return f.getbbox(txt)[2] - f.getbbox(txt)[0]


# ----------------------------------------------------------------- data / timeline
class Story:
    def __init__(self, game, review):
        self.g, self.r = game, review
        self.plies = game["plies"]
        self.backend = game["backend"]
        self.t0 = []
        t = T_INTRO
        for p in self.plies:
            self.t0.append(t)
            t += T_Q if p["player"] == "quantum" else T_SF
        self.t_end = t
        self.t_sum = t + T_END
        self.total = self.t_sum + T_SUM
        self.boards = [chess.Board(p["fen_before"]) for p in self.plies] + [chess.Board(self.plies[-1]["fen_after"])]
        self.moves = [chess.Move.from_uci(p["uci"]) for p in self.plies]
        q = [p for p in self.plies if p["player"] == "quantum"]
        cap = [p for p in q if p["ideal_p_capture"] > 0]
        self.stats = {
            "n_cap": len(cap), "n_q": len(q),
            "real": sum(p["capture_hits"] for p in cap) / max(1, sum(p["shots"] for p in cap)),
            "ideal": sum(p["ideal_p_capture"] for p in cap) / max(1, len(cap)),
            "random": sum(sum(l["marked"] for l in p["legal"]) / 2 ** (p["qubits"] - 8) for p in cap) / max(1, len(cap)),
            "twoq": sum(p["twoq"] for p in q) / max(1, len(q)),
            "jobs": len(q),
        }
        self.q_index = {}
        k = 0
        for i, p in enumerate(self.plies):
            if p["player"] == "quantum":
                k += 1
                self.q_index[i] = k

    def slide_start(self, i):
        p = self.plies[i]
        return self.t0[i] + (Q_MEASURE if p["player"] == "quantum" else 0.15)

    def state(self, t):
        """Which ply is current and how far along."""
        if t < T_INTRO:
            return -1
        for i in range(len(self.plies) - 1, -1, -1):
            if t >= self.t0[i]:
                return i
        return -1


# ----------------------------------------------------------------- drawing
def draw_header(img, d):
    f1, f2 = font("black", 66), font("black", 66)
    a, b = "REAL QUANTUM COMPUTER", "vs STOCKFISH 19"
    d.text((W / 2, HEADER_Y + 36), a, font=f1, fill=(196, 160, 255), anchor="mm")
    d.text((W / 2, HEADER_Y + 112), b, font=f2, fill=WHITE, anchor="mm")
    d.text((W / 2, HEADER_Y + 170), "every white move = one measurement on IBM's quantum chip",
           font=font("semi", 30), fill=MUTED, anchor="mm")


def draw_strip(img, d, st, cur, t):
    """Horizontal move list like the chess.com app, with classification icons."""
    y0, y1 = STRIP_Y, STRIP_Y + 62
    d.rectangle([0, y0, W, y1], fill=PANEL)
    shown = 0 if cur < 0 else (cur if t < st.slide_start(cur) else cur + 1)
    if shown == 0:
        d.text((30, (y0 + y1) / 2), "Starting position", font=font("semi", 30), fill=MUTED, anchor="lm")
        return
    tokens = []
    fb, fn = font("bold", 30), font("semi", 28)
    for i in range(shown):
        p = st.plies[i]
        if i % 2 == 0:
            tokens.append(("num", f"{i // 2 + 1}.", None))
        tokens.append(("mv", p["san"], i))
    xs, x = [], 0
    for kind, txt, i in tokens:
        w = text_w(txt, fn if kind == "num" else fb) + (40 if kind == "mv" else 0)
        xs.append((x, w))
        x += w + (10 if kind == "num" else 22)
    shift = 30
    if xs and xs[-1][0] + xs[-1][1] + shift > W - 30:
        shift = W - 30 - (xs[-1][0] + xs[-1][1])
    for (kind, txt, i), (x, w) in zip(tokens, xs):
        X = x + shift
        if X + w < 0:
            continue
        cy = (y0 + y1) / 2
        if kind == "num":
            d.text((X, cy), txt, font=fn, fill=DIM, anchor="lm")
            continue
        if i == shown - 1:
            rounded(d, [X - 8, cy - 23, X + w + 4, cy + 23], 6, PANEL3)
        d.text((X + 36, cy), txt, font=fb, fill=WHITE, anchor="lm")
        paste_badge(img, st.r["plies"][i]["class"], X + 14, cy, 14)


START_COUNT = {chess.PAWN: 8, chess.KNIGHT: 2, chess.BISHOP: 2, chess.ROOK: 2, chess.QUEEN: 1}
START_BOARD = None   # a renderer may set this to an odds start position


def captured(board, color):
    """Pieces of `color` that are gone from the board (for the other side's bar)."""
    start = ({pt: len(START_BOARD.pieces(pt, color)) for pt in START_COUNT} if START_BOARD is not None
             else START_COUNT)
    out = []
    for pt in (chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN):
        out += [pt] * max(0, start[pt] - len(board.pieces(pt, color)))
    return out


VAL = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9}


def draw_player(img, d, y, who, board, st):
    if who == "stockfish":
        img.alpha_composite(engine_avatar(72), (16, y + 6))
        name, sub = "Stockfish 19", getattr(st, "sf_sub", "full strength · black")
        mine, theirs = chess.BLACK, chess.WHITE
    else:
        img.alpha_composite(atom_avatar(72), (16, y + 6))
        name, sub = "Quantum Computer", f"IBM {st.backend} · 156 qubits · white"
        mine, theirs = chess.WHITE, chess.BLACK
    d.text((104, y + 8), name, font=font("bold", 34), fill=WHITE, anchor="la")
    d.text((104, y + 52), sub, font=font("semi", 24), fill=MUTED, anchor="la")
    caps = captured(board, theirs)
    x = W - 24
    adv = sum(VAL[p] for p in caps) - sum(VAL[p] for p in captured(board, mine))
    if adv > 0:
        d.text((x, y + 42), f"+{adv}", font=font("bold", 28), fill=MUTED, anchor="rm")
        x -= text_w(f"+{adv}", font("bold", 28)) + 10
    groups = []
    for pt in sorted(set(caps), reverse=True):
        groups.append((pt, caps.count(pt)))
    for pt, n in groups:
        sym = chess.piece_symbol(pt)
        sym = sym.upper() if theirs == chess.WHITE else sym
        icon = piece_img(sym, 40)
        for k in range(n):
            x -= 18 if k else 40
            img.alpha_composite(icon, (int(x), y + 22))
        x -= 8


def draw_eval_bar(d, wp, label, white_ahead):
    x0, y0, x1, y1 = EVAL_X, BOARD_Y, EVAL_X + EVAL_W, BOARD_Y + 8 * SQ
    d.rectangle([x0, y0, x1, y1], fill=(64, 61, 58))
    h = int((y1 - y0) * wp)
    d.rectangle([x0, y1 - h, x1, y1], fill=(240, 240, 238))
    f = font("bold", 19)
    if white_ahead:
        d.text(((x0 + x1) / 2, y1 - 14), label, font=f, fill=(60, 60, 60), anchor="mm")
    else:
        d.text(((x0 + x1) / 2, y0 + 14), label, font=f, fill=(230, 230, 230), anchor="mm")


def eval_text(lbl, wp, final_result=None):
    if final_result:
        return final_result
    if lbl.startswith("M"):
        return lbl
    v = lbl.lstrip("+-")
    return v


def draw_board(img, st, cur, t):
    """Board with last-move highlight, sliding piece, check glow, badge, best-move arrow."""
    if cur < 0:
        base_board, hl = st.boards[0], None
        moving = None
    else:
        ss = st.slide_start(cur)
        if t < ss:   # still thinking: previous move shown
            base_board = st.boards[cur]
            hl = (st.moves[cur - 1].from_square, st.moves[cur - 1].to_square) if cur > 0 else None
            moving = None
        else:
            k = ease((t - ss) / SLIDE)
            mv = st.moves[cur]
            hl = (mv.from_square, mv.to_square)
            if k < 1:
                base_board, moving = st.boards[cur], (mv, k)
            else:
                base_board, moving = st.boards[cur + 1], None
    img.alpha_composite(board_base(hl), (BOARD_X, BOARD_Y))
    if moving is None and base_board.is_check():
        ksq = base_board.king(base_board.turn)
        img.alpha_composite(check_glow(), sq_xy(ksq))
    slide = []
    skip = set()
    if moving:
        mv, k = moving
        b = base_board
        skip.add(mv.from_square)
        slide.append((b.piece_at(mv.from_square).symbol(), mv.from_square, mv.to_square, k))
        if b.is_castling(mv):
            rook_from = chess.H1 if chess.square_file(mv.to_square) == 6 else chess.A1
            if b.turn == chess.BLACK:
                rook_from += 56
            rook_to = chess.F1 if chess.square_file(mv.to_square) == 6 else chess.D1
            if b.turn == chess.BLACK:
                rook_to += 56
            skip.add(rook_from)
            slide.append((b.piece_at(rook_from).symbol(), rook_from, rook_to, k))
    for sq, pc in base_board.piece_map().items():
        if sq in skip:
            continue
        img.alpha_composite(piece_img(pc.symbol(), SQ), sq_xy(sq))
    for sym, a, b2, k in slide:
        (xa, ya), (xb, yb) = sq_xy(a), sq_xy(b2)
        img.alpha_composite(piece_img(sym, SQ), (int(xa + (xb - xa) * k), int(ya + (yb - ya) * k)))
    if cur >= 0 and t >= st.slide_start(cur) + SLIDE:
        rv = st.r["plies"][cur]
        p = st.plies[cur]
        since = t - (st.slide_start(cur) + SLIDE)
        if p["player"] == "quantum" and rv["class"] in ("inaccuracy", "mistake", "blunder") and rv["best_san"] \
                and since > 0.45 and t < st.t_end:
            bm = st.boards[cur].parse_san(rv["best_san"])
            img.alpha_composite(arrow_overlay(bm.from_square, bm.to_square), (BOARD_X, BOARD_Y))
        sc = 0.0 if since < 0.05 else (1.25 * ease((since - 0.05) / 0.12) if since < 0.17 else
                                         1.25 - 0.25 * ease((since - 0.17) / 0.12))
        x, y = sq_xy(st.moves[cur].to_square)
        paste_badge(img, rv["class"], x + SQ - 16, y + 16, 24, sc)


def draw_panel(img, d, st, cur, t):
    y = PANEL_Y
    if cur < 0:      # intro card
        rounded(d, [16, y, W - 16, H - 20], 14, PANEL)
        d.text((44, y + 30), "HOW THE QUANTUM COMPUTER PLAYS", font=font("black", 34), fill=(196, 160, 255))
        n0 = st.boards[0].legal_moves.count()
        lines = [f"Holds all {n0} legal moves at once (superposition)",
                 "Looks up each move's square and reads the board",
                 "Grover interference boosts moves that capture",
                 "One measurement on IBM hardware = its move",
                 "No chess engine, no scores, no backup plan"]
        for k, line in enumerate(lines):
            a = ease((t - 0.4 - k * 0.55) / 0.35)
            if a <= 0:
                continue
            yy = y + 100 + k * 56
            col = tuple(int(c * a + BG[j] * (1 - a)) for j, c in enumerate(WHITE))
            rounded(d, [44, yy - 4, 84, yy + 36], 8, tuple(int(c * a + PANEL[j] * (1 - a)) for j, c in enumerate((96, 70, 170))))
            d.text((64, yy + 16), str(k + 1), font=font("black", 26), fill=col, anchor="mm")
            d.text((102, yy + 16), line, font=font("semi", 31), fill=col, anchor="lm")
        return

    # --- review row
    p, rv = st.plies[cur], st.r["plies"][cur]
    revealed = t >= st.slide_start(cur) + SLIDE
    rounded(d, [16, y, W - 16, y + 112], 14, PANEL)
    if p["player"] == "quantum" and not revealed:
        dots = "." * (1 + int(t * 3) % 3)
        d.text((40, y + 34), f"Quantum computer is measuring{dots}", font=font("bold", 36), fill=(196, 160, 255), anchor="lm")
        d.text((40, y + 80), f"IBM job {p['job']} · {p['legal'].__len__()} legal moves · {p['twoq']:,} two-qubit gates",
               font=font("semi", 25), fill=MUTED, anchor="lm")
    elif revealed:
        paste_badge(img, rv["class"], 58, y + 40, 24)
        d.text((96, y + 38), f"{p['san']} {PHRASE[rv['class']]}", font=font("bold", 38), fill=WHITE, anchor="lm")
        if p["player"] == "quantum":
            sub = f"Best was {rv['best_san']}" if rv["class"] not in ("best",) else "The engine's top choice"
            sub += f" · measured on {st.backend} in {p['seconds']:.1f} s"
        else:
            sub = "Checkmate" if p["san"].endswith("#") else "Stockfish 19 · 0.5 s per move"
        d.text((96, y + 84), sub, font=font("semi", 26), fill=MUTED, anchor="lm")
        final = st.g["result"] if p["san"].endswith("#") else None
        lbl = rv["eval_after"]
        wp = rv["white_wp_after"]
        txt = final or ((("" if wp >= 0.5 else "-") + lbl) if lbl.startswith("M") else lbl)
        f = font("bold", 32)
        tw = text_w(txt, f)
        box = [W - 40 - tw - 28, y + 20, W - 40, y + 70]
        rounded(d, box, 8, (240, 240, 238) if wp >= 0.5 else (20, 20, 20))
        d.text(((box[0] + box[2]) / 2, (box[1] + box[3]) / 2), txt, font=f,
               fill=(40, 40, 40) if wp >= 0.5 else WHITE, anchor="mm")
    else:
        d.text((40, y + 56), "Stockfish is thinking…", font=font("bold", 36), fill=MUTED, anchor="lm")

    # --- quantum measurement box: latest quantum ply at or before cur
    qi = cur if p["player"] == "quantum" else cur - 1
    q = st.plies[qi]
    yb = y + 126
    rounded(d, [16, yb, W - 16, H - 20], 14, PANEL)
    measuring = qi == cur and not revealed
    grow = ease((t - st.t0[qi]) / (Q_MEASURE * 0.9)) if qi == cur else 1.0
    d.text((40, yb + 32), f"QUANTUM MEASUREMENT · MOVE {st.q_index[qi]}", font=font("black", 28),
           fill=(196, 160, 255), anchor="lm")
    d.text((W - 40, yb + 32), f"{q['shots']} shots", font=font("semi", 26), fill=MUTED, anchor="rm")
    legal = q["legal"]
    shots = q["shots"]
    idx = q["chosen_index"]
    order = sorted(range(len(legal)), key=lambda i: -legal[i]["count"])
    rows = [idx] + [i for i in sorted(range(len(legal)), key=lambda i: -legal[i]["ideal_p"]) if legal[i]["marked"]][:1]
    for i in order:
        if len(rows) >= 3:
            break
        if i not in rows:
            rows.append(i)
    rows = sorted(dict.fromkeys(rows), key=lambda i: -legal[i]["count"])[:3]
    top = max(max(legal[i]["count"] / shots, legal[i]["ideal_p"]) for i in rows)
    bx0, bx1 = 196, W - 180
    for k, i in enumerate(rows):
        ry = yb + 56 + k * 46
        L = legal[i]
        d.text((40, ry + 14), L["san"], font=font("bold", 32), fill=WHITE, anchor="lm")
        real = L["count"] / shots * grow
        wr = (bx1 - bx0) * real / top
        d.rounded_rectangle([bx0, ry, bx0 + max(4, wr), ry + 20], 5, fill=QBLUE)
        wi = (bx1 - bx0) * L["ideal_p"] / top
        d.rounded_rectangle([bx0, ry + 25, bx0 + max(4, wi), ry + 33], 3, fill=QPURPLE)
        d.text((bx0 + wr + 10, ry + 10), f"{int(round(L['count'] * grow))}", font=font("semi", 24), fill=MUTED, anchor="lm")
        if i == idx and not measuring:
            rounded(d, [W - 168, ry - 4, W - 40, ry + 32], 7, GREEN)
            d.text((W - 104, ry + 14), "PLAYED", font=font("black", 22), fill=WHITE, anchor="mm")
        elif L["marked"]:
            d.text((W - 104, ry + 14), "capture", font=font("semi", 22), fill=QPURPLE, anchor="mm")
    ly = H - 88
    d.rounded_rectangle([40, ly - 9, 64, ly + 9], 4, fill=QBLUE)
    d.text((74, ly), "real IBM chip", font=font("semi", 25), fill=WHITE, anchor="lm")
    d.rounded_rectangle([268, ly - 5, 292, ly + 5], 3, fill=QPURPLE)
    d.text((302, ly), "perfect quantum computer", font=font("semi", 25), fill=WHITE, anchor="lm")
    d.text((W - 40, ly), "played = first shot", font=font("semi", 25), fill=MUTED, anchor="rm")
    if q["ideal_p_capture"] > 0:
        msg = (f"Perfect QC grabs a capture {q['ideal_p_capture']:.0%} of the time · "
               f"real chip {q['capture_hits'] / shots:.0%}")
    else:
        msg = "No capture on the board: even a perfect QC picks at random"
    d.text((40, H - 48), msg, font=font("semi", 25), fill=MUTED, anchor="lm")


def draw_gameover(img, d, st, t):
    a = ease((t - st.t_end - 0.4) / 0.4)
    if a <= 0:
        return
    ov = Image.new("RGBA", (8 * SQ, 8 * SQ), (0, 0, 0, int(110 * a)))
    img.alpha_composite(ov, (BOARD_X, BOARD_Y))
    cw, ch = 640, 300
    cx, cy = BOARD_X + 4 * SQ, BOARD_Y + 4 * SQ
    card = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
    cd = ImageDraw.Draw(card)
    cd.rounded_rectangle([0, 0, cw - 1, ch - 1], 22, fill=(38, 37, 34, int(250 * a)))
    cd.rounded_rectangle([0, 0, cw - 1, 120], 22, fill=(129, 182, 76, int(255 * a)))
    cd.rectangle([0, 100, cw - 1, 120], fill=(129, 182, 76, int(255 * a)))
    cd.text((cw / 2, 62), "Stockfish Won", font=font("black", 54), fill=(255, 255, 255, int(255 * a)), anchor="mm")
    cd.text((cw / 2, 168), "by checkmate", font=font("semi", 34), fill=(200, 200, 198, int(255 * a)), anchor="mm")
    n = st.stats["n_q"]
    cd.text((cw / 2, 236), f"{n} quantum moves · {n} real IBM jobs", font=font("semi", 28),
            fill=(170, 168, 165, int(255 * a)), anchor="mm")
    img.alpha_composite(card, (int(cx - cw / 2), int(cy - ch / 2)))


def draw_summary(img, d, st, t):
    a = ease((t - st.t_sum) / 0.5)
    y0 = TOPBAR_Y - 8
    panel = Image.new("RGBA", (W, H - y0), BG + (int(255 * a),))
    img.alpha_composite(panel, (0, y0))
    if a < 0.3:
        return
    d = ImageDraw.Draw(img)
    rounded(d, [16, y0 + 6, W - 16, H - 20], 16, PANEL)
    d.text((W / 2, y0 + 62), "Game Review", font=font("black", 58), fill=WHITE, anchor="mm")
    acc = st.r["accuracy"]
    img.alpha_composite(atom_avatar(110), (180, y0 + 120))
    img.alpha_composite(engine_avatar(110), (W - 290, y0 + 120))
    d.text((235, y0 + 250), "Quantum", font=font("bold", 30), fill=WHITE, anchor="mm")
    d.text((W - 235, y0 + 250), "Stockfish 19", font=font("bold", 30), fill=WHITE, anchor="mm")
    d.text((W / 2, y0 + 300), "Accuracy", font=font("semi", 30), fill=MUTED, anchor="mm")
    for x, val, light in ((235, acc["quantum"], True), (W - 235, acc["stockfish"], False)):
        rounded(d, [x - 100, y0 + 330, x + 100, y0 + 410], 10, (240, 240, 238) if light else (20, 20, 20))
        d.text((x, y0 + 370), f"{val:.1f}", font=font("black", 50), fill=(40, 40, 40) if light else WHITE, anchor="mm")
    rows = ["brilliant", "great", "best", "excellent", "good", "book", "inaccuracy", "mistake", "blunder"]
    for k, cls in enumerate(rows):
        ry = y0 + 470 + k * 62
        rk = ease((t - st.t_sum - 0.5 - k * 0.12) / 0.25)
        if rk <= 0:
            continue
        col = CLS[cls][0]
        d.text((70, ry), cls.capitalize(), font=font("semi", 34), fill=WHITE, anchor="lm")
        cq = st.r["counts"]["quantum"].get(cls, 0)
        cs = st.r["counts"]["stockfish"].get(cls, 0)
        d.text((520, ry), str(cq), font=font("black", 38), fill=col if cq else DIM, anchor="mm")
        paste_badge(img, cls, 660, ry, 22)
        d.text((800, ry), str(cs), font=font("black", 38), fill=col if cs else DIM, anchor="mm")
    s = st.stats
    vb = ease((t - st.t_sum - 2.2) / 0.4)
    if vb > 0:
        yb = y0 + 1040
        rounded(d, [40, yb, W - 40, yb + 440], 14, PANEL2)
        d.text((70, yb + 40), "Why so bad?", font=font("black", 38), fill=(196, 160, 255), anchor="lm")
        lines = [f"When a capture was on the board, a perfect quantum",
                 f"computer would grab it {s['ideal']:.0%} of the time.",
                 f"The real chip: {s['real']:.1%}. Blind guessing: {s['random']:.1%}.",
                 f"Each move took ~{s['twoq']:,.0f} two-qubit operations; noise",
                 f"wipes out the quantum signal long before that."]
        for k, line in enumerate(lines):
            d.text((70, yb + 96 + k * 44), line, font=font("semi", 31), fill=WHITE, anchor="lm")
        foot = [f"{s['jobs']} quantum moves = {s['jobs']} real jobs on IBM {st.backend}",
                "Stockfish 19 at full strength, 0.5 s per move"]
        for k, line in enumerate(foot):
            d.text((70, yb + 340 + k * 40), line, font=font("semi", 27), fill=MUTED, anchor="lm")


def render_frame(st, t):
    img = Image.new("RGBA", (W, H), BG + (255,))
    d = ImageDraw.Draw(img)
    draw_header(img, d)
    cur = st.state(t)
    if t >= st.t_end:
        cur = len(st.plies) - 1
    draw_strip(img, d, st, cur, t)
    # position shown on the bars follows the board
    if cur < 0:
        shown = st.boards[0]
    else:
        shown = st.boards[cur + 1] if t >= st.slide_start(cur) + SLIDE else st.boards[cur]
    rounded(d, [0, TOPBAR_Y, W, TOPBAR_Y + 85], 0, BG)
    draw_player(img, d, TOPBAR_Y, "stockfish", shown, st)
    draw_player(img, d, BOTBAR_Y, "quantum", shown, st)
    # eval bar, animated between plies
    if cur < 0:
        wp, lbl, white_ahead = st.r["start_white_wp"], st.r["start_eval"].lstrip("+-"), True
    else:
        rv = st.r["plies"][cur]
        prev = st.r["plies"][cur - 1]["white_wp_after"] if cur > 0 else st.r["start_white_wp"]
        k = ease((t - st.slide_start(cur) - SLIDE) / 0.45)
        wp = prev + (rv["white_wp_after"] - prev) * k
        src = rv if k > 0.5 else (st.r["plies"][cur - 1] if cur > 0 else {"eval_after": st.r["start_eval"], "white_wp_after": st.r["start_white_wp"]})
        white_ahead = src["white_wp_after"] >= 0.5
        lbl = st.g["result"] if (k > 0.5 and st.plies[cur]["san"].endswith("#")) else eval_text(src["eval_after"], src["white_wp_after"])
    draw_eval_bar(d, max(0.0, min(1.0, wp)), lbl, white_ahead)
    draw_board(img, st, cur, t)
    draw_panel(img, d, st, cur, t)
    if t >= st.t_end:
        draw_gameover(img, d, st, t)
    if t >= st.t_sum:
        draw_summary(img, d, st, t)
    return img.convert("RGB")


# ----------------------------------------------------------------- audio
def _bp(x, lo, hi):
    b, a = butter(2, [lo / (SR / 2), hi / (SR / 2)], btype="band")
    return lfilter(b, a, x)


def knock(bright=1.0, seed=0):
    rng = np.random.default_rng(seed)
    n = int(0.16 * SR)
    t = np.arange(n) / SR
    noise = _bp(rng.standard_normal(n), 350, 2600 + 1400 * bright) * np.exp(-t / 0.011)
    body = np.sin(2 * np.pi * 190 * t) * np.exp(-t / 0.035) * 0.9 + np.sin(2 * np.pi * 1180 * t) * np.exp(-t / 0.012) * 0.35
    x = noise / (np.abs(noise).max() + 1e-9) + body
    return x / np.abs(x).max()


def build_audio(st, total):
    out = np.zeros(int(total * SR) + SR)

    def add(snd, at, gain):
        i = int(at * SR)
        j = min(len(out), i + len(snd))
        out[i:j] += snd[: j - i] * gain

    t = np.arange(int(0.9 * SR)) / SR
    shimmer = sum(np.sin(2 * np.pi * f * t + ph) for f, ph in ((523.3, 0), (784, 1), (1046.5, 2), (1568, 3)))
    shimmer *= (0.5 + 0.5 * np.sin(2 * np.pi * 11 * t)) * np.sin(np.pi * t / 0.9) ** 2
    shimmer /= np.abs(shimmer).max()
    tc = np.arange(int(1.6 * SR)) / SR
    chime = (np.sin(2 * np.pi * 659.3 * tc) * np.exp(-tc / 0.5) +
             0.8 * np.where(tc > 0.14, np.sin(2 * np.pi * 987.8 * (tc - 0.14)) * np.exp(-np.maximum(tc - 0.14, 0) / 0.6), 0))
    chime /= np.abs(chime).max()
    ping = np.sin(2 * np.pi * 1320 * tc[: int(0.5 * SR)]) * np.exp(-tc[: int(0.5 * SR)] / 0.12)
    add(chime, 0.25, 0.30)
    for i, p in enumerate(st.plies):
        b, mv = st.boards[i], st.moves[i]
        at = st.slide_start(i) + SLIDE - 0.02
        if p["player"] == "quantum":
            add(shimmer, st.t0[i] + 0.05, 0.10)
        if b.is_capture(mv):
            add(knock(1.6, i), at, 0.75); add(knock(1.2, i + 99), at + 0.028, 0.45)
        elif b.is_castling(mv):
            add(knock(1.0, i), at, 0.6); add(knock(1.0, i + 50), at + 0.11, 0.5)
        else:
            add(knock(1.0, i), at, 0.6)
        if st.boards[i + 1].is_check():
            add(ping, at + 0.03, 0.22)
    add(chime, st.t_end + 0.4, 0.35)
    add(chime, st.t_sum + 0.1, 0.25)
    out = out[: int(total * SR)]
    out = out / max(1.0, np.abs(out).max() / 0.9)
    return (out * 32767).astype(np.int16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--game", default="game_v2.json")
    ap.add_argument("--review", default="review_v2.json")
    ap.add_argument("--out", default="quantum_vs_stockfish_v2.mp4")
    ap.add_argument("--stills", default=None, help="comma-separated seconds; saves PNGs instead of a video")
    a = ap.parse_args()
    st = Story(json.load(open(a.game, encoding="utf-8")), json.load(open(a.review, encoding="utf-8")))
    print(f"video length {st.total:.1f}s, {int(st.total * FPS)} frames")
    if a.stills:
        os.makedirs("stills", exist_ok=True)
        for s in a.stills.split(","):
            render_frame(st, float(s)).save(f"stills/t{float(s):06.2f}.png")
        return
    wav = os.path.splitext(a.out)[0] + ".wav"
    with wave.open(wav, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR)
        w.writeframes(build_audio(st, st.total).tobytes())
    n = int(round(st.total * FPS))
    ff = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                           "-r", str(FPS), "-i", "-", "-i", wav, "-c:v", "libx264", "-preset", "medium", "-crf", "18",
                           "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart",
                           a.out], stdin=subprocess.PIPE)
    for f in range(n):
        ff.stdin.write(render_frame(st, f / FPS).tobytes())
        if f % 150 == 0:
            print(f"frame {f}/{n}", flush=True)
    ff.stdin.close()
    ff.wait()
    os.remove(wav)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
