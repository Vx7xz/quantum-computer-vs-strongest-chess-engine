# Quantum computer vs the strongest chess engine

A real IBM quantum computer plays chess against Stockfish. Every one of the quantum side's moves was run as a job on IBM hardware (ibm_fez in the first game, ibm_marrakesh from v2 on). Each game was rendered as a chess.com-style video.

## The first game

The quantum computer played White against Stockfish (Black), which was limited to about 1350 Elo, on IBM's `ibm_fez`. The quantum side lost by checkmate in 11 moves.

```
[Event "Quantum vs Stockfish"]
[Date "2026.11.27"]
[White "Quantum (ibm_fez)"]
[Black "Stockfish 1350"]
[Result "0-1"]

1. e4 c5 2. Nh3 Nc6 3. Ng5 e6 4. h4 a6 5. f3 h6 6. Rh2 hxg5 7. Bc4 Qc7
8. hxg5 Qg3+ 9. Kf1 Rxh2 10. d4 a5 11. Be2 Rh1# 0-1
```

- Video: [quantum_vs_stockfish_video.mp4](quantum_vs_stockfish_video.mp4)
- Code: [quantum_vs_stockfish.py](quantum_vs_stockfish.py)
- Full move-by-move log, including the shot counts for every candidate move: [game_log.txt](game_log.txt) and [game_moves.json](game_moves.json)

**How it worked:**
- A regular computer scored each legal move.
- The scores were encoded as amplitudes in an 8-qubit circuit.
- The chip was measured 64 times, and one of those measurements chose the move.
- The circuits were deep (about 340–440 two-qubit gates), so hardware noise swamped the signal. The quantum side played many near-random moves, for example 2.Nh3 and 6.Rh2.

## Every game

| Version | Folder | Opponent | Result |
|---|---|---|---|
| First game | root | Stockfish ~1350 Elo | Lost, mated in 11 |
| v2: QROM + Grover search, about 6,600 two-qubit gates per move | `v2/` | Stockfish full strength | Lost in 11 moves (accuracy 69.0) |
| v3: one qubit per move plus fact qubits | `v3/` | Stockfish full strength | Lost in 22 moves (accuracy 76.1) |
| v4a: fixed "brain" circuit, chip-only pick | `v4/game_v4a.*` | Stockfish full strength | Lost in 15 moves (accuracy 74.9) |
| v4: the same 44-gate brain for every move; the most-fired move is played | `v4/game_v4.*` | Stockfish full strength | Lost in 23 moves (accuracy 79.4) |
| v5: v4 plus one-move-ahead facts (hanging pieces, mate) | `v4/game_v5.*` | Stockfish skill 0, depth 1, **without its queen** | **Won by checkmate, 57.Qca8#** |

Each folder has its game's PGN, its JSON log, an analysis review and the rendered video.

## Honest notes

- **The quantum computer never beat full-strength Stockfish.**
  - Its one win came against Stockfish's weakest setting (skill 0, depth 1), and Stockfish started without its queen ("queen odds").
  - Without the queen, the v5 brain lost every simulated game, even against that weakest setting.
- **The v5 work splits between the two computers:**
  - The regular computer lists the legal moves and writes plain facts about each move into qubits, including a one-move-ahead look on a scratch board.
  - The quantum chip weighs those facts in a fixed circuit, about 46 two-qubit gates per move.
  - The regular computer then counts the measurements and plays the move that fired most often.
- **Quantum hardware added no playing strength.** Because of noise, the chip picked its own ideal move only 30 times out of 57 in game v5. A regular computer running the same formula would play better.

## Running it

- **Requirements:** Python with `qiskit`, `qiskit-ibm-runtime`, `python-chess` and `numpy`.
- **IBM account:** a saved account (`QiskitRuntimeService.save_account(...)`).
- **Stockfish:** a Stockfish binary at `stockfish/stockfish-windows-x86-64-universal.exe`. It is not included; download it from https://stockfishchess.org.

Dry run on an ideal simulator:

```
cd v4
python play_v5.py --backend local --weights weights_v5.json --out dry_run.json --pgn dry_run.pgn
```

On IBM hardware, the game v5 settings:

```
cd v4
python play_v5.py --backend ibm --device ibm_marrakesh --copies 8 --shots 300 --read most --weights weights_v5.json \
  --fen "rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1" --skill 0 --depth 1 --out my_game.json --pgn my_game.pgn
```
