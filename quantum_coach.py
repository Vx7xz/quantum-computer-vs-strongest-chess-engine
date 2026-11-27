#!/usr/bin/env python3
"""
Quantum Coach - the quantum computer applies a chess rule BY ITSELF.

Task: "From which squares would a white bishop give check to the black king?"

The classical computer only gives the king's square. It does NOT tell the
circuit which squares are answers. Inside the circuit:
  1. 6 qubits hold ALL 64 squares at once (superposition): file x (3 bits), rank y (3 bits)
  2. Oracle = real arithmetic on the qubits (reversible adders):
        on anti-diagonal   <=>  x + y      == kx + ky
        on diagonal        <=>  x + (7-y)  == kx + 7 - ky      (7-y = NOT y on 3 bits)
     A square is a checking square if it is on EXACTLY ONE of the two
     (both = the king's own square). Each test is kicked straight into the
     phase of an ancilla in |->, so the phase is (-1)^f1 * (-1)^f2.
  3. Grover diffusion (interference) amplifies the checking squares.
  4. Measure: checking squares should come out most of the time.

Usage:
  python quantum_coach.py --backend local            # ideal simulator
  python quantum_coach.py --backend fake             # simulator with ibm_fez noise model (needs qiskit-aer)
  python quantum_coach.py --backend ibm              # real IBM hardware (uses saved account)
  python quantum_coach.py --backend ibm --king d5
"""
import argparse, json, math
import chess
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
from qiskit.circuit.library import CDKMRippleCarryAdder
from qiskit.transpiler import generate_preset_pass_manager


def checking_squares(king):
    """Classical ground truth, ONLY used to score the result afterwards."""
    kx, ky = chess.square_file(king), chess.square_rank(king)
    return {s for s in chess.SQUARES if s != king and
            abs(chess.square_file(s) - kx) == abs(chess.square_rank(s) - ky)}


def build(king, iterations):
    kx, ky = chess.square_file(king), chess.square_rank(king)
    S, Dg = kx + ky, kx + 7 - ky                    # the only classical input: two numbers from the king square
    x, y = QuantumRegister(3, "file"), QuantumRegister(3, "rank")
    cin, cout = QuantumRegister(1, "cin"), QuantumRegister(1, "cout")
    ph = QuantumRegister(1, "phase")                # ancilla in |-> : flipping it = phase kickback
    c = ClassicalRegister(6, "c")
    qc = QuantumCircuit(x, y, cin, cout, ph, c)
    add = CDKMRippleCarryAdder(3, "full")           # y <- x + y, carry in cout

    def equals(const, target):
        """flip target if (cout,y) == const (4-bit)"""
        bits = [y[0], y[1], y[2], cout[0]]
        zeros = [b for i, b in enumerate(bits) if not (const >> i) & 1]
        if zeros: qc.x(zeros)
        qc.mcx(bits, target)
        if zeros: qc.x(zeros)

    def oracle():
        # phase (-1)^f1 * (-1)^f2 = -1 iff the square is on EXACTLY ONE king diagonal
        # (on both = the king's own square). Each flag is kicked straight into the phase.
        qc.append(add, [cin[0], *x, *y, cout[0]]); equals(S, ph[0]); qc.append(add.inverse(), [cin[0], *x, *y, cout[0]])
        qc.x(y)
        qc.append(add, [cin[0], *x, *y, cout[0]]); equals(Dg, ph[0]); qc.append(add.inverse(), [cin[0], *x, *y, cout[0]])
        qc.x(y)

    def diffusion():
        q = [*x, *y]
        qc.h(q); qc.x(q)
        qc.h(q[-1]); qc.mcx(q[:-1], q[-1]); qc.h(q[-1])
        qc.x(q); qc.h(q)

    qc.x(ph); qc.h(ph)                               # |->
    qc.h([*x, *y])                                   # all 64 squares at once
    for _ in range(iterations):
        oracle(); diffusion()
    qc.measure([*x, *y], c)                          # bit order: c0..c2 = file, c3..c5 = rank
    return qc


def run(qc, backend, shots):
    if backend == "local":
        from qiskit.primitives import StatevectorSampler
        pm = generate_preset_pass_manager(basis_gates=["cx", "rz", "sx", "x"], optimization_level=3)
        t = pm.run(qc)
        return StatevectorSampler().run([qc], shots=shots).result()[0].data.c.get_counts(), t, "local ideal simulator", None
    from qiskit_ibm_runtime import SamplerV2
    if backend == "fake":
        from qiskit_ibm_runtime.fake_provider import FakeFez
        dev = FakeFez(); name = "ibm_fez NOISE MODEL (simulated)"
    else:
        from qiskit_ibm_runtime import QiskitRuntimeService
        dev = QiskitRuntimeService().least_busy(operational=True, simulator=False); name = dev.name
    t = generate_preset_pass_manager(backend=dev, optimization_level=3).run(qc)
    job = SamplerV2(mode=dev).run([t], shots=shots)
    jid = job.job_id() if backend == "ibm" else None
    if jid: print(f"job {jid} submitted to {name}, waiting...", flush=True)
    return job.result()[0].data.c.get_counts(), t, name, jid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["local", "fake", "ibm"], default="local")
    ap.add_argument("--king", default="e8", help="black king square")
    ap.add_argument("--iterations", type=int, default=None, help="Grover iterations (default: optimal)")
    ap.add_argument("--shots", type=int, default=4000)
    ap.add_argument("--json", default="coach_result.json")
    a = ap.parse_args()

    king = chess.parse_square(a.king)
    truth = checking_squares(king)
    M, N = len(truth), 64
    theta = math.asin(math.sqrt(M / N))
    # on noisy hardware 1 iteration wins (shorter circuit); ideal simulator uses the optimal count
    it = a.iterations if a.iterations is not None else (
        max(1, round(math.pi / (4 * theta) - 0.5)) if a.backend == "local" else 1)
    p_ideal = math.sin((2 * it + 1) * theta) ** 2

    qc = build(king, it)
    counts, t, name, jid = run(qc, a.backend, a.shots)
    twoq = sum(v for k, v in t.count_ops().items() if k in ("cx", "cz", "ecr"))

    per_sq = {}
    for bits, n in counts.items():
        v = int(bits, 2); sq = chess.square(v & 7, v >> 3)
        per_sq[sq] = per_sq.get(sq, 0) + n
    hit = sum(n for s, n in per_sq.items() if s in truth) / a.shots

    print(f"\nBackend: {name}")
    print(f"Black king on {a.king}. Checking squares (true answer, {M} of 64): "
          + " ".join(sorted(chess.square_name(s) for s in truth)))
    print(f"Grover iterations: {it}   qubits used: {qc.num_qubits}   two-qubit gates after transpile: {twoq}")
    print(f"Random guess would hit a checking square: {M / N:.0%}")
    print(f"Ideal quantum computer would hit:          {p_ideal:.0%}")
    print(f"This run hit:                              {hit:.0%}\n")
    print("Measurement heat map (% of shots per square; * = true checking square, K = king)")
    for r in range(7, -1, -1):
        row = f" {r + 1} "
        for fl in range(8):
            s = chess.square(fl, r)
            pct = 100 * per_sq.get(s, 0) / a.shots
            mark = "K" if s == king else ("*" if s in truth else " ")
            row += f"{pct:4.0f}{mark}"
        print(row)
    print("     " + "    ".join("abcdefgh"))
    top = sorted(per_sq.items(), key=lambda kv: -kv[1])[:M]
    print("\nMost measured squares:", " ".join(f"{chess.square_name(s)}{'*' if s in truth else ''}" for s, _ in top))
    json.dump({"backend": name, "job": jid, "king": a.king, "iterations": it, "twoq": twoq,
               "truth": sorted(chess.square_name(s) for s in truth), "random": M / N, "ideal": p_ideal,
               "hit": hit, "shots": a.shots,
               "counts": {chess.square_name(s): n for s, n in per_sq.items()}},
              open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
