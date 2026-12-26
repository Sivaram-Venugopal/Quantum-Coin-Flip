"""
Quantum Coin Flip & Multi-Bit Random Number Generator (QRNG)
Quantum Computing Virtual Internship — Beginner Level (Project 2)

Demonstrates:
  1. Single-qubit Quantum Coin Flip (Hadamard gate + measurement) & Bloch sphere
  2. Shot-count convergence toward the theoretical 50/50 distribution
  3. 4-qubit Quantum Random Number Generator (0-15) with chi-square uniformity test
  4. 3-qubit Quantum Dice Roll (1-6) using rejection sampling
  5. Brief comparison with Python's classical PRNG (Mersenne Twister)

Outputs all circuit diagrams, plots, and exact simulation metrics to ./outputs/.

Reference:
  - Quantum Computing Internship Handbook, Project 2 (pp. 4-5)
  - Qiskit Community Tutorials: Random Number Generation
"""

from pathlib import Path
import json
import random

import numpy as np
from scipy.stats import chisquare
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for reliable file export
import matplotlib.pyplot as plt

from qiskit import QuantumCircuit, transpile
from qiskit.quantum_info import Statevector
from qiskit.visualization import plot_bloch_multivector, plot_histogram
from qiskit_aer import AerSimulator

# ---------------------------------------------------------------------------
# Configuration & Output Directory
# ---------------------------------------------------------------------------
OUTPUT_DIR = Path(__file__).parent / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Clean, modern academic color palette
NAVY = "#0F2942"
TEAL = "#0D9488"
CYAN = "#0284C7"
AMBER = "#D97706"
SLATE = "#475569"
LIGHT_BG = "#F8FAFC"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 0.9,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})


def run_circuit(qc: QuantumCircuit, simulator: AerSimulator, shots: int,
                memory: bool = False, seed_simulator: int | None = None):
    """Transpile and execute a quantum circuit on the AerSimulator."""
    transpiled = transpile(qc, simulator)
    run_kwargs = {"shots": shots, "memory": memory}
    if seed_simulator is not None:
        run_kwargs["seed_simulator"] = seed_simulator
    job = simulator.run(transpiled, **run_kwargs)
    return job.result()


def part1_single_qubit_coin_flip(simulator: AerSimulator, shots: int = 1024) -> dict:
    """Build, inspect, visualize, and simulate a 1-qubit quantum coin flip."""
    print("\n" + "=" * 65)
    print("PART 1: Single-Qubit Quantum Coin Flip")
    print("=" * 65)

    # Step 1: Create statevector circuit (before measurement) to inspect |+>
    sv_circuit = QuantumCircuit(1)
    sv_circuit.h(0)  # Apply Hadamard gate: |0> -> (|0> + |1>) / sqrt(2)
    state = Statevector.from_instruction(sv_circuit)
    probs = state.probabilities_dict()
    print(f"Statevector before measurement: {np.round(state.data, 4)}")
    print(f"Theoretical probabilities:      {probs}")

    # Plot Bloch sphere of the |+> superposition state
    fig_bloch = plot_bloch_multivector(state)
    fig_bloch.suptitle("Qubit State After Hadamard Gate: |+> = (|0> + |1>)/sqrt(2)",
                       fontsize=12, fontweight="bold", color=NAVY, y=0.98)
    bloch_path = OUTPUT_DIR / "01_bloch_superposition.png"
    fig_bloch.savefig(bloch_path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig_bloch)

    # Step 2: Build the full coin-flip circuit with measurement
    qc = QuantumCircuit(1, 1, name="Quantum Coin Flip")
    qc.h(0)           # Create equal 50/50 superposition
    qc.measure(0, 0)  # Collapse qubit 0 into classical bit 0

    print("\nCircuit diagram (text):")
    print(qc.draw(output="text"))

    # Save visual circuit diagram
    fig_circ = qc.draw(output="mpl", style="iqp", scale=1.5)
    fig_circ.suptitle("1-Qubit Quantum Coin Flip Circuit", fontsize=12,
                      fontweight="bold", color=NAVY, y=1.02)
    circ_path = OUTPUT_DIR / "02_coin_flip_circuit.png"
    fig_circ.savefig(circ_path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig_circ)

    # Step 3: Simulate 1,024 coin flips (memory=True keeps individual outcomes)
    result = run_circuit(qc, simulator, shots=shots, memory=True, seed_simulator=42)
    counts = result.get_counts()
    memory = result.get_memory()

    c0 = int(counts.get("0", 0))
    c1 = int(counts.get("1", 0))
    p0 = c0 / shots * 100
    p1 = c1 / shots * 100
    sample_bits = memory[:20]
    sample_coins = ["H" if b == "0" else "T" for b in sample_bits]

    # Chi-square test against fair 50/50 coin
    chi_stat, p_val = chisquare([c0, c1], [shots / 2, shots / 2])

    print(f"\nResults ({shots} shots):")
    print(f"  '0' (Heads): {c0} ({p0:.2f}%)")
    print(f"  '1' (Tails): {c1} ({p1:.2f}%)")
    print(f"  Chi-square stat = {chi_stat:.4f}, p-value = {p_val:.4f}")
    print(f"  First 20 raw bits:   {''.join(sample_bits)}")
    print(f"  First 20 coin flips: {' '.join(sample_coins)}")

    # Plot histogram with clear counts, percentages, and 50% reference line
    fig, ax = plt.subplots(figsize=(7, 4.6))
    labels = ["'0'\n(Heads)", "'1'\n(Tails)"]
    values = [c0, c1]
    colors = [NAVY, TEAL]
    bars = ax.bar(labels, values, width=0.48, color=colors, edgecolor="white", linewidth=1.2)
    ax.axhline(shots / 2, color=AMBER, linestyle="--", linewidth=1.8,
               label=f"Theoretical Expected (50% = {shots // 2})")

    for bar, val in zip(bars, values):
        pct = val / shots * 100
        ax.text(bar.get_x() + bar.get_width() / 2, val + shots * 0.018,
                f"{val}\n({pct:.2f}%)", ha="center", va="bottom",
                fontsize=11, fontweight="bold", color=NAVY)

    ax.set_ylim(0, shots * 0.65)
    ax.set_ylabel("Measurement Counts", fontsize=11, color=NAVY, fontweight="bold")
    ax.set_title(f"1-Qubit Quantum Coin Flip Results ({shots:,} Shots)",
                 fontsize=13, fontweight="bold", color=NAVY, pad=12)
    ax.grid(axis="y", linestyle=":", alpha=0.55)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=True, facecolor="white", edgecolor="#CBD5E1", loc="upper right")

    fig.text(0.5, -0.055,
             f"Chi-Square Test vs. Fair Coin: χ² = {chi_stat:.4f}, p = {p_val:.4f} (Uniform if p > 0.05)",
             ha="center", fontsize=9.5, color=SLATE, style="italic")
    hist_path = OUTPUT_DIR / "03_coin_flip_histogram.png"
    fig.savefig(hist_path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    return {
        "shots": shots,
        "statevector": [round(float(x.real), 4) for x in state.data],
        "counts": {"0": c0, "1": c1},
        "percentages": {"0": round(p0, 2), "1": round(p1, 2)},
        "chi_square": round(float(chi_stat), 4),
        "p_value": round(float(p_val), 4),
        "first_20_bits": "".join(sample_bits),
        "first_20_coins": " ".join(sample_coins),
        "circuit_text": str(qc.draw(output="text")),
    }


def part2_shot_convergence(simulator: AerSimulator) -> list[dict]:
    """Measure how observed probabilities converge to 50% as shots increase."""
    print("\n" + "=" * 65)
    print("PART 2: Shot-Count Convergence Analysis")
    print("=" * 65)

    qc = QuantumCircuit(1, 1)
    qc.h(0)
    qc.measure(0, 0)

    shot_list = [10, 50, 100, 500, 1024, 5000, 10000]
    records = []

    for idx, s in enumerate(shot_list):
        res = run_circuit(qc, simulator, shots=s, seed_simulator=100 + idx)
        counts = res.get_counts()
        c0 = int(counts.get("0", 0))
        c1 = int(counts.get("1", 0))
        p0 = c0 / s * 100
        p1 = c1 / s * 100
        dev = abs(p0 - 50.0)
        records.append({
            "shots": s,
            "count_0": c0,
            "count_1": c1,
            "pct_0": round(p0, 2),
            "pct_1": round(p1, 2),
            "deviation_pct": round(dev, 2),
        })
        print(f"  Shots={s:5d} | '0': {c0:4d} ({p0:5.2f}%) | '1': {c1:4d} ({p1:5.2f}%) | |Dev|={dev:5.2f}%")

    # Plot dual-panel convergence chart
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))
    xs = [r["shots"] for r in records]
    p0s = [r["pct_0"] for r in records]
    p1s = [r["pct_1"] for r in records]
    devs = [r["deviation_pct"] for r in records]

    ax1.plot(xs, p0s, marker="o", linewidth=2.2, color=NAVY, markersize=7, label="P('0') Heads")
    ax1.plot(xs, p1s, marker="s", linewidth=2.2, color=TEAL, markersize=6.5, label="P('1') Tails")
    ax1.axhline(50.0, color=AMBER, linestyle="--", linewidth=1.6, label="Ideal 50.0%")
    ax1.set_xscale("log")
    ax1.set_ylim(25, 75)
    ax1.set_xlabel("Number of Shots (log scale)", fontsize=10.5, fontweight="bold", color=NAVY)
    ax1.set_ylabel("Observed Percentage (%)", fontsize=10.5, fontweight="bold", color=NAVY)
    ax1.set_title("Probability Convergence to 50%", fontsize=11.5, fontweight="bold", color=NAVY)
    ax1.grid(True, which="both", linestyle=":", alpha=0.5)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(frameon=True, facecolor="white", edgecolor="#CBD5E1")

    bars = ax2.bar([str(x) for x in xs], devs, color=CYAN, width=0.58, edgecolor="white")
    for bar, d in zip(bars, devs):
        ax2.text(bar.get_x() + bar.get_width() / 2, d + 0.4, f"{d:.1f}%",
                 ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=NAVY)
    ax2.set_ylim(0, max(devs) * 1.25 + 2)
    ax2.set_xlabel("Number of Shots", fontsize=10.5, fontweight="bold", color=NAVY)
    ax2.set_ylabel("Absolute Deviation from 50% (%)", fontsize=10.5, fontweight="bold", color=NAVY)
    ax2.set_title("Sampling Error Shrinks with More Shots", fontsize=11.5, fontweight="bold", color=NAVY)
    ax2.grid(axis="y", linestyle=":", alpha=0.5)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.suptitle("Law of Large Numbers in Quantum Coin Flip Simulation",
                 fontsize=13, fontweight="bold", color=NAVY, y=1.02)
    fig.tight_layout()
    conv_path = OUTPUT_DIR / "04_shot_convergence.png"
    fig.savefig(conv_path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    return records


def part3_multibit_qrng(simulator: AerSimulator, n_qubits: int = 4, shots: int = 4096) -> dict:
    """Generate uniform n-bit random integers (0 to 2^n - 1) using n Hadamard gates."""
    print("\n" + "=" * 65)
    print(f"PART 3: {n_qubits}-Qubit Quantum Random Number Generator (0–{2**n_qubits - 1})")
    print("=" * 65)

    # Create n-qubit circuit with H gate on every qubit
    qc = QuantumCircuit(n_qubits, n_qubits, name=f"{n_qubits}-Qubit QRNG")
    qc.h(range(n_qubits))                  # Superposition across all n qubits
    qc.barrier()
    qc.measure(range(n_qubits), range(n_qubits))  # Measure all qubits into classical bits

    print("\nCircuit diagram (text):")
    print(qc.draw(output="text"))

    fig_circ = qc.draw(output="mpl", style="iqp", scale=1.35)
    fig_circ.suptitle(f"{n_qubits}-Qubit Quantum Random Number Generator Circuit",
                      fontsize=12, fontweight="bold", color=NAVY, y=1.02)
    circ_path = OUTPUT_DIR / "05_qrng_4bit_circuit.png"
    fig_circ.savefig(circ_path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig_circ)

    result = run_circuit(qc, simulator, shots=shots, memory=True, seed_simulator=7)
    counts = result.get_counts()
    memory = result.get_memory()

    n_states = 2 ** n_qubits
    expected = shots / n_states
    ordered_bits = [format(i, f"0{n_qubits}b") for i in range(n_states)]
    ordered_counts = [int(counts.get(b, 0)) for b in ordered_bits]

    # Sample first 12 generated random numbers (binary -> decimal)
    sample_pairs = [(b, int(b, 2)) for b in memory[:12]]
    chi_stat, p_val = chisquare(ordered_counts, [expected] * n_states)

    # Shannon entropy (bits per sample; ideal = n_qubits = 4.0000)
    probs_arr = np.array(ordered_counts) / shots
    entropy = float(-np.sum(probs_arr[probs_arr > 0] * np.log2(probs_arr[probs_arr > 0])))

    print(f"\nResults ({shots} shots, expected {expected:.0f} per state):")
    print(f"  Min count = {min(ordered_counts)}, Max count = {max(ordered_counts)}, Mean = {np.mean(ordered_counts):.2f}")
    print(f"  Chi-square stat = {chi_stat:.4f}, p-value = {p_val:.4f}")
    print(f"  Shannon Entropy = {entropy:.4f} / {n_qubits:.4f} bits")
    print(f"  Sample generated values (bin->dec): {sample_pairs[:8]}")

    # Plot histogram of all 16 outcomes
    fig, ax = plt.subplots(figsize=(10.5, 4.7))
    x_labels = [f"{b}\n({i})" for i, b in enumerate(ordered_bits)]
    bars = ax.bar(range(n_states), ordered_counts, color=TEAL, edgecolor="white", width=0.72)
    ax.axhline(expected, color=AMBER, linestyle="--", linewidth=1.8,
               label=f"Ideal Uniform Expected ({expected:.0f} counts)")

    for bar, val in zip(bars, ordered_counts):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 5, str(val),
                ha="center", va="bottom", fontsize=8.2, fontweight="bold", color=NAVY)

    ax.set_xticks(range(n_states))
    ax.set_xticklabels(x_labels, fontsize=7.6)
    ax.set_ylim(0, max(ordered_counts) * 1.2)
    ax.set_xlabel("Bitstring (Decimal Value)", fontsize=10.5, fontweight="bold", color=NAVY)
    ax.set_ylabel("Measurement Counts", fontsize=10.5, fontweight="bold", color=NAVY)
    ax.set_title(f"4-Qubit QRNG Distribution: Uniform Random Numbers 0–15 ({shots:,} Shots)",
                 fontsize=12.5, fontweight="bold", color=NAVY, pad=12)
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=True, facecolor="white", edgecolor="#CBD5E1", loc="upper right")

    fig.text(0.5, -0.075,
             f"Chi-Square: χ² = {chi_stat:.4f}, p = {p_val:.4f} (Uniform)  |  Shannon Entropy: {entropy:.4f} / 4.0000 bits",
             ha="center", fontsize=9.5, color=SLATE, style="italic")
    hist_path = OUTPUT_DIR / "06_qrng_4bit_histogram.png"
    fig.savefig(hist_path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    return {
        "n_qubits": n_qubits,
        "shots": shots,
        "expected_per_state": expected,
        "counts": {b: int(counts.get(b, 0)) for b in ordered_bits},
        "min_count": min(ordered_counts),
        "max_count": max(ordered_counts),
        "chi_square": round(float(chi_stat), 4),
        "p_value": round(float(p_val), 4),
        "shannon_entropy": round(entropy, 4),
        "sample_pairs": [{"binary": b, "decimal": d} for b, d in sample_pairs],
        "circuit_text": str(qc.draw(output="text")),
    }


def part4_quantum_dice_roll(simulator: AerSimulator, target_rolls: int = 1200) -> dict:
    """Mini-project extension: 3-qubit Quantum Dice Roll (1-6) via rejection sampling."""
    print("\n" + "=" * 65)
    print("PART 4: Bonus Mini-Project — 3-Qubit Quantum Dice Roll (1–6)")
    print("=" * 65)

    qc = QuantumCircuit(3, 3, name="Quantum Dice")
    qc.h([0, 1, 2])
    qc.measure([0, 1, 2], [0, 1, 2])

    # Run enough shots to easily obtain target_rolls valid outcomes in {1..6}
    total_raw_shots = 2000
    result = run_circuit(qc, simulator, shots=total_raw_shots, memory=True, seed_simulator=2026)
    memory = result.get_memory()

    raw_values = [int(b, 2) for b in memory]
    valid_rolls = []
    rejected = 0
    for val in raw_values:
        if 1 <= val <= 6:
            valid_rolls.append(val)
            if len(valid_rolls) == target_rolls:
                break
        else:
            rejected += 1

    raw_counts = [raw_values.count(i) for i in range(8)]
    dice_counts = [valid_rolls.count(i) for i in range(1, 7)]
    chi_stat, p_val = chisquare(dice_counts, [target_rolls / 6] * 6)
    used_shots = len(valid_rolls) + rejected
    rej_rate = rejected / used_shots * 100

    print(f"  Raw shots consumed: {used_shots} | Valid rolls kept: {len(valid_rolls)} | Rejected (0 or 7): {rejected} ({rej_rate:.2f}%)")
    print(f"  Dice counts (1–6): {dict(zip(range(1, 7), dice_counts))}")
    print(f"  Chi-square stat = {chi_stat:.4f}, p-value = {p_val:.4f}")
    print(f"  First 15 dice rolls: {valid_rolls[:15]}")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.3))

    raw_colors = [AMBER if i in (0, 7) else CYAN for i in range(8)]
    b1 = ax1.bar([str(i) for i in range(8)], raw_counts, color=raw_colors, edgecolor="white", width=0.65)
    ax1.axhline(total_raw_shots / 8, color=SLATE, linestyle="--", linewidth=1.4, label=f"Expected ({total_raw_shots//8})")
    for bar, v in zip(b1, raw_counts):
        ax1.text(bar.get_x() + bar.get_width() / 2, v + 5, str(v),
                 ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=NAVY)
    ax1.set_title(f"Raw 3-Qubit Outcomes (0–7, {total_raw_shots} Shots)", fontsize=11, fontweight="bold", color=NAVY)
    ax1.set_xlabel("Decimal Value (Amber = Rejected 0 & 7)", fontsize=9.8, color=NAVY, fontweight="bold")
    ax1.set_ylabel("Counts", fontsize=10, color=NAVY, fontweight="bold")
    ax1.set_ylim(0, max(raw_counts) * 1.2)
    ax1.grid(axis="y", linestyle=":", alpha=0.5)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(frameon=True, facecolor="white", edgecolor="#CBD5E1")

    b2 = ax2.bar([f"Face {i}" for i in range(1, 7)], dice_counts, color=NAVY, edgecolor="white", width=0.58)
    ax2.axhline(target_rolls / 6, color=AMBER, linestyle="--", linewidth=1.6, label=f"Ideal Fair Die ({target_rolls//6})")
    for bar, v in zip(b2, dice_counts):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 4, f"{v}\n({v/target_rolls*100:.1f}%)",
                 ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=NAVY)
    ax2.set_title(f"Filtered Quantum Dice Rolls (1–6, {target_rolls} Rolls)", fontsize=11, fontweight="bold", color=NAVY)
    ax2.set_xlabel("Dice Face", fontsize=9.8, color=NAVY, fontweight="bold")
    ax2.set_ylabel("Counts", fontsize=10, color=NAVY, fontweight="bold")
    ax2.set_ylim(0, max(dice_counts) * 1.28)
    ax2.grid(axis="y", linestyle=":", alpha=0.5)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(frameon=True, facecolor="white", edgecolor="#CBD5E1")

    fig.suptitle("Bonus Extension: 3-Qubit Quantum Dice Roll Using Rejection Sampling",
                 fontsize=13, fontweight="bold", color=NAVY, y=1.02)
    fig.text(0.5, -0.045,
             f"Rejection Rate: {rej_rate:.2f}% (Theoretical: 25.0%)  |  Fair Die Chi-Square: χ² = {chi_stat:.4f}, p = {p_val:.4f}",
             ha="center", fontsize=9.5, color=SLATE, style="italic")
    fig.tight_layout()
    dice_path = OUTPUT_DIR / "07_quantum_dice_roll.png"
    fig.savefig(dice_path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    return {
        "target_rolls": target_rolls,
        "used_shots": used_shots,
        "rejected_shots": rejected,
        "rejection_rate_pct": round(rej_rate, 2),
        "raw_counts_0_to_7": {str(i): raw_counts[i] for i in range(8)},
        "dice_counts_1_to_6": {str(i): dice_counts[i - 1] for i in range(1, 7)},
        "chi_square": round(float(chi_stat), 4),
        "p_value": round(float(p_val), 4),
        "first_15_rolls": valid_rolls[:15],
    }


def part5_classical_comparison(shots: int = 1024) -> dict:
    """Compare statistical fairness with Python's classical PRNG."""
    print("\n" + "=" * 65)
    print("PART 5: Classical PRNG Comparison (Mersenne Twister)")
    print("=" * 65)

    rng = random.Random(42)
    bits = [rng.getrandbits(1) for _ in range(shots)]
    c0 = bits.count(0)
    c1 = bits.count(1)
    chi_stat, p_val = chisquare([c0, c1], [shots / 2, shots / 2])
    print(f"  Classical PRNG ({shots} flips): '0'={c0} ({c0/shots*100:.2f}%), '1'={c1} ({c1/shots*100:.2f}%)")
    print(f"  Chi-square stat = {chi_stat:.4f}, p-value = {p_val:.4f}")

    return {
        "shots": shots,
        "counts": {"0": c0, "1": c1},
        "percentages": {"0": round(c0 / shots * 100, 2), "1": round(c1 / shots * 100, 2)},
        "chi_square": round(float(chi_stat), 4),
        "p_value": round(float(p_val), 4),
    }


def main():
    import qiskit
    import qiskit_aer

    print("Quantum Coin Flip & Random Bit Generator — Simulation Run")
    print(f"Qiskit v{qiskit.__version__} | Qiskit Aer v{qiskit_aer.__version__}")

    simulator = AerSimulator()

    results = {
        "environment": {
            "qiskit_version": qiskit.__version__,
            "qiskit_aer_version": qiskit_aer.__version__,
        },
        "part1_coin_flip": part1_single_qubit_coin_flip(simulator, shots=1024),
        "part2_shot_convergence": part2_shot_convergence(simulator),
        "part3_multibit_qrng": part3_multibit_qrng(simulator, n_qubits=4, shots=4096),
        "part4_quantum_dice": part4_quantum_dice_roll(simulator, target_rolls=1200),
        "part5_classical_prng": part5_classical_comparison(shots=1024),
    }

    results_path = OUTPUT_DIR / "results.json"
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("\n" + "=" * 65)
    print(f"ALL DONE! Outputs saved to: {OUTPUT_DIR.resolve()}")
    print("=" * 65)


if __name__ == "__main__":
    main()
