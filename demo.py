"""Demo: generate and visualize synthetic appliance signatures."""

import sys
from pathlib import Path

# Add project root to path for imports
project_root = Path(__file__).parent.resolve()
sys.path.insert(0, str(project_root))

# Output directory for figures
figures_dir = project_root / "figures"
figures_dir.mkdir(exist_ok=True)

import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")

from appliance_sig_gen import SignatureGenerator

# -- setup generator (India grid: 230V, 50Hz) --
gen = SignatureGenerator(grid_voltage=230.0, grid_freq=50.0, sample_rate=4000.0, seed=42)

print("Available appliances:", gen.list_appliances())

# -- generate one of each representative type --
demos = {
    "Kettle (Resistive)": gen.generate_one("kettle", duration=5.0),
    "Ceiling Fan (Motor)": gen.generate_one("ceiling_fan", duration=5.0),
    "Laptop Charger (SMPS)": gen.generate_one("laptop_charger", duration=5.0),
    "Refrigerator (Thermostat)": gen.generate_one("refrigerator", duration=60.0),
    "Washing Machine (Multi)": gen.generate_one("washing_machine", duration=50.0),
    "Inverter AC (VFD)": gen.generate_one("inverter_ac", duration=30.0),
}

# ===== FIGURE 1: Current waveforms =====
fig, axes = plt.subplots(3, 2, figsize=(16, 14))
fig.suptitle("Synthetic Appliance Load Signatures — Current Waveforms", fontsize=16, fontweight="bold")

for ax, (label, sig) in zip(axes.flat, demos.items()):
    # show 3 cycles from steady state (for short sigs) or first 0.1s
    n_show = min(int(0.1 * sig.sample_rate), len(sig.time))
    # for thermostat/multi, show full profile instead
    if sig.appliance_type in ("thermostat_cycling", "multi_state", "inverter_driven"):
        # show real power profile (cycle-averaged)
        samples_per_cycle = int(sig.sample_rate / sig.grid_freq)
        t_cycles = np.arange(len(sig.real_power)) * (1.0 / sig.grid_freq)
        ax.plot(t_cycles, sig.real_power, color="#ea580b", linewidth=1.0)
        ax.set_ylabel("Real Power (W)")
        ax.set_xlabel("Time (s)")
    else:
        # zoom into waveform
        start = len(sig.time) // 2  # middle for steady state
        end = start + n_show
        ax.plot(sig.time[start:end] - sig.time[start], sig.current[start:end],
                color="#ea580b", linewidth=0.8)
        ax.set_ylabel("Current (A)")
        ax.set_xlabel("Time (s)")

    ax.set_title(label, fontsize=12, fontweight="bold")
    ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(figures_dir / "fig1_waveforms.png", dpi=150, bbox_inches="tight")
print(f"Saved {figures_dir / 'fig1_waveforms.png'}")

# ===== FIGURE 2: V-I trajectories (Lissajous) =====
fig2, axes2 = plt.subplots(2, 3, figsize=(16, 10))
fig2.suptitle("V-I Trajectories (Steady-State)", fontsize=16, fontweight="bold")

for ax, (label, sig) in zip(axes2.flat, demos.items()):
    if sig.appliance_type in ("thermostat_cycling", "multi_state", "inverter_driven"):
        # pick an ON period for trajectory
        # find where power is significant
        P = sig.real_power
        on_mask = P > 0.3 * np.max(P)
        if np.any(on_mask):
            on_idx = np.where(on_mask)[0]
            mid = on_idx[len(on_idx) // 2]
            samples_per_cycle = int(sig.sample_rate / sig.grid_freq)
            cycle_start = mid * samples_per_cycle
            cycle_end = cycle_start + 3 * samples_per_cycle
        else:
            cycle_start = len(sig.time) // 2
            cycle_end = cycle_start + int(0.06 * sig.sample_rate)
    else:
        # middle 3 cycles
        samples_per_cycle = int(sig.sample_rate / sig.grid_freq)
        mid = len(sig.time) // 2
        cycle_start = mid
        cycle_end = mid + 3 * samples_per_cycle

    cycle_end = min(cycle_end, len(sig.time))
    ax.plot(sig.voltage[cycle_start:cycle_end], sig.current[cycle_start:cycle_end],
            color="#ea580b", linewidth=0.6, alpha=0.8)
    ax.set_xlabel("Voltage (V)")
    ax.set_ylabel("Current (A)")
    ax.set_title(label.split("(")[0].strip(), fontsize=11, fontweight="bold")
    ax.grid(True, alpha=0.3)
    ax.axhline(y=0, color="gray", linewidth=0.5)
    ax.axvline(x=0, color="gray", linewidth=0.5)

plt.tight_layout()
plt.savefig(figures_dir / "fig2_vi_trajectory.png", dpi=150, bbox_inches="tight")
print(f"Saved {figures_dir / 'fig2_vi_trajectory.png'}")

# ===== FIGURE 3: Harmonic spectrum =====
fig3, axes3 = plt.subplots(2, 3, figsize=(16, 10))
fig3.suptitle("Current Harmonic Spectrum (% of Fundamental)", fontsize=16, fontweight="bold")

for ax, (label, sig) in zip(axes3.flat, demos.items()):
    harmonics = sig.harmonics
    orders = list(range(1, 16))
    magnitudes = [harmonics[h]["percent_of_fundamental"] for h in orders]

    colors = ["#ea580b" if h == 1 else "#94a3b8" for h in orders]
    ax.bar(orders, magnitudes, color=colors, edgecolor="white", linewidth=0.5)
    ax.set_xlabel("Harmonic Order")
    ax.set_ylabel("% of Fundamental")
    ax.set_title(label.split("(")[0].strip(), fontsize=11, fontweight="bold")
    ax.set_xticks(orders)
    ax.grid(True, alpha=0.3, axis="y")

plt.tight_layout()
plt.savefig(figures_dir / "fig3_harmonics.png", dpi=150, bbox_inches="tight")
print(f"Saved {figures_dir / 'fig3_harmonics.png'}")

# ===== Print summary table =====
print("\n" + "=" * 80)
print(f"{'Appliance':<25} {'Type':<18} {'P_avg (W)':<12} {'Q_avg (VAR)':<12} {'PF_avg':<8}")
print("=" * 80)
for label, sig in demos.items():
    P_avg = np.mean(sig.real_power)
    Q_avg = np.mean(sig.reactive_power)
    pf_avg = np.mean(sig.power_factor)
    print(f"{label:<25} {sig.appliance_type:<18} {P_avg:<12.1f} {Q_avg:<12.1f} {pf_avg:<8.3f}")

# ===== Quick Monte Carlo demo =====
print("\n\nMonte Carlo: generating 10 varied kettles...")
batch = gen.generate_batch("kettle", n=10, duration=3.0)
powers = [np.mean(s.real_power) for s in batch]
print(f"  Power range: {min(powers):.0f}W - {max(powers):.0f}W")
print(f"  Mean: {np.mean(powers):.0f}W, Std: {np.std(powers):.0f}W")

print("\nDone.")
