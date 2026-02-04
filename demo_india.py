"""Demo: India-specific appliance signatures."""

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

gen = SignatureGenerator(grid_voltage=230.0, grid_freq=50.0, sample_rate=4000.0, seed=42)

# list all India-specific appliances
india_appliances = [k for k in gen.list_appliances() if k not in [
    "kettle", "iron", "toaster", "incandescent_bulb", "space_heater",
    "ceiling_fan", "water_pump", "old_ac_compressor", "mixer_grinder",
    "laptop_charger", "phone_charger", "led_tv", "desktop_pc", "led_bulb",
    "refrigerator", "water_heater", "washing_machine", "dishwasher",
    "inverter_ac", "inverter_fridge"
]]
print(f"India-specific appliances ({len(india_appliances)}):")
for a in india_appliances:
    print(f"  - {a}")

# generate signatures
demos = {}
durations = {
    "desert_cooler": 120, "triac_fan_speed1": 5, "triac_fan_speed3": 5,
    "triac_fan_speed5": 5, "resistive_regulator_fan": 5,
    "storage_geyser_6l": 300, "storage_geyser_15l": 600, "storage_geyser_25l": 900,
    "induction_cooktop_low": 15, "induction_cooktop_high": 15,
    "submersible_pump_0_5hp": 20, "submersible_pump_1hp": 20,
    "voltage_stabilizer_ac": 30, "voltage_stabilizer_fridge": 30,
    "immersion_rod": 10, "ro_purifier": 300,
    "set_top_box": 5, "tube_light_36w": 5, "tube_light_28w": 5,
    "bldc_fan": 5,
}

print("\nGenerating signatures...")
for name in india_appliances:
    dur = durations.get(name, 10)
    demos[name] = gen.generate_one(name, duration=dur)
    P_avg = np.mean(demos[name].real_power)
    pf_avg = np.mean(demos[name].power_factor)
    print(f"  {name:<30s} P_avg={P_avg:7.1f}W  PF={pf_avg:.3f}")

# ===== FIGURE 1: Triac fan at different speeds =====
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle("Ceiling Fan with Triac Regulator -- Speed Comparison", fontsize=14, fontweight="bold")

for ax, speed_key, label in zip(axes,
    ["triac_fan_speed1", "triac_fan_speed3", "triac_fan_speed5"],
    ["Speed 1 (low)", "Speed 3 (mid)", "Speed 5 (full)"]):
    sig = demos[speed_key]
    spc = int(sig.sample_rate / sig.grid_freq)
    mid = len(sig.time) // 2
    n = 3 * spc
    ax.plot(sig.time[mid:mid+n] - sig.time[mid], sig.current[mid:mid+n],
            color="#ea580b", linewidth=0.8)
    ax.set_title(f"{label}\n({np.mean(sig.real_power):.0f}W avg)", fontsize=11, fontweight="bold")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Current (A)")
    ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(figures_dir / "india_fig1_triac_speeds.png", dpi=150, bbox_inches="tight")
print(f"\nSaved {figures_dir / 'india_fig1_triac_speeds.png'}")

# ===== FIGURE 2: High-power India appliances - power profiles =====
fig2, axes2 = plt.subplots(2, 3, figsize=(18, 10))
fig2.suptitle("India High-Power Appliances -- Power Profiles", fontsize=14, fontweight="bold")

profile_appliances = [
    ("desert_cooler", "Desert Cooler (blower+pump)"),
    ("storage_geyser_15l", "15L Storage Geyser"),
    ("induction_cooktop_low", "Induction Cooktop (low)"),
    ("induction_cooktop_high", "Induction Cooktop (high)"),
    ("submersible_pump_1hp", "Submersible Pump 1HP"),
    ("immersion_rod", "Immersion Rod"),
]

for ax, (key, label) in zip(axes2.flat, profile_appliances):
    sig = demos[key]
    spc = int(sig.sample_rate / sig.grid_freq)
    t_cycles = np.arange(len(sig.real_power)) / sig.grid_freq
    ax.plot(t_cycles, sig.real_power, color="#ea580b", linewidth=0.8)
    ax.set_title(f"{label}\n({np.mean(sig.real_power):.0f}W avg)", fontsize=11, fontweight="bold")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Real Power (W)")
    ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(figures_dir / "india_fig2_power_profiles.png", dpi=150, bbox_inches="tight")
print(f"Saved {figures_dir / 'india_fig2_power_profiles.png'}")

# ===== FIGURE 3: V-I trajectories for India appliances =====
fig3, axes3 = plt.subplots(2, 4, figsize=(20, 10))
fig3.suptitle("V-I Trajectories -- India-Specific Appliances", fontsize=14, fontweight="bold")

vi_appliances = [
    ("triac_fan_speed1", "Triac Fan (Speed 1)"),
    ("triac_fan_speed5", "Triac Fan (Speed 5)"),
    ("bldc_fan", "BLDC Fan"),
    ("tube_light_36w", "Tube Light 36W"),
    ("induction_cooktop_high", "Induction Cooktop"),
    ("set_top_box", "Set-Top Box"),
    ("immersion_rod", "Immersion Rod"),
    ("ro_purifier", "RO Purifier"),
]

for ax, (key, label) in zip(axes3.flat, vi_appliances):
    sig = demos[key]
    spc = int(sig.sample_rate / sig.grid_freq)
    P = sig.real_power
    on_mask = P > 0.3 * np.max(P)
    if np.any(on_mask):
        on_idx = np.where(on_mask)[0]
        mid = on_idx[len(on_idx)//2]
        start = mid * spc
    else:
        start = len(sig.time) // 2
    end = min(start + 3 * spc, len(sig.time))

    ax.plot(sig.voltage[start:end], sig.current[start:end],
            color="#ea580b", linewidth=0.6, alpha=0.8)
    ax.set_xlabel("V")
    ax.set_ylabel("A")
    ax.set_title(label, fontsize=10, fontweight="bold")
    ax.grid(True, alpha=0.3)
    ax.axhline(y=0, color="gray", linewidth=0.5)
    ax.axvline(x=0, color="gray", linewidth=0.5)

plt.tight_layout()
plt.savefig(figures_dir / "india_fig3_vi_trajectories.png", dpi=150, bbox_inches="tight")
print(f"Saved {figures_dir / 'india_fig3_vi_trajectories.png'}")

# ===== FIGURE 4: Harmonic comparison -- triac vs BLDC vs tube light =====
fig4, axes4 = plt.subplots(1, 4, figsize=(20, 5))
fig4.suptitle("Current Harmonics -- Fan & Lighting Technologies", fontsize=14, fontweight="bold")

harm_appliances = [
    ("triac_fan_speed1", "Triac Fan (Spd 1)"),
    ("triac_fan_speed5", "Triac Fan (Spd 5)"),
    ("bldc_fan", "BLDC Fan"),
    ("tube_light_36w", "Tube Light 36W"),
]

for ax, (key, label) in zip(axes4, harm_appliances):
    sig = demos[key]
    harmonics = sig.harmonics
    orders = list(range(1, 16))
    mags = [harmonics[h]["percent_of_fundamental"] for h in orders]
    colors = ["#ea580b" if h == 1 else "#94a3b8" for h in orders]
    ax.bar(orders, mags, color=colors, edgecolor="white", linewidth=0.5)
    ax.set_xlabel("Harmonic Order")
    ax.set_ylabel("% of Fundamental")
    ax.set_title(label, fontsize=10, fontweight="bold")
    ax.set_xticks(orders)
    ax.grid(True, alpha=0.3, axis="y")

plt.tight_layout()
plt.savefig(figures_dir / "india_fig4_harmonics.png", dpi=150, bbox_inches="tight")
print(f"Saved {figures_dir / 'india_fig4_harmonics.png'}")

# ===== FIGURE 5: Geyser thermal cycling comparison =====
fig5, axes5 = plt.subplots(1, 3, figsize=(18, 5))
fig5.suptitle("Storage Geyser -- Thermal Cycling by Tank Size", fontsize=14, fontweight="bold")

for ax, (key, label) in zip(axes5, [
    ("storage_geyser_6l", "6L (1500W)"),
    ("storage_geyser_15l", "15L (2000W)"),
    ("storage_geyser_25l", "25L (2500-3000W)")]):
    sig = demos[key]
    t_cycles = np.arange(len(sig.real_power)) / sig.grid_freq
    ax.plot(t_cycles / 60, sig.real_power, color="#ea580b", linewidth=0.8)
    ax.set_title(label, fontsize=11, fontweight="bold")
    ax.set_xlabel("Time (minutes)")
    ax.set_ylabel("Real Power (W)")
    ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(figures_dir / "india_fig5_geyser_thermal.png", dpi=150, bbox_inches="tight")
print(f"Saved {figures_dir / 'india_fig5_geyser_thermal.png'}")

# ===== Summary table =====
print("\n" + "=" * 95)
print(f"{'Appliance':<32s} {'Type':<22s} {'P_avg (W)':<12s} {'Q_avg (VAR)':<12s} {'PF_avg':<8s}")
print("=" * 95)
for name, sig in demos.items():
    P_avg = np.mean(sig.real_power)
    Q_avg = np.mean(sig.reactive_power)
    pf_avg = np.mean(sig.power_factor)
    print(f"{name:<32s} {sig.appliance_type:<22s} {P_avg:<12.1f} {Q_avg:<12.1f} {pf_avg:<8.3f}")

print(f"\nTotal India-specific appliances: {len(india_appliances)}")
print(f"Total catalog: {len(gen.list_appliances())}")
print("\nDone.")
