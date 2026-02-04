"""
Aggregate household load simulator.

Combines appliance ownership (household archetypes), usage schedules,
and power signatures to produce synthetic smart meter data with
per-appliance ground truth labels.

Output resolutions: 1-min, 5-min, 15-min (RDSS default), 1-hour.

Design:
- Internal resolution: 1 minute (1440 points/day)
- Each appliance gets a stochastic ON/OFF schedule
- When ON, power is sampled from the signature generator's parameter distributions
  (steady-state real power -- we don't need waveform-level detail here)
- Aggregate = sum of all appliance powers + noise
- Ground truth = per-appliance power time series
"""

import json
import os
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from .household import (
    HOUSEHOLD_ARCHETYPES,
    instantiate_household,
    resolve_appliance_name,
)
from .schedules import (
    USAGE_SCHEDULES,
    DEFAULT_SCHEDULE,
    get_schedule,
    generate_multi_day_schedule,
    MINUTES_PER_DAY,
)


RESOLUTION_MAP = {
    "1min": 1,
    "5min": 5,
    "15min": 15,
    "1hr": 60,
    "1h": 60,
    "hour": 60,
}


@dataclass
class AppliancePowerProfile:
    """Steady-state power characteristics for a specific appliance instance."""
    name: str               # unique instance name
    catalog_name: str       # key in signature catalog
    location: str
    rated_power_w: float    # steady-state real power when ON
    reactive_power_var: float
    power_factor: float
    standby_power_w: float  # power when OFF but plugged in


@dataclass
class SimulationResult:
    """Full output of a household simulation."""
    # metadata
    archetype: str
    season: str
    n_days: int
    resolution_min: int
    n_timesteps: int
    household_appliances: list  # list of AppliancePowerProfile

    # time axis
    time_minutes: np.ndarray   # minutes from start

    # aggregate
    aggregate_power_w: np.ndarray        # total real power (W)
    aggregate_reactive_var: np.ndarray   # total reactive power (VAR)
    aggregate_energy_kwh: np.ndarray     # cumulative energy (kWh)

    # per-appliance ground truth
    appliance_power_w: dict    # {appliance_name: np.ndarray of W}

    # per-category aggregation
    category_power_w: dict     # {category: np.ndarray of W}

    def interval_energy_kwh(self) -> np.ndarray:
        """Energy consumed in each interval (kWh)."""
        return self.aggregate_power_w * (self.resolution_min / 60.0) / 1000.0

    def daily_energy_kwh(self) -> np.ndarray:
        """Total energy per day (kWh)."""
        intervals_per_day = MINUTES_PER_DAY // self.resolution_min
        ie = self.interval_energy_kwh()
        n_full_days = len(ie) // intervals_per_day
        if n_full_days == 0:
            return np.array([ie.sum()])
        daily = ie[:n_full_days * intervals_per_day].reshape(n_full_days, intervals_per_day).sum(axis=1)
        return daily

    def to_csv(self, path: str):
        """Export to CSV (aggregate + per-appliance)."""
        import csv
        with open(path, "w", newline="") as f:
            writer = csv.writer(f)
            # header
            app_names = sorted(self.appliance_power_w.keys())
            cat_names = sorted(self.category_power_w.keys())
            header = ["time_min", "aggregate_W", "aggregate_VAR"] + \
                     [f"app_{n}_W" for n in app_names] + \
                     [f"cat_{c}_W" for c in cat_names]
            writer.writerow(header)
            for i in range(self.n_timesteps):
                row = [
                    self.time_minutes[i],
                    round(self.aggregate_power_w[i], 1),
                    round(self.aggregate_reactive_var[i], 1),
                ]
                for n in app_names:
                    row.append(round(self.appliance_power_w[n][i], 1))
                for c in cat_names:
                    row.append(round(self.category_power_w[c][i], 1))
                writer.writerow(row)

    def to_npz(self, path: str):
        """Export to compressed numpy archive."""
        data = {
            "time_minutes": self.time_minutes,
            "aggregate_power_w": self.aggregate_power_w,
            "aggregate_reactive_var": self.aggregate_reactive_var,
        }
        for name, arr in self.appliance_power_w.items():
            data[f"app_{name}"] = arr
        for cat, arr in self.category_power_w.items():
            data[f"cat_{cat}"] = arr
        np.savez_compressed(path, **data)

    def summary(self) -> str:
        """Human-readable summary."""
        lines = [
            f"Household: {self.archetype}  |  Season: {self.season}  |  {self.n_days} days",
            f"Resolution: {self.resolution_min}-min  |  Timesteps: {self.n_timesteps}",
            f"Appliances: {len(self.household_appliances)}",
            f"",
            f"Daily energy: {self.daily_energy_kwh().mean():.1f} kWh/day "
            f"(range {self.daily_energy_kwh().min():.1f} - {self.daily_energy_kwh().max():.1f})",
            f"Peak power: {self.aggregate_power_w.max():.0f} W",
            f"Avg power: {self.aggregate_power_w.mean():.0f} W",
            f"",
            f"Category breakdown (avg W):",
        ]
        for cat in sorted(self.category_power_w.keys()):
            avg = self.category_power_w[cat].mean()
            pct = 100 * avg / max(self.aggregate_power_w.mean(), 0.01)
            lines.append(f"  {cat:<20s} {avg:7.1f} W  ({pct:4.1f}%)")
        return "\n".join(lines)


# ============================================================================
# Appliance category mapping
# ============================================================================

APPLIANCE_CATEGORY = {
    # cooling
    "inverter_ac": "cooling",
    "old_ac_compressor": "cooling",
    "desert_cooler": "cooling",
    "triac_fan_speed1": "cooling",
    "triac_fan_speed3": "cooling",
    "triac_fan_speed5": "cooling",
    "resistive_regulator_fan": "cooling",
    "bldc_fan": "cooling",
    "ceiling_fan": "cooling",
    # heating
    "storage_geyser_6l": "water_heating",
    "storage_geyser_15l": "water_heating",
    "storage_geyser_25l": "water_heating",
    "immersion_rod": "water_heating",
    "water_heater": "water_heating",
    "space_heater": "space_heating",
    # kitchen
    "mixer_grinder": "kitchen",
    "induction_cooktop_low": "kitchen",
    "induction_cooktop_high": "kitchen",
    "kettle": "kitchen",
    "toaster": "kitchen",
    "microwave": "kitchen",
    "dishwasher": "kitchen",
    # refrigeration
    "refrigerator": "refrigeration",
    "inverter_fridge": "refrigeration",
    # laundry
    "washing_machine": "laundry",
    "iron": "laundry",
    # lighting
    "led_bulb": "lighting",
    "tube_light_36w": "lighting",
    "tube_light_28w": "lighting",
    "incandescent_bulb": "lighting",
    # entertainment
    "led_tv": "entertainment",
    "set_top_box": "entertainment",
    "desktop_pc": "entertainment",
    # electronics
    "phone_charger": "electronics",
    "laptop_charger": "electronics",
    # water
    "ro_purifier": "water",
    "water_pump": "water",
    "submersible_pump_0_5hp": "water",
    "submersible_pump_1hp": "water",
    # stabilizer -- categorize with what it protects
    "voltage_stabilizer_ac": "cooling",
    "voltage_stabilizer_fridge": "refrigeration",
}


# ============================================================================
# Typical steady-state power for each catalog appliance (W, VAR, standby W)
# These are mid-range values; the simulator adds ±10-20% variation.
# ============================================================================

TYPICAL_POWER = {
    # (real_power_W, reactive_power_VAR, standby_W)
    "kettle": (1800, 0, 0),
    "iron": (1100, 0, 0),
    "toaster": (900, 0, 0),
    "incandescent_bulb": (60, 0, 0),
    "space_heater": (1200, 0, 0),
    "ceiling_fan": (55, 45, 0),
    "water_pump": (500, 400, 0),
    "old_ac_compressor": (1500, 1000, 5),
    "mixer_grinder": (600, 450, 0),
    "laptop_charger": (55, 30, 2),
    "phone_charger": (12, 8, 0.5),
    "led_tv": (80, 30, 3),
    "desktop_pc": (300, 80, 5),
    "led_bulb": (10, 5, 0),
    "refrigerator": (150, 120, 3),
    "water_heater": (2000, 0, 0),
    "washing_machine": (400, 200, 3),
    "dishwasher": (1500, 300, 3),
    "inverter_ac": (1200, 200, 8),
    "inverter_fridge": (100, 40, 3),
    # India-specific
    "desert_cooler": (210, 280, 0),
    "triac_fan_speed1": (18, 30, 0),
    "triac_fan_speed3": (40, 35, 0),
    "triac_fan_speed5": (70, 75, 0),
    "resistive_regulator_fan": (50, 40, 0),
    "storage_geyser_6l": (1500, 0, 0),
    "storage_geyser_15l": (2000, 0, 0),
    "storage_geyser_25l": (2700, 0, 0),
    "induction_cooktop_low": (500, 400, 3),
    "induction_cooktop_high": (1500, 200, 3),
    "submersible_pump_0_5hp": (400, 350, 0),
    "submersible_pump_1hp": (800, 700, 0),
    "voltage_stabilizer_ac": (15, 40, 5),
    "voltage_stabilizer_fridge": (10, 25, 3),
    "immersion_rod": (1200, 0, 0),
    "ro_purifier": (40, 30, 3),
    "set_top_box": (20, 15, 12),
    "tube_light_36w": (44, 35, 0),
    "tube_light_28w": (34, 25, 0),
    "bldc_fan": (30, 3, 0),
    "microwave": (1000, 100, 3),
}


class HouseholdSimulator:
    """
    Monte Carlo household aggregate load simulator.

    Usage:
        sim = HouseholdSimulator(seed=42)

        # quick: use a predefined archetype
        result = sim.simulate("upper_middle_metro", season="summer", n_days=7)

        # or custom appliance list
        result = sim.simulate_custom(
            appliances=[{"catalog_name": "inverter_ac", "name": "bedroom_ac"}, ...],
            season="winter", n_days=3
        )

        print(result.summary())
        result.to_csv("output.csv")
    """

    def __init__(
        self,
        seed: Optional[int] = None,
        power_variation_pct: float = 15.0,
        meter_noise_w: float = 5.0,
        meter_quantization_w: float = 1.0,
    ):
        self.rng = np.random.default_rng(seed)
        self.power_var_pct = power_variation_pct / 100.0
        self.meter_noise = meter_noise_w
        self.meter_quant = meter_quantization_w

    def _sample_power_profile(self, catalog_name: str) -> AppliancePowerProfile:
        """Sample a power profile with variation for an appliance instance."""
        base = TYPICAL_POWER.get(catalog_name, (100, 50, 0))
        P, Q, standby = base

        # add variation
        P *= (1 + self.rng.uniform(-self.power_var_pct, self.power_var_pct))
        Q *= (1 + self.rng.uniform(-self.power_var_pct, self.power_var_pct))
        P = max(P, 1.0)
        Q = max(Q, 0.0)
        S = np.sqrt(P**2 + Q**2)
        pf = P / S if S > 0 else 1.0

        return AppliancePowerProfile(
            name="",  # set by caller
            catalog_name=catalog_name,
            location="",
            rated_power_w=P,
            reactive_power_var=Q,
            power_factor=pf,
            standby_power_w=standby,
        )

    def simulate(
        self,
        archetype_key: str,
        season: str = "summer",
        n_days: int = 7,
        resolution: str = "15min",
        start_day: int = 0,  # 0=Monday
    ) -> SimulationResult:
        """
        Simulate a household from a predefined archetype.

        Args:
            archetype_key: key in HOUSEHOLD_ARCHETYPES
            season: "summer", "winter", or "monsoon"
            n_days: simulation duration in days
            resolution: output resolution ("1min", "5min", "15min", "1hr")
            start_day: 0=Mon, 1=Tue, ..., 6=Sun

        Returns:
            SimulationResult with aggregate and per-appliance data
        """
        appliance_list = instantiate_household(archetype_key, self.rng)
        return self._run_simulation(
            appliance_list, archetype_key, season, n_days, resolution, start_day
        )

    def simulate_custom(
        self,
        appliances: list[dict],
        season: str = "summer",
        n_days: int = 7,
        resolution: str = "15min",
        start_day: int = 0,
        archetype_label: str = "custom",
    ) -> SimulationResult:
        """
        Simulate with a custom appliance list.

        Each dict needs at minimum: {"catalog_name": "...", "name": "..."}
        Optional: "location"
        """
        return self._run_simulation(
            appliances, archetype_label, season, n_days, resolution, start_day
        )

    def _run_simulation(
        self,
        appliance_list: list[dict],
        archetype_label: str,
        season: str,
        n_days: int,
        resolution: str,
        start_day: int,
    ) -> SimulationResult:
        """Core simulation loop."""
        res_min = RESOLUTION_MAP.get(resolution, 15)
        total_minutes = n_days * MINUTES_PER_DAY
        n_out = total_minutes // res_min

        # weekend days for schedule generation
        weekend_days = set()
        for d in range(n_days):
            day_of_week = (start_day + d) % 7
            if day_of_week in (5, 6):
                weekend_days.add(d % 7)

        # prepare appliance profiles
        profiles = []
        for appl in appliance_list:
            catalog_name = appl.get("catalog_name", appl.get("name", "led_bulb"))
            profile = self._sample_power_profile(catalog_name)
            profile.name = appl.get("name", catalog_name)
            profile.location = appl.get("location", "")
            profiles.append(profile)

        # generate 1-min ON/OFF schedules for each appliance
        appliance_schedules = {}  # name -> np.ndarray (total_minutes,)
        for prof in profiles:
            sched = get_schedule(prof.catalog_name)
            on_off = generate_multi_day_schedule(
                sched, n_days, season, tuple(weekend_days), self.rng
            )
            appliance_schedules[prof.name] = on_off

        # compute 1-min power for each appliance
        appliance_power_1min = {}   # name -> np.ndarray (total_minutes,)
        appliance_reactive_1min = {}

        for prof in profiles:
            on_off = appliance_schedules[prof.name]
            # power = rated when ON, standby when OFF
            p = np.where(on_off > 0.5, prof.rated_power_w, prof.standby_power_w)
            q = np.where(on_off > 0.5, prof.reactive_power_var, 0.0)

            # add small random fluctuation cycle-to-cycle (±2%)
            noise = 1.0 + self.rng.normal(0, 0.02, len(p))
            p = p * noise
            q = q * np.abs(noise)

            appliance_power_1min[prof.name] = p.astype(np.float32)
            appliance_reactive_1min[prof.name] = q.astype(np.float32)

        # aggregate at 1-min
        agg_p_1min = np.zeros(total_minutes, dtype=np.float32)
        agg_q_1min = np.zeros(total_minutes, dtype=np.float32)
        for name in appliance_power_1min:
            agg_p_1min += appliance_power_1min[name]
            agg_q_1min += appliance_reactive_1min[name]

        # add meter noise
        agg_p_1min += self.rng.normal(0, self.meter_noise, total_minutes).astype(np.float32)
        agg_p_1min = np.maximum(agg_p_1min, 0)

        # quantize (simulate meter ADC resolution)
        if self.meter_quant > 0:
            agg_p_1min = np.round(agg_p_1min / self.meter_quant) * self.meter_quant

        # downsample to output resolution
        def downsample(arr, factor):
            n_full = (len(arr) // factor) * factor
            return arr[:n_full].reshape(-1, factor).mean(axis=1)

        if res_min > 1:
            agg_p = downsample(agg_p_1min, res_min)
            agg_q = downsample(agg_q_1min, res_min)
            app_power = {
                name: downsample(arr, res_min)
                for name, arr in appliance_power_1min.items()
            }
        else:
            agg_p = agg_p_1min
            agg_q = agg_q_1min
            app_power = appliance_power_1min

        n_out = len(agg_p)
        time_min = np.arange(n_out) * res_min

        # cumulative energy
        energy_kwh = np.cumsum(agg_p * (res_min / 60.0) / 1000.0)

        # category aggregation
        cat_power = {}
        for prof in profiles:
            cat = APPLIANCE_CATEGORY.get(prof.catalog_name, "other")
            if cat not in cat_power:
                cat_power[cat] = np.zeros(n_out, dtype=np.float32)
            cat_power[cat] += app_power[prof.name]

        return SimulationResult(
            archetype=archetype_label,
            season=season,
            n_days=n_days,
            resolution_min=res_min,
            n_timesteps=n_out,
            household_appliances=profiles,
            time_minutes=time_min,
            aggregate_power_w=agg_p,
            aggregate_reactive_var=agg_q,
            aggregate_energy_kwh=energy_kwh,
            appliance_power_w=app_power,
            category_power_w=cat_power,
        )

    def simulate_batch(
        self,
        archetype_key: str,
        n_households: int = 10,
        season: str = "summer",
        n_days: int = 7,
        resolution: str = "15min",
    ) -> list[SimulationResult]:
        """Simulate multiple households from the same archetype."""
        results = []
        for _ in range(n_households):
            start_day = self.rng.integers(0, 7)
            result = self.simulate(archetype_key, season, n_days, resolution, start_day)
            results.append(result)
        return results

    def simulate_all_archetypes(
        self,
        n_per_archetype: int = 5,
        season: str = "summer",
        n_days: int = 7,
        resolution: str = "15min",
    ) -> dict[str, list[SimulationResult]]:
        """Simulate households across all archetypes."""
        all_results = {}
        for key in HOUSEHOLD_ARCHETYPES:
            all_results[key] = self.simulate_batch(
                key, n_per_archetype, season, n_days, resolution
            )
        return all_results

    @staticmethod
    def list_archetypes() -> list[str]:
        """List available household archetypes."""
        return list(HOUSEHOLD_ARCHETYPES.keys())

    @staticmethod
    def describe_archetype(key: str) -> str:
        """Get description of a household archetype."""
        arch = HOUSEHOLD_ARCHETYPES[key]
        return (f"{arch.name}\n"
                f"  Region: {arch.region}, Income: {arch.income_tier}\n"
                f"  Dwelling: {arch.dwelling_type}, Occupants: {arch.occupants}\n"
                f"  {arch.description}\n"
                f"  Appliances: {len(arch.appliances)} types")
