"""Monte Carlo signature generator -- sample parameter distributions to produce varied signatures."""

import json
import os
import numpy as np
from typing import Optional
from .models.base import BaseAppliance, SignatureOutput
from .models.resistive import ResistiveLoad
from .models.motor import InductionMotor
from .models.smps import SwitchedModePSU
from .models.thermostat import ThermostatCycling
from .models.multistate import MultiStateAppliance
from .models.inverter_drive import InverterDriven
from .models.desert_cooler import DesertCooler
from .models.triac_fan import TriacFan
from .models.geyser import StorageGeyser
from .models.induction_cooktop import InductionCooktop
from .models.submersible_pump import SubmersiblePump
from .models.voltage_stabilizer import VoltageStabilizer
from .models.india_common import ImmersionRod, ROPurifier, SetTopBox, TubeLight, BLDCFan


# common appliance presets with typical parameter ranges
APPLIANCE_CATALOG = {
    "kettle": {"model": "resistive", "rated_power": (1500, 2200), "temp_rise": (80, 100)},
    "iron": {"model": "resistive", "rated_power": (800, 1500), "temp_rise": (100, 200)},
    "toaster": {"model": "resistive", "rated_power": (700, 1200), "warmup_time": (0.5, 1.5)},
    "incandescent_bulb": {"model": "resistive", "rated_power": (40, 100), "temp_rise": (200, 300)},
    "space_heater": {"model": "resistive", "rated_power": (500, 2000), "temp_rise": (50, 150)},
    "ceiling_fan": {"model": "motor", "rated_power": (30, 80), "power_factor": (0.55, 0.75),
                    "inrush_multiplier": (3, 5), "startup_time": (0.5, 1.5)},
    "water_pump": {"model": "motor", "rated_power": (250, 750), "power_factor": (0.60, 0.80),
                   "inrush_multiplier": (5, 7), "startup_time": (1.0, 3.0)},
    "old_ac_compressor": {"model": "motor", "rated_power": (1000, 2500), "power_factor": (0.60, 0.80),
                          "inrush_multiplier": (5, 8), "startup_time": (1.5, 3.0)},
    "mixer_grinder": {"model": "motor", "rated_power": (500, 750), "power_factor": (0.55, 0.70),
                      "inrush_multiplier": (4, 6), "startup_time": (0.3, 1.0)},
    "laptop_charger": {"model": "smps", "rated_power": (30, 100), "conduction_angle": (40, 70),
                       "has_pfc": False},
    "phone_charger": {"model": "smps", "rated_power": (5, 30), "conduction_angle": (30, 60),
                      "has_pfc": False},
    "led_tv": {"model": "smps", "rated_power": (30, 150), "conduction_angle": (50, 80),
               "has_pfc": True},
    "desktop_pc": {"model": "smps", "rated_power": (200, 500), "conduction_angle": (60, 80),
                   "has_pfc": True},
    "led_bulb": {"model": "smps", "rated_power": (5, 20), "conduction_angle": (35, 65),
                 "has_pfc": False},
    "refrigerator": {"model": "thermostat", "rated_power": (80, 250), "power_factor": (0.55, 0.70),
                     "on_duration": (10, 30), "off_duration": (20, 60), "is_motor_type": True},
    "water_heater": {"model": "thermostat", "rated_power": (1500, 3000), "power_factor": (0.95, 1.0),
                     "on_duration": (30, 120), "off_duration": (60, 300), "is_motor_type": False},
    "washing_machine": {"model": "multistate"},
    "dishwasher": {"model": "multistate"},
    "inverter_ac": {"model": "inverter", "rated_power": (800, 2500), "power_factor": (0.90, 0.97),
                    "modulation_period": (20, 60), "modulation_depth": (0.2, 0.4)},
    "inverter_fridge": {"model": "inverter", "rated_power": (50, 200), "power_factor": (0.85, 0.95),
                        "modulation_period": (30, 120), "modulation_depth": (0.15, 0.35)},
    # === India-specific appliances ===
    "desert_cooler": {"model": "desert_cooler", "blower_power": (150, 280),
                      "pump_power": (18, 40), "speed_setting": (0.4, 1.0)},
    "triac_fan_speed1": {"model": "triac_fan", "rated_power": (50, 80),
                         "firing_angle": (110, 130), "regulator_type": "triac"},
    "triac_fan_speed3": {"model": "triac_fan", "rated_power": (50, 80),
                         "firing_angle": (55, 70), "regulator_type": "triac"},
    "triac_fan_speed5": {"model": "triac_fan", "rated_power": (50, 80),
                         "firing_angle": (0, 10), "regulator_type": "triac"},
    "resistive_regulator_fan": {"model": "triac_fan", "rated_power": (50, 80),
                                "firing_angle": (40, 100), "regulator_type": "resistive"},
    "storage_geyser_6l": {"model": "geyser", "rated_power": (1500, 1500),
                          "tank_size_liters": 6, "initial_temp": (15, 28)},
    "storage_geyser_15l": {"model": "geyser", "rated_power": (2000, 2000),
                           "tank_size_liters": 15, "initial_temp": (15, 28)},
    "storage_geyser_25l": {"model": "geyser", "rated_power": (2500, 3000),
                           "tank_size_liters": 25, "initial_temp": (15, 28)},
    "induction_cooktop_low": {"model": "induction_cooktop", "max_power": (1800, 2200),
                              "power_setting": (200, 600)},
    "induction_cooktop_high": {"model": "induction_cooktop", "max_power": (1800, 2200),
                               "power_setting": (1000, 2000)},
    "submersible_pump_0_5hp": {"model": "submersible_pump", "rated_power": (350, 400),
                               "inrush_multiplier": (7, 10), "startup_time": (2, 4)},
    "submersible_pump_1hp": {"model": "submersible_pump", "rated_power": (700, 800),
                             "inrush_multiplier": (7, 10), "startup_time": (3, 5)},
    "voltage_stabilizer_ac": {"model": "voltage_stabilizer", "connected_load": (1000, 2500),
                              "connected_load_pf": (0.75, 0.90)},
    "voltage_stabilizer_fridge": {"model": "voltage_stabilizer", "connected_load": (100, 250),
                                  "connected_load_pf": (0.55, 0.70)},
    "immersion_rod": {"model": "immersion_rod", "rated_power": (1000, 1500)},
    "ro_purifier": {"model": "ro_purifier", "pump_power": (24, 48),
                    "pump_on_duration": (20, 90), "pump_off_duration": (60, 300)},
    "set_top_box": {"model": "set_top_box", "active_power": (15, 30),
                    "standby_power": (8, 15)},
    "tube_light_36w": {"model": "tube_light", "rated_power": (36, 36),
                       "has_pfc": False},
    "tube_light_28w": {"model": "tube_light", "rated_power": (28, 28),
                       "has_pfc": False},
    "bldc_fan": {"model": "bldc_fan", "rated_power": (28, 38),
                 "speed_setting": (0.3, 1.0)},
}

MODEL_MAP = {
    "resistive": ResistiveLoad,
    "motor": InductionMotor,
    "smps": SwitchedModePSU,
    "thermostat": ThermostatCycling,
    "multistate": MultiStateAppliance,
    "inverter": InverterDriven,
    "desert_cooler": DesertCooler,
    "triac_fan": TriacFan,
    "geyser": StorageGeyser,
    "induction_cooktop": InductionCooktop,
    "submersible_pump": SubmersiblePump,
    "voltage_stabilizer": VoltageStabilizer,
    "immersion_rod": ImmersionRod,
    "ro_purifier": ROPurifier,
    "set_top_box": SetTopBox,
    "tube_light": TubeLight,
    "bldc_fan": BLDCFan,
}


class SignatureGenerator:
    """
    Generate synthetic appliance signatures via Monte Carlo parameter sampling.
    
    Usage:
        gen = SignatureGenerator(seed=42)
        
        # single appliance
        sig = gen.generate_one("kettle", duration=10.0)
        
        # batch: 100 varied kettles
        sigs = gen.generate_batch("kettle", n=100, duration=10.0)
        
        # random mix across all types
        sigs = gen.generate_dataset(n_per_type=50, duration=10.0)
    """

    def __init__(
        self,
        grid_voltage: float = 230.0,
        grid_freq: float = 50.0,
        sample_rate: float = 1000.0,
        noise_std: float = 0.01,
        seed: Optional[int] = None,
    ):
        self.grid_voltage = grid_voltage
        self.grid_freq = grid_freq
        self.sample_rate = sample_rate
        self.noise_std = noise_std
        self.rng = np.random.default_rng(seed)

    def _sample_param(self, spec: dict) -> float:
        """Sample a single parameter from its distribution spec."""
        if isinstance(spec, tuple):
            return self.rng.uniform(spec[0], spec[1])
        dist = spec.get("dist", "uniform")
        if dist == "uniform":
            return self.rng.uniform(spec["low"], spec["high"])
        elif dist == "normal":
            return self.rng.normal(spec["mean"], spec["std"])
        elif dist == "choice":
            return self.rng.choice(spec["options"], p=spec.get("weights"))
        elif dist == "randint":
            return int(self.rng.integers(spec["low"], spec["high"]))
        return spec.get("default", 0)

    def _build_appliance(self, appliance_name: str) -> BaseAppliance:
        """Build an appliance instance with sampled parameters."""
        catalog = APPLIANCE_CATALOG.get(appliance_name)
        if catalog is None:
            raise ValueError(f"Unknown appliance: {appliance_name}. "
                             f"Available: {list(APPLIANCE_CATALOG.keys())}")

        model_key = catalog["model"]
        model_cls = MODEL_MAP[model_key]

        # sample parameters from catalog ranges
        kwargs = {
            "name": appliance_name,
            "grid_voltage": self.grid_voltage,
            "grid_freq": self.grid_freq,
            "sample_rate": self.sample_rate,
            "noise_std": self.noise_std,
            "seed": int(self.rng.integers(0, 2**31)),
        }

        for key, val in catalog.items():
            if key == "model":
                continue
            if isinstance(val, tuple) and len(val) == 2:
                kwargs[key] = self.rng.uniform(val[0], val[1])
            else:
                kwargs[key] = val

        return model_cls(**kwargs)

    def generate_one(self, appliance_name: str, duration: float = 10.0) -> SignatureOutput:
        """Generate a single signature with randomly sampled parameters."""
        appliance = self._build_appliance(appliance_name)
        return appliance.generate(duration=duration)

    def generate_batch(self, appliance_name: str, n: int = 100,
                       duration: float = 10.0) -> list[SignatureOutput]:
        """Generate n varied signatures of the same appliance type."""
        return [self.generate_one(appliance_name, duration) for _ in range(n)]

    def generate_dataset(self, n_per_type: int = 50, duration: float = 10.0,
                         appliance_types: list[str] = None) -> list[SignatureOutput]:
        """Generate a full labeled dataset across appliance types."""
        if appliance_types is None:
            appliance_types = list(APPLIANCE_CATALOG.keys())

        dataset = []
        for atype in appliance_types:
            dur = duration
            # models that need longer durations
            model_type = APPLIANCE_CATALOG[atype]["model"]
            if model_type in ("thermostat", "multistate", "geyser", "desert_cooler",
                              "ro_purifier", "voltage_stabilizer"):
                dur = max(duration, 120.0)
            elif model_type in ("inverter", "submersible_pump", "induction_cooktop"):
                dur = max(duration, 30.0)
            elif model_type == "immersion_rod":
                dur = max(duration, 60.0)

            batch = self.generate_batch(atype, n=n_per_type, duration=dur)
            dataset.extend(batch)

        return dataset

    def export_dataset(self, dataset: list[SignatureOutput], output_dir: str,
                       format: str = "npz"):
        """Export dataset to files."""
        os.makedirs(output_dir, exist_ok=True)

        if format == "npz":
            for i, sig in enumerate(dataset):
                fname = f"{sig.appliance_name}_{i:04d}.npz"
                np.savez_compressed(
                    os.path.join(output_dir, fname),
                    time=sig.time,
                    voltage=sig.voltage,
                    current=sig.current,
                    real_power=sig.real_power,
                    reactive_power=sig.reactive_power,
                    apparent_power=sig.apparent_power,
                    power_factor=sig.power_factor,
                    meta=json.dumps({
                        "appliance_type": sig.appliance_type,
                        "appliance_name": sig.appliance_name,
                        "params": sig.params,
                        "sample_rate": sig.sample_rate,
                        "grid_freq": sig.grid_freq,
                    }),
                )
        elif format == "csv":
            for i, sig in enumerate(dataset):
                fname = f"{sig.appliance_name}_{i:04d}.csv"
                sig.to_csv(os.path.join(output_dir, fname))

        # write manifest
        manifest = []
        for i, sig in enumerate(dataset):
            ext = "npz" if format == "npz" else "csv"
            manifest.append({
                "file": f"{sig.appliance_name}_{i:04d}.{ext}",
                "appliance_type": sig.appliance_type,
                "appliance_name": sig.appliance_name,
                "params": sig.params,
            })
        with open(os.path.join(output_dir, "manifest.json"), "w") as f:
            json.dump(manifest, f, indent=2)

    @staticmethod
    def list_appliances() -> list[str]:
        return list(APPLIANCE_CATALOG.keys())

    @staticmethod
    def get_appliance_info(name: str) -> dict:
        return APPLIANCE_CATALOG.get(name, {})
