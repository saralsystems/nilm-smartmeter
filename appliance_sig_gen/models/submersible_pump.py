"""Submersible / Borewell Pump: high-power motor with severe inrush."""

import numpy as np
from .base import BaseAppliance, SignatureOutput


class SubmersiblePump(BaseAppliance):
    """
    Submersible borewell pump, very common in Indian homes.
    
    Physics:
    - Single-phase capacitor-start induction motor, 0.5-2 HP
    - Very high inrush: 7-10x rated (water column adds load)
    - Long startup: 2-5 seconds (pump priming, water column lift)
    - Steady state: moderate PF (0.65-0.80), significant 3rd/5th harmonics
    - Often run through a starter/contactor with slight voltage sag
    - Usage: 15-45 minutes, 1-3 times per day
    - Capacitor-start creates asymmetric current during startup
    """

    def __init__(
        self,
        rated_power: float = 750.0,       # watts (1HP = 746W)
        power_factor: float = 0.72,
        inrush_multiplier: float = 8.0,
        startup_time: float = 3.0,        # seconds
        capacitor_effect: float = 0.15,   # asymmetry from start capacitor
        water_column_factor: float = 1.2, # additional load from water lift
        h3: float = 0.10,
        h5: float = 0.06,
        h7: float = 0.03,
        voltage_sag: float = 0.05,        # fractional voltage drop during inrush
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.rated_power = rated_power
        self.pf = power_factor
        self.inrush_mult = inrush_multiplier
        self.startup_time = startup_time
        self.cap_effect = capacitor_effect
        self.water_factor = water_column_factor
        self.h3 = h3
        self.h5 = h5
        self.h7 = h7
        self.v_sag = voltage_sag

    def generate(self, duration: float = 30.0, **kwargs) -> SignatureOutput:
        t = self._make_time(duration)
        omega = 2 * np.pi * self.grid_freq

        # voltage with sag during startup
        v_peak = self.grid_voltage * np.sqrt(2)
        sag_env = 1.0 - self.v_sag * np.exp(-t / (self.startup_time / 2))
        v = v_peak * sag_env * (np.sin(omega * t) + 0.02 * np.sin(3 * omega * t))

        phi = np.arccos(np.clip(self.pf, 0, 1))
        I_rated = self.rated_power * self.water_factor / (self.grid_voltage * self.pf)
        I_peak = I_rated * np.sqrt(2)

        # startup envelope: very high inrush decaying slowly
        tau = self.startup_time / 3
        env = 1.0 + (self.inrush_mult - 1.0) * np.exp(-t / tau)

        # capacitor-start asymmetry (decays as centrifugal switch opens at ~75% speed)
        cap_switch_time = self.startup_time * 0.7
        cap_env = np.where(t < cap_switch_time,
                           self.cap_effect * np.exp(-t / (cap_switch_time / 2)),
                           0.0)

        # current waveform
        i_fund = np.sin(omega * t - phi)
        # capacitor adds a leading component during start
        i_cap = cap_env * np.sin(omega * t + np.pi / 4)
        i_harmonics = (self.h3 * np.sin(3 * omega * t - 3 * phi) +
                       self.h5 * np.sin(5 * omega * t - 5 * phi) +
                       self.h7 * np.sin(7 * omega * t - 7 * phi))

        i = I_peak * env * (i_fund + i_cap + i_harmonics)
        i = self._add_noise(i)

        P, Q, S, pf = self._compute_power(t, v, i)

        return SignatureOutput(
            time=t, voltage=v, current=i,
            real_power=P, reactive_power=Q, apparent_power=S, power_factor=pf,
            appliance_type="submersible_pump",
            appliance_name=self.name or "Submersible Pump",
            params={
                "rated_power": self.rated_power, "inrush_mult": self.inrush_mult,
                "startup_time": self.startup_time, "water_factor": self.water_factor,
            },
            sample_rate=self.sample_rate, grid_freq=self.grid_freq,
        )

    @staticmethod
    def get_param_distributions() -> dict:
        return {
            "rated_power": {"dist": "choice", "options": [375, 550, 750, 1100, 1500],
                            "weights": [0.15, 0.25, 0.30, 0.20, 0.10]},
            "power_factor": {"dist": "uniform", "low": 0.62, "high": 0.82},
            "inrush_multiplier": {"dist": "uniform", "low": 6, "high": 10},
            "startup_time": {"dist": "uniform", "low": 2.0, "high": 5.0},
            "water_column_factor": {"dist": "uniform", "low": 1.0, "high": 1.4},
        }
