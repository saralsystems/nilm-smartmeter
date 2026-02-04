"""Inverter-driven loads: modern ACs, variable-speed compressors, VFD motors."""

import numpy as np
from .base import BaseAppliance, SignatureOutput


class InverterDriven(BaseAppliance):
    """
    Variable-speed drive with rectifier front end.
    
    Physics:
    - SMPS-like front end (rectifier + DC bus capacitor)
    - Power varies continuously as speed changes
    - Current harmonics from rectifier, but with PFC in modern units
    - Soft start (ramp up over seconds)
    - Power modulation as compressor speed adjusts to load
    """

    def __init__(
        self,
        rated_power: float = 1500.0,     # watts (inverter AC)
        min_power_frac: float = 0.25,    # minimum power as fraction of rated
        power_factor: float = 0.92,      # typically higher due to PFC
        conduction_angle: float = 75.0,  # wider than basic SMPS due to PFC
        modulation_period: float = 30.0, # seconds -- speed adjustment period
        modulation_depth: float = 0.3,   # how much power varies (0-1)
        ramp_time: float = 3.0,          # soft start ramp
        switching_harmonic_freq: float = 4000.0,  # inverter switching freq
        switching_harmonic_amp: float = 0.02,      # as fraction of fundamental
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.rated_power = rated_power
        self.min_power_frac = min_power_frac
        self.pf = power_factor
        self.cond_angle = conduction_angle
        self.mod_period = modulation_period
        self.mod_depth = modulation_depth
        self.ramp_time = ramp_time
        self.sw_freq = switching_harmonic_freq
        self.sw_amp = switching_harmonic_amp

    def generate(self, duration: float = 60.0, **kwargs) -> SignatureOutput:
        t = self._make_time(duration)
        v = self._make_voltage(t)
        omega = 2 * np.pi * self.grid_freq

        # power modulation profile (compressor speed varying)
        power_frac = (1.0 - self.mod_depth / 2) + \
                     (self.mod_depth / 2) * np.sin(2 * np.pi * t / self.mod_period)
        power_frac = np.clip(power_frac, self.min_power_frac, 1.0)

        # soft start ramp
        ramp = np.clip(t / self.ramp_time, 0, 1)
        power_frac = power_frac * ramp

        # current model: blend of sinusoidal (PFC) and rectifier-like
        phi = np.arccos(np.clip(self.pf, 0, 1))
        theta_rad = np.radians(self.cond_angle / 2)
        threshold = np.cos(theta_rad)
        phase = (omega * t) % (2 * np.pi)
        rect_sin = np.abs(np.sin(phase))

        # rectifier component
        i_rect = np.where(
            rect_sin > threshold,
            (rect_sin - threshold) / (1.0 - threshold),
            0.0
        ) * np.sign(np.sin(phase))

        # sinusoidal PFC component
        i_sin = np.sin(omega * t - phi)

        # blend: higher PF = more sinusoidal
        pfc_blend = (self.pf - 0.5) / 0.5  # 0 at PF=0.5, 1 at PF=1.0
        pfc_blend = np.clip(pfc_blend, 0, 1)
        i_base = pfc_blend * i_sin + (1 - pfc_blend) * i_rect

        # add switching frequency harmonic (small high-freq ripple)
        if self.sw_freq < self.sample_rate / 2:  # respect Nyquist
            i_sw = self.sw_amp * np.sin(2 * np.pi * self.sw_freq * t)
        else:
            i_sw = 0

        # scale to power
        I_rated_peak = (self.rated_power / (self.grid_voltage * self.pf)) * np.sqrt(2)
        i = I_rated_peak * power_frac * (i_base + i_sw)

        i = self._add_noise(i)
        P, Q, S, pf_arr = self._compute_power(t, v, i)

        return SignatureOutput(
            time=t, voltage=v, current=i,
            real_power=P, reactive_power=Q, apparent_power=S, power_factor=pf_arr,
            appliance_type="inverter_driven",
            appliance_name=self.name or "Inverter-Driven Load",
            params={
                "rated_power": self.rated_power,
                "power_factor": self.pf,
                "modulation_period": self.mod_period,
                "modulation_depth": self.mod_depth,
                "switching_freq": self.sw_freq,
            },
            sample_rate=self.sample_rate,
            grid_freq=self.grid_freq,
        )

    @staticmethod
    def get_param_distributions() -> dict:
        return {
            "rated_power": {"dist": "uniform", "low": 300, "high": 5000},
            "min_power_frac": {"dist": "uniform", "low": 0.15, "high": 0.40},
            "power_factor": {"dist": "uniform", "low": 0.85, "high": 0.98},
            "conduction_angle": {"dist": "uniform", "low": 60, "high": 90},
            "modulation_period": {"dist": "uniform", "low": 10, "high": 120},
            "modulation_depth": {"dist": "uniform", "low": 0.1, "high": 0.5},
            "ramp_time": {"dist": "uniform", "low": 1.0, "high": 5.0},
            "switching_harmonic_freq": {"dist": "uniform", "low": 2000, "high": 16000},
            "switching_harmonic_amp": {"dist": "uniform", "low": 0.005, "high": 0.05},
        }
