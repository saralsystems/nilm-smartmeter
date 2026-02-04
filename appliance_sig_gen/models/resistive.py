"""Resistive load: heaters, irons, kettles, incandescent bulbs, toasters."""

import numpy as np
from .base import BaseAppliance, SignatureOutput


class ResistiveLoad(BaseAppliance):
    """
    Pure or near-pure resistive load.
    
    Physics: i(t) = v(t) / R, with R = V_rms^2 / P_rated.
    Optional slight temperature coefficient (NTC for heating elements).
    """

    def __init__(
        self,
        rated_power: float = 1000.0,   # watts
        power_factor: float = 1.0,     # ~1.0 for resistive
        temp_coeff: float = 0.0004,    # resistance increase per degree C
        warmup_time: float = 2.0,      # seconds to reach thermal steady state
        temp_rise: float = 50.0,       # degrees C rise at steady state
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.rated_power = rated_power
        self.pf = power_factor
        self.temp_coeff = temp_coeff
        self.warmup_time = warmup_time
        self.temp_rise = temp_rise

    def generate(self, duration: float = 10.0, **kwargs) -> SignatureOutput:
        t = self._make_time(duration)
        v = self._make_voltage(t)
        omega = 2 * np.pi * self.grid_freq

        # base resistance at rated power
        R_base = self.grid_voltage ** 2 / self.rated_power

        # temperature-dependent resistance (exponential warmup)
        temp_profile = self.temp_rise * (1 - np.exp(-t / (self.warmup_time / 3)))
        R_t = R_base * (1 + self.temp_coeff * temp_profile)

        # current: v(t)/R(t), slight phase shift if pf < 1
        phase_shift = np.arccos(np.clip(self.pf, -1, 1))
        i_ideal = (self.grid_voltage * np.sqrt(2) * np.sin(omega * t - phase_shift)) / R_t
        i = self._add_noise(i_ideal)

        P, Q, S, pf = self._compute_power(t, v, i)

        return SignatureOutput(
            time=t, voltage=v, current=i,
            real_power=P, reactive_power=Q, apparent_power=S, power_factor=pf,
            appliance_type="resistive",
            appliance_name=self.name or "Resistive Load",
            params={"rated_power": self.rated_power, "power_factor": self.pf,
                    "temp_coeff": self.temp_coeff, "warmup_time": self.warmup_time},
            sample_rate=self.sample_rate,
            grid_freq=self.grid_freq,
        )

    @staticmethod
    def get_param_distributions() -> dict:
        return {
            "rated_power": {"dist": "uniform", "low": 40, "high": 3000},
            "power_factor": {"dist": "uniform", "low": 0.95, "high": 1.0},
            "temp_coeff": {"dist": "uniform", "low": 0.0001, "high": 0.001},
            "warmup_time": {"dist": "uniform", "low": 0.5, "high": 5.0},
            "temp_rise": {"dist": "uniform", "low": 10, "high": 200},
        }
