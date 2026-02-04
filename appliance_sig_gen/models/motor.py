"""Single-phase induction motor: fans, pumps, old ACs, compressors, fridges."""

import numpy as np
from .base import BaseAppliance, SignatureOutput


class InductionMotor(BaseAppliance):
    """
    Single-phase induction motor with RL equivalent circuit.
    
    Physics:
    - Inrush: ~5-7x rated current, decaying exponential with L/R time constant
    - Steady state: lagging PF (0.5-0.85 typical), 3rd/5th harmonics from saturation
    - Startup transient: 0.5-3s depending on load inertia
    """

    def __init__(
        self,
        rated_power: float = 750.0,       # watts
        power_factor: float = 0.70,       # lagging
        inrush_multiplier: float = 6.0,   # peak inrush / rated current
        startup_time: float = 1.5,        # seconds to reach steady state
        mechanical_load_var: float = 0.05, # fractional load variation (torque ripple)
        third_harmonic: float = 0.08,     # 3rd harmonic as fraction of fundamental
        fifth_harmonic: float = 0.04,     # 5th harmonic fraction
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.rated_power = rated_power
        self.pf = power_factor
        self.inrush_mult = inrush_multiplier
        self.startup_time = startup_time
        self.mech_load_var = mechanical_load_var
        self.h3 = third_harmonic
        self.h5 = fifth_harmonic

    def generate(self, duration: float = 10.0, **kwargs) -> SignatureOutput:
        t = self._make_time(duration)
        v = self._make_voltage(t)
        omega = 2 * np.pi * self.grid_freq

        # rated RMS current
        I_rated = self.rated_power / (self.grid_voltage * self.pf)
        I_peak = I_rated * np.sqrt(2)

        # phase angle from PF (lagging)
        phi = np.arccos(np.clip(self.pf, 0, 1))

        # startup envelope: exponential decay from inrush to rated
        tau = self.startup_time / 4  # L/R time constant
        envelope = 1.0 + (self.inrush_mult - 1.0) * np.exp(-t / tau)

        # mechanical load variation (slow oscillation simulating torque ripple)
        mech_var = 1.0 + self.mech_load_var * np.sin(2 * np.pi * 2.0 * t)

        # fundamental + harmonics from magnetic saturation
        i_fund = np.sin(omega * t - phi)
        i_h3 = self.h3 * np.sin(3 * omega * t - 3 * phi)
        i_h5 = self.h5 * np.sin(5 * omega * t - 5 * phi)

        i = I_peak * envelope * mech_var * (i_fund + i_h3 + i_h5)
        i = self._add_noise(i)

        P, Q, S, pf = self._compute_power(t, v, i)

        return SignatureOutput(
            time=t, voltage=v, current=i,
            real_power=P, reactive_power=Q, apparent_power=S, power_factor=pf,
            appliance_type="induction_motor",
            appliance_name=self.name or "Induction Motor",
            params={
                "rated_power": self.rated_power, "power_factor": self.pf,
                "inrush_multiplier": self.inrush_mult, "startup_time": self.startup_time,
                "h3": self.h3, "h5": self.h5,
            },
            sample_rate=self.sample_rate,
            grid_freq=self.grid_freq,
        )

    @staticmethod
    def get_param_distributions() -> dict:
        return {
            "rated_power": {"dist": "uniform", "low": 50, "high": 3000},
            "power_factor": {"dist": "uniform", "low": 0.50, "high": 0.85},
            "inrush_multiplier": {"dist": "uniform", "low": 4.0, "high": 8.0},
            "startup_time": {"dist": "uniform", "low": 0.3, "high": 3.0},
            "mechanical_load_var": {"dist": "uniform", "low": 0.01, "high": 0.10},
            "third_harmonic": {"dist": "uniform", "low": 0.03, "high": 0.15},
            "fifth_harmonic": {"dist": "uniform", "low": 0.01, "high": 0.08},
        }
