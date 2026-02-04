"""Switched-Mode Power Supply: laptop chargers, TVs, LED drivers, monitors."""

import numpy as np
from .base import BaseAppliance, SignatureOutput


class SwitchedModePSU(BaseAppliance):
    """
    SMPS with diode bridge rectifier + capacitor input.
    
    Physics:
    - Current flows only near voltage peaks (capacitor charging)
    - Conduction angle theta determines harmonic content
    - Heavy odd harmonics (3rd, 5th, 7th, 9th...)
    - Low power factor (0.5-0.7 without PFC, 0.95+ with active PFC)
    - THD typically 80-150% without PFC
    """

    def __init__(
        self,
        rated_power: float = 65.0,        # watts
        conduction_angle: float = 60.0,    # degrees -- narrower = more distorted
        has_pfc: bool = False,             # active power factor correction
        pfc_effectiveness: float = 0.90,   # how well PFC works (1.0 = perfect)
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.rated_power = rated_power
        self.conduction_angle = conduction_angle
        self.has_pfc = has_pfc
        self.pfc_eff = pfc_effectiveness

    def _rectifier_current(self, t: np.ndarray) -> np.ndarray:
        """
        Model rectifier input current.
        Current pulses near voltage peaks, shaped by conduction angle.
        """
        omega = 2 * np.pi * self.grid_freq
        theta_rad = np.radians(self.conduction_angle / 2)

        # phase of voltage
        phase = (omega * t) % (2 * np.pi)

        # current flows when |sin(wt)| > cos(theta/2)
        # i.e., near peaks of rectified voltage
        threshold = np.cos(theta_rad)
        rect_sin = np.abs(np.sin(phase))

        # current pulse shape: raised-cosine-like during conduction
        i = np.where(
            rect_sin > threshold,
            (rect_sin - threshold) / (1.0 - threshold),
            0.0,
        )

        # give it proper polarity (follows voltage sign)
        i = i * np.sign(np.sin(phase))

        # scale to match rated power
        # approximate RMS calculation for scaling
        i_rms_norm = np.sqrt(np.mean(i ** 2))
        if i_rms_norm > 0:
            target_i_rms = self.rated_power / self.grid_voltage  # apparent current approx
            i = i * (target_i_rms / i_rms_norm)

        return i

    def generate(self, duration: float = 10.0, **kwargs) -> SignatureOutput:
        t = self._make_time(duration)
        v = self._make_voltage(t)
        omega = 2 * np.pi * self.grid_freq

        if self.has_pfc:
            # PFC makes current sinusoidal-ish, blend between rectifier and sinusoid
            i_rect = self._rectifier_current(t)
            I_rms = self.rated_power / self.grid_voltage
            i_sin = I_rms * np.sqrt(2) * np.sin(omega * t)
            i = self.pfc_eff * i_sin + (1 - self.pfc_eff) * i_rect
        else:
            i = self._rectifier_current(t)

        # soft start (capacitor charge, ~0.5s)
        startup_env = 1 - np.exp(-t / 0.15)
        i = i * startup_env

        i = self._add_noise(i)

        P, Q, S, pf = self._compute_power(t, v, i)

        return SignatureOutput(
            time=t, voltage=v, current=i,
            real_power=P, reactive_power=Q, apparent_power=S, power_factor=pf,
            appliance_type="smps",
            appliance_name=self.name or "SMPS Load",
            params={
                "rated_power": self.rated_power,
                "conduction_angle": self.conduction_angle,
                "has_pfc": self.has_pfc,
                "pfc_effectiveness": self.pfc_eff,
            },
            sample_rate=self.sample_rate,
            grid_freq=self.grid_freq,
        )

    @staticmethod
    def get_param_distributions() -> dict:
        return {
            "rated_power": {"dist": "uniform", "low": 5, "high": 500},
            "conduction_angle": {"dist": "uniform", "low": 30, "high": 90},
            "has_pfc": {"dist": "choice", "options": [True, False], "weights": [0.3, 0.7]},
            "pfc_effectiveness": {"dist": "uniform", "low": 0.80, "high": 0.98},
        }
