"""Ceiling Fan with Triac Regulator: the most common Indian fan speed control."""

import numpy as np
from .base import BaseAppliance, SignatureOutput


class TriacFan(BaseAppliance):
    """
    Ceiling fan with triac-based electronic regulator.
    
    Physics:
    - Triac chops the voltage waveform at a firing angle alpha
    - At full speed (alpha~0): normal induction motor waveform
    - At low speed (alpha~120deg): heavily distorted, rich harmonics
    - The chopped voltage through an inductive motor load creates
      characteristic current distortion different from resistive dimming
    - Speed 1 (alpha~110-120deg): ~15-25W, very distorted
    - Speed 2 (alpha~85-95deg): ~25-35W
    - Speed 3 (alpha~55-70deg): ~35-50W
    - Speed 4 (alpha~25-40deg): ~50-65W
    - Speed 5 (alpha~0-10deg): ~65-80W, near-sinusoidal
    - Old resistive regulators just waste power as heat, PF stays same
    """

    def __init__(
        self,
        rated_power: float = 75.0,         # watts at full speed
        motor_pf: float = 0.65,            # PF of the motor itself
        firing_angle: float = 60.0,        # degrees (0=full, 150=near-off)
        motor_inductance_pu: float = 0.3,  # per-unit inductance (affects current shape)
        regulator_type: str = "triac",     # "triac" or "resistive"
        h3_base: float = 0.06,
        h5_base: float = 0.03,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.rated_power = rated_power
        self.motor_pf = motor_pf
        self.firing_angle = firing_angle
        self.motor_L = motor_inductance_pu
        self.reg_type = regulator_type
        self.h3_base = h3_base
        self.h5_base = h5_base

    def _triac_chopped_current(self, t: np.ndarray) -> np.ndarray:
        """
        Generate current waveform for triac-controlled inductive load.
        
        Triac fires at angle alpha each half-cycle. Current continues
        to flow past voltage zero crossing due to inductance (current
        extinction angle depends on L/R ratio).
        """
        omega = 2 * np.pi * self.grid_freq
        alpha_rad = np.radians(self.firing_angle)
        
        # motor parameters
        phi_motor = np.arccos(np.clip(self.motor_pf, 0, 1))
        Z = self.grid_voltage / (self.rated_power / self.motor_pf)  # impedance
        V_peak = self.grid_voltage * np.sqrt(2)
        
        # effective power reduction from firing angle
        # approximate: P/P_rated ≈ (1 - alpha/180)^1.5 for motor loads
        power_frac = max((1 - self.firing_angle / 170) ** 1.5, 0.05)
        I_peak = (self.rated_power * power_frac / (self.grid_voltage * self.motor_pf)) * np.sqrt(2)
        
        phase = (omega * t) % (2 * np.pi)
        
        i = np.zeros_like(t)
        
        # positive half cycle: triac fires at alpha, current flows until extinction
        # negative half cycle: fires at pi+alpha
        extinction_extension = self.motor_L * 0.5  # radians past zero crossing
        
        for idx in range(len(t)):
            p = phase[idx]
            
            # positive half
            if alpha_rad <= p < (np.pi + extinction_extension):
                if p < np.pi:
                    # during conduction: i follows v with motor impedance
                    i[idx] = I_peak * np.sin(p - phi_motor)
                else:
                    # extinction tail (current decaying through inductance)
                    decay = np.exp(-(p - np.pi) / (self.motor_L * 0.3))
                    i[idx] = I_peak * np.sin(np.pi - phi_motor) * decay
                    
            # negative half
            elif (np.pi + alpha_rad) <= p < (2 * np.pi + extinction_extension):
                p_neg = p - np.pi
                if p_neg < np.pi:
                    i[idx] = -I_peak * np.sin(p_neg - phi_motor)
                else:
                    decay = np.exp(-(p_neg - np.pi) / (self.motor_L * 0.3))
                    i[idx] = -I_peak * np.sin(np.pi - phi_motor) * decay
        
        return i

    def generate(self, duration: float = 10.0, **kwargs) -> SignatureOutput:
        t = self._make_time(duration)
        v = self._make_voltage(t)
        omega = 2 * np.pi * self.grid_freq

        if self.reg_type == "triac":
            i = self._triac_chopped_current(t)
            
            # startup inrush (mild for fans, ~2-3x, decays in 0.5s)
            inrush_env = 1.0 + 1.5 * np.exp(-t / 0.15)
            i = i * inrush_env
        else:
            # resistive regulator: motor sees reduced voltage, waveform stays sinusoidal
            # regulator wastes power as heat
            power_frac = max(1 - self.firing_angle / 170, 0.1)
            phi = np.arccos(np.clip(self.motor_pf, 0, 1))
            I_peak = (self.rated_power * power_frac / 
                      (self.grid_voltage * self.motor_pf)) * np.sqrt(2)
            
            i = I_peak * (
                np.sin(omega * t - phi) +
                self.h3_base * np.sin(3 * omega * t - 3 * phi) +
                self.h5_base * np.sin(5 * omega * t - 5 * phi)
            )
            inrush_env = 1.0 + 1.5 * np.exp(-t / 0.15)
            i = i * inrush_env

        i = self._add_noise(i)
        P, Q, S, pf = self._compute_power(t, v, i)

        return SignatureOutput(
            time=t, voltage=v, current=i,
            real_power=P, reactive_power=Q, apparent_power=S, power_factor=pf,
            appliance_type="triac_fan",
            appliance_name=self.name or "Ceiling Fan (Triac)",
            params={
                "rated_power": self.rated_power, "firing_angle": self.firing_angle,
                "regulator_type": self.reg_type, "motor_pf": self.motor_pf,
            },
            sample_rate=self.sample_rate, grid_freq=self.grid_freq,
        )

    @staticmethod
    def get_param_distributions() -> dict:
        return {
            "rated_power": {"dist": "uniform", "low": 50, "high": 80},
            "motor_pf": {"dist": "uniform", "low": 0.55, "high": 0.70},
            "firing_angle": {"dist": "uniform", "low": 0, "high": 130},
            "motor_inductance_pu": {"dist": "uniform", "low": 0.15, "high": 0.45},
            "regulator_type": {"dist": "choice", "options": ["triac", "resistive"],
                               "weights": [0.7, 0.3]},
        }
