"""Induction Cooktop: high-power SMPS with variable power levels."""

import numpy as np
from .base import BaseAppliance, SignatureOutput


class InductionCooktop(BaseAppliance):
    """
    Induction cooktop (single burner, common in Indian kitchens).
    
    Physics:
    - Front end: full-bridge rectifier -> DC bus -> high-freq inverter -> coil
    - Input current: SMPS-like with narrow conduction angle at lower powers
    - Most have active PFC at higher power levels (>1000W)
    - Power control via duty cycling of the inverter (ON/OFF modulation)
      at low powers, and frequency control at higher powers
    - At 200-600W: inverter duty-cycles with ~1-3 second period
      (audible clicking sound) -- this creates a distinctive ON/OFF pattern
    - At 800-2000W: continuous operation, SMPS waveform
    - Multiple preset power levels: 200, 400, 600, 800, 1000, 1200, 1500, 2000W
    - Standby: ~2-5W (control electronics)
    """

    def __init__(
        self,
        max_power: float = 2000.0,
        power_setting: float = 1000.0,    # selected power level
        pfc_threshold: float = 800.0,     # PFC kicks in above this
        pfc_effectiveness: float = 0.88,
        conduction_angle: float = 55.0,
        duty_cycle_period: float = 2.0,   # seconds for low-power modulation
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.max_power = max_power
        self.power_setting = power_setting
        self.pfc_threshold = pfc_threshold
        self.pfc_eff = pfc_effectiveness
        self.cond_angle = conduction_angle
        self.duty_period = duty_cycle_period

    def generate(self, duration: float = 30.0, **kwargs) -> SignatureOutput:
        t = self._make_time(duration)
        v = self._make_voltage(t)
        omega = 2 * np.pi * self.grid_freq

        # determine operating mode
        use_duty_cycling = self.power_setting < self.pfc_threshold
        use_pfc = self.power_setting >= self.pfc_threshold

        # --- base current shape (SMPS rectifier) ---
        theta_rad = np.radians(self.cond_angle / 2)
        threshold = np.cos(theta_rad)
        phase = (omega * t) % (2 * np.pi)
        rect_sin = np.abs(np.sin(phase))

        i_rect = np.where(
            rect_sin > threshold,
            (rect_sin - threshold) / (1.0 - threshold),
            0.0
        ) * np.sign(np.sin(phase))

        # sinusoidal PFC component
        i_sin = np.sin(omega * t)

        if use_pfc:
            # blend based on PFC effectiveness
            i_base = self.pfc_eff * i_sin + (1 - self.pfc_eff) * i_rect
            operating_power = self.power_setting
        else:
            i_base = i_rect
            # at full burst power during ON phase of duty cycle
            operating_power = self.max_power

        # scale to operating power
        i_rms_norm = np.sqrt(np.mean(i_base ** 2))
        if i_rms_norm > 0:
            target_i_rms = operating_power / self.grid_voltage
            i_base = i_base * (target_i_rms / i_rms_norm)

        # --- duty cycling envelope for low power settings ---
        if use_duty_cycling:
            duty_ratio = self.power_setting / self.max_power
            # square wave modulation with slight transition
            cycle_phase = (t % self.duty_period) / self.duty_period
            # ON for duty_ratio fraction of each period
            envelope = np.where(cycle_phase < duty_ratio, 1.0, 0.0)
            # smooth transitions (20ms ramp)
            ramp_samples = int(0.02 * self.sample_rate)
            for idx in range(1, len(envelope)):
                if envelope[idx] != envelope[idx - 1]:
                    # smooth over ramp_samples
                    start = idx
                    end = min(idx + ramp_samples, len(envelope))
                    if envelope[idx] > envelope[idx - 1]:
                        envelope[start:end] = np.linspace(0, 1, end - start)
                    else:
                        envelope[start:end] = np.linspace(1, 0, end - start)
            i_base = i_base * envelope

        # soft start (1 second ramp)
        startup = np.clip(t / 0.5, 0, 1)
        i = self._add_noise(i_base * startup)

        P, Q, S, pf = self._compute_power(t, v, i)

        return SignatureOutput(
            time=t, voltage=v, current=i,
            real_power=P, reactive_power=Q, apparent_power=S, power_factor=pf,
            appliance_type="induction_cooktop",
            appliance_name=self.name or "Induction Cooktop",
            params={
                "max_power": self.max_power, "power_setting": self.power_setting,
                "duty_cycling": use_duty_cycling, "has_pfc": use_pfc,
            },
            sample_rate=self.sample_rate, grid_freq=self.grid_freq,
        )

    @staticmethod
    def get_param_distributions() -> dict:
        return {
            "max_power": {"dist": "choice", "options": [1800, 2000, 2200],
                          "weights": [0.3, 0.5, 0.2]},
            "power_setting": {"dist": "choice",
                              "options": [200, 400, 600, 800, 1000, 1200, 1500, 2000],
                              "weights": [0.05, 0.10, 0.15, 0.20, 0.20, 0.15, 0.10, 0.05]},
            "pfc_effectiveness": {"dist": "uniform", "low": 0.80, "high": 0.95},
            "conduction_angle": {"dist": "uniform", "low": 40, "high": 70},
        }
