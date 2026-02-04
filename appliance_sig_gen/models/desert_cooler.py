"""Desert/Evaporative Cooler: fan motor + water pump, common across North/Central India."""

import numpy as np
from .base import BaseAppliance, SignatureOutput


class DesertCooler(BaseAppliance):
    """
    Desert cooler with blower motor + submersible water pump.
    
    Physics:
    - Main blower: single-phase induction motor, 150-250W, PF 0.55-0.70
    - Water pump: small motor, 18-40W, PF 0.45-0.60, cycles on/off
    - Pump runs ~30s ON, ~60s OFF to wet the pads
    - Total: 170-290W with periodic pump cycling superimposed
    - Speed control via regulator (resistive or triac -- modeled separately)
    - Startup: blower inrush + pump inrush staggered by ~1s
    """

    def __init__(
        self,
        blower_power: float = 185.0,      # watts
        blower_pf: float = 0.62,
        blower_inrush: float = 5.0,
        blower_startup_time: float = 1.5,
        pump_power: float = 25.0,          # watts
        pump_pf: float = 0.50,
        pump_inrush: float = 4.0,
        pump_on_duration: float = 30.0,    # seconds
        pump_off_duration: float = 60.0,   # seconds
        pump_startup_delay: float = 1.0,   # delay after blower starts
        blower_h3: float = 0.09,
        blower_h5: float = 0.05,
        pump_h3: float = 0.07,
        speed_setting: float = 1.0,        # 0.4 (low) to 1.0 (high)
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.blower_power = blower_power
        self.blower_pf = blower_pf
        self.blower_inrush = blower_inrush
        self.blower_startup = blower_startup_time
        self.pump_power = pump_power
        self.pump_pf = pump_pf
        self.pump_inrush = pump_inrush
        self.pump_on = pump_on_duration
        self.pump_off = pump_off_duration
        self.pump_delay = pump_startup_delay
        self.blower_h3 = blower_h3
        self.blower_h5 = blower_h5
        self.pump_h3 = pump_h3
        self.speed = speed_setting

    def generate(self, duration: float = 120.0, **kwargs) -> SignatureOutput:
        t = self._make_time(duration)
        v = self._make_voltage(t)
        omega = 2 * np.pi * self.grid_freq

        # --- blower motor ---
        phi_b = np.arccos(np.clip(self.blower_pf, 0, 1))
        I_blower_peak = (self.blower_power * self.speed / 
                         (self.grid_voltage * self.blower_pf)) * np.sqrt(2)
        
        tau_b = self.blower_startup / 4
        env_b = 1.0 + (self.blower_inrush - 1.0) * np.exp(-t / tau_b)
        
        i_blower = I_blower_peak * env_b * (
            np.sin(omega * t - phi_b) +
            self.blower_h3 * np.sin(3 * omega * t - 3 * phi_b) +
            self.blower_h5 * np.sin(5 * omega * t - 5 * phi_b)
        )

        # --- water pump (cycling) ---
        phi_p = np.arccos(np.clip(self.pump_pf, 0, 1))
        I_pump_peak = (self.pump_power / (self.grid_voltage * self.pump_pf)) * np.sqrt(2)
        pump_cycle = self.pump_on + self.pump_off

        i_pump = np.zeros_like(t)
        for idx in range(len(t)):
            t_adj = t[idx] - self.pump_delay
            if t_adj < 0:
                continue
            t_in_cycle = t_adj % pump_cycle
            if t_in_cycle < self.pump_on:
                # pump ON with inrush
                tau_p = 0.3
                env_p = 1.0 + (self.pump_inrush - 1.0) * np.exp(-t_in_cycle / tau_p)
                i_pump[idx] = I_pump_peak * env_p * (
                    np.sin(omega * t[idx] - phi_p) +
                    self.pump_h3 * np.sin(3 * omega * t[idx] - 3 * phi_p)
                )

        i = self._add_noise(i_blower + i_pump)
        P, Q, S, pf = self._compute_power(t, v, i)

        return SignatureOutput(
            time=t, voltage=v, current=i,
            real_power=P, reactive_power=Q, apparent_power=S, power_factor=pf,
            appliance_type="desert_cooler",
            appliance_name=self.name or "Desert Cooler",
            params={
                "blower_power": self.blower_power, "pump_power": self.pump_power,
                "speed_setting": self.speed, "pump_duty": self.pump_on / pump_cycle,
            },
            sample_rate=self.sample_rate, grid_freq=self.grid_freq,
        )

    @staticmethod
    def get_param_distributions() -> dict:
        return {
            "blower_power": {"dist": "uniform", "low": 150, "high": 280},
            "blower_pf": {"dist": "uniform", "low": 0.55, "high": 0.70},
            "pump_power": {"dist": "uniform", "low": 18, "high": 40},
            "pump_on_duration": {"dist": "uniform", "low": 20, "high": 45},
            "pump_off_duration": {"dist": "uniform", "low": 40, "high": 90},
            "speed_setting": {"dist": "uniform", "low": 0.4, "high": 1.0},
        }
