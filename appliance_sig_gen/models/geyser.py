"""Storage Geyser / Water Heater: 1-3kW resistive element with thermostat."""

import numpy as np
from .base import BaseAppliance, SignatureOutput


class StorageGeyser(BaseAppliance):
    """
    Indian storage water heater (geyser).
    
    Physics:
    - Heating element: pure resistive, 1500-3000W typical
    - Thermostat: bimetallic, cycles ON/OFF to maintain temperature
    - First heating cycle (cold start): long ON, 15-30 min
    - Subsequent cycles: shorter ON (5-10 min), OFF (15-30 min)
    - NTC characteristic: resistance increases ~0.04%/deg C as element heats
    - Standby: near zero (no electronics, just mechanical thermostat)
    - Common sizes: 6L (1.5kW), 10L (2kW), 15L (2kW), 25L (2.5-3kW)
    - Indian households typically run for 15-30 min before bath
    """

    def __init__(
        self,
        rated_power: float = 2000.0,
        tank_size_liters: float = 15.0,
        initial_temp: float = 25.0,      # deg C (ambient water temp)
        set_temp: float = 60.0,          # thermostat setpoint
        hysteresis: float = 5.0,         # thermostat deadband
        element_temp_coeff: float = 0.0004,
        heat_loss_rate: float = 0.5,     # deg C per minute (standby loss)
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.rated_power = rated_power
        self.tank_size = tank_size_liters
        self.initial_temp = initial_temp
        self.set_temp = set_temp
        self.hysteresis = hysteresis
        self.temp_coeff = element_temp_coeff
        self.heat_loss = heat_loss_rate

    def _simulate_thermal(self, duration: float, dt: float = 1.0):
        """
        Simulate thermostat cycling based on thermal model.
        Returns array of ON/OFF states at 1-second resolution.
        """
        n_steps = int(duration / dt)
        temp = self.initial_temp
        element_on = True  # starts heating
        states = np.zeros(n_steps)
        temps = np.zeros(n_steps)

        # specific heat: 4186 J/(kg*C), 1 liter ≈ 1 kg
        thermal_mass = self.tank_size * 4186  # J/C

        for i in range(n_steps):
            temps[i] = temp
            states[i] = 1.0 if element_on else 0.0

            if element_on:
                # heating: dT = P*dt / thermal_mass
                dT = (self.rated_power * dt) / thermal_mass
                temp += dT
                if temp >= self.set_temp:
                    element_on = False
            else:
                # cooling (standby heat loss)
                temp -= self.heat_loss * dt / 60.0
                if temp <= (self.set_temp - self.hysteresis):
                    element_on = True

        return states, temps

    def generate(self, duration: float = 600.0, **kwargs) -> SignatureOutput:
        t = self._make_time(duration)
        v = self._make_voltage(t)
        omega = 2 * np.pi * self.grid_freq

        # thermal simulation at 1-second resolution
        on_off_states, temps = self._simulate_thermal(duration, dt=1.0)

        # base resistance
        R_base = self.grid_voltage ** 2 / self.rated_power

        i = np.zeros_like(t)
        for idx in range(len(t)):
            t_sec = int(t[idx])
            t_sec = min(t_sec, len(on_off_states) - 1)

            if on_off_states[t_sec] > 0.5:
                # ON: resistive current with temp-dependent R
                element_temp = temps[t_sec] + 200  # element much hotter than water
                R = R_base * (1 + self.temp_coeff * element_temp)
                V_peak = self.grid_voltage * np.sqrt(2)
                i[idx] = (V_peak * np.sin(omega * t[idx])) / R
            else:
                # OFF: essentially zero (mechanical thermostat, no standby)
                i[idx] = 0.0

        i = self._add_noise(i)
        P, Q, S, pf = self._compute_power(t, v, i)

        return SignatureOutput(
            time=t, voltage=v, current=i,
            real_power=P, reactive_power=Q, apparent_power=S, power_factor=pf,
            appliance_type="storage_geyser",
            appliance_name=self.name or "Storage Geyser",
            params={
                "rated_power": self.rated_power, "tank_size": self.tank_size,
                "set_temp": self.set_temp, "initial_temp": self.initial_temp,
            },
            sample_rate=self.sample_rate, grid_freq=self.grid_freq,
        )

    @staticmethod
    def get_param_distributions() -> dict:
        return {
            "rated_power": {"dist": "uniform", "low": 1500, "high": 3000},
            "tank_size_liters": {"dist": "choice", "options": [6, 10, 15, 25],
                                  "weights": [0.15, 0.30, 0.35, 0.20]},
            "initial_temp": {"dist": "uniform", "low": 15, "high": 30},
            "set_temp": {"dist": "uniform", "low": 50, "high": 70},
            "hysteresis": {"dist": "uniform", "low": 3, "high": 8},
        }
