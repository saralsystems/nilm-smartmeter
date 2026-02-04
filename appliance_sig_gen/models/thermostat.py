"""Thermostat-cycling loads: refrigerators, water heaters, space heaters with thermostats."""

import numpy as np
from .base import BaseAppliance, SignatureOutput


class ThermostatCycling(BaseAppliance):
    """
    Appliance that cycles on/off based on thermostat.
    
    Physics:
    - ON period: constant load (resistive or motor)
    - OFF period: zero or standby power
    - Transition has inrush (motor type) or instant-on (resistive type)
    - Cycle period and duty cycle depend on thermal mass and setpoint
    """

    def __init__(
        self,
        rated_power: float = 150.0,       # watts (compressor for fridge)
        power_factor: float = 0.65,       # motor-type default
        on_duration: float = 15.0,        # seconds ON per cycle
        off_duration: float = 25.0,       # seconds OFF per cycle
        is_motor_type: bool = True,       # True=compressor, False=heating element
        inrush_multiplier: float = 5.0,   # only for motor type
        startup_time: float = 1.0,        # inrush decay time
        standby_power: float = 3.0,       # watts during OFF (electronics)
        third_harmonic: float = 0.06,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.rated_power = rated_power
        self.pf = power_factor
        self.on_duration = on_duration
        self.off_duration = off_duration
        self.is_motor = is_motor_type
        self.inrush_mult = inrush_multiplier
        self.startup_time = startup_time
        self.standby_power = standby_power
        self.h3 = third_harmonic

    def generate(self, duration: float = 60.0, **kwargs) -> SignatureOutput:
        t = self._make_time(duration)
        v = self._make_voltage(t)
        omega = 2 * np.pi * self.grid_freq

        cycle_period = self.on_duration + self.off_duration
        phi = np.arccos(np.clip(self.pf, 0, 1)) if self.is_motor else 0.0

        I_rated = self.rated_power / (self.grid_voltage * self.pf if self.is_motor
                                       else self.grid_voltage)
        I_peak = I_rated * np.sqrt(2)
        I_standby = self.standby_power / self.grid_voltage * np.sqrt(2)

        i = np.zeros_like(t)

        for idx in range(len(t)):
            t_in_cycle = t[idx] % cycle_period
            if t_in_cycle < self.on_duration:
                # ON state
                t_since_on = t_in_cycle

                # envelope: inrush for motor type
                if self.is_motor and t_since_on < self.startup_time * 3:
                    tau = self.startup_time / 3
                    env = 1.0 + (self.inrush_mult - 1.0) * np.exp(-t_since_on / tau)
                else:
                    env = 1.0

                fund = np.sin(omega * t[idx] - phi)
                harm = self.h3 * np.sin(3 * omega * t[idx] - 3 * phi) if self.is_motor else 0
                i[idx] = I_peak * env * (fund + harm)
            else:
                # OFF state -- standby
                i[idx] = I_standby * np.sin(omega * t[idx])

        i = self._add_noise(i)
        P, Q, S, pf = self._compute_power(t, v, i)

        return SignatureOutput(
            time=t, voltage=v, current=i,
            real_power=P, reactive_power=Q, apparent_power=S, power_factor=pf,
            appliance_type="thermostat_cycling",
            appliance_name=self.name or "Thermostat-Cycling Load",
            params={
                "rated_power": self.rated_power, "on_duration": self.on_duration,
                "off_duration": self.off_duration, "is_motor": self.is_motor,
                "duty_cycle": self.on_duration / cycle_period,
            },
            sample_rate=self.sample_rate,
            grid_freq=self.grid_freq,
        )

    @staticmethod
    def get_param_distributions() -> dict:
        return {
            "rated_power": {"dist": "uniform", "low": 80, "high": 2000},
            "power_factor": {"dist": "uniform", "low": 0.55, "high": 0.85},
            "on_duration": {"dist": "uniform", "low": 5, "high": 60},
            "off_duration": {"dist": "uniform", "low": 10, "high": 120},
            "is_motor_type": {"dist": "choice", "options": [True, False], "weights": [0.6, 0.4]},
            "inrush_multiplier": {"dist": "uniform", "low": 3.0, "high": 7.0},
            "startup_time": {"dist": "uniform", "low": 0.3, "high": 2.0},
            "standby_power": {"dist": "uniform", "low": 0.5, "high": 10.0},
        }
