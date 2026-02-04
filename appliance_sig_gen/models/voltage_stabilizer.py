"""Voltage Stabilizer: relay-switched autotransformer, ubiquitous in India."""

import numpy as np
from .base import BaseAppliance, SignatureOutput


class VoltageStabilizer(BaseAppliance):
    """
    Relay-type servo/relay voltage stabilizer.
    
    Physics:
    - Autotransformer with relay-switched taps
    - No power consumption when output ≈ input (just core losses ~5-15W)
    - When correcting: draws additional reactive power from tap switching
    - Relay switching creates brief transients (5-20ms interruption)
    - Servo-type: motor drives variac, continuous but slow correction
    - Common ratings: 1kVA (AC), 3kVA (fridge+TV), 5kVA (whole house)
    
    The stabilizer itself doesn't consume much, but its relay transients
    and transformer magnetizing current create a distinctive signature
    that's visible in high-res data. At 15-min resolution, it's essentially
    invisible -- its value in the signature library is for higher-res NILM.
    
    This model captures the stabilizer + its connected load.
    """

    def __init__(
        self,
        core_loss: float = 10.0,          # watts (no-load transformer loss)
        connected_load: float = 1500.0,   # watts of downstream load
        connected_load_pf: float = 0.80,
        correction_range: float = 15.0,   # % voltage correction
        relay_switch_interval: float = 5.0,  # seconds between corrections
        relay_transient_duration: float = 0.015,  # 15ms
        magnetizing_current_pct: float = 3.0,  # % of rated as magnetizing current
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.core_loss = core_loss
        self.load_power = connected_load
        self.load_pf = connected_load_pf
        self.correction_range = correction_range
        self.switch_interval = relay_switch_interval
        self.transient_dur = relay_transient_duration
        self.mag_current_pct = magnetizing_current_pct

    def generate(self, duration: float = 30.0, **kwargs) -> SignatureOutput:
        t = self._make_time(duration)
        v = self._make_voltage(t)
        omega = 2 * np.pi * self.grid_freq

        # simulate input voltage fluctuation (typical Indian grid: ±10-15%)
        v_fluct_period = 8.0  # slow grid voltage variation
        v_correction = (self.correction_range / 100) * np.sin(2 * np.pi * t / v_fluct_period)

        # connected load current
        phi = np.arccos(np.clip(self.load_pf, 0, 1))
        I_load_peak = (self.load_power / (self.grid_voltage * self.load_pf)) * np.sqrt(2)
        i_load = I_load_peak * np.sin(omega * t - phi)

        # transformer magnetizing current (90 degrees lagging, with saturation harmonics)
        I_mag = (self.mag_current_pct / 100) * I_load_peak
        i_mag = I_mag * (np.sin(omega * t - np.pi / 2) +
                         0.3 * np.sin(3 * omega * t - 3 * np.pi / 2))

        # core loss component (in phase with voltage)
        I_core = self.core_loss / self.grid_voltage * np.sqrt(2)
        i_core = I_core * np.sin(omega * t)

        # relay switching transients
        i_transient = np.zeros_like(t)
        switch_times = np.arange(self.switch_interval, duration, self.switch_interval)
        # add randomness to switch timing
        switch_times += self.rng.normal(0, 0.5, len(switch_times))

        for st in switch_times:
            mask = (t >= st) & (t < st + self.transient_dur)
            # brief current spike during relay contact bounce
            spike_mag = 3.0 * I_load_peak
            t_local = t[mask] - st
            i_transient[mask] = spike_mag * np.exp(-t_local / 0.003) * \
                                np.sin(omega * t[mask])

        i = self._add_noise(i_load + i_mag + i_core + i_transient)
        P, Q, S, pf = self._compute_power(t, v, i)

        return SignatureOutput(
            time=t, voltage=v, current=i,
            real_power=P, reactive_power=Q, apparent_power=S, power_factor=pf,
            appliance_type="voltage_stabilizer",
            appliance_name=self.name or "Voltage Stabilizer",
            params={
                "core_loss": self.core_loss, "connected_load": self.load_power,
                "correction_range": self.correction_range,
            },
            sample_rate=self.sample_rate, grid_freq=self.grid_freq,
        )

    @staticmethod
    def get_param_distributions() -> dict:
        return {
            "core_loss": {"dist": "uniform", "low": 5, "high": 20},
            "connected_load": {"dist": "uniform", "low": 500, "high": 3000},
            "connected_load_pf": {"dist": "uniform", "low": 0.65, "high": 0.95},
            "relay_switch_interval": {"dist": "uniform", "low": 3, "high": 15},
            "magnetizing_current_pct": {"dist": "uniform", "low": 2, "high": 5},
        }
