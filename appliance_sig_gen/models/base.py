"""Base class for all appliance electrical signature models."""

import numpy as np
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class SignatureOutput:
    """Container for generated electrical signature data."""
    time: np.ndarray           # seconds
    voltage: np.ndarray        # volts (instantaneous)
    current: np.ndarray        # amps (instantaneous)
    real_power: np.ndarray     # watts (cycle-averaged)
    reactive_power: np.ndarray # VAR (cycle-averaged)
    apparent_power: np.ndarray # VA (cycle-averaged)
    power_factor: np.ndarray   # dimensionless
    appliance_type: str = ""
    appliance_name: str = ""
    params: dict = field(default_factory=dict)
    sample_rate: float = 1000.0  # Hz
    grid_freq: float = 50.0      # Hz

    @property
    def rms_current(self) -> np.ndarray:
        """Compute per-cycle RMS current."""
        samples_per_cycle = int(self.sample_rate / self.grid_freq)
        n_full_cycles = len(self.current) // samples_per_cycle
        rms = np.zeros(n_full_cycles)
        for i in range(n_full_cycles):
            start = i * samples_per_cycle
            end = start + samples_per_cycle
            rms[i] = np.sqrt(np.mean(self.current[start:end] ** 2))
        return rms

    @property
    def harmonics(self) -> dict:
        """Compute current harmonics from a steady-state window."""
        samples_per_cycle = int(self.sample_rate / self.grid_freq)
        # take middle 10 cycles for steady-state
        mid = len(self.current) // 2
        n_samples = 10 * samples_per_cycle
        start = max(0, mid - n_samples // 2)
        end = start + n_samples
        segment = self.current[start:end]

        fft = np.fft.rfft(segment)
        freqs = np.fft.rfftfreq(len(segment), 1.0 / self.sample_rate)

        # find fundamental index
        fund_idx = np.argmin(np.abs(freqs - self.grid_freq))
        fund_mag = np.abs(fft[fund_idx])

        harmonics = {}
        for h in range(1, 21):
            h_idx = np.argmin(np.abs(freqs - h * self.grid_freq))
            mag = np.abs(fft[h_idx])
            harmonics[h] = {
                "magnitude": float(mag),
                "percent_of_fundamental": float(mag / fund_mag * 100) if fund_mag > 0 else 0.0,
                "frequency": float(h * self.grid_freq),
            }
        return harmonics

    def to_dict(self) -> dict:
        return {
            "time": self.time.tolist(),
            "voltage": self.voltage.tolist(),
            "current": self.current.tolist(),
            "real_power": self.real_power.tolist(),
            "reactive_power": self.reactive_power.tolist(),
            "apparent_power": self.apparent_power.tolist(),
            "power_factor": self.power_factor.tolist(),
            "appliance_type": self.appliance_type,
            "appliance_name": self.appliance_name,
            "params": self.params,
            "sample_rate": self.sample_rate,
            "grid_freq": self.grid_freq,
        }

    def to_csv(self, path: str):
        import csv
        with open(path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["time_s", "voltage_V", "current_A", "real_power_W",
                             "reactive_power_VAR", "apparent_power_VA", "power_factor"])
            # cycle-averaged quantities need upsampling or we write per-sample for v/i
            for i in range(len(self.time)):
                cycle_idx = min(i * len(self.real_power) // len(self.time), len(self.real_power) - 1)
                writer.writerow([
                    f"{self.time[i]:.6f}",
                    f"{self.voltage[i]:.4f}",
                    f"{self.current[i]:.6f}",
                    f"{self.real_power[cycle_idx]:.4f}",
                    f"{self.reactive_power[cycle_idx]:.4f}",
                    f"{self.apparent_power[cycle_idx]:.4f}",
                    f"{self.power_factor[cycle_idx]:.4f}",
                ])


class BaseAppliance(ABC):
    """Abstract base for appliance signature models."""

    def __init__(
        self,
        name: str = "",
        grid_voltage: float = 230.0,  # RMS volts (India default)
        grid_freq: float = 50.0,      # Hz
        sample_rate: float = 1000.0,  # Hz
        noise_std: float = 0.01,      # fractional noise on current
        seed: Optional[int] = None,
    ):
        self.name = name
        self.grid_voltage = grid_voltage
        self.grid_freq = grid_freq
        self.sample_rate = sample_rate
        self.noise_std = noise_std
        self.rng = np.random.default_rng(seed)

    def _make_time(self, duration: float) -> np.ndarray:
        return np.arange(0, duration, 1.0 / self.sample_rate)

    def _make_voltage(self, t: np.ndarray) -> np.ndarray:
        """Grid voltage with slight realistic distortion."""
        v_peak = self.grid_voltage * np.sqrt(2)
        omega = 2 * np.pi * self.grid_freq
        # add ~2% 3rd harmonic (typical grid distortion)
        v = v_peak * (np.sin(omega * t) + 0.02 * np.sin(3 * omega * t))
        return v

    def _add_noise(self, signal: np.ndarray) -> np.ndarray:
        peak = np.max(np.abs(signal)) if np.max(np.abs(signal)) > 0 else 1.0
        noise = self.rng.normal(0, self.noise_std * peak, len(signal))
        return signal + noise

    def _compute_power(self, t: np.ndarray, v: np.ndarray, i: np.ndarray):
        """Compute per-cycle power quantities."""
        samples_per_cycle = int(self.sample_rate / self.grid_freq)
        n_cycles = len(t) // samples_per_cycle

        P = np.zeros(n_cycles)
        Q = np.zeros(n_cycles)
        S = np.zeros(n_cycles)
        pf = np.zeros(n_cycles)

        for c in range(n_cycles):
            s = c * samples_per_cycle
            e = s + samples_per_cycle
            v_cyc = v[s:e]
            i_cyc = i[s:e]

            P[c] = np.mean(v_cyc * i_cyc)
            v_rms = np.sqrt(np.mean(v_cyc ** 2))
            i_rms = np.sqrt(np.mean(i_cyc ** 2))
            S[c] = v_rms * i_rms
            Q[c] = np.sqrt(max(S[c] ** 2 - P[c] ** 2, 0))
            pf[c] = P[c] / S[c] if S[c] > 0 else 0.0

        return P, Q, S, pf

    @abstractmethod
    def generate(self, duration: float = 10.0, **kwargs) -> SignatureOutput:
        """Generate signature for given duration (seconds)."""
        ...

    @abstractmethod
    def get_param_distributions(self) -> dict:
        """Return parameter distributions for Monte Carlo sampling."""
        ...
