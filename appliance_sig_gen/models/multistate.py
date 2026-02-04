"""Multi-state appliances: washing machines, dishwashers, dryers."""

import numpy as np
from .base import BaseAppliance, SignatureOutput


class MultiStateAppliance(BaseAppliance):
    """
    Appliance with a sequence of distinct operational states.
    
    Example: Washing machine
    - Fill (solenoid valve): ~50W, PF ~0.5
    - Wash (motor slow): ~300W, PF ~0.65
    - Drain (pump): ~100W, PF ~0.60
    - Spin (motor fast): ~500W, PF ~0.70
    - Idle between states: ~5W
    
    Each state has its own power, PF, harmonic profile, and duration.
    """

    def __init__(
        self,
        states: list[dict] = None,
        transition_time: float = 0.5,  # seconds to ramp between states
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.transition_time = transition_time

        # default: washing machine cycle
        if states is None:
            self.states = [
                {"name": "fill", "power": 50, "pf": 0.50, "duration": 8, "h3": 0.02, "inrush": 2.0},
                {"name": "wash", "power": 300, "pf": 0.65, "duration": 15, "h3": 0.08, "inrush": 4.0},
                {"name": "idle1", "power": 5, "pf": 0.40, "duration": 3, "h3": 0.01, "inrush": 1.0},
                {"name": "drain", "power": 100, "pf": 0.60, "duration": 5, "h3": 0.05, "inrush": 3.0},
                {"name": "spin", "power": 500, "pf": 0.70, "duration": 12, "h3": 0.10, "inrush": 5.0},
                {"name": "idle2", "power": 5, "pf": 0.40, "duration": 2, "h3": 0.01, "inrush": 1.0},
            ]
        else:
            self.states = states

    def generate(self, duration: float = None, **kwargs) -> SignatureOutput:
        # total duration from states if not specified
        if duration is None:
            duration = sum(s["duration"] for s in self.states) + 2.0

        t = self._make_time(duration)
        v = self._make_voltage(t)
        omega = 2 * np.pi * self.grid_freq
        i = np.zeros_like(t)

        # build state timeline
        state_boundaries = []
        cum_time = 0.0
        for s in self.states:
            state_boundaries.append((cum_time, cum_time + s["duration"], s))
            cum_time += s["duration"]

        for idx in range(len(t)):
            current_t = t[idx]

            # find current state
            state = self.states[-1]  # default last
            time_in_state = 0.0
            for start, end, s in state_boundaries:
                if start <= current_t < end:
                    state = s
                    time_in_state = current_t - start
                    break
            else:
                if current_t >= cum_time:
                    # after all states, idle
                    state = {"power": 5, "pf": 0.40, "h3": 0.01, "inrush": 1.0}
                    time_in_state = current_t - cum_time

            power = state["power"]
            pf = state["pf"]
            h3 = state.get("h3", 0.0)
            inrush = state.get("inrush", 1.0)

            phi = np.arccos(np.clip(pf, 0, 1))
            I_peak = (power / (self.grid_voltage * pf)) * np.sqrt(2) if pf > 0 else 0

            # inrush at state transition
            if time_in_state < self.transition_time * 3:
                tau = self.transition_time / 2
                env = 1.0 + (inrush - 1.0) * np.exp(-time_in_state / tau)
            else:
                env = 1.0

            fund = np.sin(omega * t[idx] - phi)
            harm = h3 * np.sin(3 * omega * t[idx] - 3 * phi)
            i[idx] = I_peak * env * (fund + harm)

        i = self._add_noise(i)
        P, Q, S, pf_arr = self._compute_power(t, v, i)

        return SignatureOutput(
            time=t, voltage=v, current=i,
            real_power=P, reactive_power=Q, apparent_power=S, power_factor=pf_arr,
            appliance_type="multi_state",
            appliance_name=self.name or "Multi-State Appliance",
            params={"states": [s["name"] for s in self.states],
                    "n_states": len(self.states)},
            sample_rate=self.sample_rate,
            grid_freq=self.grid_freq,
        )

    @staticmethod
    def get_param_distributions() -> dict:
        """Return distributions for randomly generating state parameters."""
        return {
            "n_states": {"dist": "randint", "low": 3, "high": 8},
            "state_power": {"dist": "uniform", "low": 5, "high": 2000},
            "state_pf": {"dist": "uniform", "low": 0.40, "high": 0.90},
            "state_duration": {"dist": "uniform", "low": 2, "high": 30},
            "state_h3": {"dist": "uniform", "low": 0.01, "high": 0.15},
            "state_inrush": {"dist": "uniform", "low": 1.0, "high": 6.0},
            "transition_time": {"dist": "uniform", "low": 0.2, "high": 1.0},
        }
