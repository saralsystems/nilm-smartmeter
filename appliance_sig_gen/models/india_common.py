"""Additional India-specific appliance models."""

import numpy as np
from .base import BaseAppliance, SignatureOutput


class ImmersionRod(BaseAppliance):
    """
    Immersion rod water heater: cheap, high-power, pure resistive.
    
    Physics:
    - Bare heating element dipped in water bucket
    - 1000-1500W, near-unity PF
    - No thermostat -- manual ON/OFF
    - Instant full power, slight NTC as element heats
    - Typical duration: 10-20 minutes
    - Very common in lower-income Indian households
    """

    def __init__(
        self,
        rated_power: float = 1000.0,
        temp_coeff: float = 0.0003,
        warmup_time: float = 3.0,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.rated_power = rated_power
        self.temp_coeff = temp_coeff
        self.warmup_time = warmup_time

    def generate(self, duration: float = 600.0, **kwargs) -> SignatureOutput:
        t = self._make_time(duration)
        v = self._make_voltage(t)
        omega = 2 * np.pi * self.grid_freq

        R_base = self.grid_voltage ** 2 / self.rated_power
        temp_rise = 150 * (1 - np.exp(-t / (self.warmup_time * 2)))
        R_t = R_base * (1 + self.temp_coeff * temp_rise)

        V_peak = self.grid_voltage * np.sqrt(2)
        i = self._add_noise(V_peak * np.sin(omega * t) / R_t)

        P, Q, S, pf = self._compute_power(t, v, i)
        return SignatureOutput(
            time=t, voltage=v, current=i,
            real_power=P, reactive_power=Q, apparent_power=S, power_factor=pf,
            appliance_type="immersion_rod",
            appliance_name=self.name or "Immersion Rod",
            params={"rated_power": self.rated_power},
            sample_rate=self.sample_rate, grid_freq=self.grid_freq,
        )

    @staticmethod
    def get_param_distributions() -> dict:
        return {
            "rated_power": {"dist": "choice", "options": [1000, 1500],
                            "weights": [0.6, 0.4]},
        }


class ROPurifier(BaseAppliance):
    """
    RO Water Purifier: small pump + UV lamp + electronics.
    
    Physics:
    - RO booster pump: 24V DC via SMPS, 25-40W, PF ~0.55
    - UV lamp: small SMPS driver, 11-16W
    - Control electronics: 3-5W standby
    - Pump runs in bursts: ON when tap opened, continues 30-60s after
    - Distinctive: small SMPS signature with periodic pump cycling
    """

    def __init__(
        self,
        pump_power: float = 35.0,
        uv_power: float = 11.0,
        standby_power: float = 3.0,
        pump_pf: float = 0.55,
        conduction_angle: float = 50.0,
        pump_on_duration: float = 45.0,
        pump_off_duration: float = 120.0,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.pump_power = pump_power
        self.uv_power = uv_power
        self.standby_power = standby_power
        self.pump_pf = pump_pf
        self.cond_angle = conduction_angle
        self.pump_on = pump_on_duration
        self.pump_off = pump_off_duration

    def generate(self, duration: float = 300.0, **kwargs) -> SignatureOutput:
        t = self._make_time(duration)
        v = self._make_voltage(t)
        omega = 2 * np.pi * self.grid_freq

        # SMPS rectifier shape
        theta_rad = np.radians(self.cond_angle / 2)
        threshold = np.cos(theta_rad)
        phase = (omega * t) % (2 * np.pi)
        rect_sin = np.abs(np.sin(phase))
        i_shape = np.where(
            rect_sin > threshold,
            (rect_sin - threshold) / (1.0 - threshold),
            0.0
        ) * np.sign(np.sin(phase))

        # pump cycling
        cycle = self.pump_on + self.pump_off
        i = np.zeros_like(t)
        for idx in range(len(t)):
            t_in_cycle = t[idx] % cycle
            if t_in_cycle < self.pump_on:
                total_power = self.pump_power + self.uv_power + self.standby_power
            else:
                total_power = self.standby_power

            i_rms_target = total_power / self.grid_voltage
            # scale shape
            shape_rms = np.sqrt(np.mean(i_shape ** 2)) if np.mean(i_shape ** 2) > 0 else 1
            i[idx] = i_shape[idx] * (i_rms_target / shape_rms)

        i = self._add_noise(i)
        P, Q, S, pf = self._compute_power(t, v, i)

        return SignatureOutput(
            time=t, voltage=v, current=i,
            real_power=P, reactive_power=Q, apparent_power=S, power_factor=pf,
            appliance_type="ro_purifier",
            appliance_name=self.name or "RO Water Purifier",
            params={"pump_power": self.pump_power, "uv_power": self.uv_power},
            sample_rate=self.sample_rate, grid_freq=self.grid_freq,
        )

    @staticmethod
    def get_param_distributions() -> dict:
        return {
            "pump_power": {"dist": "uniform", "low": 24, "high": 48},
            "uv_power": {"dist": "choice", "options": [11, 16], "weights": [0.7, 0.3]},
            "pump_on_duration": {"dist": "uniform", "low": 20, "high": 90},
            "pump_off_duration": {"dist": "uniform", "low": 60, "high": 300},
        }


class SetTopBox(BaseAppliance):
    """
    DTH/Cable Set-Top Box: always-on small SMPS.
    
    Physics:
    - Small SMPS, 15-30W
    - Always ON (even in standby: 10-15W)
    - Constant power baseline -- contributes to household phantom load
    - Distinctive narrow conduction angle SMPS signature
    """

    def __init__(
        self,
        active_power: float = 22.0,
        standby_power: float = 12.0,
        conduction_angle: float = 45.0,
        is_active: bool = True,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.active_power = active_power
        self.standby_power = standby_power
        self.cond_angle = conduction_angle
        self.is_active = is_active

    def generate(self, duration: float = 10.0, **kwargs) -> SignatureOutput:
        t = self._make_time(duration)
        v = self._make_voltage(t)
        omega = 2 * np.pi * self.grid_freq

        power = self.active_power if self.is_active else self.standby_power

        theta_rad = np.radians(self.cond_angle / 2)
        threshold = np.cos(theta_rad)
        phase = (omega * t) % (2 * np.pi)
        rect_sin = np.abs(np.sin(phase))

        i_shape = np.where(
            rect_sin > threshold,
            (rect_sin - threshold) / (1.0 - threshold),
            0.0
        ) * np.sign(np.sin(phase))

        i_rms_norm = np.sqrt(np.mean(i_shape ** 2))
        if i_rms_norm > 0:
            i = i_shape * (power / self.grid_voltage) / i_rms_norm
        else:
            i = i_shape

        i = self._add_noise(i)
        P, Q, S, pf = self._compute_power(t, v, i)

        return SignatureOutput(
            time=t, voltage=v, current=i,
            real_power=P, reactive_power=Q, apparent_power=S, power_factor=pf,
            appliance_type="set_top_box",
            appliance_name=self.name or "Set-Top Box",
            params={"active_power": self.active_power, "standby_power": self.standby_power},
            sample_rate=self.sample_rate, grid_freq=self.grid_freq,
        )

    @staticmethod
    def get_param_distributions() -> dict:
        return {
            "active_power": {"dist": "uniform", "low": 15, "high": 30},
            "standby_power": {"dist": "uniform", "low": 8, "high": 15},
            "conduction_angle": {"dist": "uniform", "low": 35, "high": 55},
        }


class TubeLight(BaseAppliance):
    """
    Fluorescent tube light with electronic ballast.
    
    Physics:
    - Electronic ballast: SMPS-like front end (rectifier + cap)
    - After ignition: relatively constant power
    - Ignition transient: brief high-voltage pulse, current spike
    - Common in India: 36W T8, 28W T5, or 20W T8
    - Electronic ballast has PFC in better models
    - Cheap ballasts: very distorted current, high THD (>100%)
    - Being replaced by LED tubes but still very prevalent
    """

    def __init__(
        self,
        rated_power: float = 36.0,
        ballast_loss: float = 8.0,         # watts lost in ballast
        conduction_angle: float = 50.0,
        has_pfc: bool = False,
        pfc_effectiveness: float = 0.85,
        ignition_time: float = 0.5,        # seconds to strike arc
        ignition_power_mult: float = 2.0,  # power during ignition
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.rated_power = rated_power
        self.ballast_loss = ballast_loss
        self.cond_angle = conduction_angle
        self.has_pfc = has_pfc
        self.pfc_eff = pfc_effectiveness
        self.ignition_time = ignition_time
        self.ignition_mult = ignition_power_mult

    def generate(self, duration: float = 10.0, **kwargs) -> SignatureOutput:
        t = self._make_time(duration)
        v = self._make_voltage(t)
        omega = 2 * np.pi * self.grid_freq

        total_power = self.rated_power + self.ballast_loss

        # ignition envelope
        ignition_env = np.where(
            t < self.ignition_time,
            self.ignition_mult * (1 - t / self.ignition_time) + 1.0,
            1.0
        )

        theta_rad = np.radians(self.cond_angle / 2)
        threshold = np.cos(theta_rad)
        phase = (omega * t) % (2 * np.pi)
        rect_sin = np.abs(np.sin(phase))

        i_rect = np.where(
            rect_sin > threshold,
            (rect_sin - threshold) / (1.0 - threshold),
            0.0
        ) * np.sign(np.sin(phase))

        if self.has_pfc:
            i_sin = np.sin(omega * t)
            i_base = self.pfc_eff * i_sin + (1 - self.pfc_eff) * i_rect
        else:
            i_base = i_rect

        i_rms_norm = np.sqrt(np.mean(i_base ** 2))
        if i_rms_norm > 0:
            i = i_base * ignition_env * (total_power / self.grid_voltage) / i_rms_norm
        else:
            i = i_base

        i = self._add_noise(i)
        P, Q, S, pf = self._compute_power(t, v, i)

        return SignatureOutput(
            time=t, voltage=v, current=i,
            real_power=P, reactive_power=Q, apparent_power=S, power_factor=pf,
            appliance_type="tube_light",
            appliance_name=self.name or "Tube Light",
            params={"rated_power": self.rated_power, "has_pfc": self.has_pfc},
            sample_rate=self.sample_rate, grid_freq=self.grid_freq,
        )

    @staticmethod
    def get_param_distributions() -> dict:
        return {
            "rated_power": {"dist": "choice", "options": [20, 28, 36],
                            "weights": [0.25, 0.35, 0.40]},
            "ballast_loss": {"dist": "uniform", "low": 4, "high": 12},
            "conduction_angle": {"dist": "uniform", "low": 35, "high": 65},
            "has_pfc": {"dist": "choice", "options": [True, False],
                        "weights": [0.2, 0.8]},
        }


class BLDCFan(BaseAppliance):
    """
    BLDC (Brushless DC) Ceiling Fan: energy-efficient, gaining market share.
    
    Physics:
    - SMPS front end (rectifier + PFC + DC bus)
    - BLDC motor driven by electronic commutation
    - 28-35W at full speed vs 75W for conventional fan
    - Current waveform: SMPS-like but with PFC (better models)
    - Remote-controlled speed: electronic, not triac
    - Smooth speed transitions (no chopping artifacts)
    - Brands: Atomberg, Crompton Energion, Havells 5-star
    """

    def __init__(
        self,
        rated_power: float = 32.0,
        power_factor: float = 0.90,        # good PFC
        speed_setting: float = 1.0,        # 0.3 to 1.0
        min_power: float = 8.0,            # watts at lowest speed
        conduction_angle: float = 75.0,
        pfc_effectiveness: float = 0.90,
        startup_ramp: float = 2.0,         # soft electronic start
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.rated_power = rated_power
        self.pf = power_factor
        self.speed = speed_setting
        self.min_power = min_power
        self.cond_angle = conduction_angle
        self.pfc_eff = pfc_effectiveness
        self.startup_ramp = startup_ramp

    def generate(self, duration: float = 10.0, **kwargs) -> SignatureOutput:
        t = self._make_time(duration)
        v = self._make_voltage(t)
        omega = 2 * np.pi * self.grid_freq

        # power varies with speed (approximately cubic for fan: P ∝ n^3)
        power = self.min_power + (self.rated_power - self.min_power) * (self.speed ** 3)

        # soft electronic startup
        ramp = np.clip(t / self.startup_ramp, 0, 1)
        power_profile = power * ramp

        # SMPS with PFC
        theta_rad = np.radians(self.cond_angle / 2)
        threshold = np.cos(theta_rad)
        phase = (omega * t) % (2 * np.pi)
        rect_sin = np.abs(np.sin(phase))

        i_rect = np.where(
            rect_sin > threshold,
            (rect_sin - threshold) / (1.0 - threshold),
            0.0
        ) * np.sign(np.sin(phase))

        i_sin = np.sin(omega * t)
        i_base = self.pfc_eff * i_sin + (1 - self.pfc_eff) * i_rect

        i_rms_norm = np.sqrt(np.mean(i_base ** 2))
        if i_rms_norm > 0:
            # modulate amplitude with power profile
            i = np.zeros_like(t)
            # per-sample scaling
            for idx in range(len(t)):
                i[idx] = i_base[idx] * (power_profile[idx] / self.grid_voltage) / i_rms_norm
        else:
            i = i_base

        i = self._add_noise(i)
        P, Q, S, pf = self._compute_power(t, v, i)

        return SignatureOutput(
            time=t, voltage=v, current=i,
            real_power=P, reactive_power=Q, apparent_power=S, power_factor=pf,
            appliance_type="bldc_fan",
            appliance_name=self.name or "BLDC Ceiling Fan",
            params={"rated_power": self.rated_power, "speed": self.speed,
                    "actual_power": power},
            sample_rate=self.sample_rate, grid_freq=self.grid_freq,
        )

    @staticmethod
    def get_param_distributions() -> dict:
        return {
            "rated_power": {"dist": "uniform", "low": 28, "high": 38},
            "speed_setting": {"dist": "uniform", "low": 0.3, "high": 1.0},
            "min_power": {"dist": "uniform", "low": 5, "high": 12},
            "pfc_effectiveness": {"dist": "uniform", "low": 0.82, "high": 0.95},
        }
