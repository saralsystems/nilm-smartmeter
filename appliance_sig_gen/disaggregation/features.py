"""
Feature extraction for NILM disaggregation from 15-minute power data.

Features designed for low-resolution (15-min) smart meter data where
transient signatures are invisible. Focus on:
- Power levels and changes
- Temporal patterns (time-of-day, day-of-week)
- Rolling statistics for pattern detection
- Change-point indicators for event detection
"""

from dataclasses import dataclass, field
from typing import Optional
import numpy as np


@dataclass
class FeatureConfig:
    """Configuration for feature extraction."""

    # Rolling window sizes (in number of intervals)
    rolling_windows: tuple[int, ...] = (4, 8, 24)  # 1hr, 2hr, 6hr at 15-min

    # Whether to include temporal features
    include_time_features: bool = True

    # Whether to include rolling statistics
    include_rolling_stats: bool = True

    # Whether to include change-point features
    include_change_features: bool = True

    # Whether to include seasonal/contextual features
    include_contextual: bool = True

    # Resolution in minutes (for time encoding)
    resolution_min: int = 15

    # Power normalization (typical household max)
    power_norm_w: float = 5000.0


@dataclass
class ExtractedFeatures:
    """Container for extracted features."""

    # Core features matrix: shape (n_timesteps, n_features)
    X: np.ndarray

    # Feature names for interpretability
    feature_names: list[str]

    # Original power values (for reference)
    power_w: np.ndarray

    # Time axis in minutes
    time_minutes: np.ndarray

    # Metadata
    n_timesteps: int
    n_features: int
    config: FeatureConfig

    def __post_init__(self):
        self.n_timesteps, self.n_features = self.X.shape


class FeatureExtractor:
    """
    Extract features from 15-minute aggregate power data for FHMM disaggregation.

    Features extracted:
    1. Power features: normalized power, delta power, power²
    2. Temporal features: time-of-day (sin/cos), day-of-week one-hot
    3. Rolling statistics: mean, std, min, max over multiple windows
    4. Change-point features: absolute change, change direction, step magnitude
    5. Contextual features: season encoding, archetype hints
    """

    def __init__(self, config: Optional[FeatureConfig] = None):
        self.config = config or FeatureConfig()

    def extract(
        self,
        power_w: np.ndarray,
        time_minutes: Optional[np.ndarray] = None,
        season: Optional[str] = None,
        archetype: Optional[str] = None,
        start_day: int = 0,  # 0=Monday
    ) -> ExtractedFeatures:
        """
        Extract features from aggregate power time series.

        Args:
            power_w: Aggregate power in watts, shape (n_timesteps,)
            time_minutes: Time axis in minutes from start. If None, generated.
            season: "summer", "winter", or "monsoon" for seasonal features
            archetype: Household archetype key for contextual priors
            start_day: Starting day of week (0=Monday)

        Returns:
            ExtractedFeatures with feature matrix and metadata
        """
        n_timesteps = len(power_w)

        # Generate time axis if not provided
        if time_minutes is None:
            time_minutes = np.arange(n_timesteps) * self.config.resolution_min

        features = []
        feature_names = []

        # 1. Power features
        power_feats, power_names = self._extract_power_features(power_w)
        features.append(power_feats)
        feature_names.extend(power_names)

        # 2. Temporal features
        if self.config.include_time_features:
            time_feats, time_names = self._extract_temporal_features(
                time_minutes, start_day
            )
            features.append(time_feats)
            feature_names.extend(time_names)

        # 3. Rolling statistics
        if self.config.include_rolling_stats:
            roll_feats, roll_names = self._extract_rolling_features(power_w)
            features.append(roll_feats)
            feature_names.extend(roll_names)

        # 4. Change-point features
        if self.config.include_change_features:
            change_feats, change_names = self._extract_change_features(power_w)
            features.append(change_feats)
            feature_names.extend(change_names)

        # 5. Contextual features
        if self.config.include_contextual:
            ctx_feats, ctx_names = self._extract_contextual_features(
                n_timesteps, season, archetype
            )
            features.append(ctx_feats)
            feature_names.extend(ctx_names)

        # Combine all features
        X = np.hstack(features)

        return ExtractedFeatures(
            X=X,
            feature_names=feature_names,
            power_w=power_w,
            time_minutes=time_minutes,
            n_timesteps=n_timesteps,
            n_features=len(feature_names),
            config=self.config,
        )

    def _extract_power_features(
        self, power_w: np.ndarray
    ) -> tuple[np.ndarray, list[str]]:
        """Extract power-based features."""
        n = len(power_w)
        norm = self.config.power_norm_w

        # Normalized power
        power_norm = power_w / norm

        # Delta power (change from previous interval)
        delta_power = np.zeros(n)
        delta_power[1:] = power_w[1:] - power_w[:-1]
        delta_power_norm = delta_power / norm

        # Power squared (emphasizes high-power appliances)
        power_sq_norm = (power_w / norm) ** 2

        # Log power (compresses dynamic range)
        log_power = np.log1p(power_w) / np.log1p(norm)

        features = np.column_stack([
            power_norm,
            delta_power_norm,
            power_sq_norm,
            log_power,
        ])

        names = ["power_norm", "delta_power_norm", "power_sq_norm", "log_power"]

        return features, names

    def _extract_temporal_features(
        self,
        time_minutes: np.ndarray,
        start_day: int,
    ) -> tuple[np.ndarray, list[str]]:
        """Extract time-based features."""
        n = len(time_minutes)

        # Time of day in minutes (0-1440)
        time_of_day = time_minutes % 1440

        # Sinusoidal encoding for 24-hour cycle
        tod_radians = 2 * np.pi * time_of_day / 1440
        tod_sin = np.sin(tod_radians)
        tod_cos = np.cos(tod_radians)

        # 12-hour cycle (captures AM/PM patterns)
        tod_sin_12h = np.sin(2 * tod_radians)
        tod_cos_12h = np.cos(2 * tod_radians)

        # Day of week (0=Monday to 6=Sunday)
        day_of_week = ((time_minutes // 1440).astype(int) + start_day) % 7

        # One-hot encoding for day of week
        dow_onehot = np.zeros((n, 7))
        for i in range(n):
            dow_onehot[i, day_of_week[i]] = 1.0

        # Weekend indicator
        is_weekend = ((day_of_week == 5) | (day_of_week == 6)).astype(float)

        # Hour of day (0-23) one-hot for peak periods
        hour_of_day = (time_of_day / 60).astype(int)
        is_morning_peak = ((hour_of_day >= 6) & (hour_of_day < 10)).astype(float)
        is_evening_peak = ((hour_of_day >= 18) & (hour_of_day < 22)).astype(float)
        is_night = ((hour_of_day >= 22) | (hour_of_day < 6)).astype(float)

        features = np.column_stack([
            tod_sin,
            tod_cos,
            tod_sin_12h,
            tod_cos_12h,
            dow_onehot,
            is_weekend.reshape(-1, 1),
            is_morning_peak.reshape(-1, 1),
            is_evening_peak.reshape(-1, 1),
            is_night.reshape(-1, 1),
        ])

        names = [
            "tod_sin", "tod_cos", "tod_sin_12h", "tod_cos_12h",
            "dow_mon", "dow_tue", "dow_wed", "dow_thu", "dow_fri", "dow_sat", "dow_sun",
            "is_weekend", "is_morning_peak", "is_evening_peak", "is_night",
        ]

        return features, names

    def _extract_rolling_features(
        self, power_w: np.ndarray
    ) -> tuple[np.ndarray, list[str]]:
        """Extract rolling statistics over multiple windows."""
        n = len(power_w)
        norm = self.config.power_norm_w

        all_features = []
        all_names = []

        for window in self.config.rolling_windows:
            # Rolling mean
            roll_mean = self._rolling_stat(power_w, window, np.mean) / norm

            # Rolling std
            roll_std = self._rolling_stat(power_w, window, np.std) / norm

            # Rolling min
            roll_min = self._rolling_stat(power_w, window, np.min) / norm

            # Rolling max
            roll_max = self._rolling_stat(power_w, window, np.max) / norm

            # Rolling range (max - min)
            roll_range = roll_max - roll_min

            all_features.extend([roll_mean, roll_std, roll_min, roll_max, roll_range])
            all_names.extend([
                f"roll_mean_{window}", f"roll_std_{window}",
                f"roll_min_{window}", f"roll_max_{window}", f"roll_range_{window}",
            ])

        features = np.column_stack(all_features)
        return features, all_names

    def _extract_change_features(
        self, power_w: np.ndarray
    ) -> tuple[np.ndarray, list[str]]:
        """Extract change-point and event detection features."""
        n = len(power_w)
        norm = self.config.power_norm_w

        # First-order difference
        diff1 = np.zeros(n)
        diff1[1:] = power_w[1:] - power_w[:-1]

        # Absolute change
        abs_change = np.abs(diff1) / norm

        # Change direction: +1 increase, -1 decrease, 0 stable
        change_dir = np.sign(diff1)

        # Second-order difference (acceleration)
        diff2 = np.zeros(n)
        diff2[2:] = diff1[2:] - diff1[1:-1]
        abs_accel = np.abs(diff2) / norm

        # Step change indicator (large sudden change)
        step_threshold = 200  # W
        is_step_up = (diff1 > step_threshold).astype(float)
        is_step_down = (diff1 < -step_threshold).astype(float)

        # Sustained change (change maintained for next interval)
        sustained_up = np.zeros(n)
        sustained_down = np.zeros(n)
        for i in range(1, n - 1):
            if diff1[i] > step_threshold and power_w[i + 1] >= power_w[i] - 50:
                sustained_up[i] = 1.0
            if diff1[i] < -step_threshold and power_w[i + 1] <= power_w[i] + 50:
                sustained_down[i] = 1.0

        features = np.column_stack([
            abs_change,
            change_dir,
            abs_accel,
            is_step_up,
            is_step_down,
            sustained_up,
            sustained_down,
        ])

        names = [
            "abs_change", "change_dir", "abs_accel",
            "is_step_up", "is_step_down", "sustained_up", "sustained_down",
        ]

        return features, names

    def _extract_contextual_features(
        self,
        n_timesteps: int,
        season: Optional[str],
        archetype: Optional[str],
    ) -> tuple[np.ndarray, list[str]]:
        """Extract seasonal and archetype contextual features."""
        # Season one-hot encoding
        seasons = ["summer", "winter", "monsoon"]
        season_onehot = np.zeros((n_timesteps, 3))
        if season in seasons:
            season_onehot[:, seasons.index(season)] = 1.0

        # Archetype encoding (income tier indicator)
        # Maps to expected energy consumption tier
        archetype_tiers = {
            "low_income_north": 0,
            "low_income_south": 0,
            "lower_middle_north": 1,
            "lower_middle_south": 1,
            "upper_middle_metro": 2,
            "upper_middle_north": 2,
            "high_income_metro": 3,
            "rural_agricultural": 1,
        }

        # Income tier as continuous (0-3)
        income_tier = np.zeros(n_timesteps)
        if archetype in archetype_tiers:
            income_tier[:] = archetype_tiers[archetype] / 3.0

        # Region indicator (north vs south climate)
        is_north = np.zeros(n_timesteps)
        if archetype and "north" in archetype:
            is_north[:] = 1.0

        is_metro = np.zeros(n_timesteps)
        if archetype and "metro" in archetype:
            is_metro[:] = 1.0

        features = np.column_stack([
            season_onehot,
            income_tier.reshape(-1, 1),
            is_north.reshape(-1, 1),
            is_metro.reshape(-1, 1),
        ])

        names = [
            "season_summer", "season_winter", "season_monsoon",
            "income_tier", "is_north", "is_metro",
        ]

        return features, names

    def _rolling_stat(
        self,
        arr: np.ndarray,
        window: int,
        stat_fn: callable,
    ) -> np.ndarray:
        """Compute rolling statistic with edge handling."""
        n = len(arr)
        result = np.zeros(n)

        for i in range(n):
            start = max(0, i - window + 1)
            result[i] = stat_fn(arr[start:i + 1])

        return result

    def extract_batch(
        self,
        power_batch: list[np.ndarray],
        time_batch: Optional[list[np.ndarray]] = None,
        seasons: Optional[list[str]] = None,
        archetypes: Optional[list[str]] = None,
    ) -> list[ExtractedFeatures]:
        """
        Extract features from multiple power time series.

        Args:
            power_batch: List of power arrays
            time_batch: List of time arrays (optional)
            seasons: List of seasons (optional)
            archetypes: List of archetypes (optional)

        Returns:
            List of ExtractedFeatures objects
        """
        n_samples = len(power_batch)

        time_batch = time_batch or [None] * n_samples
        seasons = seasons or [None] * n_samples
        archetypes = archetypes or [None] * n_samples

        return [
            self.extract(
                power_w=power_batch[i],
                time_minutes=time_batch[i],
                season=seasons[i],
                archetype=archetypes[i],
            )
            for i in range(n_samples)
        ]


def compute_appliance_labels(
    appliance_power_w: dict[str, np.ndarray],
    on_threshold_w: float = 10.0,
) -> dict[str, np.ndarray]:
    """
    Convert appliance power arrays to binary ON/OFF labels.

    Args:
        appliance_power_w: Dict mapping appliance name to power array
        on_threshold_w: Power threshold to consider appliance ON

    Returns:
        Dict mapping appliance name to binary state array
    """
    labels = {}
    for name, power in appliance_power_w.items():
        labels[name] = (power > on_threshold_w).astype(np.int32)
    return labels


def compute_category_labels(
    category_power_w: dict[str, np.ndarray],
    on_threshold_w: float = 10.0,
) -> dict[str, np.ndarray]:
    """
    Convert category power arrays to binary ON/OFF labels.

    Args:
        category_power_w: Dict mapping category to power array
        on_threshold_w: Power threshold to consider category active

    Returns:
        Dict mapping category to binary state array
    """
    labels = {}
    for name, power in category_power_w.items():
        labels[name] = (power > on_threshold_w).astype(np.int32)
    return labels
