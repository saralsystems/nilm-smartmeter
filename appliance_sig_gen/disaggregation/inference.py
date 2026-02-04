"""
Inference module for NILM disaggregation.

Takes trained FHMM model and applies it to real smart meter data
to produce per-appliance power estimates and confidence scores.
"""

from dataclasses import dataclass, field
from typing import Optional
import numpy as np

from .fhmm import FactorialHMM, ApplianceHMM
from .features import FeatureExtractor, FeatureConfig, ExtractedFeatures


@dataclass
class ApplianceEstimate:
    """Estimated power consumption for a single appliance."""

    # Appliance identity
    name: str
    category: str

    # Power estimates
    power_w: np.ndarray           # Estimated power per interval
    state_sequence: np.ndarray    # Most likely state per interval
    state_posteriors: np.ndarray  # Posterior probability per state, shape (T, n_states)

    # Confidence metrics
    confidence: float             # Overall confidence (0-1)
    total_energy_kwh: float       # Total energy over the period

    # State statistics
    on_fraction: float            # Fraction of time in ON state
    n_transitions: int            # Number of state transitions

    def mean_power_when_on(self) -> float:
        """Average power when appliance is ON."""
        on_mask = self.state_sequence > 0
        if on_mask.sum() > 0:
            return float(np.mean(self.power_w[on_mask]))
        return 0.0


@dataclass
class DisaggregationResult:
    """Complete disaggregation result for a household."""

    # Input data
    aggregate_power_w: np.ndarray
    time_minutes: np.ndarray
    n_timesteps: int
    resolution_min: int

    # Per-appliance estimates
    appliance_estimates: dict[str, ApplianceEstimate]

    # Per-category aggregates
    category_power_w: dict[str, np.ndarray]

    # Background/unexplained power
    background_power_w: np.ndarray
    residual_power_w: np.ndarray

    # Metadata
    season: Optional[str] = None
    archetype: Optional[str] = None

    # Overall metrics
    total_energy_kwh: float = 0.0
    explained_fraction: float = 0.0

    def __post_init__(self):
        self._compute_aggregates()

    def _compute_aggregates(self):
        """Compute total energy and explained fraction."""
        # Total energy
        interval_hours = self.resolution_min / 60
        self.total_energy_kwh = float(
            np.sum(self.aggregate_power_w) * interval_hours / 1000
        )

        # Explained power
        explained = np.zeros(self.n_timesteps)
        for est in self.appliance_estimates.values():
            explained += est.power_w
        explained += self.background_power_w

        # Explained fraction
        total_power = np.sum(self.aggregate_power_w)
        if total_power > 0:
            self.explained_fraction = float(np.sum(explained) / total_power)
        else:
            self.explained_fraction = 1.0

        # Residual
        self.residual_power_w = self.aggregate_power_w - explained

    def get_appliance_power(self, name: str) -> Optional[np.ndarray]:
        """Get power array for a specific appliance."""
        if name in self.appliance_estimates:
            return self.appliance_estimates[name].power_w
        return None

    def get_category_power(self, category: str) -> Optional[np.ndarray]:
        """Get aggregated power for a category."""
        return self.category_power_w.get(category)

    def daily_energy_kwh(self) -> np.ndarray:
        """Compute daily energy totals."""
        intervals_per_day = 1440 // self.resolution_min
        n_days = self.n_timesteps // intervals_per_day

        daily = np.zeros(n_days)
        interval_hours = self.resolution_min / 60

        for d in range(n_days):
            start = d * intervals_per_day
            end = start + intervals_per_day
            daily[d] = np.sum(self.aggregate_power_w[start:end]) * interval_hours / 1000

        return daily

    def appliance_daily_energy_kwh(self, name: str) -> Optional[np.ndarray]:
        """Compute daily energy for a specific appliance."""
        if name not in self.appliance_estimates:
            return None

        power = self.appliance_estimates[name].power_w
        intervals_per_day = 1440 // self.resolution_min
        n_days = self.n_timesteps // intervals_per_day

        daily = np.zeros(n_days)
        interval_hours = self.resolution_min / 60

        for d in range(n_days):
            start = d * intervals_per_day
            end = start + intervals_per_day
            daily[d] = np.sum(power[start:end]) * interval_hours / 1000

        return daily

    def to_dict(self) -> dict:
        """Convert to dictionary for JSON serialization."""
        return {
            "n_timesteps": self.n_timesteps,
            "resolution_min": self.resolution_min,
            "total_energy_kwh": self.total_energy_kwh,
            "explained_fraction": self.explained_fraction,
            "season": self.season,
            "archetype": self.archetype,
            "appliances": {
                name: {
                    "category": est.category,
                    "total_energy_kwh": est.total_energy_kwh,
                    "confidence": est.confidence,
                    "on_fraction": est.on_fraction,
                    "mean_power_when_on": est.mean_power_when_on(),
                }
                for name, est in self.appliance_estimates.items()
            },
            "category_energy_kwh": {
                cat: float(np.sum(power) * self.resolution_min / 60 / 1000)
                for cat, power in self.category_power_w.items()
            },
        }

    def summary(self) -> str:
        """Generate human-readable summary."""
        lines = [
            f"Disaggregation Result",
            f"=" * 50,
            f"Duration: {self.n_timesteps} intervals ({self.n_timesteps * self.resolution_min / 60:.1f} hours)",
            f"Resolution: {self.resolution_min} minutes",
            f"Total Energy: {self.total_energy_kwh:.2f} kWh",
            f"Explained: {self.explained_fraction * 100:.1f}%",
            f"",
            f"Appliance Breakdown:",
            f"-" * 50,
        ]

        # Sort by energy
        sorted_apps = sorted(
            self.appliance_estimates.items(),
            key=lambda x: x[1].total_energy_kwh,
            reverse=True,
        )

        for name, est in sorted_apps:
            lines.append(
                f"  {name:25s} {est.total_energy_kwh:6.2f} kWh "
                f"({est.confidence * 100:4.0f}% conf, {est.on_fraction * 100:4.0f}% on)"
            )

        lines.extend([
            f"",
            f"Category Breakdown:",
            f"-" * 50,
        ])

        for cat, power in sorted(
            self.category_power_w.items(),
            key=lambda x: np.sum(x[1]),
            reverse=True,
        ):
            energy = np.sum(power) * self.resolution_min / 60 / 1000
            lines.append(f"  {cat:25s} {energy:6.2f} kWh")

        return "\n".join(lines)


class Disaggregator:
    """
    Apply trained FHMM to disaggregate smart meter data.

    Takes aggregate power readings and produces per-appliance estimates
    with confidence scores.
    """

    def __init__(
        self,
        model: FactorialHMM,
        feature_config: Optional[FeatureConfig] = None,
    ):
        self.model = model
        self.feature_extractor = FeatureExtractor(feature_config)

    def disaggregate(
        self,
        aggregate_power_w: np.ndarray,
        time_minutes: Optional[np.ndarray] = None,
        season: Optional[str] = None,
        archetype: Optional[str] = None,
        resolution_min: int = 15,
        use_posteriors: bool = False,
        n_gibbs_samples: int = 50,
    ) -> DisaggregationResult:
        """
        Disaggregate aggregate power into per-appliance estimates.

        Args:
            aggregate_power_w: Total power readings, shape (n_timesteps,)
            time_minutes: Time axis in minutes (optional)
            season: Season hint for contextual priors
            archetype: Household archetype hint
            resolution_min: Resolution in minutes (default 15)
            use_posteriors: If True, use Gibbs sampling for posterior estimates
            n_gibbs_samples: Number of Gibbs samples if use_posteriors=True

        Returns:
            DisaggregationResult with per-appliance estimates
        """
        n_timesteps = len(aggregate_power_w)

        # Generate time axis if not provided
        if time_minutes is None:
            time_minutes = np.arange(n_timesteps) * resolution_min

        # Extract features (for future use with hybrid models)
        features = self.feature_extractor.extract(
            power_w=aggregate_power_w,
            time_minutes=time_minutes,
            season=season,
            archetype=archetype,
        )

        # Run FHMM disaggregation
        if use_posteriors:
            # Use Gibbs sampling for uncertainty estimates
            posteriors = self.model.compute_state_posteriors(
                aggregate_power_w, n_samples=n_gibbs_samples
            )
            appliance_power = self.model.disaggregate(aggregate_power_w)
        else:
            # Use Viterbi (faster, no uncertainty)
            appliance_power = self.model.disaggregate(aggregate_power_w)
            posteriors = None

        # Build appliance estimates
        appliance_estimates = {}
        category_power = {}

        for hmm in self.model.appliance_hmms:
            name = hmm.name

            if name not in appliance_power:
                continue

            power = appliance_power[name]

            # Get state sequence via Viterbi on estimated power
            state_seq, _ = hmm.viterbi(power)

            # Get posteriors if computed
            if posteriors and name in posteriors:
                state_post = posteriors[name]
            else:
                state_post = self._compute_hard_posteriors(state_seq, hmm.n_states)

            # Compute confidence
            confidence = self._compute_confidence(
                power, aggregate_power_w, state_post, hmm
            )

            # Compute energy
            interval_hours = resolution_min / 60
            total_energy = float(np.sum(power) * interval_hours / 1000)

            # On fraction
            on_mask = state_seq > 0
            on_fraction = float(np.mean(on_mask))

            # Number of transitions
            n_transitions = int(np.sum(np.abs(np.diff(state_seq)) > 0))

            estimate = ApplianceEstimate(
                name=name,
                category=hmm.category,
                power_w=power,
                state_sequence=state_seq,
                state_posteriors=state_post,
                confidence=confidence,
                total_energy_kwh=total_energy,
                on_fraction=on_fraction,
                n_transitions=n_transitions,
            )

            appliance_estimates[name] = estimate

            # Aggregate by category
            if hmm.category not in category_power:
                category_power[hmm.category] = np.zeros(n_timesteps)
            category_power[hmm.category] += power

        # Background power
        background = np.full(n_timesteps, self.model.params.background_mean_w)

        return DisaggregationResult(
            aggregate_power_w=aggregate_power_w,
            time_minutes=time_minutes,
            n_timesteps=n_timesteps,
            resolution_min=resolution_min,
            appliance_estimates=appliance_estimates,
            category_power_w=category_power,
            background_power_w=background,
            residual_power_w=np.zeros(n_timesteps),  # Will be computed in __post_init__
            season=season,
            archetype=archetype,
        )

    def _compute_hard_posteriors(
        self,
        state_seq: np.ndarray,
        n_states: int,
    ) -> np.ndarray:
        """Convert hard state sequence to one-hot posteriors."""
        n_timesteps = len(state_seq)
        posteriors = np.zeros((n_timesteps, n_states))

        for t in range(n_timesteps):
            posteriors[t, state_seq[t]] = 1.0

        return posteriors

    def _compute_confidence(
        self,
        power: np.ndarray,
        aggregate: np.ndarray,
        posteriors: np.ndarray,
        hmm: ApplianceHMM,
    ) -> float:
        """
        Compute confidence score for an appliance estimate.

        Confidence is based on:
        1. Posterior entropy (lower is better)
        2. Power level consistency with model parameters
        3. Ratio of appliance power to aggregate (higher is more detectable)
        """
        # Posterior entropy (0 = certain, log(n_states) = uncertain)
        epsilon = 1e-10
        entropy = -np.sum(posteriors * np.log(posteriors + epsilon), axis=1)
        max_entropy = np.log(hmm.n_states)
        mean_entropy = float(np.mean(entropy))
        entropy_score = 1.0 - (mean_entropy / max_entropy) if max_entropy > 0 else 1.0

        # Power ratio score (appliances contributing more power are more detectable)
        mean_appliance_power = float(np.mean(power))
        mean_aggregate_power = float(np.mean(aggregate))

        if mean_aggregate_power > 0:
            power_ratio = mean_appliance_power / mean_aggregate_power
            ratio_score = min(power_ratio * 5, 1.0)  # Scale so 20% contribution -> 1.0
        else:
            ratio_score = 0.0

        # Consistency score: how well power matches expected state levels
        consistency_scores = []
        for s in range(hmm.n_states):
            state_mask = posteriors[:, s] > 0.5
            if state_mask.sum() > 0:
                state_power = power[state_mask]
                expected = hmm.params.state_params[s].mean_w
                std = hmm.params.state_params[s].std_w

                if std > 0:
                    z_scores = np.abs(state_power - expected) / std
                    consistency_scores.append(np.mean(z_scores < 2))  # Within 2 std

        consistency_score = float(np.mean(consistency_scores)) if consistency_scores else 0.5

        # Weighted combination
        confidence = 0.4 * entropy_score + 0.3 * ratio_score + 0.3 * consistency_score

        return max(0.0, min(1.0, confidence))

    def disaggregate_batch(
        self,
        power_batch: list[np.ndarray],
        time_batch: Optional[list[np.ndarray]] = None,
        seasons: Optional[list[str]] = None,
        archetypes: Optional[list[str]] = None,
        resolution_min: int = 15,
    ) -> list[DisaggregationResult]:
        """
        Disaggregate multiple power time series.

        Args:
            power_batch: List of aggregate power arrays
            time_batch: List of time arrays (optional)
            seasons: List of seasons (optional)
            archetypes: List of archetypes (optional)
            resolution_min: Resolution in minutes

        Returns:
            List of DisaggregationResult objects
        """
        n_samples = len(power_batch)

        time_batch = time_batch or [None] * n_samples
        seasons = seasons or [None] * n_samples
        archetypes = archetypes or [None] * n_samples

        return [
            self.disaggregate(
                aggregate_power_w=power_batch[i],
                time_minutes=time_batch[i],
                season=seasons[i],
                archetype=archetypes[i],
                resolution_min=resolution_min,
            )
            for i in range(n_samples)
        ]


def create_default_disaggregator() -> Disaggregator:
    """Create a Disaggregator with default FHMM parameters."""
    from .fhmm import create_default_fhmm
    model = create_default_fhmm()
    return Disaggregator(model)
