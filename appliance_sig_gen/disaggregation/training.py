"""
Training pipeline for FHMM disaggregation model.

Learns HMM parameters from synthetic household simulation data:
- State emission parameters (power mean/std per state)
- Transition probabilities
- Initial state distributions

Uses the Baum-Welch algorithm (EM) for parameter estimation.
"""

from dataclasses import dataclass, field
from typing import Optional
import numpy as np
from scipy.special import logsumexp

from .fhmm import (
    ApplianceHMM,
    ApplianceHMMParams,
    FactorialHMM,
    FactorialHMMParams,
    StateParams,
)


@dataclass
class TrainingConfig:
    """Configuration for model training."""

    # Number of EM iterations for Baum-Welch
    n_em_iterations: int = 20

    # Convergence threshold for log-likelihood
    convergence_threshold: float = 1e-4

    # Minimum variance for emission distributions
    min_variance: float = 25.0  # 5W std minimum

    # Transition probability smoothing (Dirichlet prior)
    transition_smoothing: float = 0.01

    # Number of states per appliance type
    n_states_by_appliance: dict = field(default_factory=lambda: {
        "inverter_ac": 3,
        "old_ac_compressor": 2,
        "storage_geyser_15l": 2,
        "storage_geyser_25l": 2,
        "storage_geyser_6l": 2,
        "immersion_rod": 2,
        "water_heater": 2,
        "refrigerator": 2,
        "inverter_fridge": 2,
        "desert_cooler": 2,
        "submersible_pump_0_5hp": 2,
        "submersible_pump_1hp": 2,
        "washing_machine": 3,
        "induction_cooktop_low": 2,
        "induction_cooktop_high": 2,
        "lighting": 3,
        "electronics": 3,
    })

    # Appliances to model individually (others grouped into categories)
    target_appliances: list[str] = field(default_factory=lambda: [
        "inverter_ac",
        "old_ac_compressor",
        "storage_geyser_15l",
        "storage_geyser_25l",
        "refrigerator",
        "desert_cooler",
        "submersible_pump_0_5hp",
        "submersible_pump_1hp",
        "washing_machine",
    ])

    # Categories to model as aggregates
    target_categories: list[str] = field(default_factory=lambda: [
        "lighting",
        "electronics",
        "kitchen",
    ])

    # Random seed for reproducibility
    seed: Optional[int] = 42


class ModelTrainer:
    """
    Train FHMM parameters from synthetic simulation data.

    Uses Baum-Welch (EM) algorithm to learn:
    1. Per-appliance HMM parameters from ground-truth appliance power
    2. Background/baseload statistics
    3. Observation noise level
    """

    def __init__(self, config: Optional[TrainingConfig] = None):
        self.config = config or TrainingConfig()
        self.rng = np.random.default_rng(self.config.seed)

    def train_from_simulations(
        self,
        simulation_results: list,  # list[SimulationResult]
    ) -> FactorialHMM:
        """
        Train FHMM from a batch of household simulations.

        Args:
            simulation_results: List of SimulationResult objects from HouseholdSimulator

        Returns:
            Trained FactorialHMM model
        """
        # Collect training data per appliance/category
        appliance_data = self._collect_appliance_data(simulation_results)
        category_data = self._collect_category_data(simulation_results)

        # Train individual appliance HMMs
        appliance_params = []

        for appliance_name in self.config.target_appliances:
            if appliance_name in appliance_data and len(appliance_data[appliance_name]) > 0:
                power_sequences = appliance_data[appliance_name]
                n_states = self.config.n_states_by_appliance.get(appliance_name, 2)

                params = self._train_appliance_hmm(
                    appliance_name=appliance_name,
                    power_sequences=power_sequences,
                    n_states=n_states,
                    category=self._get_category(appliance_name),
                )
                appliance_params.append(params)

        # Train category-level HMMs
        for category_name in self.config.target_categories:
            if category_name in category_data and len(category_data[category_name]) > 0:
                power_sequences = category_data[category_name]
                n_states = self.config.n_states_by_appliance.get(category_name, 3)

                params = self._train_appliance_hmm(
                    appliance_name=category_name,
                    power_sequences=power_sequences,
                    n_states=n_states,
                    category=category_name,
                )
                appliance_params.append(params)

        # Estimate background power and noise
        background_mean, background_std = self._estimate_background(simulation_results)
        observation_noise = self._estimate_noise(simulation_results)

        # Create FHMM
        fhmm_params = FactorialHMMParams(
            appliance_params=appliance_params,
            background_mean_w=background_mean,
            background_std_w=background_std,
            observation_noise_w=observation_noise,
        )

        return FactorialHMM(fhmm_params)

    def _collect_appliance_data(
        self, simulation_results: list
    ) -> dict[str, list[np.ndarray]]:
        """Collect power sequences per appliance across all simulations."""
        data = {}

        for result in simulation_results:
            for appliance_name, power in result.appliance_power_w.items():
                # Normalize appliance name (remove instance suffix like "_1", "_2")
                base_name = self._normalize_appliance_name(appliance_name)

                if base_name not in data:
                    data[base_name] = []
                data[base_name].append(power)

        return data

    def _collect_category_data(
        self, simulation_results: list
    ) -> dict[str, list[np.ndarray]]:
        """Collect power sequences per category across all simulations."""
        data = {}

        for result in simulation_results:
            for category_name, power in result.category_power_w.items():
                if category_name not in data:
                    data[category_name] = []
                data[category_name].append(power)

        return data

    def _normalize_appliance_name(self, name: str) -> str:
        """Remove instance suffix from appliance name (e.g., 'led_bulb_1' -> 'led_bulb')."""
        parts = name.rsplit("_", 1)
        if len(parts) == 2 and parts[1].isdigit():
            return parts[0]
        return name

    def _get_category(self, appliance_name: str) -> str:
        """Get category for an appliance."""
        # Import here to avoid circular dependency
        from ..simulator.engine import APPLIANCE_CATEGORY
        return APPLIANCE_CATEGORY.get(appliance_name, "other")

    def _train_appliance_hmm(
        self,
        appliance_name: str,
        power_sequences: list[np.ndarray],
        n_states: int,
        category: str,
    ) -> ApplianceHMMParams:
        """
        Train HMM parameters for a single appliance using Baum-Welch.

        Args:
            appliance_name: Name of the appliance
            power_sequences: List of power time series
            n_states: Number of HMM states
            category: Appliance category

        Returns:
            Trained ApplianceHMMParams
        """
        # Initialize parameters using k-means on power levels
        state_params, trans_prob, init_prob = self._initialize_params(
            power_sequences, n_states
        )

        # Create initial HMM
        params = ApplianceHMMParams(
            name=appliance_name,
            category=category,
            n_states=n_states,
            state_params=state_params,
            trans_prob=trans_prob,
            init_prob=init_prob,
        )
        hmm = ApplianceHMM(params)

        # Run Baum-Welch EM
        prev_log_lik = float("-inf")

        for iteration in range(self.config.n_em_iterations):
            # E-step: compute expected sufficient statistics
            gamma_sum, xi_sum, emission_stats = self._e_step(hmm, power_sequences)

            # M-step: update parameters
            state_params, trans_prob, init_prob = self._m_step(
                n_states, gamma_sum, xi_sum, emission_stats
            )

            # Update HMM
            params = ApplianceHMMParams(
                name=appliance_name,
                category=category,
                n_states=n_states,
                state_params=state_params,
                trans_prob=trans_prob,
                init_prob=init_prob,
            )
            hmm = ApplianceHMM(params)

            # Check convergence
            log_lik = sum(
                hmm.forward(seq)[1] for seq in power_sequences
            )

            if abs(log_lik - prev_log_lik) < self.config.convergence_threshold:
                break

            prev_log_lik = log_lik

        return params

    def _initialize_params(
        self,
        power_sequences: list[np.ndarray],
        n_states: int,
    ) -> tuple[list[StateParams], np.ndarray, np.ndarray]:
        """Initialize HMM parameters using power level clustering."""
        # Concatenate all sequences
        all_power = np.concatenate(power_sequences)

        # Simple k-means-style initialization
        # Sort unique power levels and divide into n_states bins
        sorted_power = np.sort(all_power)

        # Find state boundaries
        boundaries = np.linspace(0, len(sorted_power) - 1, n_states + 1, dtype=int)

        state_params = []
        for i in range(n_states):
            start, end = boundaries[i], boundaries[i + 1]
            state_power = sorted_power[start:end]

            if len(state_power) > 0:
                mean = np.mean(state_power)
                std = max(np.std(state_power), np.sqrt(self.config.min_variance))
            else:
                # Empty bin: use interpolation
                mean = i * (np.max(all_power) / n_states)
                std = np.sqrt(self.config.min_variance)

            state_params.append(StateParams(mean_w=mean, std_w=std))

        # Initialize transition matrix with high self-transition
        trans_prob = np.ones((n_states, n_states)) * self.config.transition_smoothing
        np.fill_diagonal(trans_prob, 0.9)
        trans_prob /= trans_prob.sum(axis=1, keepdims=True)

        # Initialize initial distribution (favor OFF/low states)
        init_prob = np.ones(n_states) * 0.1
        init_prob[0] = 0.9 - 0.1 * (n_states - 1)
        init_prob /= init_prob.sum()

        return state_params, trans_prob, init_prob

    def _e_step(
        self,
        hmm: ApplianceHMM,
        power_sequences: list[np.ndarray],
    ) -> tuple[np.ndarray, np.ndarray, dict]:
        """
        E-step: compute expected sufficient statistics.

        Returns:
            gamma_sum: Sum of posterior state probabilities per state
            xi_sum: Sum of transition counts
            emission_stats: Dict with power sums and squared sums per state
        """
        n_states = hmm.n_states

        gamma_sum = np.zeros(n_states)
        xi_sum = np.zeros((n_states, n_states))

        emission_stats = {
            "power_sum": np.zeros(n_states),
            "power_sq_sum": np.zeros(n_states),
            "count": np.zeros(n_states),
        }

        for power_w in power_sequences:
            n_timesteps = len(power_w)

            # Forward-backward
            alpha, log_lik = hmm.forward(power_w)
            beta = hmm.backward(power_w)

            # Compute gamma (posterior state probabilities)
            log_gamma = alpha + beta - log_lik
            gamma = np.exp(log_gamma)

            # Accumulate gamma statistics
            gamma_sum += gamma.sum(axis=0)

            # Accumulate emission statistics
            for s in range(n_states):
                emission_stats["power_sum"][s] += np.sum(gamma[:, s] * power_w)
                emission_stats["power_sq_sum"][s] += np.sum(gamma[:, s] * power_w ** 2)
                emission_stats["count"][s] += np.sum(gamma[:, s])

            # Compute xi (transition counts)
            emission_log_p = hmm.emission_log_prob(power_w)

            for t in range(n_timesteps - 1):
                for i in range(n_states):
                    for j in range(n_states):
                        log_xi = (
                            alpha[t, i]
                            + hmm.log_trans[i, j]
                            + emission_log_p[t + 1, j]
                            + beta[t + 1, j]
                            - log_lik
                        )
                        xi_sum[i, j] += np.exp(log_xi)

        return gamma_sum, xi_sum, emission_stats

    def _m_step(
        self,
        n_states: int,
        gamma_sum: np.ndarray,
        xi_sum: np.ndarray,
        emission_stats: dict,
    ) -> tuple[list[StateParams], np.ndarray, np.ndarray]:
        """
        M-step: update parameters from sufficient statistics.

        Returns:
            state_params: Updated emission parameters
            trans_prob: Updated transition matrix
            init_prob: Updated initial distribution
        """
        # Update emission parameters
        state_params = []
        for s in range(n_states):
            count = emission_stats["count"][s]
            if count > 1e-10:
                mean = emission_stats["power_sum"][s] / count
                variance = (
                    emission_stats["power_sq_sum"][s] / count - mean ** 2
                )
                variance = max(variance, self.config.min_variance)
                std = np.sqrt(variance)
            else:
                mean = 0.0
                std = np.sqrt(self.config.min_variance)

            state_params.append(StateParams(mean_w=mean, std_w=std))

        # Update transition matrix with smoothing
        trans_prob = xi_sum + self.config.transition_smoothing
        trans_prob /= trans_prob.sum(axis=1, keepdims=True)

        # Update initial distribution
        init_prob = gamma_sum / gamma_sum.sum()

        return state_params, trans_prob, init_prob

    def _estimate_background(
        self, simulation_results: list
    ) -> tuple[float, float]:
        """Estimate background/baseload power from simulation data."""
        # Background is estimated from always-on devices and standby power
        # Use minimum power as proxy for background

        min_powers = []
        for result in simulation_results:
            # Get 5th percentile as background estimate
            min_powers.append(np.percentile(result.aggregate_power_w, 5))

        if min_powers:
            mean = np.mean(min_powers)
            std = max(np.std(min_powers), 10.0)
        else:
            mean = 30.0
            std = 15.0

        return mean, std

    def _estimate_noise(self, simulation_results: list) -> float:
        """Estimate observation noise from simulation data."""
        # Noise is already applied in simulation (meter_noise_w parameter)
        # Return reasonable default for 15-min data
        return 10.0

    def train_single_appliance(
        self,
        appliance_name: str,
        power_sequences: list[np.ndarray],
        n_states: Optional[int] = None,
    ) -> ApplianceHMMParams:
        """
        Train a single appliance HMM from power sequences.

        Args:
            appliance_name: Name of the appliance
            power_sequences: List of power time series
            n_states: Number of states (default from config)

        Returns:
            Trained ApplianceHMMParams
        """
        if n_states is None:
            n_states = self.config.n_states_by_appliance.get(appliance_name, 2)

        category = self._get_category(appliance_name)

        return self._train_appliance_hmm(
            appliance_name=appliance_name,
            power_sequences=power_sequences,
            n_states=n_states,
            category=category,
        )


def generate_training_data(
    n_households: int = 100,
    archetypes: Optional[list[str]] = None,
    seasons: Optional[list[str]] = None,
    n_days: int = 7,
    seed: Optional[int] = None,
) -> list:
    """
    Generate synthetic training data using HouseholdSimulator.

    Args:
        n_households: Number of households to simulate
        archetypes: List of archetypes to use (default: all)
        seasons: List of seasons to use (default: all)
        n_days: Number of days per simulation
        seed: Random seed

    Returns:
        List of SimulationResult objects
    """
    from ..simulator import HouseholdSimulator

    sim = HouseholdSimulator(seed=seed)

    if archetypes is None:
        archetypes = sim.list_archetypes()

    if seasons is None:
        seasons = ["summer", "winter", "monsoon"]

    results = []
    rng = np.random.default_rng(seed)

    for i in range(n_households):
        archetype = archetypes[i % len(archetypes)]
        season = seasons[i % len(seasons)]

        result = sim.simulate(
            archetype_key=archetype,
            season=season,
            n_days=n_days,
            resolution="15min",
        )
        results.append(result)

    return results
