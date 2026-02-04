"""
Factorial Hidden Markov Model for NILM Disaggregation.

The FHMM models aggregate power as the sum of multiple independent HMMs,
one per appliance. Each appliance has a small number of states (OFF, ON_low,
ON_high) with learned emission parameters (power mean/std per state).

For 15-minute resolution, we focus on high-power appliances with distinctive
patterns: AC, geyser, refrigerator, desert cooler, submersible pump.
"""

from dataclasses import dataclass, field
from enum import IntEnum
from typing import Optional
import numpy as np
from scipy.special import logsumexp


class ApplianceState(IntEnum):
    """Appliance operational states."""
    OFF = 0
    ON_LOW = 1
    ON_HIGH = 2


@dataclass
class StateParams:
    """Parameters for a single state's emission distribution."""
    mean_w: float  # Mean power consumption in watts
    std_w: float   # Standard deviation in watts

    def log_prob(self, power_w: np.ndarray) -> np.ndarray:
        """Compute log probability of observed power under Gaussian emission."""
        # Gaussian log probability
        var = self.std_w ** 2
        if var < 1e-6:
            var = 1e-6
        log_p = -0.5 * np.log(2 * np.pi * var) - 0.5 * ((power_w - self.mean_w) ** 2) / var
        return log_p


@dataclass
class ApplianceHMMParams:
    """Parameters for a single-appliance HMM."""

    # Appliance identity
    name: str
    category: str

    # Number of states (typically 2-3)
    n_states: int = 2

    # State emission parameters: list of StateParams
    state_params: list[StateParams] = field(default_factory=list)

    # Transition matrix: shape (n_states, n_states)
    # trans_prob[i, j] = P(state_t = j | state_{t-1} = i)
    trans_prob: Optional[np.ndarray] = None

    # Initial state distribution: shape (n_states,)
    init_prob: Optional[np.ndarray] = None

    def __post_init__(self):
        if not self.state_params:
            # Default: OFF state and one ON state
            self.state_params = [
                StateParams(mean_w=0.0, std_w=5.0),  # OFF
                StateParams(mean_w=100.0, std_w=20.0),  # ON
            ]

        if self.trans_prob is None:
            # Default transition: high self-transition (sticky states)
            self.trans_prob = np.array([
                [0.95, 0.05],  # OFF -> OFF, OFF -> ON
                [0.05, 0.95],  # ON -> OFF, ON -> ON
            ])

        if self.init_prob is None:
            # Default: start in OFF state
            self.init_prob = np.array([0.9, 0.1])


class ApplianceHMM:
    """
    Single-appliance Hidden Markov Model.

    Models one appliance's power consumption as an HMM with:
    - States: OFF, ON_LOW, ON_HIGH (2-3 states depending on appliance)
    - Emissions: Gaussian distribution of power consumption per state
    - Transitions: Sticky transitions (appliances tend to stay in current state)
    """

    def __init__(self, params: ApplianceHMMParams):
        self.params = params
        self.name = params.name
        self.category = params.category
        self.n_states = params.n_states

        # Convert to log probabilities for numerical stability
        self.log_trans = np.log(params.trans_prob + 1e-10)
        self.log_init = np.log(params.init_prob + 1e-10)

    def emission_log_prob(self, power_w: np.ndarray) -> np.ndarray:
        """
        Compute emission log probabilities for all states.

        Args:
            power_w: Observed power, shape (n_timesteps,)

        Returns:
            Log probabilities, shape (n_timesteps, n_states)
        """
        n_timesteps = len(power_w)
        log_probs = np.zeros((n_timesteps, self.n_states))

        for s, state_param in enumerate(self.params.state_params):
            log_probs[:, s] = state_param.log_prob(power_w)

        return log_probs

    def forward(self, power_w: np.ndarray) -> tuple[np.ndarray, float]:
        """
        Forward algorithm: compute alpha values and log-likelihood.

        Args:
            power_w: Observed power for this appliance, shape (n_timesteps,)

        Returns:
            alpha: Forward probabilities (log), shape (n_timesteps, n_states)
            log_likelihood: Total log-likelihood of observations
        """
        n_timesteps = len(power_w)
        emission_log_p = self.emission_log_prob(power_w)

        alpha = np.zeros((n_timesteps, self.n_states))

        # Initialize
        alpha[0] = self.log_init + emission_log_p[0]

        # Forward pass
        for t in range(1, n_timesteps):
            for j in range(self.n_states):
                alpha[t, j] = logsumexp(alpha[t - 1] + self.log_trans[:, j]) + emission_log_p[t, j]

        log_likelihood = logsumexp(alpha[-1])
        return alpha, log_likelihood

    def backward(self, power_w: np.ndarray) -> np.ndarray:
        """
        Backward algorithm: compute beta values.

        Args:
            power_w: Observed power, shape (n_timesteps,)

        Returns:
            beta: Backward probabilities (log), shape (n_timesteps, n_states)
        """
        n_timesteps = len(power_w)
        emission_log_p = self.emission_log_prob(power_w)

        beta = np.zeros((n_timesteps, self.n_states))

        # Initialize: beta[T-1] = 0 (log(1))
        beta[-1] = 0.0

        # Backward pass
        for t in range(n_timesteps - 2, -1, -1):
            for i in range(self.n_states):
                beta[t, i] = logsumexp(
                    self.log_trans[i, :] + emission_log_p[t + 1] + beta[t + 1]
                )

        return beta

    def viterbi(self, power_w: np.ndarray) -> tuple[np.ndarray, float]:
        """
        Viterbi algorithm: find most likely state sequence.

        Args:
            power_w: Observed power, shape (n_timesteps,)

        Returns:
            states: Most likely state sequence, shape (n_timesteps,)
            log_prob: Log probability of the best path
        """
        n_timesteps = len(power_w)
        emission_log_p = self.emission_log_prob(power_w)

        # Viterbi variables
        delta = np.zeros((n_timesteps, self.n_states))
        psi = np.zeros((n_timesteps, self.n_states), dtype=np.int32)

        # Initialize
        delta[0] = self.log_init + emission_log_p[0]

        # Forward pass
        for t in range(1, n_timesteps):
            for j in range(self.n_states):
                candidates = delta[t - 1] + self.log_trans[:, j]
                psi[t, j] = np.argmax(candidates)
                delta[t, j] = candidates[psi[t, j]] + emission_log_p[t, j]

        # Backtrack
        states = np.zeros(n_timesteps, dtype=np.int32)
        states[-1] = np.argmax(delta[-1])
        log_prob = delta[-1, states[-1]]

        for t in range(n_timesteps - 2, -1, -1):
            states[t] = psi[t + 1, states[t + 1]]

        return states, log_prob

    def posterior(self, power_w: np.ndarray) -> np.ndarray:
        """
        Compute posterior state probabilities (gamma).

        Args:
            power_w: Observed power, shape (n_timesteps,)

        Returns:
            gamma: Posterior probabilities, shape (n_timesteps, n_states)
        """
        alpha, log_lik = self.forward(power_w)
        beta = self.backward(power_w)

        # gamma[t, i] = P(state_t = i | observations)
        log_gamma = alpha + beta - log_lik
        gamma = np.exp(log_gamma)

        return gamma

    def expected_power(self, states: np.ndarray) -> np.ndarray:
        """
        Compute expected power consumption given state sequence.

        Args:
            states: State sequence, shape (n_timesteps,)

        Returns:
            Expected power in watts, shape (n_timesteps,)
        """
        power = np.zeros(len(states))
        for t, s in enumerate(states):
            power[t] = self.params.state_params[s].mean_w
        return power

    def sample(
        self,
        n_timesteps: int,
        rng: Optional[np.random.Generator] = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Sample a state sequence and corresponding power.

        Args:
            n_timesteps: Number of time steps to sample
            rng: Random number generator

        Returns:
            states: Sampled state sequence
            power: Sampled power values
        """
        if rng is None:
            rng = np.random.default_rng()

        states = np.zeros(n_timesteps, dtype=np.int32)
        power = np.zeros(n_timesteps)

        # Initial state
        states[0] = rng.choice(self.n_states, p=self.params.init_prob)
        power[0] = rng.normal(
            self.params.state_params[states[0]].mean_w,
            self.params.state_params[states[0]].std_w
        )

        # Sample transitions
        for t in range(1, n_timesteps):
            states[t] = rng.choice(self.n_states, p=self.params.trans_prob[states[t - 1]])
            power[t] = rng.normal(
                self.params.state_params[states[t]].mean_w,
                self.params.state_params[states[t]].std_w
            )

        power = np.maximum(power, 0)  # Power can't be negative
        return states, power


@dataclass
class FactorialHMMParams:
    """Parameters for the Factorial HMM."""

    # List of individual appliance HMMs
    appliance_params: list[ApplianceHMMParams] = field(default_factory=list)

    # Background/baseload power (always-on devices)
    background_mean_w: float = 50.0
    background_std_w: float = 20.0

    # Observation noise (meter measurement noise)
    observation_noise_w: float = 10.0


class FactorialHMM:
    """
    Factorial Hidden Markov Model for NILM disaggregation.

    The aggregate power is modeled as the sum of:
    - Individual appliance HMMs (each with independent state evolution)
    - Background/baseload power (always-on devices not modeled individually)
    - Observation noise

    Inference uses iterative conditional modes (ICM) for tractability,
    as exact inference is intractable for many appliances.
    """

    def __init__(self, params: FactorialHMMParams):
        self.params = params
        self.appliance_hmms = [
            ApplianceHMM(ap) for ap in params.appliance_params
        ]
        self.n_appliances = len(self.appliance_hmms)
        self.appliance_names = [hmm.name for hmm in self.appliance_hmms]

    def disaggregate(
        self,
        aggregate_power_w: np.ndarray,
        n_iterations: int = 10,
        init_method: str = "threshold",
    ) -> dict[str, np.ndarray]:
        """
        Disaggregate aggregate power into per-appliance estimates.

        Uses Iterative Conditional Modes (ICM): iteratively optimize
        each appliance's state sequence while holding others fixed.

        Args:
            aggregate_power_w: Total power consumption, shape (n_timesteps,)
            n_iterations: Number of ICM iterations
            init_method: "threshold" or "random" initialization

        Returns:
            Dict mapping appliance name to estimated power array
        """
        n_timesteps = len(aggregate_power_w)

        # Initialize state sequences
        if init_method == "threshold":
            states = self._initialize_threshold(aggregate_power_w)
        else:
            states = self._initialize_random(n_timesteps)

        # ICM iterations
        for iteration in range(n_iterations):
            # Update each appliance in turn
            for i, hmm in enumerate(self.appliance_hmms):
                # Compute residual (aggregate minus other appliances)
                residual = aggregate_power_w.copy()
                for j, other_hmm in enumerate(self.appliance_hmms):
                    if j != i:
                        residual -= other_hmm.expected_power(states[j])

                # Subtract background
                residual -= self.params.background_mean_w

                # Clip to non-negative
                residual = np.maximum(residual, 0)

                # Run Viterbi on residual
                states[i], _ = hmm.viterbi(residual)

        # Convert states to power estimates
        result = {}
        for i, hmm in enumerate(self.appliance_hmms):
            power = hmm.expected_power(states[i])
            result[hmm.name] = power

        return result

    def _initialize_threshold(
        self, aggregate_power_w: np.ndarray
    ) -> list[np.ndarray]:
        """Initialize states using power thresholds."""
        n_timesteps = len(aggregate_power_w)
        states = []

        for hmm in self.appliance_hmms:
            # Get ON state power level
            if hmm.n_states >= 2:
                on_power = hmm.params.state_params[1].mean_w
            else:
                on_power = 100.0

            # Simple threshold: appliance is ON if aggregate is above its power level
            threshold = on_power * 0.5
            state = (aggregate_power_w > threshold).astype(np.int32)

            # Ensure we use valid states
            state = np.minimum(state, hmm.n_states - 1)
            states.append(state)

        return states

    def _initialize_random(self, n_timesteps: int) -> list[np.ndarray]:
        """Initialize states randomly."""
        rng = np.random.default_rng()
        states = []

        for hmm in self.appliance_hmms:
            state = rng.integers(0, hmm.n_states, size=n_timesteps)
            states.append(state)

        return states

    def compute_state_posteriors(
        self,
        aggregate_power_w: np.ndarray,
        n_samples: int = 100,
    ) -> dict[str, np.ndarray]:
        """
        Compute approximate posterior state probabilities via Gibbs sampling.

        Args:
            aggregate_power_w: Aggregate power, shape (n_timesteps,)
            n_samples: Number of Gibbs samples

        Returns:
            Dict mapping appliance name to posterior probabilities,
            shape (n_timesteps, n_states)
        """
        n_timesteps = len(aggregate_power_w)
        rng = np.random.default_rng()

        # Initialize
        states = self._initialize_threshold(aggregate_power_w)

        # Accumulate samples
        state_counts = {}
        for hmm in self.appliance_hmms:
            state_counts[hmm.name] = np.zeros((n_timesteps, hmm.n_states))

        # Gibbs sampling
        for sample in range(n_samples):
            for i, hmm in enumerate(self.appliance_hmms):
                # Compute residual
                residual = aggregate_power_w.copy()
                for j, other_hmm in enumerate(self.appliance_hmms):
                    if j != i:
                        residual -= other_hmm.expected_power(states[j])
                residual -= self.params.background_mean_w
                residual = np.maximum(residual, 0)

                # Sample from posterior using forward-filtering backward-sampling
                states[i] = self._ffbs_sample(hmm, residual, rng)

                # Accumulate counts
                for t in range(n_timesteps):
                    state_counts[hmm.name][t, states[i][t]] += 1

        # Normalize to probabilities
        posteriors = {}
        for name, counts in state_counts.items():
            posteriors[name] = counts / n_samples

        return posteriors

    def _ffbs_sample(
        self,
        hmm: ApplianceHMM,
        power_w: np.ndarray,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """
        Forward-filtering backward-sampling for a single HMM.

        Args:
            hmm: The appliance HMM
            power_w: Observed power for this appliance
            rng: Random number generator

        Returns:
            Sampled state sequence
        """
        n_timesteps = len(power_w)

        # Forward filtering
        alpha, _ = hmm.forward(power_w)

        # Backward sampling
        states = np.zeros(n_timesteps, dtype=np.int32)

        # Sample last state
        probs = np.exp(alpha[-1] - logsumexp(alpha[-1]))
        states[-1] = rng.choice(hmm.n_states, p=probs)

        # Sample backwards
        for t in range(n_timesteps - 2, -1, -1):
            log_probs = alpha[t] + hmm.log_trans[:, states[t + 1]]
            probs = np.exp(log_probs - logsumexp(log_probs))
            states[t] = rng.choice(hmm.n_states, p=probs)

        return states

    def log_likelihood(self, aggregate_power_w: np.ndarray) -> float:
        """
        Compute approximate log-likelihood of aggregate power.

        Uses the disaggregation result to estimate per-appliance contributions.
        """
        # Get disaggregation
        appliance_power = self.disaggregate(aggregate_power_w)

        # Compute predicted aggregate
        predicted = np.zeros_like(aggregate_power_w)
        for power in appliance_power.values():
            predicted += power
        predicted += self.params.background_mean_w

        # Gaussian likelihood
        residual = aggregate_power_w - predicted
        var = self.params.observation_noise_w ** 2
        log_lik = -0.5 * np.sum(np.log(2 * np.pi * var) + residual ** 2 / var)

        return log_lik


# Default appliance HMM configurations for Indian households
def get_default_appliance_params() -> list[ApplianceHMMParams]:
    """
    Get default HMM parameters for common Indian appliances.

    These are starting points for training; actual parameters
    should be learned from synthetic data.
    """
    return [
        # Inverter AC: high power, 2 states
        ApplianceHMMParams(
            name="inverter_ac",
            category="cooling",
            n_states=3,
            state_params=[
                StateParams(mean_w=0.0, std_w=5.0),     # OFF
                StateParams(mean_w=400.0, std_w=50.0),  # Low cooling
                StateParams(mean_w=1200.0, std_w=100.0), # High cooling
            ],
            trans_prob=np.array([
                [0.92, 0.06, 0.02],
                [0.05, 0.90, 0.05],
                [0.03, 0.07, 0.90],
            ]),
            init_prob=np.array([0.6, 0.3, 0.1]),
        ),

        # Storage geyser: high power, 2 states, thermostat cycling
        ApplianceHMMParams(
            name="geyser",
            category="water_heating",
            n_states=2,
            state_params=[
                StateParams(mean_w=0.0, std_w=5.0),      # OFF
                StateParams(mean_w=2000.0, std_w=100.0), # ON (heating)
            ],
            trans_prob=np.array([
                [0.90, 0.10],  # Turns on for morning/evening use
                [0.15, 0.85],  # Stays on for ~15-20 min cycles
            ]),
            init_prob=np.array([0.95, 0.05]),
        ),

        # Refrigerator: cycling pattern
        ApplianceHMMParams(
            name="refrigerator",
            category="refrigeration",
            n_states=2,
            state_params=[
                StateParams(mean_w=5.0, std_w=3.0),    # OFF (standby)
                StateParams(mean_w=120.0, std_w=20.0), # ON (compressor running)
            ],
            trans_prob=np.array([
                [0.85, 0.15],  # ~25-50 min off
                [0.20, 0.80],  # ~15-30 min on
            ]),
            init_prob=np.array([0.4, 0.6]),
        ),

        # Desert cooler: 2 states (has cycling pump)
        ApplianceHMMParams(
            name="desert_cooler",
            category="cooling",
            n_states=2,
            state_params=[
                StateParams(mean_w=0.0, std_w=5.0),
                StateParams(mean_w=200.0, std_w=30.0),
            ],
            trans_prob=np.array([
                [0.92, 0.08],
                [0.06, 0.94],
            ]),
            init_prob=np.array([0.7, 0.3]),
        ),

        # Submersible pump: high power, short bursts
        ApplianceHMMParams(
            name="submersible_pump",
            category="water",
            n_states=2,
            state_params=[
                StateParams(mean_w=0.0, std_w=5.0),
                StateParams(mean_w=600.0, std_w=80.0),
            ],
            trans_prob=np.array([
                [0.96, 0.04],  # Runs 1-2 times per day
                [0.30, 0.70],  # Runs for 15-30 min
            ]),
            init_prob=np.array([0.95, 0.05]),
        ),

        # Washing machine: multi-state
        ApplianceHMMParams(
            name="washing_machine",
            category="laundry",
            n_states=3,
            state_params=[
                StateParams(mean_w=0.0, std_w=5.0),     # OFF
                StateParams(mean_w=150.0, std_w=30.0),  # Wash/rinse
                StateParams(mean_w=400.0, std_w=50.0),  # Spin
            ],
            trans_prob=np.array([
                [0.95, 0.04, 0.01],
                [0.15, 0.70, 0.15],
                [0.20, 0.10, 0.70],
            ]),
            init_prob=np.array([0.9, 0.08, 0.02]),
        ),

        # Lighting (aggregate): continuous variable
        ApplianceHMMParams(
            name="lighting",
            category="lighting",
            n_states=3,
            state_params=[
                StateParams(mean_w=0.0, std_w=5.0),
                StateParams(mean_w=50.0, std_w=20.0),   # Few lights
                StateParams(mean_w=150.0, std_w=40.0),  # Many lights
            ],
            trans_prob=np.array([
                [0.85, 0.12, 0.03],
                [0.10, 0.80, 0.10],
                [0.05, 0.15, 0.80],
            ]),
            init_prob=np.array([0.3, 0.5, 0.2]),
        ),

        # Electronics (aggregate): TV, chargers, etc.
        ApplianceHMMParams(
            name="electronics",
            category="entertainment",
            n_states=3,
            state_params=[
                StateParams(mean_w=20.0, std_w=10.0),   # Standby
                StateParams(mean_w=80.0, std_w=20.0),   # TV on
                StateParams(mean_w=200.0, std_w=50.0),  # TV + PC/gaming
            ],
            trans_prob=np.array([
                [0.90, 0.08, 0.02],
                [0.08, 0.85, 0.07],
                [0.05, 0.10, 0.85],
            ]),
            init_prob=np.array([0.4, 0.4, 0.2]),
        ),
    ]


def create_default_fhmm() -> FactorialHMM:
    """Create a Factorial HMM with default Indian appliance parameters."""
    params = FactorialHMMParams(
        appliance_params=get_default_appliance_params(),
        background_mean_w=30.0,
        background_std_w=15.0,
        observation_noise_w=10.0,
    )
    return FactorialHMM(params)
