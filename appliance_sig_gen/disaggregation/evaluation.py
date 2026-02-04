"""
Evaluation metrics for NILM disaggregation.

Standard metrics for comparing disaggregation estimates against ground truth:
- Per-appliance: accuracy, precision, recall, F1, MAE, energy estimation error
- Aggregate: total energy accuracy, proportion of energy correctly assigned
"""

from dataclasses import dataclass, field
from typing import Optional
import numpy as np

from .inference import DisaggregationResult


@dataclass
class ApplianceMetrics:
    """Evaluation metrics for a single appliance."""

    name: str
    category: str

    # State detection metrics (binary: ON/OFF)
    accuracy: float = 0.0
    precision: float = 0.0
    recall: float = 0.0
    f1_score: float = 0.0

    # Power estimation metrics
    mae_w: float = 0.0           # Mean Absolute Error in watts
    rmse_w: float = 0.0          # Root Mean Square Error in watts
    nrmse: float = 0.0           # Normalized RMSE (by mean power)

    # Energy metrics
    true_energy_kwh: float = 0.0
    estimated_energy_kwh: float = 0.0
    energy_error_pct: float = 0.0  # Percentage error in total energy

    # Detection metrics
    true_on_fraction: float = 0.0
    estimated_on_fraction: float = 0.0

    # Counts for confusion matrix
    true_positives: int = 0
    false_positives: int = 0
    true_negatives: int = 0
    false_negatives: int = 0


@dataclass
class EvaluationMetrics:
    """Complete evaluation metrics for a disaggregation result."""

    # Per-appliance metrics
    appliance_metrics: dict[str, ApplianceMetrics] = field(default_factory=dict)

    # Per-category metrics (aggregated)
    category_metrics: dict[str, ApplianceMetrics] = field(default_factory=dict)

    # Aggregate metrics
    total_mae_w: float = 0.0
    total_rmse_w: float = 0.0
    total_energy_error_pct: float = 0.0
    explained_energy_pct: float = 0.0

    # Average metrics across appliances
    mean_accuracy: float = 0.0
    mean_f1: float = 0.0
    mean_energy_error_pct: float = 0.0

    # Weighted metrics (by energy)
    weighted_mae_w: float = 0.0
    weighted_f1: float = 0.0

    def summary(self) -> str:
        """Generate human-readable summary."""
        lines = [
            "Disaggregation Evaluation Results",
            "=" * 60,
            f"",
            f"Aggregate Metrics:",
            f"  Total MAE:           {self.total_mae_w:8.1f} W",
            f"  Total RMSE:          {self.total_rmse_w:8.1f} W",
            f"  Energy Error:        {self.total_energy_error_pct:8.1f}%",
            f"  Explained Energy:    {self.explained_energy_pct:8.1f}%",
            f"",
            f"Average Across Appliances:",
            f"  Mean Accuracy:       {self.mean_accuracy * 100:8.1f}%",
            f"  Mean F1 Score:       {self.mean_f1:8.3f}",
            f"  Mean Energy Error:   {self.mean_energy_error_pct:8.1f}%",
            f"",
            f"Weighted Metrics (by energy):",
            f"  Weighted MAE:        {self.weighted_mae_w:8.1f} W",
            f"  Weighted F1:         {self.weighted_f1:8.3f}",
            f"",
            f"Per-Appliance Results:",
            f"-" * 60,
            f"{'Appliance':<20} {'Acc':>6} {'F1':>6} {'MAE':>8} {'E.Err%':>8}",
            f"-" * 60,
        ]

        # Sort by energy
        sorted_apps = sorted(
            self.appliance_metrics.items(),
            key=lambda x: x[1].true_energy_kwh,
            reverse=True,
        )

        for name, m in sorted_apps:
            lines.append(
                f"{name:<20} {m.accuracy * 100:5.1f}% {m.f1_score:6.3f} "
                f"{m.mae_w:7.1f}W {m.energy_error_pct:7.1f}%"
            )

        if self.category_metrics:
            lines.extend([
                f"",
                f"Per-Category Results:",
                f"-" * 60,
            ])

            for cat, m in sorted(
                self.category_metrics.items(),
                key=lambda x: x[1].true_energy_kwh,
                reverse=True,
            ):
                lines.append(
                    f"{cat:<20} {m.accuracy * 100:5.1f}% {m.f1_score:6.3f} "
                    f"{m.mae_w:7.1f}W {m.energy_error_pct:7.1f}%"
                )

        return "\n".join(lines)


def evaluate_disaggregation(
    result: DisaggregationResult,
    true_appliance_power: dict[str, np.ndarray],
    true_category_power: Optional[dict[str, np.ndarray]] = None,
    on_threshold_w: float = 10.0,
    resolution_min: int = 15,
) -> EvaluationMetrics:
    """
    Evaluate disaggregation result against ground truth.

    Args:
        result: DisaggregationResult from Disaggregator
        true_appliance_power: Ground truth power per appliance
        true_category_power: Ground truth power per category (optional)
        on_threshold_w: Power threshold for ON state
        resolution_min: Resolution in minutes for energy calculation

    Returns:
        EvaluationMetrics with comprehensive metrics
    """
    metrics = EvaluationMetrics()
    interval_hours = resolution_min / 60

    # Per-appliance metrics
    total_true_energy = 0.0
    total_estimated_energy = 0.0
    appliance_weights = []

    for name, estimate in result.appliance_estimates.items():
        # Find matching ground truth
        true_power = _find_matching_power(name, true_appliance_power)

        if true_power is None:
            continue

        # Ensure same length
        min_len = min(len(true_power), len(estimate.power_w))
        true_power = true_power[:min_len]
        est_power = estimate.power_w[:min_len]

        # Compute metrics
        app_metrics = _compute_appliance_metrics(
            name=name,
            category=estimate.category,
            true_power=true_power,
            est_power=est_power,
            on_threshold_w=on_threshold_w,
            interval_hours=interval_hours,
        )

        metrics.appliance_metrics[name] = app_metrics

        # Accumulate for averaging
        total_true_energy += app_metrics.true_energy_kwh
        total_estimated_energy += app_metrics.estimated_energy_kwh
        appliance_weights.append((app_metrics.true_energy_kwh, app_metrics))

    # Per-category metrics
    if true_category_power:
        for cat, true_power in true_category_power.items():
            if cat in result.category_power_w:
                est_power = result.category_power_w[cat]

                min_len = min(len(true_power), len(est_power))
                true_power = true_power[:min_len]
                est_power = est_power[:min_len]

                cat_metrics = _compute_appliance_metrics(
                    name=cat,
                    category=cat,
                    true_power=true_power,
                    est_power=est_power,
                    on_threshold_w=on_threshold_w,
                    interval_hours=interval_hours,
                )

                metrics.category_metrics[cat] = cat_metrics

    # Aggregate metrics
    if metrics.appliance_metrics:
        # Average metrics
        accuracies = [m.accuracy for m in metrics.appliance_metrics.values()]
        f1_scores = [m.f1_score for m in metrics.appliance_metrics.values()]
        energy_errors = [abs(m.energy_error_pct) for m in metrics.appliance_metrics.values()]
        maes = [m.mae_w for m in metrics.appliance_metrics.values()]

        metrics.mean_accuracy = float(np.mean(accuracies))
        metrics.mean_f1 = float(np.mean(f1_scores))
        metrics.mean_energy_error_pct = float(np.mean(energy_errors))

        # Weighted metrics
        if appliance_weights:
            total_weight = sum(w for w, _ in appliance_weights)
            if total_weight > 0:
                metrics.weighted_mae_w = sum(
                    w * m.mae_w for w, m in appliance_weights
                ) / total_weight
                metrics.weighted_f1 = sum(
                    w * m.f1_score for w, m in appliance_weights
                ) / total_weight

        # Total energy error
        if total_true_energy > 0:
            metrics.total_energy_error_pct = (
                (total_estimated_energy - total_true_energy) / total_true_energy * 100
            )

        # Explained energy
        metrics.explained_energy_pct = result.explained_fraction * 100

    # Total reconstruction error
    total_estimated = np.zeros(result.n_timesteps)
    for est in result.appliance_estimates.values():
        min_len = min(len(total_estimated), len(est.power_w))
        total_estimated[:min_len] += est.power_w[:min_len]
    total_estimated += result.background_power_w

    residual = result.aggregate_power_w - total_estimated
    metrics.total_mae_w = float(np.mean(np.abs(residual)))
    metrics.total_rmse_w = float(np.sqrt(np.mean(residual ** 2)))

    return metrics


def _find_matching_power(
    name: str, power_dict: dict[str, np.ndarray]
) -> Optional[np.ndarray]:
    """Find matching ground truth power for an appliance name."""
    # Exact match
    if name in power_dict:
        return power_dict[name]

    # Try with instance suffix removed
    base_name = name.rsplit("_", 1)[0] if name[-1].isdigit() else name

    # Sum all instances
    matching = []
    for key, power in power_dict.items():
        key_base = key.rsplit("_", 1)[0] if key[-1].isdigit() else key
        if key_base == base_name or key_base == name:
            matching.append(power)

    if matching:
        # Return sum of all matching instances
        return sum(matching)

    return None


def _compute_appliance_metrics(
    name: str,
    category: str,
    true_power: np.ndarray,
    est_power: np.ndarray,
    on_threshold_w: float,
    interval_hours: float,
) -> ApplianceMetrics:
    """Compute metrics for a single appliance."""
    metrics = ApplianceMetrics(name=name, category=category)

    # Binary state labels
    true_on = true_power > on_threshold_w
    est_on = est_power > on_threshold_w

    # Confusion matrix
    metrics.true_positives = int(np.sum(true_on & est_on))
    metrics.false_positives = int(np.sum(~true_on & est_on))
    metrics.true_negatives = int(np.sum(~true_on & ~est_on))
    metrics.false_negatives = int(np.sum(true_on & ~est_on))

    # Accuracy
    total = len(true_power)
    if total > 0:
        metrics.accuracy = (metrics.true_positives + metrics.true_negatives) / total

    # Precision, Recall, F1
    if metrics.true_positives + metrics.false_positives > 0:
        metrics.precision = metrics.true_positives / (
            metrics.true_positives + metrics.false_positives
        )

    if metrics.true_positives + metrics.false_negatives > 0:
        metrics.recall = metrics.true_positives / (
            metrics.true_positives + metrics.false_negatives
        )

    if metrics.precision + metrics.recall > 0:
        metrics.f1_score = (
            2 * metrics.precision * metrics.recall
            / (metrics.precision + metrics.recall)
        )

    # Power estimation metrics
    metrics.mae_w = float(np.mean(np.abs(true_power - est_power)))
    metrics.rmse_w = float(np.sqrt(np.mean((true_power - est_power) ** 2)))

    mean_true_power = float(np.mean(true_power))
    if mean_true_power > 0:
        metrics.nrmse = metrics.rmse_w / mean_true_power

    # Energy metrics
    metrics.true_energy_kwh = float(np.sum(true_power) * interval_hours / 1000)
    metrics.estimated_energy_kwh = float(np.sum(est_power) * interval_hours / 1000)

    if metrics.true_energy_kwh > 0:
        metrics.energy_error_pct = (
            (metrics.estimated_energy_kwh - metrics.true_energy_kwh)
            / metrics.true_energy_kwh * 100
        )

    # On fraction
    metrics.true_on_fraction = float(np.mean(true_on))
    metrics.estimated_on_fraction = float(np.mean(est_on))

    return metrics


def per_appliance_metrics(
    results: list[DisaggregationResult],
    ground_truths: list[dict[str, np.ndarray]],
    on_threshold_w: float = 10.0,
) -> dict[str, ApplianceMetrics]:
    """
    Compute aggregated per-appliance metrics across multiple results.

    Args:
        results: List of DisaggregationResult
        ground_truths: List of ground truth dicts (appliance_power_w)
        on_threshold_w: ON state threshold

    Returns:
        Dict mapping appliance name to aggregated ApplianceMetrics
    """
    # Accumulate metrics per appliance
    accumulated = {}

    for result, truth in zip(results, ground_truths):
        eval_metrics = evaluate_disaggregation(
            result=result,
            true_appliance_power=truth,
            on_threshold_w=on_threshold_w,
            resolution_min=result.resolution_min,
        )

        for name, metrics in eval_metrics.appliance_metrics.items():
            if name not in accumulated:
                accumulated[name] = []
            accumulated[name].append(metrics)

    # Average metrics per appliance
    averaged = {}
    for name, metrics_list in accumulated.items():
        n = len(metrics_list)
        if n == 0:
            continue

        avg = ApplianceMetrics(
            name=name,
            category=metrics_list[0].category,
            accuracy=np.mean([m.accuracy for m in metrics_list]),
            precision=np.mean([m.precision for m in metrics_list]),
            recall=np.mean([m.recall for m in metrics_list]),
            f1_score=np.mean([m.f1_score for m in metrics_list]),
            mae_w=np.mean([m.mae_w for m in metrics_list]),
            rmse_w=np.mean([m.rmse_w for m in metrics_list]),
            nrmse=np.mean([m.nrmse for m in metrics_list]),
            true_energy_kwh=np.sum([m.true_energy_kwh for m in metrics_list]),
            estimated_energy_kwh=np.sum([m.estimated_energy_kwh for m in metrics_list]),
            energy_error_pct=np.mean([m.energy_error_pct for m in metrics_list]),
            true_on_fraction=np.mean([m.true_on_fraction for m in metrics_list]),
            estimated_on_fraction=np.mean([m.estimated_on_fraction for m in metrics_list]),
        )
        averaged[name] = avg

    return averaged


def category_metrics(
    results: list[DisaggregationResult],
    ground_truths: list[dict[str, np.ndarray]],
    on_threshold_w: float = 10.0,
) -> dict[str, ApplianceMetrics]:
    """
    Compute aggregated per-category metrics across multiple results.

    Args:
        results: List of DisaggregationResult
        ground_truths: List of ground truth category dicts (category_power_w)
        on_threshold_w: ON state threshold

    Returns:
        Dict mapping category name to aggregated ApplianceMetrics
    """
    accumulated = {}

    for result, truth in zip(results, ground_truths):
        eval_metrics = evaluate_disaggregation(
            result=result,
            true_appliance_power={},  # No appliance-level truth needed
            true_category_power=truth,
            on_threshold_w=on_threshold_w,
            resolution_min=result.resolution_min,
        )

        for name, metrics in eval_metrics.category_metrics.items():
            if name not in accumulated:
                accumulated[name] = []
            accumulated[name].append(metrics)

    # Average metrics per category
    averaged = {}
    for name, metrics_list in accumulated.items():
        n = len(metrics_list)
        if n == 0:
            continue

        avg = ApplianceMetrics(
            name=name,
            category=name,
            accuracy=np.mean([m.accuracy for m in metrics_list]),
            precision=np.mean([m.precision for m in metrics_list]),
            recall=np.mean([m.recall for m in metrics_list]),
            f1_score=np.mean([m.f1_score for m in metrics_list]),
            mae_w=np.mean([m.mae_w for m in metrics_list]),
            rmse_w=np.mean([m.rmse_w for m in metrics_list]),
            true_energy_kwh=np.sum([m.true_energy_kwh for m in metrics_list]),
            estimated_energy_kwh=np.sum([m.estimated_energy_kwh for m in metrics_list]),
            energy_error_pct=np.mean([m.energy_error_pct for m in metrics_list]),
        )
        averaged[name] = avg

    return averaged
