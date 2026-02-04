#!/usr/bin/env python3
"""
Demo: NILM Disaggregation Engine

Demonstrates the Factorial HMM disaggregation pipeline:
1. Generate synthetic training data from HouseholdSimulator
2. Train FHMM model on synthetic data
3. Run disaggregation on test household
4. Evaluate accuracy against ground truth
5. Visualize results

Usage:
    python demo_disaggregation.py
"""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# Import simulator
from appliance_sig_gen.simulator import HouseholdSimulator

# Import disaggregation modules
from appliance_sig_gen.disaggregation import (
    DisaggregationPipeline,
    PipelineConfig,
    FeatureExtractor,
    create_default_fhmm,
    Disaggregator,
    evaluate_disaggregation,
)


def demo_quick_disaggregation():
    """Quick demo using default FHMM parameters (no training)."""
    print("=" * 60)
    print("Demo 1: Quick Disaggregation with Default Model")
    print("=" * 60)

    # Generate a test household
    sim = HouseholdSimulator(seed=42)
    result = sim.simulate(
        archetype_key="upper_middle_metro",
        season="summer",
        n_days=3,
        resolution="15min",
    )

    print(f"\nSimulated household: {result.archetype}")
    print(f"Duration: {result.n_days} days, {result.n_timesteps} intervals")
    print(f"Daily energy: {result.daily_energy_kwh().mean():.1f} kWh/day")

    # Create disaggregator with default model
    disaggregator = Disaggregator(create_default_fhmm())

    # Run disaggregation
    disagg = disaggregator.disaggregate(
        aggregate_power_w=result.aggregate_power_w,
        time_minutes=result.time_minutes,
        season="summer",
        archetype="upper_middle_metro",
        resolution_min=15,
    )

    print(f"\n{disagg.summary()}")

    # Evaluate against ground truth
    metrics = evaluate_disaggregation(
        result=disagg,
        true_appliance_power=result.appliance_power_w,
        true_category_power=result.category_power_w,
        resolution_min=15,
    )

    print(f"\n{metrics.summary()}")

    return result, disagg, metrics


def demo_trained_pipeline():
    """Full demo with trained FHMM pipeline."""
    print("\n" + "=" * 60)
    print("Demo 2: Full Training Pipeline")
    print("=" * 60)

    # Configure pipeline
    config = PipelineConfig(
        n_train_households=50,  # Small for demo
        n_test_households=10,
        n_days_per_sim=5,
        train_archetypes=["upper_middle_metro", "lower_middle_north"],
        train_seasons=["summer", "winter"],
        seed=42,
    )

    # Create and run pipeline
    pipeline = DisaggregationPipeline(config)
    model, eval_metrics = pipeline.run_full_pipeline(verbose=True)

    # Export model
    export_path = Path("trained_models/fhmm_demo.json")
    pipeline.export_model(export_path)
    print(f"\nModel exported to: {export_path}")

    return pipeline, eval_metrics


def demo_feature_extraction():
    """Demonstrate feature extraction from power data."""
    print("\n" + "=" * 60)
    print("Demo 3: Feature Extraction")
    print("=" * 60)

    # Generate sample data
    sim = HouseholdSimulator(seed=123)
    result = sim.simulate("lower_middle_south", season="monsoon", n_days=2)

    # Extract features
    extractor = FeatureExtractor()
    features = extractor.extract(
        power_w=result.aggregate_power_w,
        time_minutes=result.time_minutes,
        season="monsoon",
        archetype="lower_middle_south",
    )

    print(f"\nExtracted {features.n_features} features from {features.n_timesteps} timesteps")
    print(f"\nFeature names:")
    for i, name in enumerate(features.feature_names):
        print(f"  {i:2d}. {name}")

    print(f"\nFeature matrix shape: {features.X.shape}")
    print(f"Sample features (first timestep):")
    for i, (name, val) in enumerate(zip(features.feature_names[:10], features.X[0, :10])):
        print(f"  {name}: {val:.4f}")

    return features


def visualize_disaggregation(sim_result, disagg_result, save_path=None):
    """Create visualization of disaggregation results."""
    print("\n" + "=" * 60)
    print("Creating Visualization")
    print("=" * 60)

    fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)

    time_hours = sim_result.time_minutes / 60

    # Plot 1: Aggregate power comparison
    ax1 = axes[0]
    ax1.plot(time_hours, sim_result.aggregate_power_w, 'b-', alpha=0.7, label='True Aggregate')

    # Reconstruct estimated aggregate
    estimated_total = disagg_result.background_power_w.copy()
    for est in disagg_result.appliance_estimates.values():
        estimated_total += est.power_w
    ax1.plot(time_hours, estimated_total, 'r--', alpha=0.7, label='Estimated Aggregate')

    ax1.set_ylabel('Power (W)')
    ax1.set_title('Aggregate Power: True vs Estimated')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Plot 2: Stacked appliance breakdown (ground truth)
    ax2 = axes[1]

    # Get top appliances by energy
    appliance_energy = {
        name: np.sum(power) for name, power in sim_result.appliance_power_w.items()
    }
    top_appliances = sorted(appliance_energy.keys(), key=lambda x: appliance_energy[x], reverse=True)[:6]

    colors = plt.cm.tab10(np.linspace(0, 1, len(top_appliances)))
    bottom = np.zeros(len(time_hours))

    for i, name in enumerate(top_appliances):
        power = sim_result.appliance_power_w[name]
        ax2.fill_between(time_hours, bottom, bottom + power, alpha=0.7, color=colors[i], label=name)
        bottom += power

    ax2.set_ylabel('Power (W)')
    ax2.set_title('Ground Truth: Appliance Breakdown')
    ax2.legend(loc='upper right', fontsize=8)
    ax2.grid(True, alpha=0.3)

    # Plot 3: Estimated appliance breakdown
    ax3 = axes[2]

    # Get estimated top appliances
    est_energy = {
        name: est.total_energy_kwh for name, est in disagg_result.appliance_estimates.items()
    }
    est_top = sorted(est_energy.keys(), key=lambda x: est_energy[x], reverse=True)[:6]

    bottom = np.zeros(len(time_hours))

    for i, name in enumerate(est_top):
        if name in disagg_result.appliance_estimates:
            power = disagg_result.appliance_estimates[name].power_w
            ax3.fill_between(time_hours, bottom, bottom + power, alpha=0.7, color=colors[i], label=name)
            bottom += power

    ax3.set_xlabel('Time (hours)')
    ax3.set_ylabel('Power (W)')
    ax3.set_title('Estimated: Appliance Breakdown')
    ax3.legend(loc='upper right', fontsize=8)
    ax3.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Figure saved to: {save_path}")

    plt.show()


def visualize_single_appliance(sim_result, disagg_result, appliance_name, save_path=None):
    """Visualize a single appliance: true vs estimated."""
    # Find matching ground truth
    true_power = None
    for name, power in sim_result.appliance_power_w.items():
        if appliance_name in name or name in appliance_name:
            if true_power is None:
                true_power = power.copy()
            else:
                true_power += power

    if true_power is None:
        print(f"Appliance '{appliance_name}' not found in ground truth")
        return

    # Get estimated power
    if appliance_name not in disagg_result.appliance_estimates:
        print(f"Appliance '{appliance_name}' not in estimates")
        return

    est = disagg_result.appliance_estimates[appliance_name]

    fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
    time_hours = sim_result.time_minutes / 60

    # Power comparison
    ax1 = axes[0]
    ax1.plot(time_hours, true_power, 'b-', alpha=0.7, label='True')
    ax1.plot(time_hours, est.power_w, 'r--', alpha=0.7, label='Estimated')
    ax1.set_ylabel('Power (W)')
    ax1.set_title(f'{appliance_name}: True vs Estimated Power')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # State sequence
    ax2 = axes[1]
    ax2.plot(time_hours, est.state_sequence, 'g-', linewidth=1)
    ax2.set_xlabel('Time (hours)')
    ax2.set_ylabel('State')
    ax2.set_title(f'{appliance_name}: Estimated State Sequence')
    ax2.set_yticks(range(max(est.state_sequence) + 1))
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Figure saved to: {save_path}")

    plt.show()


def main():
    """Run all demos."""
    # Create output directory
    Path("figures").mkdir(exist_ok=True)
    Path("trained_models").mkdir(exist_ok=True)

    # Demo 1: Quick disaggregation with default model
    sim_result, disagg_result, metrics = demo_quick_disaggregation()

    # Demo 2: Full training pipeline
    pipeline, eval_metrics = demo_trained_pipeline()

    # Demo 3: Feature extraction
    features = demo_feature_extraction()

    # Visualizations
    print("\n" + "=" * 60)
    print("Creating Visualizations")
    print("=" * 60)

    # Use a test result from the pipeline
    if pipeline.test_data:
        test_sim = pipeline.test_data[0]
        test_disagg = pipeline.disaggregate(
            aggregate_power_w=test_sim.aggregate_power_w,
            season=test_sim.season,
            archetype=test_sim.archetype,
        )

        visualize_disaggregation(
            test_sim, test_disagg,
            save_path="figures/disaggregation_overview.png"
        )

        # Visualize specific appliance if available
        if "inverter_ac" in test_disagg.appliance_estimates:
            visualize_single_appliance(
                test_sim, test_disagg, "inverter_ac",
                save_path="figures/inverter_ac_detail.png"
            )
        elif "refrigerator" in test_disagg.appliance_estimates:
            visualize_single_appliance(
                test_sim, test_disagg, "refrigerator",
                save_path="figures/refrigerator_detail.png"
            )

    print("\n" + "=" * 60)
    print("Demo Complete!")
    print("=" * 60)
    print("\nGenerated files:")
    print("  - trained_models/fhmm_demo.json (trained model)")
    print("  - figures/disaggregation_overview.png")
    print("  - figures/inverter_ac_detail.png or refrigerator_detail.png")


if __name__ == "__main__":
    main()
