"""
End-to-end disaggregation pipeline.

Combines training, inference, and evaluation into a single interface:
1. Generate synthetic training data
2. Train FHMM model
3. Run disaggregation on test data
4. Evaluate and report results
5. Export trained model
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Union
import json
import numpy as np

from .fhmm import FactorialHMM, FactorialHMMParams, ApplianceHMMParams, StateParams
from .training import TrainingConfig, ModelTrainer, generate_training_data
from .inference import Disaggregator, DisaggregationResult
from .evaluation import EvaluationMetrics, evaluate_disaggregation


@dataclass
class PipelineConfig:
    """Configuration for the disaggregation pipeline."""

    # Training data generation
    n_train_households: int = 100
    n_test_households: int = 20
    train_archetypes: Optional[list[str]] = None  # None = all
    train_seasons: Optional[list[str]] = None     # None = all
    n_days_per_sim: int = 7
    resolution: str = "15min"

    # Training parameters
    training_config: TrainingConfig = field(default_factory=TrainingConfig)

    # Evaluation parameters
    on_threshold_w: float = 10.0

    # Model export
    export_path: Optional[str] = None

    # Random seed
    seed: int = 42


class DisaggregationPipeline:
    """
    End-to-end pipeline for NILM disaggregation.

    Handles the complete workflow:
    1. Generate synthetic training data from HouseholdSimulator
    2. Train FHMM model on synthetic data
    3. Evaluate on held-out test data
    4. Apply to real meter data
    5. Export/import trained models
    """

    def __init__(self, config: Optional[PipelineConfig] = None):
        self.config = config or PipelineConfig()
        self.rng = np.random.default_rng(self.config.seed)

        self.model: Optional[FactorialHMM] = None
        self.disaggregator: Optional[Disaggregator] = None
        self.trainer: Optional[ModelTrainer] = None

        self.train_data: list = []
        self.test_data: list = []
        self.eval_results: Optional[EvaluationMetrics] = None

    def run_full_pipeline(
        self,
        verbose: bool = True,
    ) -> tuple[FactorialHMM, EvaluationMetrics]:
        """
        Run the complete training and evaluation pipeline.

        Args:
            verbose: Print progress messages

        Returns:
            Trained model and evaluation metrics
        """
        if verbose:
            print("=" * 60)
            print("NILM Disaggregation Pipeline")
            print("=" * 60)

        # Step 1: Generate training data
        if verbose:
            print("\n[1/4] Generating synthetic training data...")
        self.train_data = self._generate_data(
            n_households=self.config.n_train_households,
            seed=self.config.seed,
        )
        if verbose:
            print(f"      Generated {len(self.train_data)} training households")

        # Step 2: Generate test data
        if verbose:
            print("\n[2/4] Generating test data...")
        self.test_data = self._generate_data(
            n_households=self.config.n_test_households,
            seed=self.config.seed + 1000,  # Different seed for test
        )
        if verbose:
            print(f"      Generated {len(self.test_data)} test households")

        # Step 3: Train model
        if verbose:
            print("\n[3/4] Training FHMM model...")
        self.train(self.train_data, verbose=verbose)
        if verbose:
            print(f"      Trained model with {len(self.model.appliance_hmms)} appliances")

        # Step 4: Evaluate
        if verbose:
            print("\n[4/4] Evaluating on test data...")
        self.eval_results = self.evaluate(self.test_data, verbose=verbose)

        if verbose:
            print("\n" + self.eval_results.summary())

        # Export if path specified
        if self.config.export_path:
            self.export_model(self.config.export_path)
            if verbose:
                print(f"\nModel exported to: {self.config.export_path}")

        return self.model, self.eval_results

    def _generate_data(
        self,
        n_households: int,
        seed: int,
    ) -> list:
        """Generate synthetic household data."""
        return generate_training_data(
            n_households=n_households,
            archetypes=self.config.train_archetypes,
            seasons=self.config.train_seasons,
            n_days=self.config.n_days_per_sim,
            seed=seed,
        )

    def train(
        self,
        simulation_results: list,
        verbose: bool = False,
    ) -> FactorialHMM:
        """
        Train the FHMM model from simulation data.

        Args:
            simulation_results: List of SimulationResult from HouseholdSimulator
            verbose: Print progress

        Returns:
            Trained FactorialHMM model
        """
        self.trainer = ModelTrainer(self.config.training_config)
        self.model = self.trainer.train_from_simulations(simulation_results)
        self.disaggregator = Disaggregator(self.model)

        if verbose:
            print(f"      Appliances modeled: {self.model.appliance_names}")
            print(f"      Background power: {self.model.params.background_mean_w:.1f} W")

        return self.model

    def evaluate(
        self,
        test_results: list,
        verbose: bool = False,
    ) -> EvaluationMetrics:
        """
        Evaluate the trained model on test data.

        Args:
            test_results: List of SimulationResult (with ground truth)
            verbose: Print progress

        Returns:
            EvaluationMetrics
        """
        if self.disaggregator is None:
            raise ValueError("Model not trained. Call train() first.")

        all_metrics = []

        for i, sim_result in enumerate(test_results):
            # Run disaggregation
            disagg_result = self.disaggregator.disaggregate(
                aggregate_power_w=sim_result.aggregate_power_w,
                time_minutes=sim_result.time_minutes,
                season=sim_result.season,
                archetype=sim_result.archetype,
                resolution_min=sim_result.resolution_min,
            )

            # Evaluate against ground truth
            metrics = evaluate_disaggregation(
                result=disagg_result,
                true_appliance_power=sim_result.appliance_power_w,
                true_category_power=sim_result.category_power_w,
                on_threshold_w=self.config.on_threshold_w,
                resolution_min=sim_result.resolution_min,
            )

            all_metrics.append(metrics)

            if verbose and (i + 1) % 10 == 0:
                print(f"      Evaluated {i + 1}/{len(test_results)} households")

        # Aggregate metrics
        aggregated = self._aggregate_metrics(all_metrics)

        return aggregated

    def _aggregate_metrics(
        self, metrics_list: list[EvaluationMetrics]
    ) -> EvaluationMetrics:
        """Aggregate metrics across multiple test households."""
        if not metrics_list:
            return EvaluationMetrics()

        # Collect per-appliance metrics
        appliance_metrics = {}
        for metrics in metrics_list:
            for name, app_metrics in metrics.appliance_metrics.items():
                if name not in appliance_metrics:
                    appliance_metrics[name] = []
                appliance_metrics[name].append(app_metrics)

        # Average per-appliance
        from .evaluation import ApplianceMetrics

        avg_appliance = {}
        for name, app_list in appliance_metrics.items():
            if not app_list:
                continue

            avg_appliance[name] = ApplianceMetrics(
                name=name,
                category=app_list[0].category,
                accuracy=float(np.mean([m.accuracy for m in app_list])),
                precision=float(np.mean([m.precision for m in app_list])),
                recall=float(np.mean([m.recall for m in app_list])),
                f1_score=float(np.mean([m.f1_score for m in app_list])),
                mae_w=float(np.mean([m.mae_w for m in app_list])),
                rmse_w=float(np.mean([m.rmse_w for m in app_list])),
                nrmse=float(np.mean([m.nrmse for m in app_list])),
                true_energy_kwh=float(np.sum([m.true_energy_kwh for m in app_list])),
                estimated_energy_kwh=float(np.sum([m.estimated_energy_kwh for m in app_list])),
                energy_error_pct=float(np.mean([m.energy_error_pct for m in app_list])),
                true_on_fraction=float(np.mean([m.true_on_fraction for m in app_list])),
                estimated_on_fraction=float(np.mean([m.estimated_on_fraction for m in app_list])),
            )

        # Collect per-category metrics
        category_metrics = {}
        for metrics in metrics_list:
            for name, cat_metrics in metrics.category_metrics.items():
                if name not in category_metrics:
                    category_metrics[name] = []
                category_metrics[name].append(cat_metrics)

        avg_category = {}
        for name, cat_list in category_metrics.items():
            if not cat_list:
                continue

            avg_category[name] = ApplianceMetrics(
                name=name,
                category=name,
                accuracy=float(np.mean([m.accuracy for m in cat_list])),
                precision=float(np.mean([m.precision for m in cat_list])),
                recall=float(np.mean([m.recall for m in cat_list])),
                f1_score=float(np.mean([m.f1_score for m in cat_list])),
                mae_w=float(np.mean([m.mae_w for m in cat_list])),
                rmse_w=float(np.mean([m.rmse_w for m in cat_list])),
                true_energy_kwh=float(np.sum([m.true_energy_kwh for m in cat_list])),
                estimated_energy_kwh=float(np.sum([m.estimated_energy_kwh for m in cat_list])),
                energy_error_pct=float(np.mean([m.energy_error_pct for m in cat_list])),
            )

        # Aggregate overall metrics
        result = EvaluationMetrics(
            appliance_metrics=avg_appliance,
            category_metrics=avg_category,
            total_mae_w=float(np.mean([m.total_mae_w for m in metrics_list])),
            total_rmse_w=float(np.mean([m.total_rmse_w for m in metrics_list])),
            total_energy_error_pct=float(np.mean([m.total_energy_error_pct for m in metrics_list])),
            explained_energy_pct=float(np.mean([m.explained_energy_pct for m in metrics_list])),
            mean_accuracy=float(np.mean([m.mean_accuracy for m in metrics_list])),
            mean_f1=float(np.mean([m.mean_f1 for m in metrics_list])),
            mean_energy_error_pct=float(np.mean([m.mean_energy_error_pct for m in metrics_list])),
            weighted_mae_w=float(np.mean([m.weighted_mae_w for m in metrics_list])),
            weighted_f1=float(np.mean([m.weighted_f1 for m in metrics_list])),
        )

        return result

    def disaggregate(
        self,
        aggregate_power_w: np.ndarray,
        time_minutes: Optional[np.ndarray] = None,
        season: Optional[str] = None,
        archetype: Optional[str] = None,
        resolution_min: int = 15,
    ) -> DisaggregationResult:
        """
        Run disaggregation on new data.

        Args:
            aggregate_power_w: Total power readings
            time_minutes: Time axis (optional)
            season: Season hint
            archetype: Household archetype hint
            resolution_min: Resolution in minutes

        Returns:
            DisaggregationResult
        """
        if self.disaggregator is None:
            raise ValueError("Model not trained. Call train() or load_model() first.")

        return self.disaggregator.disaggregate(
            aggregate_power_w=aggregate_power_w,
            time_minutes=time_minutes,
            season=season,
            archetype=archetype,
            resolution_min=resolution_min,
        )

    def export_model(self, path: Union[str, Path]) -> None:
        """
        Export trained model to file.

        Args:
            path: Output path (JSON for params, NPZ for arrays)
        """
        if self.model is None:
            raise ValueError("No model to export. Train first.")

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        # Convert model params to serializable format
        model_data = {
            "version": "1.0",
            "background_mean_w": float(self.model.params.background_mean_w),
            "background_std_w": float(self.model.params.background_std_w),
            "observation_noise_w": float(self.model.params.observation_noise_w),
            "appliances": [],
        }

        for ap in self.model.params.appliance_params:
            app_data = {
                "name": ap.name,
                "category": ap.category,
                "n_states": int(ap.n_states),
                "state_params": [
                    {"mean_w": float(sp.mean_w), "std_w": float(sp.std_w)}
                    for sp in ap.state_params
                ],
                "trans_prob": ap.trans_prob.tolist(),
                "init_prob": ap.init_prob.tolist(),
            }
            model_data["appliances"].append(app_data)

        # Save as JSON
        with open(path, "w") as f:
            json.dump(model_data, f, indent=2)

    def load_model(self, path: Union[str, Path]) -> FactorialHMM:
        """
        Load trained model from file.

        Args:
            path: Path to model JSON file

        Returns:
            Loaded FactorialHMM
        """
        path = Path(path)

        with open(path) as f:
            model_data = json.load(f)

        # Reconstruct appliance params
        appliance_params = []
        for app_data in model_data["appliances"]:
            state_params = [
                StateParams(mean_w=sp["mean_w"], std_w=sp["std_w"])
                for sp in app_data["state_params"]
            ]

            ap = ApplianceHMMParams(
                name=app_data["name"],
                category=app_data["category"],
                n_states=app_data["n_states"],
                state_params=state_params,
                trans_prob=np.array(app_data["trans_prob"]),
                init_prob=np.array(app_data["init_prob"]),
            )
            appliance_params.append(ap)

        # Create FHMM
        fhmm_params = FactorialHMMParams(
            appliance_params=appliance_params,
            background_mean_w=model_data["background_mean_w"],
            background_std_w=model_data["background_std_w"],
            observation_noise_w=model_data["observation_noise_w"],
        )

        self.model = FactorialHMM(fhmm_params)
        self.disaggregator = Disaggregator(self.model)

        return self.model

    def quick_train(
        self,
        n_households: int = 50,
        verbose: bool = True,
    ) -> FactorialHMM:
        """
        Quick training with minimal data for testing.

        Args:
            n_households: Number of training households
            verbose: Print progress

        Returns:
            Trained model
        """
        if verbose:
            print(f"Quick training with {n_households} households...")

        data = generate_training_data(
            n_households=n_households,
            n_days=3,
            seed=self.config.seed,
        )

        return self.train(data, verbose=verbose)


def run_quick_demo(verbose: bool = True) -> tuple[DisaggregationResult, EvaluationMetrics]:
    """
    Run a quick demonstration of the disaggregation pipeline.

    Returns:
        Disaggregation result and evaluation metrics
    """
    # Create pipeline with small config
    config = PipelineConfig(
        n_train_households=30,
        n_test_households=5,
        n_days_per_sim=3,
        seed=42,
    )

    pipeline = DisaggregationPipeline(config)

    # Run full pipeline
    model, eval_metrics = pipeline.run_full_pipeline(verbose=verbose)

    # Get one disaggregation result for demonstration
    if pipeline.test_data:
        test_sim = pipeline.test_data[0]
        result = pipeline.disaggregate(
            aggregate_power_w=test_sim.aggregate_power_w,
            season=test_sim.season,
            archetype=test_sim.archetype,
        )
        return result, eval_metrics

    return None, eval_metrics
