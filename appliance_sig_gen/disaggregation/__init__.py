"""
Disaggregation Engine for India NILM

Factorial HMM-based disaggregation trained on synthetic household data
to decompose 15-minute smart meter readings into appliance-level consumption.

Key Components:
- FeatureExtractor: Extract time-series features from aggregate power data
- ApplianceHMM: Single-appliance Hidden Markov Model
- FactorialHMM: Composed model for multiple appliances
- DisaggregationPipeline: End-to-end training and inference

Target Appliances (15-min resolution feasibility):
- HIGH confidence: AC, geyser, submersible pump (high power, distinctive patterns)
- MEDIUM confidence: refrigerator, desert cooler, washing machine (cycling patterns)
- LOW confidence: lighting, electronics, fans (grouped as categories)
"""

from .features import FeatureExtractor, FeatureConfig
from .fhmm import ApplianceHMM, FactorialHMM, ApplianceState, create_default_fhmm
from .training import TrainingConfig, ModelTrainer
from .inference import DisaggregationResult, Disaggregator
from .evaluation import (
    EvaluationMetrics,
    evaluate_disaggregation,
    per_appliance_metrics,
    category_metrics,
)
from .pipeline import DisaggregationPipeline, PipelineConfig

__all__ = [
    # Features
    "FeatureExtractor",
    "FeatureConfig",
    # Models
    "ApplianceHMM",
    "FactorialHMM",
    "ApplianceState",
    "create_default_fhmm",
    # Training
    "TrainingConfig",
    "ModelTrainer",
    # Inference
    "DisaggregationResult",
    "Disaggregator",
    # Evaluation
    "EvaluationMetrics",
    "evaluate_disaggregation",
    "per_appliance_metrics",
    "category_metrics",
    # Pipeline
    "DisaggregationPipeline",
    "PipelineConfig",
]
