#!/usr/bin/env python
"""Evaluation script for hierarchical traffic demand forecasting."""

import json
import logging
import sys
from pathlib import Path

# Add project root and src/ to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import numpy as np
import torch


class NumpyEncoder(json.JSONEncoder):
    """Custom JSON encoder that handles numpy types."""

    def default(self, obj):
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)

import yaml
from torch.utils.data import DataLoader

from hierarchical_traffic_demand_forecasting_with_graph_informed_reconciliation.data.loader import (
    TrafficDataLoader,
)
from hierarchical_traffic_demand_forecasting_with_graph_informed_reconciliation.data.preprocessing import (
    TrafficDataPreprocessor,
)
from hierarchical_traffic_demand_forecasting_with_graph_informed_reconciliation.evaluation.metrics import (
    MetricsCalculator,
    calculate_coherence_score,
)
from hierarchical_traffic_demand_forecasting_with_graph_informed_reconciliation.models.model import (
    GraphReconciliationModel,
)
from hierarchical_traffic_demand_forecasting_with_graph_informed_reconciliation.utils.config import (
    get_device,
    setup_logging,
)

logger = logging.getLogger(__name__)


def load_config(config_path: str) -> dict:
    """Load configuration from YAML file."""
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    return config


def evaluate_model(
    model: torch.nn.Module,
    test_loader: DataLoader,
    device: torch.device,
    adjacency: torch.Tensor,
    hierarchy_matrices: dict,
    preprocessor: TrafficDataPreprocessor,
) -> dict:
    """
    Evaluate model on test set.

    Args:
        model: Trained model.
        test_loader: Test data loader.
        device: Device to use.
        adjacency: Graph adjacency matrix.
        hierarchy_matrices: Hierarchical aggregation matrices.
        preprocessor: Data preprocessor for inverse transform.

    Returns:
        Dictionary of evaluation metrics.
    """
    model.eval()
    metrics_calculator = MetricsCalculator()

    all_predictions = {"sensor": [], "district": [], "region": []}
    all_targets = []

    logger.info("Running evaluation on test set...")

    with torch.no_grad():
        for batch_x, batch_y in test_loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)

            # Add feature dimension if needed
            if batch_x.dim() == 3:
                batch_x = batch_x.unsqueeze(-1)

            # Forward pass
            predictions = model(batch_x, adjacency, hierarchy_matrices)

            # Store predictions
            all_predictions["sensor"].append(predictions["sensor"].cpu().numpy())
            if "district" in predictions:
                all_predictions["district"].append(predictions["district"].cpu().numpy())
            if "region" in predictions:
                all_predictions["region"].append(predictions["region"].cpu().numpy())

            all_targets.append(batch_y.cpu().numpy())

    # Concatenate all batches
    sensor_pred = np.concatenate(all_predictions["sensor"], axis=0)
    targets = np.concatenate(all_targets, axis=0)

    # Inverse transform to original scale
    sensor_pred_original = preprocessor.inverse_transform(sensor_pred.reshape(-1, sensor_pred.shape[-1]))
    targets_original = preprocessor.inverse_transform(targets.reshape(-1, targets.shape[-1]))

    sensor_pred_original = sensor_pred_original.reshape(sensor_pred.shape)
    targets_original = targets_original.reshape(targets.shape)

    # Calculate standard metrics
    metrics = metrics_calculator.calculate_all_metrics(sensor_pred_original, targets_original)

    # Calculate coherence score if hierarchical predictions are available
    if all_predictions["district"] and all_predictions["region"]:
        district_pred = np.concatenate(all_predictions["district"], axis=0)
        region_pred = np.concatenate(all_predictions["region"], axis=0)

        # Inverse transform hierarchical predictions
        district_pred_original = preprocessor.inverse_transform(
            district_pred.reshape(-1, district_pred.shape[-1])
        )
        region_pred_original = preprocessor.inverse_transform(
            region_pred.reshape(-1, region_pred.shape[-1])
        )

        district_pred_original = district_pred_original.reshape(district_pred.shape)
        region_pred_original = region_pred_original.reshape(region_pred.shape)

        # Calculate coherence
        coherence = calculate_coherence_score(
            sensor_pred_original,
            district_pred_original,
            region_pred_original,
            {
                "sensor_to_district_matrix": hierarchy_matrices["sensor_to_district_matrix"].cpu().numpy(),
                "district_to_region_matrix": hierarchy_matrices["district_to_region_matrix"].cpu().numpy(),
            },
        )
        metrics["coherence_score"] = coherence

    return metrics


def main() -> None:
    """Main evaluation function."""
    try:
        # Setup logging
        setup_logging(log_level="INFO")
        logger.info("Starting evaluation script")

        # Load configuration
        config_path = Path(__file__).parent.parent / "configs" / "default.yaml"
        config = load_config(config_path)

        # Get device
        device = get_device(config.get("device", "cuda"))

        # Data configuration
        data_config = config.get("data", {})
        num_sensors = data_config.get("num_sensors", 325)

        # Model configuration
        model_config = config.get("model", {})
        sequence_length = model_config.get("sequence_length", 12)
        prediction_horizon = model_config.get("prediction_horizon", 12)

        # Training configuration
        train_config = config.get("training", {})
        batch_size = train_config.get("batch_size", 32)
        validation_split = train_config.get("validation_split", 0.2)
        test_split = train_config.get("test_split", 0.1)

        # Load and preprocess data
        logger.info("Loading and preprocessing data...")
        data_loader = TrafficDataLoader(num_sensors=num_sensors)
        data = data_loader.load_data()

        preprocessor = TrafficDataPreprocessor(
            num_sensors=num_sensors,
            normalize=data_config.get("normalize", True),
            normalization_method=data_config.get("normalization_method", "zscore"),
        )
        data_normalized = preprocessor.fit_transform(data)

        # Create datasets
        _, _, test_dataset = data_loader.create_datasets(
            data_normalized,
            sequence_length=sequence_length,
            prediction_horizon=prediction_horizon,
            train_ratio=1.0 - validation_split - test_split,
            val_ratio=validation_split,
        )

        # Create test loader
        test_loader = DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=0,
            pin_memory=False,
        )

        logger.info(f"Test dataset size: {len(test_dataset)}")

        # Build adjacency matrix and hierarchical structure
        adjacency = preprocessor.build_adjacency_matrix(
            threshold=data_config.get("adjacency_threshold", 0.1),
            use_distance_weights=data_config.get("use_distance_weights", True),
            max_neighbors=data_config.get("max_neighbors", 10),
        )

        hierarchy_matrices = preprocessor.create_hierarchical_structure(
            num_districts=10, num_regions=3
        )

        # Move to device
        adjacency = adjacency.to(device)
        for key in ["sensor_to_district_matrix", "district_to_region_matrix"]:
            if key in hierarchy_matrices:
                hierarchy_matrices[key] = torch.FloatTensor(hierarchy_matrices[key]).to(device)

        # Initialize model
        logger.info("Initializing model...")
        model = GraphReconciliationModel(
            num_sensors=num_sensors,
            num_districts=hierarchy_matrices["num_districts"],
            num_regions=hierarchy_matrices["num_regions"],
            input_dim=model_config.get("input_dim", 1),
            hidden_dim=model_config.get("hidden_dim", 64),
            output_dim=model_config.get("output_dim", 1),
            num_gnn_layers=model_config.get("num_gnn_layers", 3),
            num_attention_heads=model_config.get("num_attention_heads", 4),
            sequence_length=sequence_length,
            prediction_horizon=prediction_horizon,
            dropout=model_config.get("dropout", 0.1),
            use_learned_reconciliation=model_config.get("use_learned_reconciliation", True),
        )
        model = model.to(device)

        # Load trained model
        checkpoint_dir = Path(config.get("experiment", {}).get("checkpoint_dir", "checkpoints"))
        checkpoint_path = checkpoint_dir / "best_model.pth"

        if checkpoint_path.exists():
            logger.info(f"Loading model from {checkpoint_path}")
            checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
            model.load_state_dict(checkpoint["model_state_dict"])
            logger.info(f"Model loaded from epoch {checkpoint.get('epoch', 'unknown')}")
        else:
            logger.warning(
                f"No checkpoint found at {checkpoint_path}. Evaluating untrained model."
            )

        # Evaluate model
        metrics = evaluate_model(
            model, test_loader, device, adjacency, hierarchy_matrices, preprocessor
        )

        # Log results
        logger.info("=" * 50)
        logger.info("Evaluation Results:")
        logger.info("=" * 50)
        for metric_name, metric_value in metrics.items():
            logger.info(f"{metric_name.upper()}: {metric_value:.4f}")
        logger.info("=" * 50)

        # Save results
        results_dir = Path("results")
        results_dir.mkdir(exist_ok=True)
        results_path = results_dir / "test_metrics.json"
        with open(results_path, "w") as f:
            json.dump(metrics, f, indent=2, cls=NumpyEncoder)
        logger.info(f"Results saved to {results_path}")

        # Compare with target metrics
        target_metrics = config.get("metrics", {})
        if target_metrics:
            logger.info("\nComparison with Target Metrics:")
            logger.info("-" * 50)
            for key, target_value in target_metrics.items():
                if key in metrics:
                    actual_value = metrics[key]
                    status = "✓" if actual_value <= target_value else "✗"
                    logger.info(
                        f"{key.upper()}: Target={target_value:.4f}, "
                        f"Actual={actual_value:.4f} {status}"
                    )
            logger.info("-" * 50)

        logger.info("Evaluation completed successfully!")

    except Exception as e:
        logger.error(f"Evaluation failed with error: {e}", exc_info=True)
        raise


if __name__ == "__main__":
    main()
