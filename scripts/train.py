#!/usr/bin/env python
"""Training script for hierarchical traffic demand forecasting."""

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
from hierarchical_traffic_demand_forecasting_with_graph_informed_reconciliation.models.model import (
    GraphReconciliationModel,
)
from hierarchical_traffic_demand_forecasting_with_graph_informed_reconciliation.training.trainer import (
    Trainer,
)
from hierarchical_traffic_demand_forecasting_with_graph_informed_reconciliation.utils.config import (
    get_device,
    set_random_seeds,
    setup_logging,
)

logger = logging.getLogger(__name__)


def load_config(config_path: str) -> dict:
    """Load configuration from YAML file."""
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    return config


def main() -> None:
    """Main training function."""
    try:
        # Setup logging
        setup_logging(log_level="INFO")
        logger.info("Starting training script")

        # Load configuration
        config_path = Path(__file__).parent.parent / "configs" / "default.yaml"
        config = load_config(config_path)
        logger.info(f"Configuration loaded from {config_path}")

        # Set random seeds for reproducibility
        seed = config.get("seed", 42)
        set_random_seeds(seed)

        # Get device
        device_str = config.get("device", "cuda")
        device = get_device(device_str)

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
        num_epochs = train_config.get("num_epochs", 100)
        learning_rate = train_config.get("learning_rate", 0.001)
        weight_decay = train_config.get("weight_decay", 0.00001)
        early_stopping_patience = train_config.get("early_stopping_patience", 15)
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
        train_dataset, val_dataset, test_dataset = data_loader.create_datasets(
            data_normalized,
            sequence_length=sequence_length,
            prediction_horizon=prediction_horizon,
            train_ratio=1.0 - validation_split - test_split,
            val_ratio=validation_split,
        )

        # Create data loaders
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=config.get("num_workers", 0),
            pin_memory=config.get("pin_memory", False),
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=config.get("num_workers", 0),
            pin_memory=config.get("pin_memory", False),
        )

        logger.info(
            f"Data loaded - Train: {len(train_dataset)}, "
            f"Val: {len(val_dataset)}, Test: {len(test_dataset)}"
        )

        # Build adjacency matrix and hierarchical structure
        logger.info("Building graph adjacency matrix and hierarchical structure...")
        adjacency = preprocessor.build_adjacency_matrix(
            threshold=data_config.get("adjacency_threshold", 0.1),
            use_distance_weights=data_config.get("use_distance_weights", True),
            max_neighbors=data_config.get("max_neighbors", 10),
        )

        hierarchy_matrices = preprocessor.create_hierarchical_structure(
            num_districts=10, num_regions=3
        )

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

        # Move model to device
        model = model.to(device)
        logger.info(f"Model initialized with {sum(p.numel() for p in model.parameters())} parameters")

        # Initialize optimizer
        optimizer_config = config.get("optimizer", {})
        optimizer_name = optimizer_config.get("name", "adamw").lower()

        if optimizer_name == "adamw":
            optimizer = torch.optim.AdamW(
                model.parameters(),
                lr=learning_rate,
                weight_decay=weight_decay,
                betas=optimizer_config.get("betas", [0.9, 0.999]),
                eps=optimizer_config.get("eps", 0.00000001),
            )
        elif optimizer_name == "adam":
            optimizer = torch.optim.Adam(
                model.parameters(),
                lr=learning_rate,
                weight_decay=weight_decay,
            )
        else:
            raise ValueError(f"Unknown optimizer: {optimizer_name}")

        # Initialize scheduler
        scheduler_config = config.get("scheduler", {})
        scheduler_name = scheduler_config.get("name", "reduce_on_plateau").lower()

        if scheduler_name == "reduce_on_plateau":
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer,
                mode=scheduler_config.get("mode", "min"),
                factor=scheduler_config.get("factor", 0.5),
                patience=scheduler_config.get("patience", 10),
                min_lr=scheduler_config.get("min_lr", 0.0000001),
            )
        elif scheduler_name == "cosine":
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=num_epochs
            )
        else:
            scheduler = None

        # Initialize trainer
        logger.info("Initializing trainer...")
        trainer = Trainer(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            optimizer=optimizer,
            scheduler=scheduler,
            device=device,
            adjacency=adjacency,
            hierarchy_matrices=hierarchy_matrices,
            loss_config=config.get("loss", {}),
            checkpoint_dir=config.get("experiment", {}).get("checkpoint_dir", "checkpoints"),
            gradient_clip_val=train_config.get("gradient_clip_val", 1.0),
        )

        # Start MLflow tracking (with error handling)
        mlflow_tracking = False
        try:
            import mlflow

            experiment_config = config.get("experiment", {})
            experiment_name = experiment_config.get("name", "graph_reconciliation_traffic")

            mlflow.set_experiment(experiment_name)
            mlflow.start_run()

            # Log parameters
            mlflow.log_params(
                {
                    "num_sensors": num_sensors,
                    "sequence_length": sequence_length,
                    "prediction_horizon": prediction_horizon,
                    "batch_size": batch_size,
                    "learning_rate": learning_rate,
                    "num_epochs": num_epochs,
                    "hidden_dim": model_config.get("hidden_dim", 64),
                    "num_gnn_layers": model_config.get("num_gnn_layers", 3),
                }
            )

            mlflow_tracking = True
            logger.info("MLflow tracking enabled")
        except Exception as e:
            logger.warning(f"MLflow tracking disabled: {e}")

        # Train model
        logger.info("Starting training...")
        history = trainer.fit(
            num_epochs=num_epochs,
            early_stopping_patience=early_stopping_patience,
            log_every_n_steps=config.get("experiment", {}).get("log_every_n_steps", 10),
            mlflow_tracking=mlflow_tracking,
        )

        # Save training history
        results_dir = Path("results")
        results_dir.mkdir(exist_ok=True)
        history_path = results_dir / "training_history.json"
        with open(history_path, "w") as f:
            json.dump(history, f, indent=2, cls=NumpyEncoder)
        logger.info(f"Training history saved to {history_path}")

        # Final evaluation
        logger.info("Running final evaluation...")
        final_metrics = trainer.validate()
        logger.info(
            f"Final validation metrics - "
            f"MAE: {final_metrics['mae']:.4f}, "
            f"RMSE: {final_metrics['rmse']:.4f}, "
            f"MAPE: {final_metrics['mape']:.4f}"
        )

        # Save final metrics
        metrics_path = results_dir / "final_metrics.json"
        with open(metrics_path, "w") as f:
            json.dump(final_metrics, f, indent=2, cls=NumpyEncoder)
        logger.info(f"Final metrics saved to {metrics_path}")

        # End MLflow run
        if mlflow_tracking:
            try:
                mlflow.log_metrics(
                    {
                        "final_mae": final_metrics["mae"],
                        "final_rmse": final_metrics["rmse"],
                        "final_mape": final_metrics["mape"],
                    }
                )
                mlflow.end_run()
            except Exception as e:
                logger.warning(f"Failed to finalize MLflow run: {e}")

        logger.info("Training script completed successfully!")

    except Exception as e:
        logger.error(f"Training failed with error: {e}", exc_info=True)
        raise


if __name__ == "__main__":
    main()
