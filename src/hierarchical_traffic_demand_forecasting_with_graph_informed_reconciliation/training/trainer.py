"""Training loop for traffic forecasting models."""

import logging
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from hierarchical_traffic_demand_forecasting_with_graph_informed_reconciliation.evaluation.metrics import (
    HierarchicalLoss,
    MetricsCalculator,
)

logger = logging.getLogger(__name__)


class EarlyStopping:
    """Early stopping to stop training when validation loss doesn't improve."""

    def __init__(self, patience: int = 10, min_delta: float = 0.0) -> None:
        """
        Initialize early stopping.

        Args:
            patience: Number of epochs to wait before stopping.
            min_delta: Minimum change in monitored value to qualify as improvement.
        """
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = None
        self.early_stop = False

    def __call__(self, val_loss: float) -> bool:
        """
        Check if training should be stopped.

        Args:
            val_loss: Current validation loss.

        Returns:
            True if training should be stopped.
        """
        if self.best_loss is None:
            self.best_loss = val_loss
        elif val_loss > self.best_loss - self.min_delta:
            self.counter += 1
            if self.counter > self.patience:
                self.early_stop = True
        else:
            self.best_loss = val_loss
            self.counter = 0

        return self.early_stop


class Trainer:
    """Trainer for traffic forecasting models."""

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        optimizer: torch.optim.Optimizer,
        scheduler: Optional[torch.optim.lr_scheduler._LRScheduler],
        device: torch.device,
        adjacency: torch.Tensor,
        hierarchy_matrices: Optional[Dict[str, torch.Tensor]] = None,
        loss_config: Optional[Dict] = None,
        checkpoint_dir: str = "checkpoints",
        gradient_clip_val: float = 1.0,
    ) -> None:
        """
        Initialize the trainer.

        Args:
            model: Model to train.
            train_loader: Training data loader.
            val_loader: Validation data loader.
            optimizer: Optimizer for training.
            scheduler: Learning rate scheduler.
            device: Device to train on.
            adjacency: Graph adjacency matrix.
            hierarchy_matrices: Hierarchical aggregation matrices.
            loss_config: Configuration for loss function.
            checkpoint_dir: Directory to save checkpoints.
            gradient_clip_val: Value for gradient clipping.
        """
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device
        self.adjacency = adjacency.to(device)
        self.hierarchy_matrices = hierarchy_matrices
        self.gradient_clip_val = gradient_clip_val

        # Move hierarchy matrices to device
        if self.hierarchy_matrices is not None:
            for key in ["sensor_to_district_matrix", "district_to_region_matrix"]:
                if key in self.hierarchy_matrices:
                    self.hierarchy_matrices[key] = torch.FloatTensor(
                        self.hierarchy_matrices[key]
                    ).to(device)

        # Initialize loss function
        loss_config = loss_config or {}
        self.criterion = HierarchicalLoss(
            base_loss=loss_config.get("base_loss", "mae"),
            coherence_weight=loss_config.get("coherence_loss_weight", 0.3),
            smoothness_weight=loss_config.get("smoothness_weight", 0.1),
        )

        # Checkpoint directory
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        # Metrics
        self.metrics_calculator = MetricsCalculator()

        # Training history
        self.history = {
            "train_loss": [],
            "val_loss": [],
            "val_mae": [],
            "val_rmse": [],
            "val_mape": [],
        }

        logger.info("Trainer initialized successfully")

    def train_epoch(self) -> float:
        """
        Train for one epoch.

        Returns:
            Average training loss.
        """
        self.model.train()
        total_loss = 0.0
        num_batches = 0

        for batch_x, batch_y in tqdm(self.train_loader, desc="Training", leave=False):
            batch_x = batch_x.to(self.device)
            batch_y = batch_y.to(self.device)

            # Add feature dimension if needed
            if batch_x.dim() == 3:
                batch_x = batch_x.unsqueeze(-1)

            # Forward pass
            self.optimizer.zero_grad()
            predictions = self.model(batch_x, self.adjacency, self.hierarchy_matrices)

            # Calculate loss
            loss = self.criterion(predictions, batch_y, self.hierarchy_matrices)

            # Backward pass
            loss.backward()

            # Gradient clipping
            if self.gradient_clip_val > 0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.gradient_clip_val)

            self.optimizer.step()

            total_loss += loss.item()
            num_batches += 1

        avg_loss = total_loss / num_batches
        return avg_loss

    def validate(self) -> Dict[str, float]:
        """
        Validate the model.

        Returns:
            Dictionary of validation metrics.
        """
        self.model.eval()
        total_loss = 0.0
        num_batches = 0

        all_predictions = []
        all_targets = []

        with torch.no_grad():
            for batch_x, batch_y in tqdm(self.val_loader, desc="Validation", leave=False):
                batch_x = batch_x.to(self.device)
                batch_y = batch_y.to(self.device)

                # Add feature dimension if needed
                if batch_x.dim() == 3:
                    batch_x = batch_x.unsqueeze(-1)

                # Forward pass
                predictions = self.model(batch_x, self.adjacency, self.hierarchy_matrices)

                # Calculate loss
                loss = self.criterion(predictions, batch_y, self.hierarchy_matrices)
                total_loss += loss.item()
                num_batches += 1

                # Store predictions and targets
                all_predictions.append(predictions["sensor"].cpu().numpy())
                all_targets.append(batch_y.cpu().numpy())

        # Aggregate predictions and targets
        all_predictions = np.concatenate(all_predictions, axis=0)
        all_targets = np.concatenate(all_targets, axis=0)

        # Calculate metrics
        metrics = self.metrics_calculator.calculate_all_metrics(all_predictions, all_targets)
        metrics["loss"] = total_loss / num_batches

        return metrics

    def fit(
        self,
        num_epochs: int,
        early_stopping_patience: int = 15,
        log_every_n_steps: int = 10,
        mlflow_tracking: bool = False,
    ) -> Dict[str, list]:
        """
        Train the model for multiple epochs.

        Args:
            num_epochs: Number of epochs to train.
            early_stopping_patience: Patience for early stopping.
            log_every_n_steps: Log every N epochs.
            mlflow_tracking: Whether to log to MLflow.

        Returns:
            Training history dictionary.
        """
        early_stopping = EarlyStopping(patience=early_stopping_patience)
        best_val_loss = float("inf")

        logger.info(f"Starting training for {num_epochs} epochs")

        for epoch in range(num_epochs):
            # Train
            train_loss = self.train_epoch()

            # Validate
            val_metrics = self.validate()

            # Update learning rate
            if self.scheduler is not None:
                if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    self.scheduler.step(val_metrics["loss"])
                else:
                    self.scheduler.step()

            # Log metrics
            self.history["train_loss"].append(train_loss)
            self.history["val_loss"].append(val_metrics["loss"])
            self.history["val_mae"].append(val_metrics["mae"])
            self.history["val_rmse"].append(val_metrics["rmse"])
            self.history["val_mape"].append(val_metrics["mape"])

            if (epoch + 1) % log_every_n_steps == 0:
                logger.info(
                    f"Epoch {epoch + 1}/{num_epochs} - "
                    f"Train Loss: {train_loss:.4f}, "
                    f"Val Loss: {val_metrics['loss']:.4f}, "
                    f"Val MAE: {val_metrics['mae']:.4f}, "
                    f"Val RMSE: {val_metrics['rmse']:.4f}, "
                    f"Val MAPE: {val_metrics['mape']:.4f}"
                )

            # MLflow logging
            if mlflow_tracking:
                try:
                    import mlflow

                    mlflow.log_metric("train_loss", train_loss, step=epoch)
                    mlflow.log_metric("val_loss", val_metrics["loss"], step=epoch)
                    mlflow.log_metric("val_mae", val_metrics["mae"], step=epoch)
                    mlflow.log_metric("val_rmse", val_metrics["rmse"], step=epoch)
                    mlflow.log_metric("val_mape", val_metrics["mape"], step=epoch)
                except Exception as e:
                    logger.warning(f"Failed to log to MLflow: {e}")

            # Save best model
            if val_metrics["loss"] < best_val_loss:
                best_val_loss = val_metrics["loss"]
                self.save_checkpoint("best_model.pth", epoch, val_metrics)
                logger.info(f"Saved best model with val_loss: {best_val_loss:.4f}")

            # Early stopping
            if early_stopping(val_metrics["loss"]):
                logger.info(f"Early stopping triggered at epoch {epoch + 1}")
                break

        logger.info("Training completed")
        return self.history

    def save_checkpoint(
        self, filename: str, epoch: int, metrics: Dict[str, float]
    ) -> None:
        """
        Save model checkpoint.

        Args:
            filename: Name of checkpoint file.
            epoch: Current epoch number.
            metrics: Current validation metrics.
        """
        checkpoint_path = self.checkpoint_dir / filename
        checkpoint = {
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "metrics": metrics,
            "history": self.history,
        }

        if self.scheduler is not None:
            checkpoint["scheduler_state_dict"] = self.scheduler.state_dict()

        torch.save(checkpoint, checkpoint_path)
        logger.info(f"Checkpoint saved to {checkpoint_path}")

    def load_checkpoint(self, filename: str) -> None:
        """
        Load model checkpoint.

        Args:
            filename: Name of checkpoint file to load.
        """
        checkpoint_path = self.checkpoint_dir / filename
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

        if self.scheduler is not None and "scheduler_state_dict" in checkpoint:
            self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

        self.history = checkpoint.get("history", self.history)
        logger.info(f"Checkpoint loaded from {checkpoint_path}")
