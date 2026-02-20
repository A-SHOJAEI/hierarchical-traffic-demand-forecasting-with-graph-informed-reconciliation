"""Evaluation metrics for hierarchical traffic forecasting."""

import logging
from typing import Dict

import numpy as np
import torch

logger = logging.getLogger(__name__)


class MetricsCalculator:
    """Calculator for traffic forecasting evaluation metrics."""

    def __init__(self) -> None:
        """Initialize the metrics calculator."""
        pass

    @staticmethod
    def mae(predictions: np.ndarray, targets: np.ndarray) -> float:
        """
        Calculate Mean Absolute Error.

        Args:
            predictions: Predicted values.
            targets: Ground truth values.

        Returns:
            MAE score.
        """
        return np.mean(np.abs(predictions - targets))

    @staticmethod
    def rmse(predictions: np.ndarray, targets: np.ndarray) -> float:
        """
        Calculate Root Mean Squared Error.

        Args:
            predictions: Predicted values.
            targets: Ground truth values.

        Returns:
            RMSE score.
        """
        return np.sqrt(np.mean((predictions - targets) ** 2))

    @staticmethod
    def mape(predictions: np.ndarray, targets: np.ndarray, epsilon: float = 1e-8) -> float:
        """
        Calculate Mean Absolute Percentage Error.

        Args:
            predictions: Predicted values.
            targets: Ground truth values.
            epsilon: Small value to avoid division by zero.

        Returns:
            MAPE score.
        """
        return np.mean(np.abs((targets - predictions) / (targets + epsilon)))

    @staticmethod
    def smape(predictions: np.ndarray, targets: np.ndarray, epsilon: float = 1e-8) -> float:
        """
        Calculate Symmetric Mean Absolute Percentage Error.

        Args:
            predictions: Predicted values.
            targets: Ground truth values.
            epsilon: Small value to avoid division by zero.

        Returns:
            SMAPE score.
        """
        denominator = (np.abs(targets) + np.abs(predictions)) / 2.0 + epsilon
        return np.mean(np.abs(targets - predictions) / denominator)

    def calculate_all_metrics(
        self, predictions: np.ndarray, targets: np.ndarray
    ) -> Dict[str, float]:
        """
        Calculate all metrics at once.

        Args:
            predictions: Predicted values.
            targets: Ground truth values.

        Returns:
            Dictionary containing all metric scores.
        """
        metrics = {
            "mae": self.mae(predictions, targets),
            "rmse": self.rmse(predictions, targets),
            "mape": self.mape(predictions, targets),
            "smape": self.smape(predictions, targets),
        }
        return metrics


def calculate_coherence_score(
    sensor_predictions: np.ndarray,
    district_predictions: np.ndarray,
    region_predictions: np.ndarray,
    hierarchy_matrices: Dict[str, np.ndarray],
) -> float:
    """
    Calculate hierarchical coherence score.

    This metric measures how well the predictions at different hierarchy levels
    are consistent with each other (i.e., district predictions should aggregate
    to region predictions, and sensor predictions should aggregate to district).

    Args:
        sensor_predictions: Sensor-level predictions of shape (batch, horizon, num_sensors).
        district_predictions: District-level predictions of shape (batch, horizon, num_districts).
        region_predictions: Region-level predictions of shape (batch, horizon, num_regions).
        hierarchy_matrices: Dictionary with aggregation matrices.

    Returns:
        Coherence score between 0 and 1 (higher is better).
    """
    sensor_to_district = hierarchy_matrices["sensor_to_district_matrix"]
    district_to_region = hierarchy_matrices["district_to_region_matrix"]

    # Aggregate sensor predictions to district level
    aggregated_districts = np.einsum("ij,bkj->bki", sensor_to_district, sensor_predictions)

    # Aggregate district predictions to region level
    aggregated_regions = np.einsum("ij,bkj->bki", district_to_region, district_predictions)

    # Calculate coherence as inverse of aggregation error
    district_coherence = 1.0 / (
        1.0 + np.mean(np.abs(aggregated_districts - district_predictions))
    )
    region_coherence = 1.0 / (1.0 + np.mean(np.abs(aggregated_regions - region_predictions)))

    # Average coherence across levels
    coherence_score = (district_coherence + region_coherence) / 2.0

    return float(coherence_score)


def calculate_temporal_smoothness(predictions: np.ndarray) -> float:
    """
    Calculate temporal smoothness of predictions.

    Measures how smooth the predictions are over time (lower is smoother).

    Args:
        predictions: Predictions of shape (batch, horizon, num_sensors).

    Returns:
        Temporal smoothness score (lower is better).
    """
    # Calculate first-order differences
    temporal_diff = np.diff(predictions, axis=1)
    smoothness = np.mean(np.abs(temporal_diff))
    return float(smoothness)


class HierarchicalLoss(torch.nn.Module):
    """
    Loss function combining base forecasting loss with hierarchical coherence.
    """

    def __init__(
        self,
        base_loss: str = "mae",
        coherence_weight: float = 0.3,
        smoothness_weight: float = 0.1,
    ) -> None:
        """
        Initialize the hierarchical loss.

        Args:
            base_loss: Base loss function ("mae" or "mse").
            coherence_weight: Weight for coherence loss term.
            smoothness_weight: Weight for temporal smoothness term.
        """
        super().__init__()
        self.base_loss = base_loss
        self.coherence_weight = coherence_weight
        self.smoothness_weight = smoothness_weight

        if base_loss == "mae":
            self.base_criterion = torch.nn.L1Loss()
        elif base_loss == "mse":
            self.base_criterion = torch.nn.MSELoss()
        else:
            raise ValueError(f"Unknown base loss: {base_loss}")

        logger.info(
            f"Initialized HierarchicalLoss with base={base_loss}, "
            f"coherence_weight={coherence_weight}, smoothness_weight={smoothness_weight}"
        )

    def forward(
        self,
        predictions: Dict[str, torch.Tensor],
        targets: torch.Tensor,
        hierarchy_matrices: Dict[str, torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Calculate the total loss.

        Args:
            predictions: Dictionary with predictions at different levels.
            targets: Ground truth sensor-level targets.
            hierarchy_matrices: Optional hierarchy aggregation matrices.

        Returns:
            Total loss value.
        """
        # Base forecasting loss at sensor level
        sensor_pred = predictions["sensor"]
        base_loss = self.base_criterion(sensor_pred, targets)

        total_loss = base_loss

        # Add coherence loss if hierarchical predictions are available
        if "district" in predictions and "region" in predictions and hierarchy_matrices is not None:
            sensor_to_district = hierarchy_matrices["sensor_to_district_matrix"]
            district_to_region = hierarchy_matrices["district_to_region_matrix"]

            # Aggregate sensor predictions to district level
            aggregated_districts = torch.einsum("ij,bkj->bki", sensor_to_district, sensor_pred)
            district_coherence_loss = self.base_criterion(
                predictions["district"], aggregated_districts
            )

            # Aggregate district predictions to region level
            aggregated_regions = torch.einsum(
                "ij,bkj->bki", district_to_region, predictions["district"]
            )
            region_coherence_loss = self.base_criterion(
                predictions["region"], aggregated_regions
            )

            coherence_loss = (district_coherence_loss + region_coherence_loss) / 2.0
            total_loss = total_loss + self.coherence_weight * coherence_loss

        # Add temporal smoothness penalty
        if self.smoothness_weight > 0:
            temporal_diff = sensor_pred[:, 1:, :] - sensor_pred[:, :-1, :]
            smoothness_loss = torch.mean(torch.abs(temporal_diff))
            total_loss = total_loss + self.smoothness_weight * smoothness_loss

        return total_loss
