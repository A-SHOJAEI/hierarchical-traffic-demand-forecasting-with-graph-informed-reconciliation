"""Tests for training utilities."""

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from hierarchical_traffic_demand_forecasting_with_graph_informed_reconciliation.evaluation.metrics import (
    HierarchicalLoss,
    MetricsCalculator,
    calculate_coherence_score,
)
from hierarchical_traffic_demand_forecasting_with_graph_informed_reconciliation.training.trainer import (
    EarlyStopping,
    Trainer,
)


class TestMetricsCalculator:
    """Tests for MetricsCalculator."""

    def test_mae(self) -> None:
        """Test MAE calculation."""
        calculator = MetricsCalculator()
        predictions = torch.tensor([1.0, 2.0, 3.0, 4.0]).numpy()
        targets = torch.tensor([1.5, 2.5, 2.5, 4.5]).numpy()

        mae = calculator.mae(predictions, targets)
        expected_mae = 0.5
        assert abs(mae - expected_mae) < 1e-6

    def test_rmse(self) -> None:
        """Test RMSE calculation."""
        calculator = MetricsCalculator()
        predictions = torch.tensor([1.0, 2.0, 3.0]).numpy()
        targets = torch.tensor([2.0, 3.0, 4.0]).numpy()

        rmse = calculator.rmse(predictions, targets)
        expected_rmse = 1.0
        assert abs(rmse - expected_rmse) < 1e-6

    def test_mape(self) -> None:
        """Test MAPE calculation."""
        calculator = MetricsCalculator()
        predictions = torch.tensor([9.0, 18.0, 27.0]).numpy()
        targets = torch.tensor([10.0, 20.0, 30.0]).numpy()

        mape = calculator.mape(predictions, targets)
        assert 0 <= mape <= 1

    def test_calculate_all_metrics(self) -> None:
        """Test calculating all metrics at once."""
        calculator = MetricsCalculator()
        predictions = torch.randn(100).numpy()
        targets = predictions + torch.randn(100).numpy() * 0.1

        metrics = calculator.calculate_all_metrics(predictions, targets)

        assert "mae" in metrics
        assert "rmse" in metrics
        assert "mape" in metrics
        assert "smape" in metrics


class TestCoherenceScore:
    """Tests for coherence score calculation."""

    def test_coherence_score(self, hierarchy_matrices: dict) -> None:
        """Test coherence score calculation."""
        batch_size = 8
        horizon = 6
        num_sensors = 50
        num_districts = 5
        num_regions = 2

        sensor_pred = torch.randn(batch_size, horizon, num_sensors).numpy()
        district_pred = torch.randn(batch_size, horizon, num_districts).numpy()
        region_pred = torch.randn(batch_size, horizon, num_regions).numpy()

        score = calculate_coherence_score(
            sensor_pred, district_pred, region_pred, hierarchy_matrices
        )

        assert 0 <= score <= 1
        assert isinstance(score, float)


class TestHierarchicalLoss:
    """Tests for HierarchicalLoss."""

    def test_initialization(self) -> None:
        """Test loss initialization."""
        loss = HierarchicalLoss(
            base_loss="mae", coherence_weight=0.3, smoothness_weight=0.1
        )
        assert loss.base_loss == "mae"
        assert loss.coherence_weight == 0.3
        assert loss.smoothness_weight == 0.1

    def test_forward_sensor_only(self) -> None:
        """Test loss calculation with sensor predictions only."""
        loss_fn = HierarchicalLoss(base_loss="mae")

        batch_size = 8
        horizon = 6
        num_sensors = 50

        predictions = {"sensor": torch.randn(batch_size, horizon, num_sensors)}
        targets = torch.randn(batch_size, horizon, num_sensors)

        loss = loss_fn(predictions, targets)

        assert loss.item() > 0
        assert not torch.isnan(loss)

    def test_forward_with_hierarchy(self, hierarchy_matrices: dict) -> None:
        """Test loss calculation with hierarchical predictions."""
        loss_fn = HierarchicalLoss(
            base_loss="mae", coherence_weight=0.3, smoothness_weight=0.1
        )

        batch_size = 8
        horizon = 6
        num_sensors = 50
        num_districts = 5
        num_regions = 2

        predictions = {
            "sensor": torch.randn(batch_size, horizon, num_sensors),
            "district": torch.randn(batch_size, horizon, num_districts),
            "region": torch.randn(batch_size, horizon, num_regions),
        }
        targets = torch.randn(batch_size, horizon, num_sensors)

        hierarchy_tensors = {
            "sensor_to_district_matrix": torch.FloatTensor(
                hierarchy_matrices["sensor_to_district_matrix"]
            ),
            "district_to_region_matrix": torch.FloatTensor(
                hierarchy_matrices["district_to_region_matrix"]
            ),
        }

        loss = loss_fn(predictions, targets, hierarchy_tensors)

        assert loss.item() > 0
        assert not torch.isnan(loss)


class TestEarlyStopping:
    """Tests for EarlyStopping."""

    def test_initialization(self) -> None:
        """Test early stopping initialization."""
        early_stop = EarlyStopping(patience=5, min_delta=0.001)
        assert early_stop.patience == 5
        assert early_stop.min_delta == 0.001
        assert early_stop.early_stop is False

    def test_early_stopping_triggers(self) -> None:
        """Test that early stopping triggers correctly."""
        early_stop = EarlyStopping(patience=3)

        # Improving loss
        assert not early_stop(1.0)
        assert not early_stop(0.9)
        assert not early_stop(0.8)

        # Worsening loss
        assert not early_stop(0.85)
        assert not early_stop(0.85)
        assert not early_stop(0.85)
        assert early_stop(0.85)  # Should trigger after patience

    def test_early_stopping_resets(self) -> None:
        """Test that counter resets on improvement."""
        early_stop = EarlyStopping(patience=3)

        assert not early_stop(1.0)
        assert not early_stop(0.9)
        assert not early_stop(0.95)  # Worse
        assert not early_stop(0.96)  # Worse
        assert not early_stop(0.85)  # Better - should reset counter
        assert not early_stop(0.90)  # Worse
        assert not early_stop(0.90)  # Worse


class TestTrainer:
    """Tests for Trainer."""

    def test_trainer_initialization(
        self,
        sample_model: torch.nn.Module,
        sample_config: dict,
        adjacency_matrix: torch.Tensor,
        device: torch.device,
    ) -> None:
        """Test trainer initialization."""
        # Create dummy data loaders
        dummy_x = torch.randn(32, sample_config["sequence_length"], sample_config["num_sensors"])
        dummy_y = torch.randn(32, sample_config["prediction_horizon"], sample_config["num_sensors"])
        dataset = TensorDataset(dummy_x, dummy_y)
        train_loader = DataLoader(dataset, batch_size=8)
        val_loader = DataLoader(dataset, batch_size=8)

        optimizer = torch.optim.Adam(sample_model.parameters(), lr=0.001)

        trainer = Trainer(
            model=sample_model,
            train_loader=train_loader,
            val_loader=val_loader,
            optimizer=optimizer,
            scheduler=None,
            device=device,
            adjacency=adjacency_matrix,
            hierarchy_matrices=None,
        )

        assert trainer.model is not None
        assert trainer.optimizer is not None

    def test_trainer_single_epoch(
        self,
        sample_model: torch.nn.Module,
        sample_config: dict,
        adjacency_matrix: torch.Tensor,
        device: torch.device,
    ) -> None:
        """Test training for a single epoch."""
        # Create dummy data loaders
        dummy_x = torch.randn(32, sample_config["sequence_length"], sample_config["num_sensors"])
        dummy_y = torch.randn(32, sample_config["prediction_horizon"], sample_config["num_sensors"])
        dataset = TensorDataset(dummy_x, dummy_y)
        train_loader = DataLoader(dataset, batch_size=8)
        val_loader = DataLoader(dataset, batch_size=8)

        optimizer = torch.optim.Adam(sample_model.parameters(), lr=0.001)

        trainer = Trainer(
            model=sample_model,
            train_loader=train_loader,
            val_loader=val_loader,
            optimizer=optimizer,
            scheduler=None,
            device=device,
            adjacency=adjacency_matrix,
            hierarchy_matrices=None,
        )

        # Train for one epoch
        train_loss = trainer.train_epoch()
        assert train_loss > 0

        # Validate
        val_metrics = trainer.validate()
        assert "mae" in val_metrics
        assert "rmse" in val_metrics
        assert val_metrics["mae"] > 0

    def test_trainer_fit(
        self,
        sample_model: torch.nn.Module,
        sample_config: dict,
        adjacency_matrix: torch.Tensor,
        device: torch.device,
    ) -> None:
        """Test full training loop."""
        # Create dummy data loaders
        dummy_x = torch.randn(32, sample_config["sequence_length"], sample_config["num_sensors"])
        dummy_y = torch.randn(32, sample_config["prediction_horizon"], sample_config["num_sensors"])
        dataset = TensorDataset(dummy_x, dummy_y)
        train_loader = DataLoader(dataset, batch_size=8)
        val_loader = DataLoader(dataset, batch_size=8)

        optimizer = torch.optim.Adam(sample_model.parameters(), lr=0.001)

        trainer = Trainer(
            model=sample_model,
            train_loader=train_loader,
            val_loader=val_loader,
            optimizer=optimizer,
            scheduler=None,
            device=device,
            adjacency=adjacency_matrix,
            hierarchy_matrices=None,
            checkpoint_dir="checkpoints/test",
        )

        # Train for a few epochs
        history = trainer.fit(num_epochs=3, early_stopping_patience=10, mlflow_tracking=False)

        assert "train_loss" in history
        assert "val_loss" in history
        assert len(history["train_loss"]) == 3
        assert len(history["val_loss"]) == 3
