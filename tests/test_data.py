"""Tests for data loading and preprocessing."""

import numpy as np
import pytest
import torch

from hierarchical_traffic_demand_forecasting_with_graph_informed_reconciliation.data.loader import (
    TrafficDataLoader,
    TrafficDataset,
)
from hierarchical_traffic_demand_forecasting_with_graph_informed_reconciliation.data.preprocessing import (
    TrafficDataPreprocessor,
)


class TestTrafficDataLoader:
    """Tests for TrafficDataLoader."""

    def test_initialization(self) -> None:
        """Test data loader initialization."""
        loader = TrafficDataLoader(num_sensors=100, num_timesteps=1000)
        assert loader.num_sensors == 100
        assert loader.num_timesteps == 1000

    def test_generate_synthetic_data(self, sample_config: dict) -> None:
        """Test synthetic data generation."""
        loader = TrafficDataLoader(
            num_sensors=sample_config["num_sensors"],
            num_timesteps=sample_config["num_timesteps"],
        )
        data = loader.generate_synthetic_data(seed=42)

        assert data.shape == (sample_config["num_timesteps"], sample_config["num_sensors"])
        assert np.all(data >= 0), "Traffic flow should be non-negative"
        assert not np.any(np.isnan(data)), "Data should not contain NaN values"

    def test_create_datasets(self, sample_data: np.ndarray, sample_config: dict) -> None:
        """Test dataset creation."""
        loader = TrafficDataLoader(
            num_sensors=sample_config["num_sensors"],
            num_timesteps=sample_config["num_timesteps"],
        )

        train_ds, val_ds, test_ds = loader.create_datasets(
            sample_data,
            sequence_length=sample_config["sequence_length"],
            prediction_horizon=sample_config["prediction_horizon"],
            train_ratio=0.7,
            val_ratio=0.2,
        )

        assert len(train_ds) > 0
        assert len(val_ds) > 0
        assert len(test_ds) > 0


class TestTrafficDataset:
    """Tests for TrafficDataset."""

    def test_dataset_creation(self, sample_data: np.ndarray, sample_config: dict) -> None:
        """Test dataset creation."""
        dataset = TrafficDataset(
            sample_data,
            sequence_length=sample_config["sequence_length"],
            prediction_horizon=sample_config["prediction_horizon"],
        )

        assert len(dataset) > 0

    def test_dataset_getitem(self, sample_data: np.ndarray, sample_config: dict) -> None:
        """Test dataset item retrieval."""
        dataset = TrafficDataset(
            sample_data,
            sequence_length=sample_config["sequence_length"],
            prediction_horizon=sample_config["prediction_horizon"],
        )

        x, y = dataset[0]

        assert x.shape == (sample_config["sequence_length"], sample_config["num_sensors"])
        assert y.shape == (sample_config["prediction_horizon"], sample_config["num_sensors"])
        assert isinstance(x, torch.Tensor)
        assert isinstance(y, torch.Tensor)

    def test_dataset_invalid_length(self, sample_config: dict) -> None:
        """Test dataset with invalid data length."""
        short_data = np.random.randn(10, sample_config["num_sensors"])

        with pytest.raises(ValueError):
            TrafficDataset(
                short_data,
                sequence_length=sample_config["sequence_length"],
                prediction_horizon=sample_config["prediction_horizon"],
            )


class TestTrafficDataPreprocessor:
    """Tests for TrafficDataPreprocessor."""

    def test_initialization(self, sample_config: dict) -> None:
        """Test preprocessor initialization."""
        preprocessor = TrafficDataPreprocessor(
            num_sensors=sample_config["num_sensors"], normalize=True
        )
        assert preprocessor.num_sensors == sample_config["num_sensors"]
        assert preprocessor.normalize is True

    def test_fit_transform(
        self, sample_data: np.ndarray, preprocessor: TrafficDataPreprocessor
    ) -> None:
        """Test data normalization."""
        normalized = preprocessor.fit_transform(sample_data)

        assert normalized.shape == sample_data.shape
        assert preprocessor.scaler is not None

        # Check that data is approximately normalized
        assert abs(normalized.mean()) < 1.0, "Mean should be close to 0"
        assert abs(normalized.std() - 1.0) < 0.5, "Std should be close to 1"

    def test_inverse_transform(
        self, sample_data: np.ndarray, preprocessor: TrafficDataPreprocessor
    ) -> None:
        """Test inverse transformation."""
        normalized = preprocessor.fit_transform(sample_data)
        denormalized = preprocessor.inverse_transform(normalized)

        np.testing.assert_array_almost_equal(sample_data, denormalized, decimal=5)

    def test_build_adjacency_matrix(self, preprocessor: TrafficDataPreprocessor) -> None:
        """Test adjacency matrix construction."""
        adjacency = preprocessor.build_adjacency_matrix(threshold=0.1, max_neighbors=5)

        assert adjacency.shape == (preprocessor.num_sensors, preprocessor.num_sensors)
        assert isinstance(adjacency, torch.Tensor)

        # Check properties
        adjacency_np = adjacency.numpy()
        assert np.all(adjacency_np >= 0), "Adjacency should be non-negative"
        assert np.all(np.diag(adjacency_np) == 0), "No self-loops"

    def test_create_hierarchical_structure(
        self, preprocessor: TrafficDataPreprocessor
    ) -> None:
        """Test hierarchical structure creation."""
        hierarchy = preprocessor.create_hierarchical_structure(
            num_districts=5, num_regions=2
        )

        assert "sensor_to_district" in hierarchy
        assert "district_to_region" in hierarchy
        assert "sensor_to_district_matrix" in hierarchy
        assert "district_to_region_matrix" in hierarchy

        assert hierarchy["num_districts"] == 5
        assert hierarchy["num_regions"] == 2

        # Check matrix shapes
        assert hierarchy["sensor_to_district_matrix"].shape == (5, preprocessor.num_sensors)
        assert hierarchy["district_to_region_matrix"].shape == (2, 5)
