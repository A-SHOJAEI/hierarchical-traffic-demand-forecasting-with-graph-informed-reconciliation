"""Pytest configuration and fixtures."""

import numpy as np
import pytest
import torch

from hierarchical_traffic_demand_forecasting_with_graph_informed_reconciliation.data.loader import (
    TrafficDataLoader,
)
from hierarchical_traffic_demand_forecasting_with_graph_informed_reconciliation.data.preprocessing import (
    TrafficDataPreprocessor,
)
from hierarchical_traffic_demand_forecasting_with_graph_informed_reconciliation.models.model import (
    GraphReconciliationModel,
)


@pytest.fixture
def sample_config() -> dict:
    """Sample configuration for testing."""
    return {
        "num_sensors": 50,
        "num_timesteps": 1000,
        "sequence_length": 12,
        "prediction_horizon": 6,
        "hidden_dim": 32,
        "batch_size": 8,
    }


@pytest.fixture
def sample_data(sample_config: dict) -> np.ndarray:
    """Generate sample traffic data."""
    data_loader = TrafficDataLoader(
        num_sensors=sample_config["num_sensors"],
        num_timesteps=sample_config["num_timesteps"],
    )
    return data_loader.generate_synthetic_data(seed=42)


@pytest.fixture
def preprocessor(sample_config: dict) -> TrafficDataPreprocessor:
    """Create a traffic data preprocessor."""
    return TrafficDataPreprocessor(
        num_sensors=sample_config["num_sensors"],
        normalize=True,
        normalization_method="zscore",
    )


@pytest.fixture
def adjacency_matrix(preprocessor: TrafficDataPreprocessor) -> torch.Tensor:
    """Generate adjacency matrix."""
    return preprocessor.build_adjacency_matrix(threshold=0.1, max_neighbors=5)


@pytest.fixture
def hierarchy_matrices(preprocessor: TrafficDataPreprocessor) -> dict:
    """Generate hierarchical structure."""
    return preprocessor.create_hierarchical_structure(num_districts=5, num_regions=2)


@pytest.fixture
def sample_model(sample_config: dict) -> GraphReconciliationModel:
    """Create a sample model."""
    return GraphReconciliationModel(
        num_sensors=sample_config["num_sensors"],
        num_districts=5,
        num_regions=2,
        input_dim=1,
        hidden_dim=sample_config["hidden_dim"],
        output_dim=1,
        num_gnn_layers=2,
        num_attention_heads=2,
        sequence_length=sample_config["sequence_length"],
        prediction_horizon=sample_config["prediction_horizon"],
        dropout=0.1,
        use_learned_reconciliation=True,
    )


@pytest.fixture
def sample_batch(sample_config: dict) -> tuple:
    """Create a sample batch of data."""
    batch_size = sample_config["batch_size"]
    seq_len = sample_config["sequence_length"]
    pred_horizon = sample_config["prediction_horizon"]
    num_sensors = sample_config["num_sensors"]

    x = torch.randn(batch_size, seq_len, num_sensors, 1)
    y = torch.randn(batch_size, pred_horizon, num_sensors)

    return x, y


@pytest.fixture
def device() -> torch.device:
    """Get device for testing."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
