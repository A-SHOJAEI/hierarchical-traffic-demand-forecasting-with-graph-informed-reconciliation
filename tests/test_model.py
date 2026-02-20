"""Tests for model architecture."""

import pytest
import torch

from hierarchical_traffic_demand_forecasting_with_graph_informed_reconciliation.models.model import (
    GraphAttentionLayer,
    GraphReconciliationModel,
    HierarchicalReconciliationLayer,
    TemporalConvLayer,
)


class TestGraphAttentionLayer:
    """Tests for GraphAttentionLayer."""

    def test_initialization(self) -> None:
        """Test layer initialization."""
        layer = GraphAttentionLayer(
            in_features=32, out_features=16, num_heads=4, dropout=0.1
        )
        assert layer.in_features == 32
        assert layer.out_features == 16
        assert layer.num_heads == 4

    def test_forward_pass(self) -> None:
        """Test forward pass through the layer."""
        layer = GraphAttentionLayer(
            in_features=32, out_features=16, num_heads=4, dropout=0.1, concat=True
        )

        batch_size = 8
        num_nodes = 50
        x = torch.randn(batch_size, num_nodes, 32)
        adjacency = torch.rand(num_nodes, num_nodes)
        adjacency = (adjacency > 0.9).float()  # Sparse adjacency

        output = layer(x, adjacency)

        assert output.shape == (batch_size, num_nodes, 16 * 4)  # concat=True


class TestTemporalConvLayer:
    """Tests for TemporalConvLayer."""

    def test_initialization(self) -> None:
        """Test layer initialization."""
        layer = TemporalConvLayer(in_channels=32, out_channels=64, kernel_size=3)
        assert layer.conv.in_channels == 32
        assert layer.conv.out_channels == 64

    def test_forward_pass(self) -> None:
        """Test forward pass through the layer."""
        layer = TemporalConvLayer(in_channels=32, out_channels=64, kernel_size=3)

        batch_size = 8
        seq_len = 12
        x = torch.randn(batch_size, 32, seq_len)

        output = layer(x)

        assert output.shape == (batch_size, 64, seq_len)


class TestHierarchicalReconciliationLayer:
    """Tests for HierarchicalReconciliationLayer."""

    def test_initialization(self) -> None:
        """Test layer initialization."""
        layer = HierarchicalReconciliationLayer(
            num_sensors=50, num_districts=5, num_regions=2, hidden_dim=32
        )
        assert layer.num_sensors == 50
        assert layer.num_districts == 5
        assert layer.num_regions == 2

    def test_forward_pass(self) -> None:
        """Test forward pass through the layer."""
        layer = HierarchicalReconciliationLayer(
            num_sensors=50, num_districts=5, num_regions=2, hidden_dim=32
        )

        batch_size = 8
        seq_len = 6
        sensor_pred = torch.randn(batch_size, seq_len, 50)
        district_pred = torch.randn(batch_size, seq_len, 5)
        region_pred = torch.randn(batch_size, seq_len, 2)

        output = layer(sensor_pred, district_pred, region_pred)

        assert output.shape == (batch_size, seq_len, 50)


class TestGraphReconciliationModel:
    """Tests for GraphReconciliationModel."""

    def test_initialization(self, sample_model: GraphReconciliationModel) -> None:
        """Test model initialization."""
        assert sample_model.num_sensors == 50
        assert sample_model.hidden_dim == 32

    def test_forward_pass_without_hierarchy(
        self, sample_model: GraphReconciliationModel, sample_batch: tuple, adjacency_matrix: torch.Tensor
    ) -> None:
        """Test forward pass without hierarchical predictions."""
        x, y = sample_batch
        predictions = sample_model(x, adjacency_matrix)

        assert "sensor" in predictions
        assert predictions["sensor"].shape == y.shape

    def test_forward_pass_with_hierarchy(
        self,
        sample_model: GraphReconciliationModel,
        sample_batch: tuple,
        adjacency_matrix: torch.Tensor,
        hierarchy_matrices: dict,
    ) -> None:
        """Test forward pass with hierarchical predictions."""
        x, y = sample_batch

        # Convert hierarchy matrices to tensors
        hierarchy_tensors = {
            "sensor_to_district_matrix": torch.FloatTensor(
                hierarchy_matrices["sensor_to_district_matrix"]
            ),
            "district_to_region_matrix": torch.FloatTensor(
                hierarchy_matrices["district_to_region_matrix"]
            ),
        }

        predictions = sample_model(x, adjacency_matrix, hierarchy_tensors)

        assert "sensor" in predictions
        assert "district" in predictions
        assert "region" in predictions

        assert predictions["sensor"].shape == y.shape
        assert predictions["district"].shape[0] == y.shape[0]
        assert predictions["region"].shape[0] == y.shape[0]

    def test_model_trainable(
        self,
        sample_model: GraphReconciliationModel,
        sample_batch: tuple,
        adjacency_matrix: torch.Tensor,
    ) -> None:
        """Test that model can be trained."""
        x, y = sample_batch
        optimizer = torch.optim.Adam(sample_model.parameters(), lr=0.001)
        criterion = torch.nn.L1Loss()

        # Forward pass
        sample_model.train()
        predictions = sample_model(x, adjacency_matrix)
        loss = criterion(predictions["sensor"], y)

        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        assert loss.item() > 0

    def test_model_device_transfer(
        self, sample_model: GraphReconciliationModel, device: torch.device
    ) -> None:
        """Test model can be moved to device."""
        sample_model = sample_model.to(device)
        assert next(sample_model.parameters()).device.type == device.type

    def test_model_output_shapes_with_different_horizons(
        self, sample_config: dict, adjacency_matrix: torch.Tensor
    ) -> None:
        """Test model with different prediction horizons."""
        for horizon in [1, 6, 12, 24]:
            model = GraphReconciliationModel(
                num_sensors=sample_config["num_sensors"],
                num_districts=5,
                num_regions=2,
                input_dim=1,
                hidden_dim=32,
                output_dim=1,
                num_gnn_layers=2,
                num_attention_heads=2,
                sequence_length=sample_config["sequence_length"],
                prediction_horizon=horizon,
                dropout=0.1,
            )

            batch_size = 4
            x = torch.randn(
                batch_size, sample_config["sequence_length"], sample_config["num_sensors"], 1
            )

            predictions = model(x, adjacency_matrix)
            assert predictions["sensor"].shape == (batch_size, horizon, sample_config["num_sensors"])
