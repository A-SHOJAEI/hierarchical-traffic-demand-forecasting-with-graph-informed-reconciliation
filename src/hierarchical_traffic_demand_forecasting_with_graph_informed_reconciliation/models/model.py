"""Graph-based hierarchical reconciliation model for traffic forecasting."""

import logging
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)


class GraphAttentionLayer(nn.Module):
    """Graph Attention Layer for capturing spatial dependencies."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        num_heads: int = 4,
        dropout: float = 0.1,
        concat: bool = True,
    ) -> None:
        """
        Initialize the graph attention layer.

        Args:
            in_features: Number of input features per node.
            out_features: Number of output features per node.
            num_heads: Number of attention heads.
            dropout: Dropout probability.
            concat: Whether to concatenate or average attention heads.
        """
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.num_heads = num_heads
        self.concat = concat
        self.dropout = dropout

        # Multi-head attention parameters
        self.W = nn.Parameter(torch.zeros(size=(in_features, out_features * num_heads)))
        nn.init.xavier_uniform_(self.W.data, gain=1.414)

        self.a = nn.Parameter(torch.zeros(size=(2 * out_features, num_heads)))
        nn.init.xavier_uniform_(self.a.data, gain=1.414)

        self.leakyrelu = nn.LeakyReLU(0.2)
        self.dropout_layer = nn.Dropout(dropout)

    def forward(
        self, x: torch.Tensor, adjacency: torch.Tensor
    ) -> torch.Tensor:
        """
        Forward pass through the attention layer.

        Args:
            x: Input features of shape (batch_size, num_nodes, in_features).
            adjacency: Adjacency matrix of shape (num_nodes, num_nodes).

        Returns:
            Output features of shape (batch_size, num_nodes, out_features * num_heads)
            if concat=True, else (batch_size, num_nodes, out_features).
        """
        batch_size, num_nodes, _ = x.shape

        # Linear transformation: (batch_size, num_nodes, out_features, num_heads)
        h = torch.matmul(x, self.W).reshape(batch_size, num_nodes, self.out_features, self.num_heads)

        # Memory-efficient attention computation
        # Split attention vector into source and target parts
        a_src = self.a[:self.out_features, :]  # (out_features, num_heads)
        a_dst = self.a[self.out_features:, :]  # (out_features, num_heads)

        # Compute attention scores for source and destination
        # (batch_size, num_nodes, num_heads)
        e_src = torch.einsum('bnfh,fh->bnh', h, a_src)
        e_dst = torch.einsum('bnfh,fh->bnh', h, a_dst)

        # Compute pairwise attention scores efficiently
        # (batch_size, num_nodes, num_nodes, num_heads)
        e = e_src.unsqueeze(2) + e_dst.unsqueeze(1)
        e = self.leakyrelu(e)

        # Apply adjacency mask
        zero_vec = -9e15 * torch.ones_like(e)
        adjacency_mask = adjacency.unsqueeze(0).unsqueeze(-1).expand_as(e)
        attention = torch.where(adjacency_mask > 0, e, zero_vec)

        # Softmax
        attention = F.softmax(attention, dim=2)
        attention = self.dropout_layer(attention)

        # Apply attention to features
        # (batch_size, num_nodes, out_features, num_heads)
        h_prime = torch.einsum('bnjh,bjfh->bnfh', attention, h)

        if self.concat:
            # Concatenate heads: (batch_size, num_nodes, out_features * num_heads)
            return h_prime.reshape(batch_size, num_nodes, -1)
        else:
            # Average heads: (batch_size, num_nodes, out_features)
            return h_prime.mean(dim=-1)


class TemporalConvLayer(nn.Module):
    """Temporal convolutional layer for capturing temporal dependencies."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
    ) -> None:
        """
        Initialize the temporal convolutional layer.

        Args:
            in_channels: Number of input channels.
            out_channels: Number of output channels.
            kernel_size: Size of the convolutional kernel.
        """
        super().__init__()
        self.conv = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size,
            padding=kernel_size // 2,
        )
        self.bn = nn.BatchNorm1d(out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the temporal layer.

        Args:
            x: Input of shape (batch_size, in_channels, sequence_length).

        Returns:
            Output of shape (batch_size, out_channels, sequence_length).
        """
        x = self.conv(x)
        x = self.bn(x)
        return F.relu(x)


class HierarchicalReconciliationLayer(nn.Module):
    """Learned reconciliation layer using graph attention."""

    def __init__(
        self,
        num_sensors: int,
        num_districts: int,
        num_regions: int,
        hidden_dim: int = 32,
    ) -> None:
        """
        Initialize the reconciliation layer.

        Args:
            num_sensors: Number of sensors (bottom level).
            num_districts: Number of districts (middle level).
            num_regions: Number of regions (top level).
            hidden_dim: Hidden dimension for reconciliation network.
        """
        super().__init__()
        self.num_sensors = num_sensors
        self.num_districts = num_districts
        self.num_regions = num_regions

        # Learnable reconciliation weights
        self.sensor_projection = nn.Linear(num_sensors, hidden_dim)
        self.district_projection = nn.Linear(num_districts, hidden_dim)
        self.region_projection = nn.Linear(num_regions, hidden_dim)

        # Attention for combining levels
        self.attention = nn.MultiheadAttention(hidden_dim, num_heads=4, batch_first=True)

        # Output projection
        self.output_projection = nn.Linear(hidden_dim, num_sensors)

    def forward(
        self,
        sensor_predictions: torch.Tensor,
        district_predictions: torch.Tensor,
        region_predictions: torch.Tensor,
    ) -> torch.Tensor:
        """
        Apply hierarchical reconciliation.

        Args:
            sensor_predictions: Sensor-level predictions of shape (batch_size, seq_len, num_sensors).
            district_predictions: District-level predictions of shape (batch_size, seq_len, num_districts).
            region_predictions: Region-level predictions of shape (batch_size, seq_len, num_regions).

        Returns:
            Reconciled sensor predictions of shape (batch_size, seq_len, num_sensors).
        """
        batch_size, seq_len, _ = sensor_predictions.shape

        # Flatten batch and sequence dimensions
        sensor_flat = sensor_predictions.reshape(-1, self.num_sensors)
        district_flat = district_predictions.reshape(-1, self.num_districts)
        region_flat = region_predictions.reshape(-1, self.num_regions)

        # Project to common hidden space
        sensor_hidden = self.sensor_projection(sensor_flat)
        district_hidden = self.district_projection(district_flat)
        region_hidden = self.region_projection(region_flat)

        # Stack for attention: (batch_size * seq_len, 3, hidden_dim)
        hierarchical_stack = torch.stack([sensor_hidden, district_hidden, region_hidden], dim=1)

        # Apply attention
        reconciled, _ = self.attention(hierarchical_stack, hierarchical_stack, hierarchical_stack)

        # Take sensor-level representation
        reconciled_sensor = reconciled[:, 0, :]  # (batch_size * seq_len, hidden_dim)

        # Project back to sensor space
        output = self.output_projection(reconciled_sensor)
        output = output.reshape(batch_size, seq_len, self.num_sensors)

        return output


class GraphReconciliationModel(nn.Module):
    """
    Graph-based hierarchical reconciliation model for traffic forecasting.

    This model combines graph neural networks with hierarchical reconciliation
    to predict traffic flow while enforcing spatial coherence constraints.
    """

    def __init__(
        self,
        num_sensors: int,
        num_districts: int = 10,
        num_regions: int = 3,
        input_dim: int = 1,
        hidden_dim: int = 64,
        output_dim: int = 1,
        num_gnn_layers: int = 3,
        num_attention_heads: int = 4,
        sequence_length: int = 12,
        prediction_horizon: int = 12,
        dropout: float = 0.1,
        use_learned_reconciliation: bool = True,
    ) -> None:
        """
        Initialize the graph reconciliation model.

        Args:
            num_sensors: Number of traffic sensors.
            num_districts: Number of districts for hierarchy.
            num_regions: Number of regions for hierarchy.
            input_dim: Dimension of input features per sensor.
            hidden_dim: Hidden dimension for the model.
            output_dim: Dimension of output features per sensor.
            num_gnn_layers: Number of graph attention layers.
            num_attention_heads: Number of attention heads.
            sequence_length: Length of input sequences.
            prediction_horizon: Number of steps to predict.
            dropout: Dropout probability.
            use_learned_reconciliation: Whether to use learned reconciliation.
        """
        super().__init__()
        self.num_sensors = num_sensors
        self.num_districts = num_districts
        self.num_regions = num_regions
        self.hidden_dim = hidden_dim
        self.sequence_length = sequence_length
        self.prediction_horizon = prediction_horizon
        self.use_learned_reconciliation = use_learned_reconciliation

        # Input embedding
        self.input_embedding = nn.Linear(input_dim, hidden_dim)

        # Temporal encoding
        self.temporal_layers = nn.ModuleList([
            TemporalConvLayer(hidden_dim, hidden_dim)
            for _ in range(2)
        ])

        # Graph attention layers
        self.gat_layers = nn.ModuleList([
            GraphAttentionLayer(
                hidden_dim if i == 0 else hidden_dim * num_attention_heads,
                hidden_dim,
                num_attention_heads,
                dropout,
                concat=(i < num_gnn_layers - 1),
            )
            for i in range(num_gnn_layers)
        ])

        # Prediction heads for different hierarchy levels
        # The last GAT layer has concat=False, so it outputs hidden_dim (not hidden_dim * num_attention_heads)
        final_dim = hidden_dim
        self.sensor_head = nn.Linear(final_dim, output_dim * prediction_horizon)
        self.district_head = nn.Linear(final_dim, output_dim * prediction_horizon)
        self.region_head = nn.Linear(final_dim, output_dim * prediction_horizon)

        # Hierarchical reconciliation
        if use_learned_reconciliation:
            self.reconciliation = HierarchicalReconciliationLayer(
                num_sensors, num_districts, num_regions
            )

        self.dropout = nn.Dropout(dropout)

        logger.info(
            f"Initialized GraphReconciliationModel with {num_sensors} sensors, "
            f"{num_gnn_layers} GNN layers, {num_attention_heads} attention heads"
        )

    def forward(
        self,
        x: torch.Tensor,
        adjacency: torch.Tensor,
        hierarchy_matrices: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass through the model.

        Args:
            x: Input sequences of shape (batch_size, sequence_length, num_sensors, input_dim).
            adjacency: Adjacency matrix of shape (num_sensors, num_sensors).
            hierarchy_matrices: Optional dictionary with aggregation matrices.

        Returns:
            Dictionary with predictions at different hierarchy levels.
        """
        batch_size, seq_len, num_nodes, _ = x.shape

        # Reshape for processing: (batch_size * seq_len, num_nodes, input_dim)
        x = x.reshape(batch_size * seq_len, num_nodes, -1)

        # Input embedding
        x = self.input_embedding(x)  # (batch_size * seq_len, num_nodes, hidden_dim)
        x = self.dropout(x)

        # Apply temporal convolutions
        # Reshape for temporal processing: (batch_size, hidden_dim, seq_len * num_nodes)
        x_temporal = x.reshape(batch_size, seq_len * num_nodes, self.hidden_dim).transpose(1, 2)
        for temp_layer in self.temporal_layers:
            x_temporal = temp_layer(x_temporal)
        x = x_temporal.transpose(1, 2).reshape(batch_size * seq_len, num_nodes, self.hidden_dim)

        # Apply graph attention layers
        for gat_layer in self.gat_layers:
            x = gat_layer(x, adjacency)
            x = self.dropout(x)

        # Aggregate over time: (batch_size, num_nodes, hidden_dim)
        x = x.reshape(batch_size, seq_len, num_nodes, -1).mean(dim=1)

        # Generate predictions at sensor level
        sensor_pred = self.sensor_head(x)  # (batch_size, num_nodes, output_dim * horizon)
        sensor_pred = sensor_pred.reshape(batch_size, num_nodes, self.prediction_horizon, -1)
        sensor_pred = sensor_pred.transpose(1, 2)  # (batch_size, horizon, num_sensors, output_dim)
        sensor_pred = sensor_pred.squeeze(-1)  # (batch_size, horizon, num_sensors)

        # Generate district and region predictions if hierarchy is available
        if hierarchy_matrices is not None:
            # Aggregate sensor predictions to district level
            sensor_to_district = hierarchy_matrices["sensor_to_district_matrix"].to(x.device)
            district_features = torch.matmul(sensor_to_district, x)  # (batch_size, num_districts, hidden_dim)
            district_pred = self.district_head(district_features)
            district_pred = district_pred.reshape(batch_size, self.num_districts, self.prediction_horizon, -1)
            district_pred = district_pred.transpose(1, 2).squeeze(-1)

            # Aggregate to region level
            district_to_region = hierarchy_matrices["district_to_region_matrix"].to(x.device)
            region_features = torch.matmul(district_to_region, district_features)
            region_pred = self.region_head(region_features)
            region_pred = region_pred.reshape(batch_size, self.num_regions, self.prediction_horizon, -1)
            region_pred = region_pred.transpose(1, 2).squeeze(-1)

            # Apply reconciliation
            if self.use_learned_reconciliation:
                sensor_pred = self.reconciliation(sensor_pred, district_pred, region_pred)

            return {
                "sensor": sensor_pred,
                "district": district_pred,
                "region": region_pred,
            }
        else:
            return {"sensor": sensor_pred}
