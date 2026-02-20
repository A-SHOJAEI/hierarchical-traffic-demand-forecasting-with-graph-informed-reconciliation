# Quick Start Guide

## Installation

1. Install dependencies:
```bash
pip install -r requirements.txt
```

Note: If torch-geometric installation fails, install PyTorch first:
```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
pip install torch-geometric torch-scatter torch-sparse
```

## Training

Run the training script:
```bash
python scripts/train.py
```

This will:
- Generate synthetic traffic data (325 sensors, ~17K timesteps)
- Build graph structure and hierarchical aggregations
- Train the model for up to 100 epochs with early stopping
- Save best checkpoint to `checkpoints/best_model.pth`
- Log training metrics and results to `results/`
- Track experiments with MLflow (if server is running)

## Evaluation

Evaluate the trained model:
```bash
python scripts/evaluate.py
```

This will:
- Load the best checkpoint
- Run evaluation on test set
- Calculate MAE, RMSE, MAPE, and coherence score
- Save results to `results/test_metrics.json`

## Testing

Run the test suite:
```bash
pytest tests/ -v --cov=src
```

## Configuration

Edit `configs/default.yaml` to customize:
- Model architecture (hidden_dim, num_gnn_layers, etc.)
- Training parameters (learning_rate, batch_size, num_epochs)
- Data generation (num_sensors, hierarchy structure)
- Loss function weights (coherence_weight, smoothness_weight)

## Project Structure

```
├── src/              # Source code
├── scripts/          # Training and evaluation scripts
├── tests/            # Unit tests
├── configs/          # Configuration files
├── checkpoints/      # Saved model checkpoints
└── results/          # Training results and metrics
```

## Expected Behavior

**Training time**: ~10-20 minutes for 100 epochs on GPU, longer on CPU
**Checkpoint size**: ~5-10 MB
**Memory usage**: ~2-4 GB GPU memory with default batch size

## Target Metrics

| Metric | Target | Description |
|--------|--------|-------------|
| MAE | ≤ 2.5 | Mean Absolute Error |
| RMSE | ≤ 4.0 | Root Mean Squared Error |
| MAPE | ≤ 0.12 | Mean Absolute Percentage Error |
| Coherence | ≥ 0.85 | Hierarchical consistency |

## Troubleshooting

**Issue**: ImportError for torch_geometric
**Solution**: Install PyTorch first, then torch-geometric with compatible versions

**Issue**: CUDA out of memory
**Solution**: Reduce batch_size in configs/default.yaml (try 16 or 8)

**Issue**: MLflow connection errors
**Solution**: Normal if MLflow server is not running. Training continues without tracking.

**Issue**: Tests fail with module not found
**Solution**: Run from project root and ensure dependencies are installed
