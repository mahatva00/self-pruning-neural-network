# Self-Pruning Neural Network on CIFAR-10

A neural network that learns to prune its own weights **during training** using learnable gate parameters and L1 sparsity regularization — no post-training pruning step required.

## How It Works

Each weight in the network is paired with a learnable **gate score**. During the forward pass, a sigmoid is applied to the gate score to produce a gate value in (0, 1), which multiplicatively masks the corresponding weight:

pruned_weight = weight × sigmoid(gate_score)

A sparsity regularization term (L1 norm of all gate values) is added to the cross-entropy loss:

Total Loss = CrossEntropyLoss + λ × SparsityLoss

The hyperparameter **λ (lambda)** controls the sparsity-accuracy tradeoff. Higher λ → more pruning, lower accuracy.

## Project Structure


self_pruning_nn/

├── data.py          # CIFAR-10 data loading

├── model.py         # PrunableLinear layer + SelfPruningNet

├── train.py         # Training loop with lambda schedule

├── evaluate.py      # Accuracy, sparsity, and gate distribution plot

├── main.py          # Runs all lambda experiments and prints summary

├── report.md        # Analysis and results

└── gate_dist_lambda_*.png  # Gate distribution plots (generated on run)

## Setup

**Requirements:** Python 3.8+, PyTorch, torchvision, matplotlib

bash
pip install torch torchvision matplotlib


## Running

bash
python main.py

This will:
1. Download CIFAR-10 automatically (into `./data/`) on first run
2. Train three models with λ = 0.1, 1.0, 5.0 for 20 epochs each
3. Print per-epoch loss, train accuracy, mean gate value, and effective λ
4. Save gate distribution plots: `gate_dist_lambda_0.1.png`, etc.
5. Print a final summary table of test accuracy and sparsity

Expected runtime: ~5–10 min per lambda on CPU, ~1–2 min on GPU.

## Key Design Decisions

- **Separate learning rates:** Weight parameters use `lr=1e-3`; gate parameters use `lr=1e-2`. This is critical — without it, Adam's adaptive scaling dampens gate gradients and pruning never occurs.
- **Lambda warmup schedule:** λ ramps linearly from `λ/10` to `λ` over the first 10 epochs, letting the network learn useful representations before aggressive pruning begins.
- **Per-layer normalized sparsity loss:** SparsityLoss is the mean of per-layer gate means, keeping it in [0, 1] regardless of network size, so λ values are interpretable.
- **Dropout (p=0.3):** Added between layers to prevent overfitting, which is essential for the gate distribution to polarize (bimodal) rather than uniformly collapse.
- **Gradient clipping on gates:** `max_norm=1.0` on gate gradients prevents the CE loss from violently rescuing gates that sparsity is trying to close.

