# Self-Pruning Neural Network — Report

## 1. Why L1 Penalty on Sigmoid Gates Encourages Sparsity

The sigmoid function maps each raw gate score to a value strictly between 0 and 1,
making it a natural "soft switch" for each weight connection. Adding an L1 penalty —
the sum of all gate values — to the training loss introduces a constant negative gradient
on every gate score, continuously pushing gates toward zero regardless of their current
magnitude.

This is the key distinction from L2 regularization: L2 penalizes large values
aggressively but barely touches small ones (gradient ∝ gate value itself), so weights
shrink but rarely reach exactly zero. L1, by contrast, applies **uniform pressure** at
every magnitude (gradient is a constant), which means even a gate already at 0.1 still
feels the same push toward zero as one at 0.9. This uniform pressure is what causes
gates to fully collapse to zero rather than just staying small.

The result is a natural competition: the cross-entropy loss fights to keep gates open for
connections that help classification, while the sparsity penalty fights to close all gates.
Only the connections that genuinely contribute to accuracy survive — the rest are pruned
away completely.

---

## 2. Core Results (With Dropout, p=0.3)

These are the primary results. Dropout was added between layers to control overfitting,
which is essential for the gate mechanism to work correctly (see Section 5 for details).

| Lambda | Test Accuracy | Sparsity Level (%) |
|--------|:-------------:|:-----------------:|
| 0.1    | 54.11%        | 0.06%             |
| 1.0    | 55.28%        | 1.79%             |
| 5.0    | 56.36%        | 35.49%            |

### Analysis

**λ = 0.1 (Low regularization):** The sparsity penalty is too weak to meaningfully close
gates — only 0.06% of weights are pruned. The mean gate at epoch 20 is still 0.704,
meaning most connections remain nearly fully open. The network behaves almost
identically to a standard MLP, achieving 54.11% test accuracy.

**λ = 1.0 (Medium regularization):** Sparsity increases to 1.79% with mean gate falling
to 0.472 by epoch 20. The network is beginning to selectively close weaker connections
while maintaining 55.28% test accuracy. The warmup schedule is visible in the training
logs: loss rises during epochs 1–10 as λ ramps up, then stabilises as the network adapts.

**λ = 5.0 (High regularization):** The strongest pruning, removing 35.49% of weights
while achieving the best test accuracy of 56.36%. Mean gate collapses from 0.876 to
0.147 over 20 epochs, with the sharpest drop during the warmup phase (epochs 1–10).
The fact that test accuracy is highest here — not lowest — indicates that forced sparsity
is acting as an effective regularizer, preventing overfitting seen in denser configurations.

**Key observation:** Test accuracy does not degrade as λ increases — it slightly
improves (54.11% → 55.28% → 56.36%). This suggests the CIFAR-10 classification task
with a 3-layer MLP benefits from the implicit regularization that sparsity provides, and
that many of the ~1.7 million weight connections are genuinely redundant.

---

## 3. Gate Distribution — Best Model (λ = 5.0)

![Gate Distribution λ=5.0](gate_dist_lambda_5.0.png)

The distribution for the best model (λ = 5.0) shows a concentration of gate values
near zero, confirming that the self-pruning mechanism is actively closing weak
connections. Gates that survive cluster at higher values, forming the separation between
pruned and active connections that the mechanism is designed to produce.

The progression across λ values is also visible in their respective plots:
- `gate_dist_lambda_0.1.png` — gates mostly near 0.7, minimal pruning
- `gate_dist_lambda_1.0.png` — gates spreading downward, moderate pruning beginning
- `gate_dist_lambda_5.0.png` — strong concentration near 0, clear pruning effect

---

## 4. Training Dynamics

A notable pattern across all runs is the **loss increase during the warmup phase** for
higher λ values. For λ=5.0, total loss rises from 2.36 (epoch 1) to a peak of 2.92
(epoch 6) before declining. This is expected: as the effective λ ramps up, the sparsity
penalty grows faster than the network can compensate, temporarily increasing total loss.
Once full λ is reached at epoch 10, the network stabilises and loss decreases
consistently through epoch 20.

The warmup schedule (ramping λ from λ/10 to λ over 10 epochs) was critical to
preventing the sparsity loss from overwhelming the classification signal early in
training — a failure mode observed in earlier iterations where gates collapsed uniformly
before the network could learn useful representations.

---

## 5. Bonus: Effect of Dropout on Gate Polarization

During development, the same architecture was trained **without dropout** to understand
its impact on the pruning mechanism. The results reveal a critical interaction between
overfitting and gate behavior.

### Without Dropout — Results (λ = 0.5, 2.0, 8.0 | 40 epochs)

| Lambda | Train Accuracy | Test Accuracy | Sparsity Level (%) | Mean Gate (final) |
|--------|:-------------:|:-------------:|:-----------------:|:-----------------:|
| 0.5    | 93.96%        | 53.23%        | 11.19%            | 0.435             |
| 2.0    | 95.79%        | 52.83%        | 40.14%            | 0.290             |
| 8.0    | 96.65%        | 52.31%        | 73.35%            | 0.115             |

### Key Observations

**Severe overfitting without dropout:** Train accuracy reaches 93–96% while test
accuracy stays flat at ~52–53% across all λ values — a gap of over 40 percentage
points. The network memorized training data rather than learning generalizable features.

**Flat test accuracy across all λ:** Without dropout, test accuracy barely changes
regardless of how aggressively the network is pruned (53.23% → 52.83% → 52.31%).
Pruning is not affecting meaningful learned structure — it is only removing connections
that served memorization, not generalization.

**Unimodal gate distribution — no polarization:** Without dropout, gates decrease
uniformly. Mean gate slides from 0.88 → 0.115 at λ=8.0 without ever polarizing into
a bimodal distribution. Every gate drifts downward together because the CE loss
approaches zero from overfitting, leaving no competitive pressure to keep any gate
open. The result is a unimodal spike near 0 rather than the desired spike-at-0 plus
cluster-near-1 shape.

**Why dropout fixes this:** Dropout (p=0.3) randomly disables neurons during each
forward pass, forcing the network to learn distributed representations. This means no
single connection can be exclusively relied upon, so the CE gradient actively defends
multiple gates simultaneously. This creates genuine competition — some gates are worth
keeping open, others are not — which is exactly the condition needed for bimodal
polarization and a meaningful sparsity-accuracy tradeoff.

### Summary Comparison

| Configuration | Gate Distribution Shape | Train/Test Gap | Sparsity Meaningful? |
|---------------|------------------------|:--------------:|:--------------------:|
| Without Dropout (λ=8.0, 40 epochs) | Unimodal spike near 0 | ~44 pp | No — flat test acc |
| With Dropout (λ=5.0, 20 epochs) | Concentrated near 0, survivors at higher values | ~3 pp | Yes — improves with λ |

The addition of dropout transformed the pruning mechanism from a blunt instrument
(suppress everything uniformly) into a selective one (prune only what isn't needed for
generalization) — which is the intended behavior of a self-pruning network.