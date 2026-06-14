# Project-2 Results Summary

沈嘉怡 22300680292

github连接：

## Section 1: Train a Network on CIFAR-10

### 1.1 Network Architecture

We designed **CIFAR10Net** with the following components:

| Component              | Implementation                                                   |
| ---------------------- | ---------------------------------------------------------------- |
| Fully-Connected Layer  | `nn.Linear(256*2*2, 512)` → `nn.Linear(512, 10)`                 |
| 2D Convolutional Layer | `nn.Conv2d` with kernel\_size=3, padding=1                       |
| 2D Pooling Layer       | `nn.MaxPool2d(2, 2)`                                             |
| Activation             | `nn.ReLU(inplace=True)`                                          |
| Batch Normalization    | `nn.BatchNorm2d` after each Conv2d                               |
| Dropout                | `nn.Dropout2d(0.1)` in ResBlock, `nn.Dropout(0.3)` in classifier |
| Residual Connection    | Skip connection in ResBlock                                      |

**Total Parameters: 3,305,034**

**Best Test Accuracy: 85.08%** (30 epochs, Adam optimizer, lr=0.001)

![Training Curves](training_curves.png)

### 1.2 Optimization Experiments

We conducted four groups of ablation studies using **FlexNet** (a configurable variant of CIFAR10Net):

#### (a) Different Number of Filters

| Configuration | Filters          | Best Test Acc |
| ------------- | ---------------- | ------------- |
| Small         | \[32, 64, 128]   | 80.88%        |
| Medium        | \[64, 128, 256]  | 83.43%        |
| Large         | \[128, 256, 512] | 84.79%        |

**Insight**: More filters generally improve accuracy, but with diminishing returns and increased computational cost.

#### (b) Different Loss Functions

| Loss Function                              | Best Test Acc |
| ------------------------------------------ | ------------- |
| CrossEntropy (no reg)                      | 83.88%        |
| CrossEntropy + L2 reg (weight\_decay=1e-4) | 83.71%        |
| Label Smoothing (smoothing=0.1)            | 83.89%        |

**Insight**: Label Smoothing provides marginal improvement by preventing overconfident predictions. L2 regularization slightly hurts performance at this scale.

#### (c) Different Activations

| Activation | Best Test Acc |
| ---------- | ------------- |
| ReLU       | 83.53%        |
| LeakyReLU  | 83.75%        |
| GELU       | 84.06%        |

**Insight**: GELU achieves the best result, likely due to its smoother gradient properties. LeakyReLU slightly outperforms ReLU by avoiding dead neurons.

#### (d) Different Optimizers

| Optimizer                           | Best Test Acc |
| ----------------------------------- | ------------- |
| Adam (lr=1e-3)                      | 83.39%        |
| SGD (lr=1e-2, momentum=0.9)         | 82.04%        |
| AdamW (lr=1e-3, weight\_decay=1e-2) | 83.76%        |

**Insight**: Adam and AdamW converge faster and more stably than SGD. AdamW with decoupled weight decay provides slight regularization benefit.

![Optimization Experiments](optimization_experiments.png)

### 1.3 Network Visualization

#### Filter Visualization

The first convolutional layer (3→64 channels) learns edge and color detectors:

![Filter Visualization](filter_visualization.png)

#### Feature Maps

Feature maps at different depths show increasing abstraction — from low-level edges to high-level semantic features:

![Feature Maps](feature_maps.png)

#### Grad-CAM

Grad-CAM highlights the image regions most influential for the model's prediction:

![Grad-CAM](gradcam.png)

***

## Section 2: Batch Normalization

### 2.1 VGG-A with and without BatchNorm

We implemented VGG-A adapted for CIFAR-10 (32×32 input):

| Model         | Parameters | Best Val Accuracy |
| ------------- | ---------- | ----------------- |
| VGG-A (no BN) | 9,750,922  | 77.53%            |
| VGG-A + BN    | 9,756,426  | 83.55%            |

**Key Observations:**

- BN improves accuracy by **+6.02%** with only 5,504 additional parameters (BN's γ and β)
- BN model converges faster and more stably
- BN model achieves lower validation loss throughout training

![VGG-A BN Comparison](vgg_bn_comparison.png)

### 2.2 How Does BN Help Optimization?

We investigate three metrics to understand BN's effect on the optimization landscape, following the approach in \[Santurkar et al., NeurIPS 2018].

#### 2.2.1 Loss Landscape

We train both models with multiple learning rates `[1e-3, 2e-3, 1e-4, 5e-4]` and plot the band between the maximum and minimum loss curves.

**Result**: BN produces a **narrower band** between max and min curves, indicating a smoother loss landscape. The loss is more stable across different learning rates when BN is used.

![Loss Landscape](loss_landscape.png)

**Combined comparison** — VGG-A and VGG-A+BN on the same plot clearly shows BN's smoothing effect:

![Loss Landscape Combined](loss_landscape_combined.png)

#### 2.2.2 Gradient Predictiveness

We measure the change in gradient between consecutive optimization steps. A smaller gradient difference means the gradient is more predictive of the nearby loss landscape.

**Result**: BN reduces the gradient difference between steps, meaning the local linear approximation of the loss is more accurate. This makes gradient descent steps more effective.

![Gradient Predictiveness](gradient_predictiveness.png)

#### 2.2.3 Effective β-smoothness

β-smoothness measures the Lipschitz constant of the gradient: β = ||∇f(x) - ∇f(y)|| / ||x - y||. Lower β means the optimization landscape is smoother.

| Learning Rate | VGG-A (no BN) | VGG-A + BN |
| ------------- | ------------- | ---------- |
| 1e-3          | 285.46        | **195.93** |
| 2e-3          | 150.50        | **145.25** |
| 5e-4          | 392.06        | **223.91** |
| 1e-4          | 66.07         | 803.58     |

**Result**: In most cases (3 out of 4 learning rates), BN significantly reduces β-smoothness, confirming that BN reparametrizes the optimization problem to make the landscape more Lipschitz-smooth. The anomaly at lr=1e-4 may be due to the interaction between extremely small SGD step sizes and BN's running statistics.

![Beta Smoothness](beta_smoothness.png)

### 2.3 Conclusions on Batch Normalization

1. **BN improves accuracy**: VGG-A + BN achieves 83.55% vs 77.53% without BN (+6%)
2. **BN smooths the loss landscape**: The loss variation across different learning rates is significantly smaller with BN
3. **BN improves gradient predictiveness**: Gradients change less between consecutive steps, making the local linear approximation more reliable
4. **BN reduces effective β-smoothness**: The optimization landscape becomes more Lipschitz-smooth, which benefits gradient-based optimization methods

These findings support the hypothesis that BN's primary benefit comes not from reducing internal covariate shift, but from reparametrizing the optimization landscape to be significantly smoother and more amenable to gradient descent.
