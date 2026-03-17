# Schedule-Free Repository Guide

## Overview

This repository implements the "Schedule-Free" optimization method from the paper "The Road Less Scheduled" by Defazio et al. The method eliminates the need for learning rate schedules while maintaining or improving performance compared to schedule-based approaches.

## Repository Structure
schedule_free/
├── schedulefree/              # Main package directory
│   ├── __init__.py           # Package exports
│   ├── adamw_schedulefree.py # Main AdamW implementation (memory-efficient)
│   ├── adamw_schedulefree_reference.py  # Reference implementation (simpler, uses more memory)
│   ├── adamw_schedulefree_paper.py      # Paper version (original experiments)
│   ├── adamw_schedulefree_closure.py    # Closure-based version
│   ├── sgd_schedulefree.py   # SGD implementation
│   ├── sgd_schedulefree_reference.py
│   ├── radam_schedulefree.py # RAdam implementation
│   ├── wrap_schedulefree.py  # Wrapper for any optimizer
│   └── test_schedulefree.py  # Unit tests
├── examples/                  # Usage examples
│   └── mnist/                # MNIST classification example
└── README.md                  # Main documentation


## Core Algorithm

The Schedule-Free method uses three sequences:

1. **z-sequence**: Base optimizer iterate (where Adam/SGD updates happen)
2. **x-sequence**: Evaluation sequence (averaged version, used for test/val)
3. **y-sequence**: Gradient location (interpolation of z and x, where gradients are computed)

The update equations are:
```
y_t = (1-β)z_t + βx_t
z_{t+1} = z_t - γ∇f(y_t)  [with Adam/SGD update]
x_{t+1} = (1-c_{t+1})x_t + c_{t+1}z_{t+1}
```

where `c_{t+1} = 1/(t+1)` for equal-weighted averaging.

## Key Implementation Files

### 1. `adamw_schedulefree.py` (Main Implementation)
- **Purpose**: Production-ready, memory-efficient AdamW Schedule-Free
- **Key Features**:
  - Uses `lerp_` operations to avoid storing all three sequences explicitly
  - Supports `foreach` operations for speed
  - Weight decay applied at **y-sequence** (line 175: `torch._foreach_add_(grad, y, alpha=decay)`)
- **Where to modify**: 
  - Weight decay location: lines 174-175 (foreach) or 200-202 (non-foreach)
  - Averaging weights: lines 141-147 (ckp1 calculation)
  - Learning rate warmup: lines 130-133

### 2. `adamw_schedulefree_reference.py` (Reference Implementation)
- **Purpose**: Simplified version that stores all three sequences explicitly
- **Key Features**:
  - Easier to understand and modify
  - Has `decay_at_z` parameter to choose weight decay location (line 59)
  - Better for experimentation and research
- **Where to modify**:
  - Weight decay location: lines 180-183 (can use `decay_at_z` flag)
  - All sequences stored: lines 176-178 (z, x, y)

### 3. `adamw_schedulefree_paper.py` (Paper Version)
- **Purpose**: Matches the exact implementation used in the paper
- **Key Difference**: Uses simplified bias correction (line 140) that can cause instability
- **Note**: Not recommended for new experiments

## Understanding the Z-Sequence Changes

The z-sequence is the base optimizer iterate. In Schedule-Free AdamW:

1. **Z-sequence update** (line 210 in main, line 189 in reference):
   ```python
   z.sub_(grad_normalized, alpha=lr)
   ```
   This is the standard AdamW update applied to z.

2. **Weight decay location**:
   - **At y** (default): `grad_normalized.add_(y, alpha=decay)` - decay computed at gradient location
   - **At z** (alternative): `z.sub_(z, alpha=lr*decay)` - decay computed at base iterate

3. **Why y-sequence for weight decay?**
   - Gradients are computed at y, so weight decay at y creates consistency
   - The y-sequence is more stable than z (it's an interpolation)
   - This aligns regularization with gradient computation

## Where to Make Changes for Your Ideas

### 1. **Modify Weight Decay Location**
   - **File**: `schedulefree/adamw_schedulefree_reference.py`
   - **Location**: Lines 180-183
   - **Current**: Uses `decay_at_z` flag to choose
   - **To test z-decay**: Set `decay_at_z=True` when creating optimizer

### 2. **Change Averaging Scheme**
   - **File**: `schedulefree/adamw_schedulefree.py` or `_reference.py`
   - **Location**: Lines 141-147 (ckp1 calculation)
   - **Current**: Equal-weighted average `c_{t+1} = 1/(t+1)`
   - **To modify**: Change the `weight` calculation (line 141)

### 3. **Modify Interpolation (β parameter)**
   - **File**: Any implementation
   - **Location**: `beta1` parameter in `betas` tuple
   - **Current**: Default is 0.9
   - **Note**: This controls the interpolation between z and x for y

### 4. **Add New Optimizer Variant**
   - **Template**: Copy `adamw_schedulefree_reference.py`
   - **Modify**: The z-sequence update (line 189 in reference)
   - **Keep**: The y and x update logic (lines 192, 195)

### 5. **Track and Visualize Sequences**
   - **File**: `analysis/weight_decay_comparison.py` (see example)
   - **Approach**: Override `step()` method to track values
   - **Store**: z, x, y values in a tracker class

## Experimental Analysis

The `analysis/weight_decay_comparison.py` script provides:

1. **Weight Decay Comparison**: Tests y vs z weight decay locations
2. **Z-Sequence Visualization**: 
   - Norm over time
   - Change magnitude
   - Distance to y and x sequences
   - Sample value trajectories
3. **Performance Metrics**: Accuracy and loss comparison

### Running Analysis

```bash
# Compare weight decay locations
python analysis/weight_decay_comparison.py --epochs 10 --runs 3

# This will:
# - Train models with weight decay at y and z
# - Generate comparison plots
# - Visualize z-sequence characteristics
# - Provide statistical analysis
```

## Key Questions Answered

### Q1: What are the value changes of the z sequence?

The z-sequence changes according to:
```
z_{t+1} = z_t - lr * (normalized_grad + decay*y_t)
```

The magnitude of changes depends on:
- Learning rate (typically 0.0025-0.01 for AdamW)
- Gradient magnitude (normalized by Adam's second moment)
- Weight decay (if applied at y, it affects the gradient)
- Step number (through bias correction)

**Visualization**: The analysis script tracks and plots z-sequence norms and changes.

### Q2: Is weight decay at y better than at z?

**Current Implementation**: Uses y-sequence (default in main implementation)

**Evidence Needed**: The analysis script tests both approaches experimentally.

**Theoretical Reasoning**:
- Y is where gradients are computed: `y = (1-β)z + βx`
- Weight decay at y aligns regularization with gradient computation
- Y is more stable (interpolation) than z (raw optimizer iterate)
- This creates consistency in the optimization process

### Q3: How much does z-sequence change?

The z-sequence can change significantly, especially:
- Early in training (large gradients)
- With high learning rates
- When weight decay is applied

The analysis script visualizes:
- L2 norm of z over time
- Per-step change magnitude
- Distance to y and x sequences

## Usage Example

```python
import schedulefree
import torch.nn as nn

model = nn.Linear(10, 1)

# Standard usage (weight decay at y)
optimizer = schedulefree.AdamWScheduleFree(
    model.parameters(),
    lr=0.0025,
    weight_decay=0.0001
)

# For experimentation (can choose decay location)
optimizer = schedulefree.AdamWScheduleFreeReference(
    model.parameters(),
    lr=0.0025,
    weight_decay=0.0001,
    decay_at_z=False  # Set to True to test z-decay
)

# Training loop
for epoch in range(epochs):
    optimizer.train()  # Switch to y-sequence
    model.train()
    for batch in train_loader:
        loss = compute_loss(batch)
        loss.backward()
        optimizer.step()
    
    optimizer.eval()  # Switch to x-sequence
    model.eval()
    val_loss = evaluate(val_loader)
```

## Next Steps for Your Research

1. **Run the analysis script** to get baseline comparisons
2. **Modify `adamw_schedulefree_reference.py`** for your experiments
3. **Add tracking** to visualize your modifications
4. **Compare results** with the baseline implementation

## References

- Paper: "The Road Less Scheduled" (arXiv:2405.15682)
- Main implementation: `schedulefree/adamw_schedulefree.py`
- Reference implementation: `schedulefree/adamw_schedulefree_reference.py`
- Example usage: `examples/mnist/main.py`
