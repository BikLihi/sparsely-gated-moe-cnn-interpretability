# Sparsely-gated Mixture-of-Expert Layers for CNN Interpretability

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-1.9+-red.svg)](https://pytorch.org/)

**Clean, standalone implementation of the paper "Sparsely-gated Mixture-of-Expert Layers for CNN Interpretability" by Svetlana Pavlitska et al.**

## 🎯 Quick Start

```bash
# Clone the repository
git clone <your-repo-url>
cd "Sparsely-gated MOE for CNN Interpretability"

# Install dependencies
pip install -r requirements.txt

# Run quick test
python examples/train_baseline.py --quick-test

# Train MoE model
python examples/train_soft_moe.py
```

## 📖 Paper Reference

```bibtex
@article{pavlitska2023sparsely,
  title={Sparsely-gated Mixture-of-Expert Layers for CNN Interpretability},
  author={Pavlitska, Svetlana and Hubschneider, Christian and Struppek, Lukas and Zöllner, J. Marius},
  journal={arXiv preprint arXiv:2204.10598},
  year={2023}
}
```

---

# Sparsely-gated Mixture-of-Expert Layers for CNN Interpretability

Clean implementation of the paper "Sparsely-gated Mixture-of-Expert Layers for CNN Interpretability" by Svetlana Pavlitska et al. (2023).

## 📄 Paper Abstract

This paper applies sparse MoE layers to CNNs for computer vision tasks and analyzes the resulting effect on model interpretability. The approach presents both soft and hard constraint-based methods to stabilize MoE training, leading to expert specialization where experts implicitly focus on individual sub-domains of the input space.

## 🏗️ Folder Structure

```
paper_implementation/
├── README.md                    # This file
├── 
├── core/                       # 🧠 Core MoE Architecture
│   ├── moe_layer.py           # Main MOELayer implementation
│   ├── resnet_moe.py          # ResNet + MoE integration  
│   └── base_models.py         # Base ResNet models
│
├── gating/                     # 🎯 Gating Networks & Routing
│   ├── topk_gate.py           # Top-K gating with losses
│   ├── soft_constraints.py    # Auxiliary importance & KL losses
│   ├── hard_constraints.py    # Relative/absolute constraints
│   ├── routing_networks.py    # GAP-FC routing from paper
│   └── base_gating.py         # Base gating network
│
├── losses/                     # 📊 Loss Functions
│   ├── auxiliary_losses.py    # Auxiliary importance loss
│   ├── constraint_losses.py   # KL divergence loss
│   └── variance_loss.py       # Variance-based losses
│
├── analysis/                   # 🔍 Analysis & Interpretability
│   ├── expert_specialization.py  # Domain specialization analysis
│   ├── per_expert_evaluation.py  # Individual expert performance
│   ├── visualization.py          # Plotting and visualization
│   ├── expert_utilization.py     # Expert usage patterns
│   └── cifar100_utils.py         # CIFAR-100 class mappings
│
├── configs/                    # ⚙️ Experiment Configurations
│   ├── baseline.yaml          # ResNet baseline
│   ├── soft_constraints.yaml  # Soft constraint experiments
│   ├── hard_constraints.yaml  # Hard constraint experiments
│   ├── kl_divergence.yaml     # KL divergence experiments
│   └── expert_ablation.yaml   # Number of experts ablation
│
├── data/                       # 📚 Data Handling
│   └── cifar100.py            # CIFAR-100 datamodule
│
└── examples/                   # 🚀 Usage Examples
    ├── train_baseline.py      # Train baseline ResNet
    ├── train_soft_moe.py      # Train with soft constraints
    ├── train_hard_moe.py      # Train with hard constraints
    └── analyze_experts.py     # Expert specialization analysis
```

## 🚀 Quick Start

### 1. Train Baseline ResNet
```bash
python examples/train_baseline.py
```

### 2. Train MoE with Soft Constraints (Auxiliary Importance Loss)
```bash
python examples/train_soft_moe.py
```

### 3. Train MoE with Hard Constraints
```bash
python examples/train_hard_moe.py
```

### 4. Analyze Expert Specialization
```bash
python examples/analyze_experts.py path/to/trained/model.ckpt
```

## 📊 Paper Results Reproduction

### Table 1: ConvMoE Performance
- **Baseline ResNet**: ~72% accuracy
- **ConvMoE + Importance**: ~74-75% accuracy  
- **ConvMoE + KL Divergence**: ~74-75% accuracy

### Table 4: Soft vs Hard Constraints
- **Soft Constraints**: Better expert utilization, supports specialization
- **Hard Constraints**: More generalized experts, higher overall performance

### Figure 3: Expert Specialization
- Experts specialize in domains like "flowers" vs "animals"
- No explicit data clustering required
- Natural emergence of semantic specialization

## 🔬 Key Components

### Soft Constraints (Section 3.2)
- **Auxiliary Importance Loss**: `losses/auxiliary_losses.py`
- **KL Divergence Loss**: `losses/constraint_losses.py`
- Encourage balanced expert utilization through auxiliary losses

### Hard Constraints (Section 3.3)
- **Relative Importance**: `gating/hard_constraints.py`
- **Absolute Importance**: `gating/hard_constraints.py`  
- Allow expert weights to become zero when constraints violated

### Expert Specialization Analysis (Section 5)
- **Domain Analysis**: `analysis/expert_specialization.py`
- **Visualization**: `analysis/visualization.py`
- **Per-Expert Evaluation**: `analysis/per_expert_evaluation.py`

## 📚 Dependencies

```bash
pip install torch torchvision pytorch-lightning
pip install hydra-core wandb
pip install matplotlib seaborn pandas numpy
pip install scikit-learn  # for t-SNE visualization
```

## 🎯 Usage Notes

1. **Modular Design**: Each component can be used independently
2. **Clear Imports**: All import paths are relative to paper_implementation/
3. **Well Documented**: Each file includes paper section references
4. **Reproducible**: Exact implementations from the original paper
5. **Extensible**: Easy to add new gating networks or analysis tools

## 📖 Paper Citation

```bibtex
@article{pavlitska2023sparsely,
  title={Sparsely-gated Mixture-of-Expert Layers for CNN Interpretability},
  author={Pavlitska, Svetlana and Hubschneider, Christian and Struppek, Lukas and Zöllner, J. Marius},
  journal={arXiv preprint arXiv:2204.10598},
  year={2023}
}
```
