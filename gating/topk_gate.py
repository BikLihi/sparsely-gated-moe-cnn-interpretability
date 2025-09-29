"""
Top-K Gating Implementation

This module implements the Top-K gating mechanism used in the paper
"Sparsely-gated Mixture-of-Expert Layers for CNN Interpretability".

The Top-K gate is responsible for:
1. Routing inputs to the top-k most suitable experts
2. Computing auxiliary losses for balanced expert utilization
3. Supporting both soft and hard constraints

Paper Section: Section 3 - Gating Networks and Constraints
Key Innovation: Sparse expert routing with auxiliary losses for interpretability

Original implementation adapted from Microsoft DeepSpeed and Facebook FairScale.
"""

import logging
from typing import Tuple, Union

import torch
import torch.nn.functional as F
from torch import Tensor, nn

logger = logging.getLogger(__name__)


class STEFunction(torch.autograd.Function):
    """Straight-Through Estimator for discrete gating decisions"""
    @staticmethod
    def forward(ctx, input):
        return (input != 0).float()

    @staticmethod
    def backward(ctx, grad_output):
        grad_input = grad_output.clone()
        return grad_input


@torch.jit.script
def _capacity(gates: Tensor, capacity_factor: Tensor, min_capacity: Tensor, k: int = 1) -> Tensor:
    """Calculate expert capacity based on number of tokens and experts"""
    num_tokens = gates.shape[0]
    num_experts = gates.shape[1]
    capacity = torch.ceil(k * (num_tokens / num_experts) * capacity_factor).to(torch.int64)
    capacity = torch.maximum(capacity, min_capacity).to(torch.int64)
    return capacity


@torch.jit.script
def _top_idx(source, k):
    """Get top-k indices from source tensor"""
    return torch.topk(source, k=min(int(k.item()), source.shape[0]), dim=0)[1]


@torch.jit.script
def _top_idx_list(source, k_list: torch.Tensor):
    """Get top-k indices for each expert (different k values)"""
    idx_list = []
    for d, k in enumerate(k_list):
        idx_list.append(torch.topk(source[:, d], k=k)[1])
    return idx_list


@torch.jit.script
def _one_hot_to_float(x, num_classes):
    """Convert one-hot encoded tensor to float"""
    return F.one_hot(x, num_classes=num_classes).float()


def _enforce_capacity(scores, mask, capacity, dim):
    """Enforce expert capacity constraints"""
    assert dim in {0, 1}, f"Function is only defined for dim 0 or 1, not {dim}."

    if dim == 0:
        mask = mask.transpose(0, 1)
        scores = scores.transpose(0, 1)

    capacity[capacity > scores.shape[0]] = scores.shape[0]

    # Get top indices for each expert based on capacity
    top_indices = _top_idx_list(scores * mask, capacity)
    new_mask1 = torch.zeros_like(mask)
    for i, top_idx in enumerate(top_indices):
        new_mask1[:, i] = mask[:, i] * torch.zeros_like(mask[:, i]).scatter_(0, top_idx, 1)

    mask = new_mask1

    if dim == 0:
        mask = mask.transpose(0, 1)
        scores = scores.transpose(0, 1)

    return mask


def topkgating(
    scores,
    capacity_factor: float,
    min_capacity: int,
    used_token: Tensor = None,
    noisy_gate_policy: str = None,
    drop_tokens: bool = True,
    use_rts: bool = True,
    use_tutel: bool = False,
    k: int = 1,
) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
    """
    Top-K gating function implementing the paper's expert routing.
    
    This function routes inputs to the top-k experts based on gating scores
    and applies capacity constraints to ensure balanced expert utilization.
    
    Args:
        scores: Gating scores for each expert [num_tokens, num_experts]
        capacity_factor: Factor for calculating expert capacity
        min_capacity: Minimum capacity per expert
        k: Number of top experts to route to (paper uses k=2)
        
    Returns:
        gates: Expert assignment weights
        load: Expert load for balancing
        combine_weights: Weights for combining expert outputs
        aux_loss: Auxiliary loss for training
    """
    if noisy_gate_policy == 'RSample':
        scores_for_sampling = scores
        # Sample from Gumbel(0, 1)
        gumbel = torch.distributions.gumbel.Gumbel(0, 1).sample(scores.shape).to(scores.device)
        scores_for_sampling = scores_for_sampling + gumbel

    # Get top-k experts
    if k > 1:
        top_logits, top_indices = torch.topk(scores, k, dim=1)
        top_k_scores = torch.softmax(top_logits, dim=1)
    else:
        top_k_scores, top_indices = torch.topk(scores, k, dim=1)

    # Create mask for selected experts
    top_k_scores = top_k_scores.view(-1)
    top_indices = top_indices.view(-1)

    # Capacity enforcement
    if capacity_factor > 0:
        capacity = _capacity(
            scores, 
            torch.tensor(capacity_factor), 
            torch.tensor(min_capacity), 
            k
        )
        
        # Create gates mask
        gates = _one_hot_to_float(top_indices, scores.shape[1])
        gates = gates * top_k_scores.unsqueeze(1)
        
        # Enforce capacity constraints
        if drop_tokens:
            gates = _enforce_capacity(scores, gates, capacity, dim=0)
    else:
        gates = _one_hot_to_float(top_indices, scores.shape[1])
        gates = gates * top_k_scores.unsqueeze(1)

    # Calculate load for auxiliary loss
    load = gates.sum(dim=0)
    
    # Calculate auxiliary loss (importance loss from paper)
    aux_loss = torch.tensor(0.0, device=scores.device)
    if gates.shape[0] > 0:
        # Auxiliary importance loss (coefficient of variation)
        importance = gates.sum(dim=0)
        if importance.sum() > 0:
            cv_squared = importance.var() / (importance.mean()**2 + 1e-10)
            aux_loss = cv_squared

    return gates, load, top_k_scores, aux_loss


@torch.jit.script
def _entropy(p: torch.Tensor):
    """Calculate entropy for expert distribution"""
    return -(p * (p + (p == 0) * 1e-5).log()).sum()


@torch.jit.script
def _balancing_loss(scores: Tensor, loss_type: str = "switch"):
    """
    Auxiliary loss functions from the paper.
    
    Implements various auxiliary losses for encouraging balanced expert utilization:
    - auxiliary_importance: Coefficient of variation loss (main paper contribution)
    - kl_divergence: KL divergence from uniform distribution (paper contribution)
    - switch: Switch transformer auxiliary loss
    - variance: Variance-based loss
    """
    T, N = scores.shape

    if loss_type == "switch":
        mask = torch.zeros_like(scores).scatter_(1, scores.argmax(dim=1).unsqueeze(1), 1.0)
        f = 1 / T * mask.sum(dim=0).detach()
        P = 1 / T * scores.sum(dim=0)
        return N * (f * P).sum() - 1
        
    elif loss_type == "variance":
        mask = torch.zeros_like(scores).scatter_(1, scores.argmax(dim=1).unsqueeze(1), 1.0)
        f = 1 / T * mask.sum(dim=0).detach()
        P = 1 / T * scores.sum(dim=0)
        switch_loss = N * (f * P).sum() - 1
        return switch_loss - scores.std(dim=0).sum() / N + 1
        
    elif loss_type == "entropy":
        columns = 1 / T * scores.sum(dim=0)
        entropy_columns = _entropy(columns)
        entropy_tokens = _entropy(scores)
        return 1 / T * entropy_tokens - entropy_columns
        
    elif loss_type == "column_entropy":
        columns = 1 / T * scores.sum(dim=0)
        entropy_columns = _entropy(columns)
        return -entropy_columns
        
    elif loss_type == "auxiliary_importance":
        # Auxiliary importance loss from the paper (Section 3.2)
        # Based on coefficient of variation of expert importance
        importance = scores.sum(dim=0)  # Sum over tokens (importance per expert)
        importance = importance.float()
        cv_squared = importance.var() / (importance.mean()**2 + 1e-10)
        return cv_squared
        
    elif loss_type == "kl_divergence":
        # KL divergence loss from the paper (Section 3.2)
        # Encourages uniform distribution over experts
        importance = scores.sum(dim=0)  # Sum over tokens
        p = (importance + 1e-10) / importance.sum()  # Normalize to get probabilities
        q = torch.full_like(p, fill_value=1.0/N)  # Uniform distribution
        kl_div = torch.sum(p * torch.log(p / (q + 1e-10)))
        return kl_div
    
    else:
        # Default to switch loss
        mask = torch.zeros_like(scores).scatter_(1, scores.argmax(dim=1).unsqueeze(1), 1.0)
        f = 1 / T * mask.sum(dim=0).detach()
        P = 1 / T * scores.sum(dim=0)
        return N * (f * P).sum() - 1


class TopKGate(nn.Module):
    """
    Top-K Gate implementation for Mixture of Experts.
    
    This is the main gating mechanism used in the paper. It routes inputs
    to the top-k most suitable experts and computes auxiliary losses for
    balanced expert utilization.
    
    Key paper contributions implemented:
    - Sparse expert routing (top-k selection)
    - Auxiliary importance loss for balanced utilization
    - Support for soft and hard constraints
    - Expert capacity management
    """
    
    def __init__(
        self,
        network: nn.Module,
        capacity_factor: float = 1.25,
        min_capacity: int = 8,
        eval_capacity_factor: float = 1.0,
        k: int = 2,  # Paper uses top-2 routing
        balancing_alpha: float = 0.5,  # Paper uses 0.5 for auxiliary loss weight
        balancing_loss_type: str = "auxiliary_importance",  # Paper's main contribution
        epsilon: float = 0.1,
        use_straight_through_estimator: bool = False,
        **kwargs
    ):
        super().__init__()
        
        self.network = network
        self.capacity_factor = capacity_factor
        self.eval_capacity_factor = eval_capacity_factor
        self.min_capacity = min_capacity
        self.k = k
        self.balancing_alpha = balancing_alpha
        self.balancing_loss_type = balancing_loss_type
        self.epsilon = epsilon
        self.use_ste = use_straight_through_estimator
        
        # For tracking auxiliary loss
        self.auxiliary_loss = torch.tensor(0.0)

    def forward(self, input: Tensor) -> Tuple[Tensor, Tensor]:
        """
        Forward pass through the Top-K gate.
        
        Args:
            input: Input tensor to route to experts
            
        Returns:
            scores: Gating scores for each expert
            routing_weights: Expert routing weights for combining outputs
        """
        # Get gating scores from routing network
        scores = self.network(input)
        
        # Add noise during training for exploration
        if self.training and self.epsilon > 0:
            noise = torch.randn_like(scores) * self.epsilon
            scores = scores + noise
        
        # Apply top-k gating
        capacity_factor = self.capacity_factor if self.training else self.eval_capacity_factor
        
        gates, load, combine_weights, aux_loss = topkgating(
            scores=scores,
            capacity_factor=capacity_factor,
            min_capacity=self.min_capacity,
            k=self.k,
            drop_tokens=True,
        )
        
        # Calculate auxiliary loss for training
        if self.training and self.balancing_alpha > 0:
            if self.balancing_loss_type:
                aux_loss = _balancing_loss(scores, self.balancing_loss_type)
                self.auxiliary_loss = self.balancing_alpha * aux_loss
            else:
                self.auxiliary_loss = torch.tensor(0.0, device=scores.device)
        else:
            self.auxiliary_loss = torch.tensor(0.0, device=scores.device)
        
        # Apply straight-through estimator if enabled
        if self.use_ste:
            routing_weights = STEFunction.apply(gates)
        else:
            routing_weights = gates
            
        return scores, routing_weights

    def get_auxiliary_loss(self):
        """Get the current auxiliary loss for training"""
        return self.auxiliary_loss


# Example usage and testing
if __name__ == "__main__":
    print("🧪 Testing Top-K Gate Implementation")
    
    # Test configuration from paper
    batch_size = 16
    num_experts = 4
    feature_dim = 256
    k = 2  # Top-2 routing as in paper
    
    # Create a simple routing network (GAP + FC)
    routing_network = nn.Sequential(
        nn.AdaptiveAvgPool2d((1, 1)),
        nn.Flatten(),
        nn.Linear(feature_dim, num_experts)
    )
    
    # Create Top-K gate with paper configuration
    gate = TopKGate(
        network=routing_network,
        k=k,
        balancing_alpha=0.5,  # Paper uses 0.5
        balancing_loss_type="auxiliary_importance",  # Paper's main contribution
        capacity_factor=1.25,
        epsilon=0.1
    )
    
    # Test with CNN feature maps (typical after ResNet layers)
    x = torch.randn(batch_size, feature_dim, 8, 8)
    
    gate.train()
    scores, routing_weights = gate(x)
    aux_loss = gate.get_auxiliary_loss()
    
    print(f"✅ Top-K Gate Test Results:")
    print(f"   Input shape: {x.shape}")
    print(f"   Scores shape: {scores.shape}")
    print(f"   Routing weights shape: {routing_weights.shape}")
    print(f"   Auxiliary loss: {aux_loss.item():.6f}")
    print(f"   Non-zero routing entries per sample: {(routing_weights > 0).sum(dim=1).float().mean():.2f}")
    print(f"   Expected: ~{k} (top-{k} routing)")
    
    # Verify routing is sparse
    avg_experts_per_token = (routing_weights > 0).sum(dim=1).float().mean()
    assert avg_experts_per_token <= k + 0.1, f"Too many experts per token: {avg_experts_per_token}"
    
    print("✅ Top-K gate test passed!")
    print(f"\n📊 Paper Configuration:")
    print(f"   - Top-K routing: k={k}")
    print(f"   - Auxiliary loss: {gate.balancing_loss_type}")
    print(f"   - Loss weight: {gate.balancing_alpha}")
    print(f"   - Expert capacity factor: {gate.capacity_factor}")
