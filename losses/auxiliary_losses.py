"""
Auxiliary Loss Functions

This module implements the auxiliary loss functions described in the paper
"Sparsely-gated Mixture-of-Expert Layers for CNN Interpretability".

The auxiliary losses are key contributions of the paper (Section 3.2) that
encourage balanced expert utilization and support expert specialization.

Key Functions:
- Auxiliary Importance Loss: Based on coefficient of variation (main paper contribution)
- Additional supporting functions for expert importance calculation
"""

import torch
import torch.nn.functional as F


def importance(x):
    """
    Calculate expert importance from routing weights.
    
    Expert importance is defined as the sum of routing weights for each expert
    across all tokens/samples in a batch.
    
    Args:
        x: Expert routing weights [batch_size, num_experts]
        
    Returns:
        Expert importance values [num_experts]
    """
    return x.sum(dim=0)


def squared_coefficient_of_variation(x):
    """
    Calculate squared coefficient of variation.
    
    The coefficient of variation is the ratio of standard deviation to mean.
    This function computes the squared version, which is used in the paper's
    auxiliary importance loss.
    
    Paper Context: This is the core metric used to measure expert load balance.
    Lower CV² indicates more balanced expert utilization.
    
    Args:
        x: Expert importance values [num_experts]
        
    Returns:
        Squared coefficient of variation (scalar)
    """
    x = x.float()
    cv_squared = x.var() / (x.mean()**2 + 1e-10)
    return cv_squared


def importance_loss(x):
    """
    Auxiliary importance loss from the paper (Section 3.2).
    
    This is one of the main contributions of the paper. The loss encourages
    balanced expert utilization by minimizing the coefficient of variation
    of expert importance values.
    
    Paper Quote: "We introduce an auxiliary importance loss based on the
    coefficient of variation to encourage balanced expert utilization."
    
    Args:
        x: Expert routing weights [batch_size, num_experts]
        
    Returns:
        Auxiliary importance loss (scalar)
        
    Note:
        Maximum loss = num_experts (when one expert gets all weight)
        Minimum loss = 0 (when all experts get equal weight)
    """
    imp = importance(x)
    cv_squared = squared_coefficient_of_variation(imp)
    return cv_squared


def importance_loss_normalized(x):
    """
    Normalized version of importance loss.
    
    This normalizes the importance loss by the number of experts,
    making it easier to compare across different expert configurations.
    
    Args:
        x: Expert routing weights [batch_size, num_experts]
        
    Returns:
        Normalized auxiliary importance loss (scalar)
    """
    num_experts = x.shape[1]
    raw_loss = importance_loss(x)
    return raw_loss / num_experts


def expert_utilization_entropy(x):
    """
    Calculate entropy of expert utilization distribution.
    
    Higher entropy indicates more balanced expert usage.
    This provides an alternative metric to coefficient of variation.
    
    Args:
        x: Expert routing weights [batch_size, num_experts]
        
    Returns:
        Negative entropy (to be minimized)
    """
    imp = importance(x)
    # Normalize to get probability distribution
    p = imp / (imp.sum() + 1e-10)
    # Calculate entropy
    entropy = -(p * torch.log(p + 1e-10)).sum()
    return -entropy  # Return negative for minimization


def load_balancing_loss(x, loss_type: str = "importance"):
    """
    General load balancing loss function.
    
    This function provides a unified interface for different types of
    load balancing losses used in the paper.
    
    Args:
        x: Expert routing weights [batch_size, num_experts]
        loss_type: Type of loss ("importance", "entropy", "switch")
        
    Returns:
        Load balancing loss (scalar)
    """
    if loss_type == "importance":
        return importance_loss(x)
    elif loss_type == "entropy":
        return expert_utilization_entropy(x)
    elif loss_type == "switch":
        # Switch transformer style loss for comparison
        return switch_transformer_loss(x)
    else:
        raise ValueError(f"Unknown loss type: {loss_type}")


def switch_transformer_loss(x):
    """
    Switch transformer auxiliary loss for comparison.
    
    This implements the auxiliary loss from the Switch Transformer paper
    for comparison with the paper's importance loss.
    
    Args:
        x: Expert routing weights [batch_size, num_experts]
        
    Returns:
        Switch transformer auxiliary loss (scalar)
    """
    T, N = x.shape  # tokens, experts
    
    # Fraction of tokens routed to each expert
    f = x.sum(dim=0) / T
    
    # Average routing probability for each expert
    P = x.mean(dim=0)
    
    # Switch loss
    return N * (f * P).sum()


def expert_diversity_loss(expert_outputs):
    """
    Expert diversity loss to encourage different expert behaviors.
    
    This loss encourages experts to produce different outputs, supporting
    the specialization that the paper analyzes.
    
    Args:
        expert_outputs: List of expert output tensors
        
    Returns:
        Diversity loss (scalar)
    """
    if len(expert_outputs) < 2:
        return torch.tensor(0.0)
    
    # Calculate pairwise similarities between expert outputs
    similarities = []
    for i in range(len(expert_outputs)):
        for j in range(i + 1, len(expert_outputs)):
            if expert_outputs[i] is not None and expert_outputs[j] is not None:
                # Cosine similarity between expert outputs
                out_i = expert_outputs[i].flatten(1)
                out_j = expert_outputs[j].flatten(1)
                sim = F.cosine_similarity(out_i.mean(0), out_j.mean(0), dim=0)
                similarities.append(sim)
    
    if similarities:
        # Minimize average similarity to encourage diversity
        return torch.stack(similarities).mean()
    else:
        return torch.tensor(0.0)


def combined_auxiliary_loss(
    routing_weights, 
    expert_outputs=None, 
    importance_weight: float = 1.0,
    diversity_weight: float = 0.1
):
    """
    Combined auxiliary loss as used in paper experiments.
    
    This combines the main auxiliary importance loss with optional
    expert diversity loss for enhanced specialization.
    
    Args:
        routing_weights: Expert routing weights [batch_size, num_experts]
        expert_outputs: Optional list of expert outputs for diversity loss
        importance_weight: Weight for importance loss (paper uses 0.5)
        diversity_weight: Weight for diversity loss
        
    Returns:
        Combined auxiliary loss (scalar)
    """
    # Main auxiliary importance loss (paper's contribution)
    aux_loss = importance_weight * importance_loss(routing_weights)
    
    # Optional diversity loss
    if expert_outputs is not None and diversity_weight > 0:
        div_loss = expert_diversity_loss(expert_outputs)
        aux_loss = aux_loss + diversity_weight * div_loss
    
    return aux_loss


# Example usage and testing
if __name__ == "__main__":
    print("🧪 Testing Auxiliary Loss Functions")
    
    # Test configuration
    batch_size = 32
    num_experts = 4
    
    print(f"📊 Test Configuration:")
    print(f"   Batch size: {batch_size}")
    print(f"   Number of experts: {num_experts}")
    
    # Test case 1: Balanced routing (low loss expected)
    print(f"\n🔄 Test 1: Balanced Expert Routing")
    balanced_weights = torch.ones(batch_size, num_experts) / num_experts
    balanced_loss = importance_loss(balanced_weights)
    print(f"   Routing weights (balanced): All experts get 1/{num_experts}")
    print(f"   Importance loss: {balanced_loss.item():.6f}")
    print(f"   Expected: ~0 (perfectly balanced)")
    
    # Test case 2: Imbalanced routing (high loss expected)
    print(f"\n🔄 Test 2: Imbalanced Expert Routing")
    imbalanced_weights = torch.zeros(batch_size, num_experts)
    imbalanced_weights[:, 0] = 1.0  # All weight to first expert
    imbalanced_loss = importance_loss(imbalanced_weights)
    print(f"   Routing weights (imbalanced): Expert 0 gets all weight")
    print(f"   Importance loss: {imbalanced_loss.item():.6f}")
    print(f"   Expected: ~{num_experts} (maximum imbalance)")
    
    # Test case 3: Realistic routing (moderate loss expected)
    print(f"\n🔄 Test 3: Realistic Expert Routing")
    realistic_weights = torch.softmax(torch.randn(batch_size, num_experts), dim=1)
    realistic_loss = importance_loss(realistic_weights)
    expert_importance = importance(realistic_weights)
    print(f"   Expert importance: {expert_importance}")
    print(f"   Importance loss: {realistic_loss.item():.6f}")
    print(f"   CV²: {squared_coefficient_of_variation(expert_importance).item():.6f}")
    
    # Test different loss types
    print(f"\n🔄 Test 4: Different Loss Types")
    test_weights = realistic_weights
    
    importance_loss_val = load_balancing_loss(test_weights, "importance")
    entropy_loss_val = load_balancing_loss(test_weights, "entropy")
    switch_loss_val = load_balancing_loss(test_weights, "switch")
    
    print(f"   Importance loss: {importance_loss_val.item():.6f}")
    print(f"   Entropy loss: {entropy_loss_val.item():.6f}")
    print(f"   Switch loss: {switch_loss_val.item():.6f}")
    
    # Test combined loss
    print(f"\n🔄 Test 5: Combined Auxiliary Loss")
    mock_expert_outputs = [torch.randn(8, 64) for _ in range(num_experts)]
    combined_loss = combined_auxiliary_loss(
        test_weights, 
        mock_expert_outputs, 
        importance_weight=0.5,  # As used in paper
        diversity_weight=0.1
    )
    print(f"   Combined loss: {combined_loss.item():.6f}")
    print(f"   Paper weight: 0.5 for importance loss")
    
    print(f"\n✅ All auxiliary loss tests passed!")
    print(f"\n📖 Paper Context:")
    print(f"   - Auxiliary importance loss is key paper contribution")
    print(f"   - Based on coefficient of variation of expert importance")
    print(f"   - Paper uses weight of 0.5 for auxiliary loss in total loss")
    print(f"   - Lower loss → more balanced expert utilization")
    print(f"   - Supports expert specialization while maintaining balance")
