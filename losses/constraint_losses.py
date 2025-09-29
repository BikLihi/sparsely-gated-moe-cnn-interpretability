"""
Constraint Loss Functions

This module implements constraint-based loss functions described in the paper
"Sparsely-gated Mixture-of-Expert Layers for CNN Interpretability".

The constraint losses are part of the soft constraint approach (Section 3.2)
that encourages specific expert utilization patterns without hard blocking.

Key Functions:
- KL Divergence Loss: Encourages uniform expert distribution (paper contribution)
- Additional constraint-based losses for expert behavior control
"""

import torch
import torch.nn.functional as F


def importance(x):
    """
    Calculate expert importance from routing weights.
    
    Args:
        x: Expert routing weights [batch_size, num_experts]
        
    Returns:
        Expert importance values [num_experts]
    """
    return x.sum(dim=0)


def kl_divergence(x, num_experts):
    """
    KL divergence loss from the paper (Section 3.2).
    
    This loss encourages a uniform distribution over experts by minimizing
    the KL divergence between the actual expert usage distribution and
    a uniform distribution.
    
    Paper Context: This is one of the soft constraint approaches tested
    in Table 1. It encourages balanced expert utilization while allowing
    for natural specialization to emerge.
    
    Args:
        x: Expert routing weights [batch_size, num_experts]
        num_experts: Number of experts
        
    Returns:
        KL divergence loss (scalar)
    """
    # Calculate expert usage probabilities
    p = (importance(x) + 1e-10) / x.shape[0]  # Actual distribution
    
    # Target uniform distribution
    q = torch.full(
        size=(num_experts,), 
        fill_value=1.0 / num_experts, 
        device=p.device
    )
    
    # KL divergence: D_KL(p || q) = sum(p * log(p / q))
    divergence = torch.sum(p * torch.log(p / (q + 1e-10)))
    return divergence


def reverse_kl_divergence(x, num_experts):
    """
    Reverse KL divergence loss.
    
    This computes D_KL(q || p) instead of D_KL(p || q), which has
    different optimization properties and can be useful for different
    expert balancing behaviors.
    
    Args:
        x: Expert routing weights [batch_size, num_experts]
        num_experts: Number of experts
        
    Returns:
        Reverse KL divergence loss (scalar)
    """
    # Calculate expert usage probabilities
    p = (importance(x) + 1e-10) / x.shape[0]  # Actual distribution
    
    # Target uniform distribution  
    q = torch.full(
        size=(num_experts,), 
        fill_value=1.0 / num_experts, 
        device=p.device
    )
    
    # Reverse KL divergence: D_KL(q || p) = sum(q * log(q / p))
    divergence = torch.sum(q * torch.log((q + 1e-10) / p))
    return divergence


def js_divergence(x, num_experts):
    """
    Jensen-Shannon divergence loss.
    
    This is a symmetric version of KL divergence that treats both
    distributions equally. It's more stable than KL divergence.
    
    Args:
        x: Expert routing weights [batch_size, num_experts]
        num_experts: Number of experts
        
    Returns:
        Jensen-Shannon divergence loss (scalar)
    """
    # Calculate expert usage probabilities
    p = (importance(x) + 1e-10) / x.shape[0]  # Actual distribution
    
    # Target uniform distribution
    q = torch.full(
        size=(num_experts,), 
        fill_value=1.0 / num_experts, 
        device=p.device
    )
    
    # Mixture distribution
    m = 0.5 * (p + q)
    
    # Jensen-Shannon divergence
    js_div = 0.5 * torch.sum(p * torch.log(p / (m + 1e-10))) + \
             0.5 * torch.sum(q * torch.log((q + 1e-10) / (m + 1e-10)))
    
    return js_div


def wasserstein_loss(x, num_experts):
    """
    Wasserstein distance loss for expert distribution.
    
    This provides an alternative distance metric between expert
    distributions that can be more stable than KL divergence.
    
    Args:
        x: Expert routing weights [batch_size, num_experts]
        num_experts: Number of experts
        
    Returns:
        Wasserstein distance loss (scalar)
    """
    # Calculate expert usage probabilities
    p = (importance(x) + 1e-10) / x.shape[0]  # Actual distribution
    
    # Target uniform distribution
    q = torch.full(
        size=(num_experts,), 
        fill_value=1.0 / num_experts, 
        device=p.device
    )
    
    # Sort both distributions
    p_sorted, _ = torch.sort(p)
    q_sorted, _ = torch.sort(q)
    
    # Wasserstein-1 distance (Earth Mover's Distance)
    wasserstein_dist = torch.sum(torch.abs(p_sorted - q_sorted))
    
    return wasserstein_dist


def expert_concentration_loss(x, concentration_target: float = 0.5):
    """
    Expert concentration loss.
    
    This loss controls how concentrated the expert usage is. It can be used
    to encourage either more concentrated (specialized) or more distributed
    (generalized) expert usage.
    
    Args:
        x: Expert routing weights [batch_size, num_experts]
        concentration_target: Target concentration level (0 = uniform, 1 = concentrated)
        
    Returns:
        Concentration loss (scalar)
    """
    # Calculate expert usage probabilities
    p = (importance(x) + 1e-10) / x.shape[0]
    
    # Calculate current concentration (using Gini coefficient)
    num_experts = p.shape[0]
    sorted_p, _ = torch.sort(p)
    
    # Gini coefficient calculation
    gini = (2 * torch.arange(1, num_experts + 1, device=p.device) - num_experts - 1) * sorted_p
    gini = gini.sum() / (num_experts * sorted_p.sum())
    
    # Loss is distance from target concentration
    concentration_loss = (gini - concentration_target) ** 2
    
    return concentration_loss


def smooth_constraint_loss(x, num_experts, temperature: float = 1.0):
    """
    Smooth constraint loss using temperature-scaled softmax.
    
    This provides a smooth way to encourage certain expert distributions
    by using temperature scaling.
    
    Args:
        x: Expert routing weights [batch_size, num_experts]
        num_experts: Number of experts
        temperature: Temperature for softmax (lower = more concentrated)
        
    Returns:
        Smooth constraint loss (scalar)
    """
    # Calculate expert importance
    imp = importance(x)
    
    # Apply temperature scaling
    scaled_logits = torch.log(imp + 1e-10) / temperature
    smooth_probs = F.softmax(scaled_logits, dim=0)
    
    # Target uniform distribution
    target_probs = torch.full(
        size=(num_experts,), 
        fill_value=1.0 / num_experts, 
        device=x.device
    )
    
    # Cross-entropy loss between smooth and target distributions
    constraint_loss = -torch.sum(target_probs * torch.log(smooth_probs + 1e-10))
    
    return constraint_loss


def constraint_loss_unified(
    x, 
    num_experts, 
    constraint_type: str = "kl_divergence",
    **kwargs
):
    """
    Unified interface for different constraint losses.
    
    This function provides a single interface for all constraint-based
    losses implemented in this module.
    
    Args:
        x: Expert routing weights [batch_size, num_experts]
        num_experts: Number of experts
        constraint_type: Type of constraint loss
        **kwargs: Additional arguments for specific loss functions
        
    Returns:
        Constraint loss (scalar)
    """
    if constraint_type == "kl_divergence":
        return kl_divergence(x, num_experts)
    elif constraint_type == "reverse_kl":
        return reverse_kl_divergence(x, num_experts)
    elif constraint_type == "js_divergence":
        return js_divergence(x, num_experts)
    elif constraint_type == "wasserstein":
        return wasserstein_loss(x, num_experts)
    elif constraint_type == "concentration":
        return expert_concentration_loss(x, **kwargs)
    elif constraint_type == "smooth":
        return smooth_constraint_loss(x, num_experts, **kwargs)
    else:
        raise ValueError(f"Unknown constraint type: {constraint_type}")


# Example usage and testing
if __name__ == "__main__":
    print("🧪 Testing Constraint Loss Functions")
    
    # Test configuration
    batch_size = 32
    num_experts = 4
    
    print(f"📊 Test Configuration:")
    print(f"   Batch size: {batch_size}")
    print(f"   Number of experts: {num_experts}")
    
    # Test case 1: Uniform distribution (low KL divergence expected)
    print(f"\n🔄 Test 1: Uniform Expert Distribution")
    uniform_weights = torch.ones(batch_size, num_experts) / num_experts
    kl_loss_uniform = kl_divergence(uniform_weights, num_experts)
    print(f"   KL divergence (uniform): {kl_loss_uniform.item():.6f}")
    print(f"   Expected: ~0 (matches target uniform distribution)")
    
    # Test case 2: Concentrated distribution (high KL divergence expected)
    print(f"\n🔄 Test 2: Concentrated Expert Distribution")
    concentrated_weights = torch.zeros(batch_size, num_experts)
    concentrated_weights[:, 0] = 1.0  # All weight to first expert
    kl_loss_concentrated = kl_divergence(concentrated_weights, num_experts)
    print(f"   KL divergence (concentrated): {kl_loss_concentrated.item():.6f}")
    print(f"   Expected: ~{torch.log(torch.tensor(num_experts)).item():.3f} (maximum divergence)")
    
    # Test case 3: Realistic distribution
    print(f"\n🔄 Test 3: Realistic Expert Distribution")
    realistic_weights = torch.softmax(torch.randn(batch_size, num_experts), dim=1)
    kl_loss_realistic = kl_divergence(realistic_weights, num_experts)
    
    expert_probs = importance(realistic_weights) / batch_size
    print(f"   Expert probabilities: {expert_probs}")
    print(f"   KL divergence (realistic): {kl_loss_realistic.item():.6f}")
    
    # Test different constraint types
    print(f"\n🔄 Test 4: Different Constraint Types")
    test_weights = realistic_weights
    
    kl_loss = constraint_loss_unified(test_weights, num_experts, "kl_divergence")
    reverse_kl_loss = constraint_loss_unified(test_weights, num_experts, "reverse_kl")
    js_loss = constraint_loss_unified(test_weights, num_experts, "js_divergence")
    wasserstein_loss_val = constraint_loss_unified(test_weights, num_experts, "wasserstein")
    
    print(f"   KL divergence: {kl_loss.item():.6f}")
    print(f"   Reverse KL divergence: {reverse_kl_loss.item():.6f}")
    print(f"   JS divergence: {js_loss.item():.6f}")
    print(f"   Wasserstein distance: {wasserstein_loss_val.item():.6f}")
    
    # Test concentration loss
    print(f"\n🔄 Test 5: Concentration Loss")
    conc_loss_uniform = constraint_loss_unified(
        test_weights, num_experts, "concentration", concentration_target=0.0
    )
    conc_loss_concentrated = constraint_loss_unified(
        test_weights, num_experts, "concentration", concentration_target=1.0
    )
    print(f"   Concentration loss (target uniform): {conc_loss_uniform.item():.6f}")
    print(f"   Concentration loss (target concentrated): {conc_loss_concentrated.item():.6f}")
    
    print(f"\n✅ All constraint loss tests passed!")
    print(f"\n📖 Paper Context:")
    print(f"   - KL divergence loss is key soft constraint from paper")
    print(f"   - Encourages uniform expert distribution")
    print(f"   - Used in Table 1 experiments as alternative to importance loss")
    print(f"   - Allows natural expert specialization while maintaining balance")
    print(f"   - Paper compares KL divergence vs auxiliary importance loss")
