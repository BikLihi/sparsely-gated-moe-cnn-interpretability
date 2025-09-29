"""
Routing Networks for Expert Selection

This module implements the routing networks mentioned in the paper
"Sparsely-gated Mixture-of-Expert Layers for CNN Interpretability".

The paper specifically discusses two main routing architectures:
1. GAP-FC: Global Average Pooling + Fully Connected
2. Conv GAP-FC: Convolution + Global Average Pooling + Fully Connected

These networks determine which experts should handle each input based on
learned representations of the input features.

Paper Section: Section 3.1 - Gating Networks
"""

import torch
from torch import nn


class OriginalGAPFCRoutingNetwork(nn.Module):
    """
    GAP-FC routing network from the paper.
    
    This is the main routing architecture used in the paper experiments.
    It uses Global Average Pooling to create a global representation
    of the input, then uses a fully connected layer to produce expert scores.
    
    Architecture: Input → GAP → Flatten → FC → Expert Scores
    
    Paper Context: This is the "SimpleGate" architecture that showed
    good performance and expert specialization in the paper experiments.
    """
    
    def __init__(self, inplanes: int, num_experts: int):
        """
        Initialize GAP-FC routing network.
        
        Args:
            inplanes: Number of input channels (e.g., 512 for ResNet layer4)
            num_experts: Number of experts to route to (paper uses 4)
        """
        super().__init__()
        self.inplanes = inplanes
        self.num_experts = num_experts
        
        # Paper architecture: GAP → FC
        self.avgpool_1x1 = nn.AdaptiveAvgPool2d((1, 1))  # Global Average Pooling
        self.flatten = nn.Flatten()                       # Flatten to 1D
        self.fc = nn.Linear(inplanes, num_experts)        # FC to expert scores
        
    def forward(self, x):
        """
        Forward pass implementing GAP-FC routing.
        
        Takes CNN feature maps and produces expert routing scores.
        
        Args:
            x: Input tensor, typically CNN feature maps [B, C, H, W]
            
        Returns:
            Expert scores [B, num_experts] (raw logits, no softmax)
        """
        if x.dim() == 4:  # 4D input: [batch, channels, height, width]
            out = self.avgpool_1x1(x)  # Global Average Pooling → [B, C, 1, 1]
            out = self.flatten(out)    # Flatten → [B, C]
        else:  # Already flattened input
            out = x
            
        out = self.fc(out)  # Fully Connected → [B, num_experts]
        return out  # Return raw scores (TopKGate handles softmax/routing)


class OriginalConvGAPFCRoutingNetwork(nn.Module):
    """
    Conv GAP-FC routing network from the paper.
    
    This is an extended version of the GAP-FC network that includes
    an additional convolutional layer before global average pooling.
    
    Architecture: Input → Conv → GAP → Flatten → FC → Expert Scores
    
    Paper Context: This "ConvGate" architecture provides additional
    representational capacity for more complex routing decisions.
    """
    
    def __init__(
        self, 
        inplanes: int, 
        num_experts: int, 
        intermediate_dim: int = 256,
        kernel_size: tuple = (3, 3), 
        bias: bool = False
    ):
        """
        Initialize Conv GAP-FC routing network.
        
        Args:
            inplanes: Number of input channels
            num_experts: Number of experts to route to
            intermediate_dim: Intermediate dimension after convolution
            kernel_size: Convolution kernel size
            bias: Whether to use bias in convolution
        """
        super().__init__()
        self.inplanes = inplanes
        self.num_experts = num_experts
        self.intermediate_dim = intermediate_dim
        
        # Paper architecture: Conv → GAP → FC
        self.conv1 = nn.Conv2d(
            inplanes, 
            intermediate_dim, 
            kernel_size=kernel_size, 
            stride=1, 
            padding=1,  # Same padding to maintain spatial dimensions
            bias=bias
        )
        self.activation = nn.ReLU(inplace=True)  # Activation after conv
        self.avgpool_1x1 = nn.AdaptiveAvgPool2d((1, 1))  # Global Average Pooling
        self.flatten = nn.Flatten()                       # Flatten to 1D
        self.fc = nn.Linear(intermediate_dim, num_experts) # FC to expert scores
        
    def forward(self, x):
        """
        Forward pass implementing Conv GAP-FC routing.
        
        Args:
            x: Input tensor [B, C, H, W]
            
        Returns:
            Expert scores [B, num_experts]
        """
        out = self.conv1(x)        # Convolution → [B, intermediate_dim, H, W]
        out = self.activation(out) # Activation
        out = self.avgpool_1x1(out) # Global Average Pooling → [B, intermediate_dim, 1, 1]
        out = self.flatten(out)     # Flatten → [B, intermediate_dim]
        out = self.fc(out)          # Fully Connected → [B, num_experts]
        return out


class AdaptiveRoutingNetwork(nn.Module):
    """
    Adaptive routing network with learnable pooling.
    
    This extends the basic GAP-FC approach with learnable pooling
    that can adapt to different spatial patterns in the input.
    """
    
    def __init__(self, inplanes: int, num_experts: int, pool_size: int = 4):
        super().__init__()
        self.inplanes = inplanes
        self.num_experts = num_experts
        
        # Learnable pooling instead of fixed GAP
        self.adaptive_pool = nn.AdaptiveAvgPool2d((pool_size, pool_size))
        self.conv_pool = nn.Conv2d(inplanes, inplanes, kernel_size=pool_size, stride=1)
        self.flatten = nn.Flatten()
        self.fc = nn.Linear(inplanes, num_experts)
        
    def forward(self, x):
        out = self.adaptive_pool(x)  # Adaptive pooling
        out = self.conv_pool(out)    # Convolution over pooled features
        out = self.flatten(out)      # Flatten
        out = self.fc(out)           # FC to experts
        return out


class MultiScaleRoutingNetwork(nn.Module):
    """
    Multi-scale routing network that captures features at different scales.
    
    This routing network processes the input at multiple scales to capture
    both fine-grained and coarse-grained features for routing decisions.
    """
    
    def __init__(self, inplanes: int, num_experts: int):
        super().__init__()
        self.inplanes = inplanes
        self.num_experts = num_experts
        
        # Multiple pooling scales
        self.pool_1x1 = nn.AdaptiveAvgPool2d((1, 1))
        self.pool_2x2 = nn.AdaptiveAvgPool2d((2, 2))
        self.pool_4x4 = nn.AdaptiveAvgPool2d((4, 4))
        
        # Combine features from different scales
        total_features = inplanes * (1 + 4 + 16)  # 1x1 + 2x2 + 4x4
        self.fc = nn.Linear(total_features, num_experts)
        self.flatten = nn.Flatten()
        
    def forward(self, x):
        # Multi-scale pooling
        feat_1x1 = self.flatten(self.pool_1x1(x))  # [B, inplanes]
        feat_2x2 = self.flatten(self.pool_2x2(x))  # [B, inplanes*4]
        feat_4x4 = self.flatten(self.pool_4x4(x))  # [B, inplanes*16]
        
        # Concatenate multi-scale features
        combined = torch.cat([feat_1x1, feat_2x2, feat_4x4], dim=1)
        
        # FC to expert scores
        out = self.fc(combined)
        return out


# Factory functions for easy creation
def create_gap_fc_routing(inplanes: int, num_experts: int):
    """Create GAP-FC routing network as used in paper experiments"""
    return OriginalGAPFCRoutingNetwork(inplanes, num_experts)


def create_conv_gap_fc_routing(inplanes: int, num_experts: int, intermediate_dim: int = 256):
    """Create Conv GAP-FC routing network as used in paper experiments"""
    return OriginalConvGAPFCRoutingNetwork(inplanes, num_experts, intermediate_dim)


# Example usage and testing
if __name__ == "__main__":
    print("🧪 Testing Routing Networks")
    
    # Test configuration from paper
    batch_size = 16
    inplanes = 512  # Typical for ResNet layer4
    num_experts = 4  # Paper uses 4 experts
    spatial_size = 8  # Typical spatial size in ResNet layer4
    
    # Create test input (ResNet layer4 features)
    x = torch.randn(batch_size, inplanes, spatial_size, spatial_size)
    
    print(f"📊 Test Configuration:")
    print(f"   Input shape: {x.shape}")
    print(f"   Number of experts: {num_experts}")
    print(f"   Expected output: ({batch_size}, {num_experts})")
    
    # Test GAP-FC routing (main paper architecture)
    print(f"\n🔄 Testing GAP-FC Routing:")
    gap_fc_routing = create_gap_fc_routing(inplanes, num_experts)
    gap_fc_scores = gap_fc_routing(x)
    print(f"   Output shape: {gap_fc_scores.shape}")
    print(f"   Score range: [{gap_fc_scores.min():.3f}, {gap_fc_scores.max():.3f}]")
    print(f"   Parameters: {sum(p.numel() for p in gap_fc_routing.parameters()):,}")
    
    # Test Conv GAP-FC routing
    print(f"\n🔄 Testing Conv GAP-FC Routing:")
    conv_gap_fc_routing = create_conv_gap_fc_routing(inplanes, num_experts)
    conv_gap_fc_scores = conv_gap_fc_routing(x)
    print(f"   Output shape: {conv_gap_fc_scores.shape}")
    print(f"   Score range: [{conv_gap_fc_scores.min():.3f}, {conv_gap_fc_scores.max():.3f}]")
    print(f"   Parameters: {sum(p.numel() for p in conv_gap_fc_routing.parameters()):,}")
    
    # Verify output shapes
    assert gap_fc_scores.shape == (batch_size, num_experts)
    assert conv_gap_fc_scores.shape == (batch_size, num_experts)
    
    print(f"\n✅ All routing network tests passed!")
    print(f"\n📖 Paper Usage:")
    print(f"   - GAP-FC: Main routing architecture in paper experiments")
    print(f"   - Conv GAP-FC: Extended architecture for complex routing")
    print(f"   - Both networks output raw scores for TopKGate processing")
    print(f"   - Typical placement: ResNet layer4 (512 input channels)")
    
    # Test gradients
    gap_fc_scores.sum().backward()
    has_gradients = any(p.grad is not None for p in gap_fc_routing.parameters())
    print(f"   - Gradient computation: {'✅' if has_gradients else '❌'}")
