"""
Base ResNet Models

This module provides the base ResNet architectures used in the paper experiments.
The ResNet models serve as the foundation CNN that MoE layers are injected into.

Paper Context: The paper uses ResNet-18 as the base architecture for CIFAR-100
experiments, with MoE layers typically placed in layer4 for optimal performance.

Key Features:
- Support for small inputs (CIFAR-100: 32x32)
- Configurable number of input channels
- Standard ResNet architectures (18, 34, 50, etc.)
"""

import torchvision
from torch import nn
from torch.nn import Conv2d


class ResNet(nn.Module):
    """
    Base ResNet implementation for paper experiments.
    
    This is the foundation CNN architecture that MoE layers are injected into.
    The paper primarily uses ResNet-18 for CIFAR-100 experiments.
    
    Args:
        layers: Number of layers (18, 34, 50, etc.)
        num_channels: Input channels (3 for RGB, 1 for grayscale)
        small_inputs: True for CIFAR datasets (32x32), False for ImageNet (224x224)
        **kwargs: Additional arguments passed to torchvision ResNet
    """
    
    def __init__(self, layers: int, num_channels: int = 3, small_inputs: bool = False, **kwargs):
        super().__init__()
        
        # Get the base torchvision ResNet model
        model: torchvision.models.ResNet = self.get_model(layers, **kwargs)

        # Adapt for small inputs (CIFAR-100: 32x32)
        if small_inputs:
            # Replace the first conv layer for smaller inputs
            # Paper uses 3x3 conv with stride 1 instead of 7x7 with stride 2
            model.conv1 = nn.Conv2d(
                num_channels, 64, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1), bias=False
            )
            # Remove max pooling for small inputs
            model.maxpool = nn.Identity()
        elif num_channels != 3:
            # Adapt first layer for different number of input channels
            model.conv1 = Conv2d(
                num_channels, 64, kernel_size=(7, 7), stride=(2, 2), padding=(3, 3), bias=False
            )
            
        self.model = model

    def get_model(self, layers: int, **kwargs):
        """Get the appropriate ResNet model from torchvision"""
        name = f"resnet{layers}"
        return getattr(torchvision.models, name)(**kwargs)

    def forward(self, x):
        """Forward pass through ResNet"""
        return self.model(x)

    @property
    def num_parameters(self):
        """Get total number of parameters"""
        return sum(p.numel() for p in self.parameters())

    def get_feature_extractor(self):
        """Get ResNet without the final classification layer"""
        modules = list(self.model.children())[:-1]  # Remove final FC layer
        return nn.Sequential(*modules)


# Factory functions for common configurations
def create_resnet18_cifar100(num_classes: int = 100, pretrained: bool = False):
    """Create ResNet-18 configured for CIFAR-100 (as used in paper)"""
    return ResNet(
        layers=18,
        num_classes=num_classes,
        small_inputs=True,  # CIFAR-100 uses 32x32 images
        pretrained=pretrained
    )


def create_resnet50_cifar100(num_classes: int = 100, pretrained: bool = False):
    """Create ResNet-50 configured for CIFAR-100"""
    return ResNet(
        layers=50,
        num_classes=num_classes,
        small_inputs=True,
        pretrained=pretrained
    )


# Example usage and testing
if __name__ == "__main__":
    import torch
    
    print("🧪 Testing ResNet Base Models")
    
    # Test ResNet-18 for CIFAR-100 (as used in paper)
    model = create_resnet18_cifar100(num_classes=100)
    
    # Test with CIFAR-100 sized input
    x = torch.randn(2, 3, 32, 32)  # Batch of 2 CIFAR-100 images
    output = model(x)
    
    print(f"✅ ResNet-18 CIFAR-100:")
    print(f"   Input shape: {x.shape}")
    print(f"   Output shape: {output.shape}")
    print(f"   Parameters: {model.num_parameters:,}")
    print(f"   Expected output: (2, 100) for CIFAR-100")
    
    # Verify output shape is correct
    assert output.shape == (2, 100), f"Expected (2, 100), got {output.shape}"
    print("✅ Base ResNet model test passed!")
    
    print(f"\n📊 Paper Configuration:")
    print(f"   - Architecture: ResNet-18")
    print(f"   - Dataset: CIFAR-100 (32x32 RGB)")
    print(f"   - Classes: 100")
    print(f"   - Small input adaptation: ✅")
    print(f"   - Expected baseline accuracy: ~72%")
