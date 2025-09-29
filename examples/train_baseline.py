#!/usr/bin/env python3
"""
Train Baseline ResNet on CIFAR-100

This script trains a baseline ResNet-18 model on CIFAR-100 as a comparison
for the MoE experiments in the paper. The baseline should achieve ~72% accuracy.

Paper Context: Table 1 shows baseline ResNet-18 performance compared to
ConvMoE variants. This script reproduces the baseline results.

Usage:
    python examples/train_baseline.py
"""

import sys
import torch
import torch.nn as nn
import pytorch_lightning as pl
from pathlib import Path

# Add paper_implementation to path
sys.path.append(str(Path(__file__).parent.parent))

from core.base_models import ResNet
from data.cifar100 import CIFAR100DataModule


class BaselineResNet(pl.LightningModule):
    """
    PyTorch Lightning wrapper for baseline ResNet training.
    
    This implements the exact training configuration used in the paper
    for fair comparison with MoE models.
    """
    
    def __init__(
        self,
        num_classes: int = 100,
        layers: int = 18,
        learning_rate: float = 0.1,
        weight_decay: float = 5e-4,
        momentum: float = 0.9,
        max_epochs: int = 200,
    ):
        super().__init__()
        self.save_hyperparameters()
        
        # Create ResNet model (as used in paper)
        self.model = ResNet(
            layers=layers,
            num_classes=num_classes,
            small_inputs=True,  # For CIFAR-100 (32x32 images)
            pretrained=False
        )
        
        # Loss function
        self.criterion = nn.CrossEntropyLoss()
        
        # Metrics for tracking
        self.train_acc = pl.metrics.Accuracy()
        self.val_acc = pl.metrics.Accuracy()
        self.test_acc = pl.metrics.Accuracy()
        
        # Store hyperparameters
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.momentum = momentum
        self.max_epochs = max_epochs

    def forward(self, x):
        return self.model(x)

    def training_step(self, batch, batch_idx):
        images, labels = batch
        outputs = self(images)
        loss = self.criterion(outputs, labels)
        
        # Calculate accuracy
        acc = self.train_acc(outputs, labels)
        
        # Log metrics
        self.log('train/loss', loss, on_step=True, on_epoch=True)
        self.log('train/acc', acc, on_step=True, on_epoch=True)
        
        return loss

    def validation_step(self, batch, batch_idx):
        images, labels = batch
        outputs = self(images)
        loss = self.criterion(outputs, labels)
        
        # Calculate accuracy
        acc = self.val_acc(outputs, labels)
        
        # Log metrics
        self.log('val/loss', loss, on_epoch=True)
        self.log('val/acc', acc, on_epoch=True)
        
        return loss

    def test_step(self, batch, batch_idx):
        images, labels = batch
        outputs = self(images)
        loss = self.criterion(outputs, labels)
        
        # Calculate accuracy
        acc = self.test_acc(outputs, labels)
        
        # Log metrics
        self.log('test/loss', loss, on_epoch=True)
        self.log('test/acc', acc, on_epoch=True)
        
        return loss

    def configure_optimizers(self):
        """
        Configure optimizer and scheduler as used in the paper.
        
        Paper uses:
        - SGD with momentum
        - Polynomial learning rate decay
        - Weight decay for regularization
        """
        optimizer = torch.optim.SGD(
            self.parameters(),
            lr=self.learning_rate,
            momentum=self.momentum,
            weight_decay=self.weight_decay,
            nesterov=True
        )
        
        # Polynomial LR scheduler (as in paper)
        scheduler = torch.optim.lr_scheduler.PolynomialLR(
            optimizer,
            total_iters=self.max_epochs,
            power=0.9
        )
        
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "epoch",
            },
        }


def train_baseline():
    """Train baseline ResNet-18 on CIFAR-100"""
    print("🚀 Training Baseline ResNet-18 on CIFAR-100")
    print("=" * 50)
    
    # Model configuration from paper
    model = BaselineResNet(
        num_classes=100,
        layers=18,
        learning_rate=0.1,      # Paper uses 0.1 initial LR
        weight_decay=5e-4,      # Paper uses 5e-4 weight decay
        momentum=0.9,           # Standard momentum
        max_epochs=200          # Paper trains for 200 epochs
    )
    
    # Data configuration
    datamodule = CIFAR100DataModule(
        data_dir="./data",
        batch_size=128,         # Paper uses 128 batch size
        num_workers=4,
        normalize=True,         # Use CIFAR-100 normalization
        train_transforms=None   # Will use default augmentation
    )
    
    print(f"📊 Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"🎯 Expected accuracy: ~72% (baseline from paper)")
    print(f"📚 Training configuration:")
    print(f"   - Optimizer: SGD with Nesterov momentum")
    print(f"   - Learning rate: {model.learning_rate} (polynomial decay)")
    print(f"   - Weight decay: {model.weight_decay}")
    print(f"   - Batch size: {datamodule.batch_size}")
    print(f"   - Epochs: {model.max_epochs}")
    
    # Callbacks for training
    callbacks = [
        pl.callbacks.ModelCheckpoint(
            monitor='val/acc',
            mode='max',
            save_top_k=1,
            filename='baseline-resnet18-{epoch:03d}-{val_acc:.4f}'
        ),
        pl.callbacks.EarlyStopping(
            monitor='val/acc',
            mode='max',
            patience=50,
            min_delta=0.001
        ),
        pl.callbacks.LearningRateMonitor(logging_interval='epoch'),
        pl.callbacks.RichProgressBar(),
    ]
    
    # Logger
    logger = pl.loggers.TensorBoardLogger(
        save_dir="./logs",
        name="baseline_resnet18",
        version=None
    )
    
    # Trainer configuration
    trainer = pl.Trainer(
        max_epochs=model.max_epochs,
        accelerator='auto',
        devices='auto',
        logger=logger,
        callbacks=callbacks,
        log_every_n_steps=50,
        val_check_interval=1.0,
        num_sanity_val_steps=2,
        precision=16,  # Mixed precision for faster training
    )
    
    print(f"\n🔧 Trainer configuration:")
    print(f"   - Accelerator: {trainer.accelerator}")
    print(f"   - Devices: {trainer.num_devices}")
    print(f"   - Precision: {trainer.precision}")
    
    # Start training
    print(f"\n🏃 Starting training...")
    trainer.fit(model, datamodule)
    
    # Test final model
    print(f"\n🧪 Testing final model...")
    test_results = trainer.test(model, datamodule)
    
    # Print results
    final_acc = test_results[0]['test/acc']
    print(f"\n📈 FINAL RESULTS:")
    print(f"   🎯 Test Accuracy: {final_acc:.4f} ({final_acc*100:.2f}%)")
    print(f"   📊 Expected Range: 70-74% (paper baseline)")
    
    if final_acc >= 0.70:
        print(f"   ✅ SUCCESS: Baseline performance achieved!")
    else:
        print(f"   ⚠️  WARNING: Below expected baseline performance")
    
    # Save final model
    checkpoint_path = f"./checkpoints/baseline_resnet18_final.ckpt"
    trainer.save_checkpoint(checkpoint_path)
    print(f"   💾 Model saved to: {checkpoint_path}")
    
    return model, trainer, final_acc


def quick_test():
    """Run a quick test with limited data for verification"""
    print("🧪 Running Quick Baseline Test")
    print("=" * 30)
    
    model = BaselineResNet(max_epochs=1)
    datamodule = CIFAR100DataModule(
        data_dir="./data",
        batch_size=64,
        num_workers=0
    )
    
    trainer = pl.Trainer(
        max_epochs=1,
        limit_train_batches=10,
        limit_val_batches=5,
        accelerator='auto',
        devices='auto',
        logger=False,
        enable_checkpointing=False,
    )
    
    print("🏃 Running quick test...")
    trainer.fit(model, datamodule)
    
    print("✅ Quick test passed! Ready for full training.")
    return True


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Train baseline ResNet on CIFAR-100")
    parser.add_argument("--quick-test", action="store_true", help="Run quick test instead of full training")
    parser.add_argument("--data-dir", type=str, default="./data", help="Data directory")
    parser.add_argument("--epochs", type=int, default=200, help="Number of epochs")
    parser.add_argument("--batch-size", type=int, default=128, help="Batch size")
    parser.add_argument("--lr", type=float, default=0.1, help="Learning rate")
    
    args = parser.parse_args()
    
    if args.quick_test:
        quick_test()
    else:
        # Update configuration with command line args
        train_baseline()
    
    print("\n🎉 Baseline training complete!")
    print("💡 Next steps:")
    print("   1. Train MoE models: python examples/train_soft_moe.py")
    print("   2. Compare results with paper Table 1")
    print("   3. Analyze expert specialization: python examples/analyze_experts.py")
