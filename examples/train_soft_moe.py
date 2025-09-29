#!/usr/bin/env python3
"""
Train MoE with Soft Constraints (Auxiliary Losses)

This script trains a ResNet-18 + ConvMoE model with soft constraints using
auxiliary importance loss, reproducing Table 1 results from the paper.

Paper Context: Table 1 shows ConvMoE with auxiliary importance loss achieving
~74-75% accuracy on CIFAR-100, demonstrating expert specialization.

Usage:
    python examples/train_soft_moe.py
"""

import sys
import torch
import torch.nn as nn
import pytorch_lightning as pl
from pathlib import Path

# Add paper_implementation to path
sys.path.append(str(Path(__file__).parent.parent))

from core.resnet_moe import create_soft_constraint_moe
from gating.routing_networks import create_gap_fc_routing
from data.cifar100 import CIFAR100DataModule


class SoftMoELitModule(pl.LightningModule):
    """
    PyTorch Lightning wrapper for Soft Constraint MoE training.
    
    This implements the soft constraint approach from Section 3.2 of the paper,
    using auxiliary importance loss to encourage balanced expert utilization
    while allowing natural expert specialization to emerge.
    """
    
    def __init__(
        self,
        num_experts: int = 4,
        num_classes: int = 100,
        layers: int = 18,
        auxiliary_loss_weight: float = 0.5,  # Paper uses 0.5
        auxiliary_loss_type: str = "auxiliary_importance",
        learning_rate: float = 0.1,
        weight_decay: float = 5e-4,
        momentum: float = 0.9,
        max_epochs: int = 200,
    ):
        super().__init__()
        self.save_hyperparameters()
        
        # Create MoE model with soft constraints
        self.model = create_soft_constraint_moe(
            routing_layer_type=create_gap_fc_routing,
            num_experts=num_experts,
            num_classes=num_classes,
            layers=layers,
            balancing_loss=auxiliary_loss_weight,
            balancing_loss_type=auxiliary_loss_type
        )
        
        # Loss function
        self.criterion = nn.CrossEntropyLoss()
        
        # Metrics
        self.train_acc = pl.metrics.Accuracy()
        self.val_acc = pl.metrics.Accuracy()
        self.test_acc = pl.metrics.Accuracy()
        
        # Store hyperparameters
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.momentum = momentum
        self.max_epochs = max_epochs
        self.auxiliary_loss_weight = auxiliary_loss_weight

    def forward(self, x):
        return self.model(x)

    def training_step(self, batch, batch_idx):
        images, labels = batch
        outputs = self(images)
        
        # Main classification loss
        main_loss = self.criterion(outputs, labels)
        
        # Auxiliary loss from MoE gating (if available)
        aux_loss = torch.tensor(0.0, device=self.device)
        total_aux_loss = 0.0
        
        # Collect auxiliary losses from all MoE layers
        for name, module in self.model.named_modules():
            if hasattr(module, 'gate') and hasattr(module.gate, 'get_auxiliary_loss'):
                aux = module.gate.get_auxiliary_loss()
                aux_loss = aux_loss + aux
                total_aux_loss += aux.item()
        
        # Total loss combines main loss and auxiliary loss
        total_loss = main_loss + aux_loss
        
        # Calculate accuracy
        acc = self.train_acc(outputs, labels)
        
        # Log metrics
        self.log('train/loss', total_loss, on_step=True, on_epoch=True)
        self.log('train/main_loss', main_loss, on_step=True, on_epoch=True)
        self.log('train/aux_loss', aux_loss, on_step=True, on_epoch=True)
        self.log('train/acc', acc, on_step=True, on_epoch=True)
        
        return total_loss

    def validation_step(self, batch, batch_idx):
        images, labels = batch
        outputs = self(images)
        
        main_loss = self.criterion(outputs, labels)
        acc = self.val_acc(outputs, labels)
        
        # Log metrics
        self.log('val/loss', main_loss, on_epoch=True)
        self.log('val/acc', acc, on_epoch=True)
        
        return main_loss

    def test_step(self, batch, batch_idx):
        images, labels = batch
        outputs = self(images)
        
        main_loss = self.criterion(outputs, labels)
        acc = self.test_acc(outputs, labels)
        
        # Log metrics
        self.log('test/loss', main_loss, on_epoch=True)
        self.log('test/acc', acc, on_epoch=True)
        
        return main_loss

    def configure_optimizers(self):
        """Configure optimizer and scheduler as used in the paper"""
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


def train_soft_moe():
    """Train MoE with soft constraints (auxiliary importance loss)"""
    print("🚀 Training ResNet-18 + ConvMoE with Soft Constraints")
    print("=" * 60)
    
    # Model configuration from paper (Table 1)
    model = SoftMoELitModule(
        num_experts=4,                    # Paper uses 4 experts
        num_classes=100,                  # CIFAR-100
        layers=18,                        # ResNet-18
        auxiliary_loss_weight=0.5,       # Paper uses 0.5 weight
        auxiliary_loss_type="auxiliary_importance",  # Paper's main contribution
        learning_rate=0.1,               # Standard SGD LR
        weight_decay=5e-4,               # Paper setting
        momentum=0.9,                    # Standard momentum
        max_epochs=200                   # Paper training length
    )
    
    # Data configuration
    datamodule = CIFAR100DataModule(
        data_dir="./data",
        batch_size=128,                  # Paper batch size
        num_workers=4,
        normalize=True
    )
    
    print(f"📊 Model Configuration:")
    print(f"   Architecture: ResNet-18 + ConvMoE")
    print(f"   Number of experts: {model.hparams.num_experts}")
    print(f"   MoE placement: layer4 (as in paper)")
    print(f"   Routing: Top-2 GAP-FC")
    print(f"   Constraint type: Soft (auxiliary importance loss)")
    print(f"   Auxiliary loss weight: {model.auxiliary_loss_weight}")
    print(f"   Parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    print(f"\n🎯 Expected Results (Table 1):")
    print(f"   Test Accuracy: ~74-75%")
    print(f"   Improvement over baseline: +2-3%")
    print(f"   Expert specialization: Expected to emerge")
    print(f"   Domain specialization: flowers, animals, vehicles, etc.")
    
    # Callbacks for training
    callbacks = [
        pl.callbacks.ModelCheckpoint(
            monitor='val/acc',
            mode='max',
            save_top_k=1,
            filename='soft-moe-{epoch:03d}-{val_acc:.4f}'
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
        name="soft_constraint_moe",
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
        precision=16,
    )
    
    print(f"\n🔧 Training Configuration:")
    print(f"   Max epochs: {model.max_epochs}")
    print(f"   Batch size: {datamodule.batch_size}")
    print(f"   Learning rate: {model.learning_rate} (polynomial decay)")
    print(f"   Weight decay: {model.weight_decay}")
    print(f"   Optimizer: SGD with Nesterov momentum")
    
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
    print(f"   📊 Expected Range: 74-75% (paper Table 1)")
    
    if final_acc >= 0.74:
        print(f"   ✅ SUCCESS: Soft constraint MoE performance achieved!")
        print(f"   🎨 Expert specialization should be observable")
    elif final_acc >= 0.72:
        print(f"   🟡 PARTIAL: Above baseline but below expected MoE performance")
    else:
        print(f"   ⚠️  WARNING: Below expected performance range")
    
    # Save final model
    checkpoint_path = f"./checkpoints/soft_moe_final.ckpt"
    trainer.save_checkpoint(checkpoint_path)
    print(f"   💾 Model saved to: {checkpoint_path}")
    
    print(f"\n🔍 Next Steps for Analysis:")
    print(f"   1. Analyze expert specialization: python examples/analyze_experts.py")
    print(f"   2. Compare with baseline: Check accuracy improvement")
    print(f"   3. Visualize expert decisions on different domains")
    print(f"   4. Study load balancing from auxiliary loss")
    
    return model, trainer, final_acc


def quick_test():
    """Run a quick test with limited data"""
    print("🧪 Running Quick Soft MoE Test")
    print("=" * 30)
    
    model = SoftMoELitModule(
        num_experts=2,  # Fewer experts for quick test
        max_epochs=1
    )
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
    
    print("✅ Quick test passed! Soft constraint MoE is working.")
    return True


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Train MoE with soft constraints")
    parser.add_argument("--quick-test", action="store_true", help="Run quick test")
    parser.add_argument("--experts", type=int, default=4, help="Number of experts")
    parser.add_argument("--aux-weight", type=float, default=0.5, help="Auxiliary loss weight")
    parser.add_argument("--epochs", type=int, default=200, help="Number of epochs")
    
    args = parser.parse_args()
    
    if args.quick_test:
        quick_test()
    else:
        train_soft_moe()
    
    print("\n🎉 Soft constraint MoE training complete!")
    print("💡 Paper Key Points:")
    print("   - Auxiliary importance loss encourages balanced expert utilization")
    print("   - Experts naturally specialize in semantic domains (flowers, animals)")
    print("   - Achieves 2-3% improvement over baseline ResNet")
    print("   - Demonstrates interpretable expert behavior without explicit clustering")
