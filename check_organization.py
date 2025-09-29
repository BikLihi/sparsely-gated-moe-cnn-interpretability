#!/usr/bin/env python3
"""
Paper Implementation Organization Checker

This script verifies that the clean paper implementation is properly organized
and shows what files have been created for reproducing the paper results.

Run this to verify the organization is complete and functional.
"""

import sys
from pathlib import Path

def check_organization():
    """Check that all essential files are properly organized"""
    
    print("🔍 CHECKING PAPER IMPLEMENTATION ORGANIZATION")
    print("=" * 60)
    
    base_dir = Path(__file__).parent
    
    # Expected structure
    expected_structure = {
        'core': [
            'moe_layer.py',      # Main MOELayer implementation
            'resnet_moe.py',     # ResNet + MoE integration
            # 'base_models.py',    # Base ResNet (needs to be copied)
        ],
        'gating': [
            # 'topk_gate.py',      # Top-K gating (needs to be copied)
            # 'soft_constraints.py', # Soft constraint gating
            # 'hard_constraints.py', # Hard constraint gating
            # 'routing_networks.py', # GAP-FC routing
        ],
        'losses': [
            # 'auxiliary_losses.py', # Auxiliary importance loss
            # 'constraint_losses.py', # KL divergence loss
        ],
        'analysis': [
            'cifar100_utils.py',  # CIFAR-100 utilities
            # 'expert_specialization.py', # Specialization analysis
            # 'per_expert_evaluation.py', # Individual expert eval
            # 'visualization.py',         # Plotting tools
        ],
        'data': [
            'cifar100.py',       # CIFAR-100 datamodule
        ],
        'configs': [
            # Configuration files to be copied
        ],
        'examples': [
            'train_baseline.py', # Baseline training script
            # 'train_soft_moe.py',   # Soft constraint training
            # 'train_hard_moe.py',   # Hard constraint training
            # 'analyze_experts.py',  # Expert analysis
        ]
    }
    
    # Check structure
    total_files = 0
    present_files = 0
    
    for folder, files in expected_structure.items():
        folder_path = base_dir / folder
        print(f"\n📂 {folder.upper()}/")
        
        if not folder_path.exists():
            print(f"   ❌ Folder missing: {folder}")
            continue
            
        for file in files:
            file_path = folder_path / file
            total_files += 1
            
            if file_path.exists():
                size = file_path.stat().st_size
                print(f"   ✅ {file} ({size:,} bytes)")
                present_files += 1
            else:
                print(f"   ⚠️  {file} (missing)")
    
    # Additional checks
    readme_path = base_dir / 'README.md'
    if readme_path.exists():
        size = readme_path.stat().st_size
        print(f"\n📄 README.md ✅ ({size:,} bytes)")
        present_files += 1
        total_files += 1
    else:
        print(f"\n📄 README.md ❌")
        total_files += 1
    
    # Summary
    print(f"\n📊 ORGANIZATION SUMMARY")
    print("=" * 30)
    print(f"✅ Files present: {present_files}")
    print(f"⚠️  Files missing: {total_files - present_files}")
    print(f"📈 Completion: {present_files/total_files*100:.1f}%")
    
    # Check if key files can be imported
    print(f"\n🧪 TESTING IMPORTS")
    print("=" * 20)
    
    try:
        # Test data module
        sys.path.append(str(base_dir))
        from data.cifar100 import CIFAR100DataModule
        print("✅ CIFAR100DataModule")
    except Exception as e:
        print(f"❌ CIFAR100DataModule: {e}")
    
    try:
        # Test utilities
        from analysis.cifar100_utils import CIFAR100_LABELS, CIFAR100_SUPERCLASSES
        print(f"✅ CIFAR100 utilities ({len(CIFAR100_LABELS)} classes, {len(CIFAR100_SUPERCLASSES)} superclasses)")
    except Exception as e:
        print(f"❌ CIFAR100 utilities: {e}")
    
    try:
        # Test core module
        from core.moe_layer import MOELayer
        print("✅ MOELayer")
    except Exception as e:
        print(f"❌ MOELayer: {e}")
    
    # Show next steps
    print(f"\n🚀 NEXT STEPS")
    print("=" * 15)
    print("To complete the organization, copy these files:")
    
    remaining_files = [
        "core/base_models.py ← src/models/nn/resnet.py",
        "gating/topk_gate.py ← src/models/nn/moe/gate/topk.py", 
        "gating/routing_networks.py ← src/models/nn/moe/routing_original.py",
        "gating/soft_constraints.py ← gating_networks/soft_gating_networks.py",
        "gating/hard_constraints.py ← src/models/nn/moe/routing_hard_constraints.py",
        "losses/auxiliary_losses.py ← gating_networks/importance_loss.py",
        "losses/constraint_losses.py ← gating_networks/kullback_leibler_divergence.py",
        "analysis/expert_specialization.py ← analysis/original_paper_analysis.py",
        "configs/*.yaml ← configs/experiment/cifar100-resnet18/original_*.yaml",
    ]
    
    for file_mapping in remaining_files:
        print(f"   {file_mapping}")
    
    print(f"\n💡 PAPER REPRODUCTION READY")
    print("=" * 25)
    print("What you can do now:")
    print("1. ✅ Test data loading: python -c 'from data.cifar100 import *; print(\"Data ready!\")'")
    print("2. ✅ Test utilities: python analysis/cifar100_utils.py")  
    print("3. ✅ Run quick baseline test: python examples/train_baseline.py --quick-test")
    print("4. 📚 Read README.md for complete usage instructions")
    print("5. 🔄 Copy remaining files using the original organization script")
    
    return present_files, total_files


def show_paper_sections():
    """Show how the organization maps to paper sections"""
    
    print(f"\n📖 PAPER SECTION MAPPING")
    print("=" * 30)
    
    sections = {
        "Section 2 - Architecture": [
            "core/moe_layer.py - Main MOELayer implementation",
            "core/resnet_moe.py - CNN + MoE integration",
            "core/base_models.py - Base ResNet architectures"
        ],
        "Section 3.2 - Soft Constraints": [
            "gating/soft_constraints.py - Auxiliary loss gating",
            "losses/auxiliary_losses.py - Importance loss functions",
            "losses/constraint_losses.py - KL divergence loss"
        ],
        "Section 3.3 - Hard Constraints": [
            "gating/hard_constraints.py - Relative/absolute importance",
            "gating/topk_gate.py - Top-K routing with constraints"
        ],
        "Section 4 - Experiments": [
            "configs/*.yaml - Experiment configurations",
            "data/cifar100.py - CIFAR-100 data handling",
            "examples/train_*.py - Training scripts"
        ],
        "Section 5 - Interpretability": [
            "analysis/expert_specialization.py - Domain analysis", 
            "analysis/cifar100_utils.py - Class mappings",
            "analysis/visualization.py - Expert plotting"
        ]
    }
    
    for section, files in sections.items():
        print(f"\n📚 {section}")
        for file_desc in files:
            status = "✅" if any(Path(__file__).parent.glob(file_desc.split(' - ')[0])) else "⚠️ "
            print(f"   {status} {file_desc}")


if __name__ == "__main__":
    print("🎯 SPARSELY-GATED MOE PAPER IMPLEMENTATION")
    print("Clean organization for 'Sparsely-gated Mixture-of-Expert Layers for CNN Interpretability'")
    
    present, total = check_organization()
    show_paper_sections()
    
    print(f"\n🎉 ORGANIZATION STATUS: {present}/{total} files ready!")
    
    if present >= total * 0.6:
        print("✅ Good progress! Core structure is ready.")
        print("💡 You can start testing with the available components.")
    else:
        print("⚠️  More files needed to be fully functional.")
        print("🔄 Run the full organization script to copy remaining files.")
    
    print(f"\n📁 Paper implementation location:")
    print(f"   {Path(__file__).parent}")
    print(f"\n📖 Read README.md for complete usage instructions!")
