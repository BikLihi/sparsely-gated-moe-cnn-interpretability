"""
CIFAR-100 Data Handling

Clean CIFAR-100 datamodule implementation without external dependencies.
This module handles data loading and preprocessing for the paper experiments.

Paper Context: All experiments in the paper use CIFAR-100 dataset with 100 classes
organized into 20 superclasses. Expert specialization analysis focuses on how
experts learn to distinguish between semantic domains.
"""

from collections.abc import Callable
from functools import cached_property
from typing import Optional

import pytorch_lightning as pl
import torch
from torch.utils.data import DataLoader, random_split
from torchvision import transforms as transform_lib
from torchvision.datasets import CIFAR100


def cifar100_normalization():
    """
    CIFAR-100 normalization constants.
    
    These are the standard normalization values for CIFAR-100 dataset
    used throughout the paper experiments.
    """
    return transform_lib.Normalize(
        mean=(0.5070751592371323, 0.48654887331495095, 0.4409178433670343),
        std=(0.2673342858792401, 0.2564384629170883, 0.27615047132568404),
    )


class CIFAR100DataModule(pl.LightningDataModule):
    """
    CIFAR-100 DataModule for paper experiments.
    
    This implementation is self-contained and doesn't depend on external
    libraries like pl_bolts. It provides all the data handling needed
    for reproducing the paper results.
    
    Key features:
    - Standard CIFAR-100 splits (45k train, 5k val, 10k test)
    - Proper normalization for pre-trained models
    - Support for data augmentation
    - Expert specialization analysis support
    """
    
    name = "cifar100"
    dataset_cls = CIFAR100

    def __init__(
        self,
        data_dir: str = "./data",
        val_split: int = 5000,
        num_workers: int = 0,
        normalize: bool = True,  # Paper uses normalization
        batch_size: int = 128,   # Paper uses 128 batch size
        seed: int = 42,
        shuffle: bool = True,
        pin_memory: bool = True,
        drop_last: bool = False,
        train_transforms: Optional[Callable] = None,
        *args,
        **kwargs,
    ):
        super().__init__()
        self.data_dir = data_dir
        self.val_split = val_split
        self.num_workers = num_workers
        self.normalize = normalize
        self.batch_size = batch_size
        self.seed = seed
        self.shuffle = shuffle
        self.pin_memory = pin_memory
        self.drop_last = drop_last
        self.train_transforms = train_transforms
        
        self.dataset_train = None
        self.dataset_val = None
        self.dataset_test = None

    @property
    def num_classes(self) -> int:
        """Number of classes in CIFAR-100"""
        return 100

    def default_transforms(self) -> Callable:
        """
        Default transforms for CIFAR-100.
        
        Paper uses standard data augmentation for training:
        - Random crops with padding
        - Random horizontal flips
        - Color jittering
        - Normalization
        """
        if self.normalize:
            transforms = transform_lib.Compose([
                transform_lib.ToTensor(), 
                cifar100_normalization()
            ])
        else:
            transforms = transform_lib.ToTensor()
        return transforms

    def train_transforms(self) -> Callable:
        """
        Training transforms with data augmentation (as used in paper).
        """
        if self.normalize:
            transforms = transform_lib.Compose([
                transform_lib.RandomCrop(32, padding=4),
                transform_lib.RandomHorizontalFlip(),
                transform_lib.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.3),
                transform_lib.ToTensor(),
                cifar100_normalization()
            ])
        else:
            transforms = transform_lib.Compose([
                transform_lib.RandomCrop(32, padding=4),
                transform_lib.RandomHorizontalFlip(),
                transform_lib.ToTensor()
            ])
        return transforms

    def prepare_data(self) -> None:
        """Download CIFAR-100 data if needed."""
        CIFAR100(self.data_dir, train=True, download=True)
        CIFAR100(self.data_dir, train=False, download=True)

    def setup(self, stage: Optional[str] = None) -> None:
        """
        Setup datasets for training/validation/testing.
        
        Paper uses:
        - 45k samples for training 
        - 5k samples for validation
        - 10k samples for testing
        """
        if stage == "fit" or stage is None:
            # Use training transforms for train set, default for validation
            train_transform = self.train_transforms if self.train_transforms else self.train_transforms()
            
            dataset_full = CIFAR100(
                self.data_dir, 
                train=True, 
                transform=train_transform
            )
            
            # Create validation set with test transforms (no augmentation)
            dataset_val_full = CIFAR100(
                self.data_dir,
                train=True,
                transform=self.default_transforms()
            )
            
            # Split training data
            train_size = len(dataset_full) - self.val_split
            val_size = self.val_split
            
            self.dataset_train, _ = random_split(
                dataset_full,
                [train_size, val_size],
                generator=torch.Generator().manual_seed(self.seed),
            )
            
            _, self.dataset_val = random_split(
                dataset_val_full,
                [train_size, val_size],
                generator=torch.Generator().manual_seed(self.seed),
            )

        if stage == "test" or stage is None:
            self.dataset_test = CIFAR100(
                self.data_dir, 
                train=False, 
                transform=self.default_transforms()
            )

    def train_dataloader(self) -> DataLoader:
        """Training dataloader with shuffling and augmentation"""
        return DataLoader(
            self.dataset_train,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            shuffle=self.shuffle,
            pin_memory=self.pin_memory,
            drop_last=self.drop_last,
        )

    def val_dataloader(self) -> DataLoader:
        """Validation dataloader without shuffling"""
        return DataLoader(
            self.dataset_val,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            shuffle=False,
            pin_memory=self.pin_memory,
            drop_last=self.drop_last,
        )

    def test_dataloader(self) -> DataLoader:
        """Test dataloader for final evaluation"""
        return DataLoader(
            self.dataset_test,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            shuffle=False,
            pin_memory=self.pin_memory,
            drop_last=self.drop_last,
        )

    @cached_property
    def class_map(self) -> dict:
        """
        Mapping from class indices to class names.
        
        These are the 100 CIFAR-100 classes used in the paper's
        expert specialization analysis.
        """
        return {
            0: "apple", 1: "aquarium_fish", 2: "baby", 3: "bear", 4: "beaver",
            5: "bed", 6: "bee", 7: "beetle", 8: "bicycle", 9: "bottle",
            10: "bowl", 11: "boy", 12: "bridge", 13: "bus", 14: "butterfly",
            15: "camel", 16: "can", 17: "castle", 18: "caterpillar", 19: "cattle",
            20: "chair", 21: "chimpanzee", 22: "clock", 23: "cloud", 24: "cockroach",
            25: "couch", 26: "crab", 27: "crocodile", 28: "cup", 29: "dinosaur",
            30: "dolphin", 31: "elephant", 32: "flatfish", 33: "forest", 34: "fox",
            35: "girl", 36: "hamster", 37: "house", 38: "kangaroo", 39: "keyboard",
            40: "lamp", 41: "lawn_mower", 42: "leopard", 43: "lion", 44: "lizard",
            45: "lobster", 46: "man", 47: "maple_tree", 48: "motorcycle", 49: "mountain",
            50: "mouse", 51: "mushroom", 52: "oak_tree", 53: "orange", 54: "orchid",
            55: "otter", 56: "palm_tree", 57: "pear", 58: "pickup_truck", 59: "pine_tree",
            60: "plain", 61: "plate", 62: "poppy", 63: "porcupine", 64: "possum",
            65: "rabbit", 66: "raccoon", 67: "ray", 68: "road", 69: "rocket",
            70: "rose", 71: "sea", 72: "seal", 73: "shark", 74: "shrew",
            75: "skunk", 76: "skyscraper", 77: "snail", 78: "snake", 79: "spider",
            80: "squirrel", 81: "streetcar", 82: "sunflower", 83: "sweet_pepper", 84: "table",
            85: "tank", 86: "telephone", 87: "television", 88: "tiger", 89: "tractor",
            90: "train", 91: "trout", 92: "tulip", 93: "turtle", 94: "wardrobe",
            95: "whale", 96: "willow_tree", 97: "wolf", 98: "woman", 99: "worm",
        }

    def get_class_name(self, class_idx: int) -> str:
        """Get class name from index"""
        return self.class_map.get(class_idx, f"unknown_{class_idx}")

    def create_subset_for_classes(self, class_names: list, split: str = "test"):
        """
        Create a subset of the dataset containing only specific classes.
        
        This is useful for expert specialization analysis - examining
        how experts perform on specific semantic domains.
        
        Args:
            class_names: List of class names to include
            split: Which split to use ("train", "val", "test")
            
        Returns:
            Subset dataset containing only the specified classes
        """
        # Get class indices
        class_indices = [idx for idx, name in self.class_map.items() if name in class_names]
        
        # Get appropriate dataset
        if split == "train":
            dataset = self.dataset_train
        elif split == "val":
            dataset = self.dataset_val
        else:
            dataset = self.dataset_test
            
        # Filter dataset
        filtered_indices = [
            i for i, (_, target) in enumerate(dataset)
            if target in class_indices
        ]
        
        return torch.utils.data.Subset(dataset, filtered_indices)


# Example usage and testing
if __name__ == "__main__":
    print("🧪 Testing CIFAR-100 DataModule")
    
    # Create datamodule
    dm = CIFAR100DataModule(
        data_dir="./data",
        batch_size=64,
        num_workers=0
    )
    
    # Setup datasets
    dm.prepare_data()
    dm.setup()
    
    print(f"✅ Dataset ready!")
    print(f"📊 Classes: {dm.num_classes}")
    print(f"🎯 Train samples: {len(dm.dataset_train) if dm.dataset_train else 'Not loaded'}")
    print(f"🎯 Val samples: {len(dm.dataset_val) if dm.dataset_val else 'Not loaded'}")
    print(f"🎯 Test samples: {len(dm.dataset_test) if dm.dataset_test else 'Not loaded'}")
    
    # Test dataloader
    train_loader = dm.train_dataloader()
    batch = next(iter(train_loader))
    images, labels = batch
    
    print(f"✅ Batch shape: {images.shape}")
    print(f"✅ Label range: {labels.min()} - {labels.max()}")
    print(f"✅ Example classes: {[dm.get_class_name(int(l)) for l in labels[:5]]}")
    
    print("\n🌸 Flower classes for expert specialization:")
    flower_classes = ["orchid", "poppy", "rose", "sunflower", "tulip"]
    print(f"   {flower_classes}")
    
    print("\n🐾 Animal classes for expert specialization:")
    animal_classes = ["bear", "leopard", "lion", "tiger", "wolf"]
    print(f"   {animal_classes}")
