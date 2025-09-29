"""
CIFAR-100 Utility Functions and Class Mappings

This module provides utility functions for CIFAR-100 analysis as used in the paper
"Sparsely-gated Mixture-of-Expert Layers for CNN Interpretability".

Key features:
- CIFAR-100 class names and superclass groupings
- Expert specialization analysis utilities
- Domain-specific class mappings for interpretability

Paper Context: The paper demonstrates that experts naturally specialize in
different semantic domains (e.g., flowers vs animals) without explicit clustering.
"""

# CIFAR-100 class names (100 classes total)
CIFAR100_LABELS = [
    'apple', 'aquarium_fish', 'baby', 'bear', 'beaver', 'bed', 'bee', 'beetle',
    'bicycle', 'bottle', 'bowl', 'boy', 'bridge', 'bus', 'butterfly', 'camel',
    'can', 'castle', 'caterpillar', 'cattle', 'chair', 'chimpanzee', 'clock',
    'cloud', 'cockroach', 'couch', 'crab', 'crocodile', 'cup', 'dinosaur',
    'dolphin', 'elephant', 'flatfish', 'forest', 'fox', 'girl', 'hamster',
    'house', 'kangaroo', 'keyboard', 'lamp', 'lawn_mower', 'leopard', 'lion',
    'lizard', 'lobster', 'man', 'maple_tree', 'motorcycle', 'mountain', 'mouse',
    'mushroom', 'oak_tree', 'orange', 'orchid', 'otter', 'palm_tree', 'pear',
    'pickup_truck', 'pine_tree', 'plain', 'plate', 'poppy', 'porcupine',
    'possum', 'rabbit', 'raccoon', 'ray', 'road', 'rocket', 'rose',
    'sea', 'seal', 'shark', 'shrew', 'skunk', 'skyscraper', 'snail', 'snake',
    'spider', 'squirrel', 'streetcar', 'sunflower', 'sweet_pepper', 'table',
    'tank', 'telephone', 'television', 'tiger', 'tractor', 'train', 'trout',
    'tulip', 'turtle', 'wardrobe', 'whale', 'willow_tree', 'wolf', 'woman',
    'worm'
]

# CIFAR-100 superclasses for high-level domain analysis
# These groupings are used to analyze expert specialization patterns as in the paper
CIFAR100_SUPERCLASSES = {
    # Natural domains that experts often specialize in
    'flowers': ['orchid', 'poppy', 'rose', 'sunflower', 'tulip'],
    'trees': ['maple_tree', 'oak_tree', 'palm_tree', 'pine_tree', 'willow_tree'],
    
    # Animal categories - paper shows experts specialize by animal type
    'large_mammals': ['bear', 'elephant', 'kangaroo', 'leopard', 'lion', 'tiger', 'wolf'],
    'small_mammals': ['beaver', 'hamster', 'mouse', 'otter', 'possum', 'rabbit', 'raccoon', 'shrew', 'skunk', 'squirrel'],
    'aquatic_animals': ['aquarium_fish', 'dolphin', 'flatfish', 'ray', 'seal', 'shark', 'trout', 'whale'],
    'insects': ['bee', 'beetle', 'butterfly', 'caterpillar', 'cockroach', 'spider'],
    'reptiles': ['crocodile', 'dinosaur', 'lizard', 'snake', 'turtle'],
    
    # Human-made objects
    'vehicles': ['bicycle', 'bus', 'motorcycle', 'pickup_truck', 'rocket', 'streetcar', 'tank', 'tractor', 'train'],
    'household_items': ['bed', 'chair', 'couch', 'cup', 'keyboard', 'lamp', 'plate', 'table', 'telephone', 'television', 'wardrobe'],
    'containers': ['bottle', 'bowl', 'can'],
    
    # People and living things
    'people': ['baby', 'boy', 'girl', 'man', 'woman'],
    'food': ['apple', 'mushroom', 'orange', 'pear', 'sweet_pepper'],
    
    # Environmental/landscape
    'buildings': ['bridge', 'castle', 'house', 'skyscraper'],
    'natural_scenes': ['cloud', 'forest', 'mountain', 'plain', 'road', 'sea'],
    
    # Other categories
    'other_animals': ['camel', 'cattle', 'chimpanzee', 'crab', 'fox', 'lobster', 'porcupine', 'worm'],
}

# Color coding for visualization (matches common semantic groupings)
SUPERCLASS_COLORS = {
    'flowers': '#FF69B4',      # Pink
    'trees': '#228B22',        # Forest Green
    'large_mammals': '#8B4513', # Saddle Brown
    'small_mammals': '#D2691E', # Chocolate
    'aquatic_animals': '#4169E1', # Royal Blue
    'insects': '#9ACD32',      # Yellow Green
    'reptiles': '#6B8E23',     # Olive Drab
    'vehicles': '#696969',     # Dim Gray
    'household_items': '#DDA0DD', # Plum
    'containers': '#F0E68C',   # Khaki
    'people': '#FFB6C1',       # Light Pink
    'food': '#FFA500',         # Orange
    'buildings': '#708090',    # Slate Gray
    'natural_scenes': '#87CEEB', # Sky Blue
    'other_animals': '#CD853F', # Peru
}


def get_superclass_for_label(label: str) -> str:
    """
    Get the superclass for a given CIFAR-100 label.
    
    This is used in expert specialization analysis to determine
    which semantic domain a class belongs to.
    
    Args:
        label: CIFAR-100 class name
        
    Returns:
        Superclass name or 'other' if not found
    """
    for superclass, labels in CIFAR100_SUPERCLASSES.items():
        if label in labels:
            return superclass
    return 'other'


def get_label_index(label: str) -> int:
    """Get the index for a given CIFAR-100 label"""
    try:
        return CIFAR100_LABELS.index(label)
    except ValueError:
        return -1


def get_classes_in_superclass(superclass: str) -> list:
    """Get all class names in a given superclass"""
    return CIFAR100_SUPERCLASSES.get(superclass, [])


def get_superclass_distribution() -> dict:
    """Get the distribution of classes across superclasses"""
    distribution = {}
    for superclass, labels in CIFAR100_SUPERCLASSES.items():
        distribution[superclass] = len(labels)
    return distribution


def create_expert_specialization_matrix(expert_predictions: dict) -> dict:
    """
    Create a matrix showing expert preferences for different superclasses.
    
    This is used to analyze expert specialization patterns as shown in
    Figure 3 of the paper.
    
    Args:
        expert_predictions: Dict mapping expert_id -> {class_name: count}
        
    Returns:
        Dict mapping expert_id -> {superclass: normalized_preference}
    """
    expert_superclass_matrix = {}
    
    for expert_id, class_counts in expert_predictions.items():
        superclass_counts = {}
        
        # Aggregate counts by superclass
        for class_name, count in class_counts.items():
            superclass = get_superclass_for_label(class_name)
            superclass_counts[superclass] = superclass_counts.get(superclass, 0) + count
        
        # Normalize to get preferences
        total_count = sum(superclass_counts.values())
        if total_count > 0:
            normalized_preferences = {
                sc: count / total_count 
                for sc, count in superclass_counts.items()
            }
        else:
            normalized_preferences = {}
            
        expert_superclass_matrix[expert_id] = normalized_preferences
    
    return expert_superclass_matrix


def identify_expert_specializations(expert_superclass_matrix: dict, threshold: float = 0.3) -> dict:
    """
    Identify which superclasses each expert specializes in.
    
    An expert is considered specialized in a superclass if it handles
    more than the threshold proportion of samples from that superclass.
    
    Args:
        expert_superclass_matrix: Output from create_expert_specialization_matrix
        threshold: Minimum proportion to consider specialization
        
    Returns:
        Dict mapping expert_id -> [specialized_superclasses]
    """
    specializations = {}
    
    for expert_id, preferences in expert_superclass_matrix.items():
        specialized_superclasses = [
            superclass for superclass, preference in preferences.items()
            if preference > threshold
        ]
        specializations[expert_id] = specialized_superclasses
    
    return specializations


def get_domain_examples() -> dict:
    """
    Get example classes for key domains mentioned in the paper.
    
    The paper specifically mentions experts specializing in domains
    like "flowers" and "animals". This function provides examples.
    """
    return {
        'flowers_domain': CIFAR100_SUPERCLASSES['flowers'],
        'animals_domain': (
            CIFAR100_SUPERCLASSES['large_mammals'] + 
            CIFAR100_SUPERCLASSES['small_mammals'] +
            CIFAR100_SUPERCLASSES['aquatic_animals']
        ),
        'vehicles_domain': CIFAR100_SUPERCLASSES['vehicles'],
        'natural_scenes_domain': (
            CIFAR100_SUPERCLASSES['natural_scenes'] +
            CIFAR100_SUPERCLASSES['trees']
        )
    }


def print_superclass_summary():
    """Print a summary of CIFAR-100 superclass organization"""
    print("🔍 CIFAR-100 Superclass Organization for Expert Analysis")
    print("=" * 60)
    
    total_classes = 0
    for superclass, labels in CIFAR100_SUPERCLASSES.items():
        print(f"📂 {superclass.upper()}: {len(labels)} classes")
        print(f"   Examples: {', '.join(labels[:3])}{'...' if len(labels) > 3 else ''}")
        total_classes += len(labels)
        print()
    
    print(f"📊 Total organized classes: {total_classes}/{len(CIFAR100_LABELS)}")
    remaining = len(CIFAR100_LABELS) - total_classes
    if remaining > 0:
        print(f"📊 Remaining classes: {remaining}")
    
    print("\n🎯 Key domains for expert specialization analysis:")
    domains = get_domain_examples()
    for domain_name, classes in domains.items():
        print(f"   {domain_name}: {len(classes)} classes")


def create_confusion_matrix_for_expert(expert_predictions: dict, target_superclass: str) -> dict:
    """
    Create a confusion matrix for an expert's performance on a specific superclass.
    
    This helps analyze how well an expert specializes in its preferred domain.
    
    Args:
        expert_predictions: Dict of {class_name: prediction_accuracy}
        target_superclass: Superclass to analyze
        
    Returns:
        Confusion statistics for the expert on this superclass
    """
    superclass_classes = get_classes_in_superclass(target_superclass)
    
    # Calculate accuracy within and outside the target superclass
    within_superclass_acc = []
    outside_superclass_acc = []
    
    for class_name, accuracy in expert_predictions.items():
        if class_name in superclass_classes:
            within_superclass_acc.append(accuracy)
        else:
            outside_superclass_acc.append(accuracy)
    
    return {
        'target_superclass': target_superclass,
        'within_superclass_mean_acc': sum(within_superclass_acc) / len(within_superclass_acc) if within_superclass_acc else 0,
        'outside_superclass_mean_acc': sum(outside_superclass_acc) / len(outside_superclass_acc) if outside_superclass_acc else 0,
        'specialization_ratio': (sum(within_superclass_acc) / len(within_superclass_acc)) / (sum(outside_superclass_acc) / len(outside_superclass_acc)) if within_superclass_acc and outside_superclass_acc else 0,
        'num_within_classes': len(within_superclass_acc),
        'num_outside_classes': len(outside_superclass_acc)
    }


# Example usage and testing
if __name__ == "__main__":
    print_superclass_summary()
    
    print("\n🧪 Testing utility functions:")
    
    # Test superclass mapping
    test_classes = ['rose', 'tiger', 'bicycle', 'cloud']
    for class_name in test_classes:
        superclass = get_superclass_for_label(class_name)
        print(f"   {class_name} → {superclass}")
    
    # Test domain examples
    print("\n🌟 Domain examples for specialization:")
    domains = get_domain_examples()
    for domain, classes in domains.items():
        print(f"   {domain}: {classes[:3]}... ({len(classes)} total)")
    
    # Mock expert specialization analysis
    print("\n🔬 Mock expert specialization analysis:")
    mock_expert_predictions = {
        0: {'rose': 10, 'tulip': 8, 'orchid': 12, 'tiger': 2, 'bicycle': 1},  # Flower specialist
        1: {'tiger': 15, 'lion': 10, 'bear': 8, 'rose': 1, 'bicycle': 2},     # Animal specialist
        2: {'bicycle': 12, 'bus': 10, 'train': 8, 'rose': 3, 'tiger': 2},     # Vehicle specialist
    }
    
    matrix = create_expert_specialization_matrix(mock_expert_predictions)
    specializations = identify_expert_specializations(matrix, threshold=0.4)
    
    for expert_id, domains in specializations.items():
        print(f"   Expert {expert_id}: Specializes in {domains}")
    
    print("\n✅ CIFAR-100 utilities ready for expert analysis!")
