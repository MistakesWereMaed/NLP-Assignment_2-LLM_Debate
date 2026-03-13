#!/usr/bin/env python
"""
Quick test script to verify StrategyQA dataset loader works.
"""
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent))

from dataset.loader import load_strategyqa, StrategyQALoader


def test_dataset_loader():
    """Test the dataset loader."""
    print("Testing StrategyQA Dataset Loader")
    print("=" * 60)
    
    # Test 1: Load small sample
    print("\n1. Loading 10 samples from validation split...")
    try:
        questions = load_strategyqa(split="validation", sample_size=10, balanced=True)
        print(f"   ✓ Loaded {len(questions)} questions")
        
        # Show sample
        if questions:
            print(f"\n   Sample question:")
            print(f"   Q: {questions[0]['question']}")
            print(f"   A: {questions[0]['answer']}")
    except Exception as e:
        print(f"   ✗ Error: {e}")
        return False
    
    # Test 2: Get dataset info
    print("\n2. Getting dataset split information...")
    try:
        loader = StrategyQALoader()
        info = loader.get_splits_info()
        print(f"   ✓ Available splits:")
        for split, size in info.items():
            print(f"     - {split}: {size} questions")
    except Exception as e:
        print(f"   ✗ Error: {e}")
        return False
    
    # Test 3: Load with balanced sampling
    print("\n3. Loading 20 balanced samples...")
    try:
        questions = load_strategyqa(split="train", sample_size=20, balanced=True)
        yes_count = sum(1 for q in questions if q["answer"] == "yes")
        no_count = sum(1 for q in questions if q["answer"] == "no")
        print(f"   ✓ Loaded {len(questions)} questions")
        print(f"     - Yes: {yes_count}, No: {no_count}")
    except Exception as e:
        print(f"   ✗ Error: {e}")
        return False
    
    print("\n" + "=" * 60)
    print("All tests passed!")
    return True


if __name__ == "__main__":
    success = test_dataset_loader()
    sys.exit(0 if success else 1)
