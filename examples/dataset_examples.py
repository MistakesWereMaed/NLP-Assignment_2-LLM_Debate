#!/usr/bin/env python
"""
Example: Using StrategyQA dataset in your code.
"""
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from dataset.loader import load_strategyqa, StrategyQALoader


def example_basic_loading():
    """Basic example: Load questions."""
    print("Example 1: Basic Loading")
    print("=" * 60)
    
    # Load 10 questions from validation split
    questions = load_strategyqa(
        split="validation",
        sample_size=10,
        balanced=True
    )
    
    print(f"Loaded {len(questions)} questions\n")
    
    # Display first question
    if questions:
        q = questions[0]
        print(f"Question: {q['question']}")
        print(f"Answer: {q['answer']}")
        print(f"Metadata: {q.get('metadata', {})}")


def example_with_metadata():
    """Example: Access reasoning metadata."""
    print("\nExample 2: With Reasoning Steps")
    print("=" * 60)
    
    # Load questions with access to steps
    questions = load_strategyqa(
        split="train",
        sample_size=3,
        balanced=True
    )
    
    for i, q in enumerate(questions, 1):
        print(f"\n{i}. {q['question']}")
        print(f"   Answer: {q['answer']}")
        
        # Access metadata if available
        meta = q.get('metadata', {})
        if meta.get('steps'):
            print(f"   Steps: {meta['steps'][:2]}...")  # Show first 2 steps
        if meta.get('decomposition'):
            print(f"   Decomposition: {meta['decomposition'][:50]}...")


def example_using_loader_class():
    """Example: Using the StrategyQALoader class directly."""
    print("\nExample 3: Using StrategyQALoader Class")
    print("=" * 60)
    
    # Create loader
    loader = StrategyQALoader(split="train", sample_size=5, seed=42)
    
    # Get info about available splits
    print("Available splits:")
    info = loader.get_splits_info()
    for split_name, count in info.items():
        print(f"  {split_name}: {count:,} questions")
    
    # Load questions
    questions = loader.load()
    print(f"\nLoaded {len(questions)} questions")


def example_dataset_statistics():
    """Example: Analyze dataset statistics."""
    print("\nExample 4: Dataset Statistics")
    print("=" * 60)
    
    # Load larger sample
    questions = load_strategyqa(
        split="train",
        sample_size=100,
        balanced=True
    )
    
    # Count yes/no
    yes_count = sum(1 for q in questions if q['answer'] == 'yes')
    no_count = sum(1 for q in questions if q['answer'] == 'no')
    
    print(f"Total questions: {len(questions)}")
    print(f"Yes answers: {yes_count} ({yes_count/len(questions)*100:.1f}%)")
    print(f"No answers: {no_count} ({no_count/len(questions)*100:.1f}%)")
    
    # Question length stats
    lengths = [len(q['question'].split()) for q in questions]
    print(f"\nQuestion lengths (in words):")
    print(f"  Min: {min(lengths)}")
    print(f"  Max: {max(lengths)}")
    print(f"  Avg: {sum(lengths)/len(lengths):.1f}")


def example_for_experiments():
    """Example: Loading data for experiments."""
    print("\nExample 5: For Experiments")
    print("=" * 60)
    
    # This mimics what the experiment runner does
    questions = load_strategyqa(
        split="train",
        sample_size=150,
        balanced=True,
        seed=42
    )
    
    print(f"Ready for experiments!")
    print(f"Dataset size: {len(questions)}")
    
    # Show format expected by experiment runner
    print(f"\nQuestion format:")
    print(f"  {questions[0]}")


if __name__ == "__main__":
    example_basic_loading()
    example_with_metadata()
    example_using_loader_class()
    example_dataset_statistics()
    example_for_experiments()
    
    print("\n" + "=" * 60)
    print("All examples completed!")
