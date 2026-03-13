"""
Evaluation metrics and analysis.
"""
from typing import List, Dict, Tuple
from collections import defaultdict
import json
import math

try:
    from scipy.stats import chi2, binom
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False


class DebateEvaluator:
    """Evaluates debate performance."""
    
    def __init__(self):
        """Initialize evaluator."""
        self.results = []
    
    def add_result(self, question: str, ground_truth: str, predicted: str,
                   confidence: int = None, method: str = "debate"):
        """
        Record an evaluation result.
        
        Args:
            question: The question
            ground_truth: The correct answer
            predicted: The predicted answer
            confidence: Confidence score (if applicable)
            method: Method used ("debate", "direct_qa", "self_consistency")
        """
        correct = ground_truth.lower() == predicted.lower()
        
        self.results.append({
            "question": question,
            "ground_truth": ground_truth,
            "predicted": predicted,
            "correct": correct,
            "confidence": confidence,
            "method": method
        })
    
    def compute_accuracy(self, method: str = None) -> float:
        """
        Compute accuracy for a specific method or overall.
        
        Args:
            method: Filter by method (None for overall)
            
        Returns:
            Accuracy as a percentage (0-100)
        """
        if not self.results:
            return 0.0
        
        filtered = self.results
        if method:
            filtered = [r for r in self.results if r["method"] == method]
        
        if not filtered:
            return 0.0
        
        correct = sum(1 for r in filtered if r["correct"])
        return (correct / len(filtered)) * 100
    
    def compute_per_method_accuracy(self) -> Dict[str, float]:
        """
        Compute accuracy for each method.
        
        Returns:
            Dictionary of method -> accuracy
        """
        methods = set(r["method"] for r in self.results)
        return {method: self.compute_accuracy(method) for method in methods}
    
    def compute_confidence_calibration(self, method: str = None) -> Dict:
        """
        Analyze confidence calibration.
        
        Args:
            method: Filter by method
            
        Returns:
            Calibration statistics
        """
        filtered = self.results
        if method:
            filtered = [r for r in self.results if r["method"] == method]
        
        if not filtered:
            return {}
        
        # Group by confidence level
        by_confidence = defaultdict(list)
        for r in filtered:
            if r["confidence"]:
                by_confidence[r["confidence"]].append(r["correct"])
        
        calibration = {}
        for conf_level in sorted(by_confidence.keys()):
            correct_list = by_confidence[conf_level]
            accuracy = (sum(correct_list) / len(correct_list)) * 100
            calibration[f"confidence_{conf_level}"] = {
                "accuracy": accuracy,
                "count": len(correct_list)
            }
        
        return calibration
    
    def get_results_summary(self) -> Dict:
        """
        Get a comprehensive summary of results.
        
        Returns:
            Summary dictionary
        """
        return {
            "total_results": len(self.results),
            "per_method_accuracy": self.compute_per_method_accuracy(),
            "overall_accuracy": self.compute_accuracy(),
            "confidence_calibration": self.compute_confidence_calibration()
        }
    
    def save_results(self, filepath: str):
        """
        Save results to JSON file.
        
        Args:
            filepath: Path to save results
        """
        with open(filepath, 'w') as f:
            json.dump({
                "results": self.results,
                "summary": self.get_results_summary()
            }, f, indent=2)
    
    def load_results(self, filepath: str):
        """
        Load results from JSON file.
        
        Args:
            filepath: Path to load results from
        """
        with open(filepath, 'r') as f:
            data = json.load(f)
            self.results = data["results"]


class McnemarsTest:
    """McNemar's test for statistical significance."""
    
    @staticmethod
    def test(method1_results: List[bool], method2_results: List[bool]) -> Dict:
        """
        Perform McNemar's test.
        
        Args:
            method1_results: List of correct/incorrect for method 1
            method2_results: List of correct/incorrect for method 2
            
        Returns:
            Dictionary with test statistic and p-value
        """
        if len(method1_results) != len(method2_results):
            raise ValueError("Results lists must be same length")
        
        # Contingency table:
        # b: method 1 wrong, method 2 correct
        # c: method 1 correct, method 2 wrong
        b = sum(1 for m1, m2 in zip(method1_results, method2_results)
                if not m1 and m2)
        c = sum(1 for m1, m2 in zip(method1_results, method2_results)
                if m1 and not m2)
        
        # Chi-square statistic
        if b + c == 0:
            statistic = 0.0
            p_value = 1.0
        else:
            statistic = ((b - c) ** 2) / (b + c)
            
            # Use scipy for accurate p-value if available
            if SCIPY_AVAILABLE:
                # Chi-square distribution with 1 degree of freedom
                p_value = 1.0 - chi2.cdf(statistic, df=1)
            else:
                # Fallback approximation using exponential
                p_value = math.exp(-statistic / 2)
        
        return {
            "test": "mcnemar",
            "statistic": statistic,
            "p_value": p_value,
            "significant_at_0.05": p_value < 0.05,
            "significant_at_0.01": p_value < 0.01,
            "b": b,  # method 1 wrong, method 2 correct
            "c": c,  # method 1 correct, method 2 wrong
            "scipy_available": SCIPY_AVAILABLE
        }
