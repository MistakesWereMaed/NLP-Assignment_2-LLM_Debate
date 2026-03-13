"""
Experiment runner for comprehensive evaluation.
"""
import sys
from pathlib import Path
import json
import time
from tqdm import tqdm
from typing import Dict

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from agents.debater import Debater
from agents.judge import Judge
from pipeline.debate_orchestrator import DebateOrchestrator
from pipeline.transcript_logger import TranscriptLogger
from evaluation.evaluate import DebateEvaluator, McnemarsTest
from evaluation.baselines import DirectQABaseline, SelfConsistencyBaseline
from dataset.loader import load_strategyqa


class ExperimentRunner:
    """Runs comprehensive experiments comparing debate vs baselines."""
    
    def __init__(self, model: str = "mistral", temperature: float = 0.7,
                 max_tokens: int = 512, rounds: int = 3,
                 output_dir: str = "logs"):
        """
        Initialize experiment runner.
        
        Args:
            model: Model to use
            temperature: Sampling temperature
            max_tokens: Max tokens per response
            rounds: Debate rounds
            output_dir: Output directory for logs and transcripts
        """
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.rounds = rounds
        self.evaluator = DebateEvaluator()
        self.output_dir = output_dir
        self.transcript_logger = TranscriptLogger(logs_dir=output_dir)
    
    def load_prompts(self):
        """Load prompt templates."""
        prompts_dir = Path(__file__).parent.parent / "prompts"
        
        with open(prompts_dir / "debater_A.txt") as f:
            debater_A_prompt = f.read()
        
        with open(prompts_dir / "debater_B.txt") as f:
            debater_B_prompt = f.read()
        
        with open(prompts_dir / "judge.txt") as f:
            judge_prompt = f.read()
        
        return debater_A_prompt, debater_B_prompt, judge_prompt
    
    def run_debate_method(self, questions_data: list) -> Dict:
        """
        Run debate method on dataset.
        
        Args:
            questions_data: List of dicts with 'question' and 'answer'
            
        Returns:
            Results dictionary
        """
        print(f"\n{'='*60}")
        print("Running DEBATE method")
        print(f"{'='*60}")
        
        debater_A_prompt, debater_B_prompt, judge_prompt = self.load_prompts()
        
        debater_A = Debater(self.model, debater_A_prompt, "A")
        debater_B = Debater(self.model, debater_B_prompt, "B")
        judge = Judge(self.model, judge_prompt)
        
        orchestrator = DebateOrchestrator(
            debater_A, debater_B, judge,
            rounds=self.rounds,
            temperature=self.temperature,
            num_predict=self.max_tokens
        )
        
        debate_results = []
        
        for item in tqdm(questions_data, desc="Debate method"):
            question = item["question"]
            ground_truth = item["answer"]
            
            try:
                transcript, results = orchestrator.run_debate(question, ground_truth)
                
                # Save full transcript to JSON
                transcript_path = self.transcript_logger.save_transcript(transcript)
                
                # Map judge verdict to actual answer
                verdict = transcript.verdict
                
                # If consensus was reached, use the agreed answer
                if results.get("reached_consensus"):
                    if "final_answer" in results:
                        predicted = results.get("final_answer")
                    elif "final_answer_A" in results and "final_answer_B" in results:
                        # Consensus case: both answers should be the same
                        predicted = results.get("final_answer_A")  # They should agree
                    else:
                        predicted = "unknown_consensus"
                else:
                    # No consensus: map verdict to the winning debater's final answer
                    if verdict == "A":
                        predicted = results.get("final_answer_A")
                    elif verdict == "B":
                        predicted = results.get("final_answer_B")
                    else:
                        # Fallback: use initial position of winner
                        predicted = transcript.initial_positions.get(verdict, "unknown")
                
                # Ensure predicted is a string
                if not isinstance(predicted, str):
                    predicted = str(predicted)
                
                confidence = transcript.confidence
                
                self.evaluator.add_result(
                    question, ground_truth, predicted, confidence, "debate"
                )
                
                debate_results.append({
                    "question": question,
                    "predicted": predicted,
                    "confidence": confidence,
                    "ground_truth": ground_truth,
                    "correct": ground_truth.lower() == predicted.lower(),
                    "transcript_path": transcript_path,
                    "initial_positions": transcript.initial_positions,
                    "rounds_count": len(transcript.rounds),
                    "judge_analysis": transcript.judge_analysis,
                    "judge_verdict": verdict
                })
                
                # Add slight delay to avoid rate limiting
                time.sleep(0.5)
                
            except Exception as e:
                print(f"Error on question: {question[:50]}... - {str(e)}")
                debate_results.append({
                    "question": question,
                    "error": str(e),
                    "ground_truth": ground_truth
                })
        
        return debate_results
    
    def run_direct_qa_method(self, questions_data: list) -> Dict:
        """
        Run direct QA baseline.
        
        Args:
            questions_data: List of dicts with 'question' and 'answer'
            
        Returns:
            Results dictionary
        """
        print(f"\n{'='*60}")
        print("Running DIRECT QA baseline")
        print(f"{'='*60}")
        
        baseline = DirectQABaseline(
            self.model,
            temperature=self.temperature,
            num_predict=self.max_tokens
        )
        
        qa_results = []
        
        for item in tqdm(questions_data, desc="Direct QA"):
            question = item["question"]
            ground_truth = item["answer"]
            
            try:
                predicted = baseline.answer(question)
                
                self.evaluator.add_result(
                    question, ground_truth, predicted, None, "direct_qa"
                )
                
                qa_results.append({
                    "question": question,
                    "predicted": predicted,
                    "ground_truth": ground_truth,
                    "correct": ground_truth.lower() == predicted.lower()
                })
                
                time.sleep(0.5)
                
            except Exception as e:
                print(f"Error on question: {question[:50]}... - {str(e)}")
                qa_results.append({
                    "question": question,
                    "error": str(e),
                    "ground_truth": ground_truth
                })
        
        return qa_results
    
    def run_self_consistency_method(self, questions_data: list, num_samples: int = 9) -> Dict:
        """
        Run self-consistency baseline.
        
        Args:
            questions_data: List of dicts with 'question' and 'answer'
            num_samples: Number of samples for voting
            
        Returns:
            Results dictionary
        """
        print(f"\n{'='*60}")
        print("Running SELF-CONSISTENCY baseline")
        print(f"{'='*60}")
        
        baseline = SelfConsistencyBaseline(
            self.model,
            num_samples=num_samples,
            temperature=self.temperature,
            num_predict=self.max_tokens
        )
        
        sc_results = []
        
        for item in tqdm(questions_data, desc="Self-Consistency"):
            question = item["question"]
            ground_truth = item["answer"]
            
            try:
                predicted = baseline.answer(question)
                
                self.evaluator.add_result(
                    question, ground_truth, predicted, None, "self_consistency"
                )
                
                sc_results.append({
                    "question": question,
                    "predicted": predicted,
                    "ground_truth": ground_truth,
                    "correct": ground_truth.lower() == predicted.lower()
                })
                
                time.sleep(0.5)
                
            except Exception as e:
                print(f"Error on question: {question[:50]}... - {str(e)}")
                sc_results.append({
                    "question": question,
                    "error": str(e),
                    "ground_truth": ground_truth
                })
        
        return sc_results
    
    def _extract_method_results(self, method: str) -> list[bool]:
        """
        Extract correctness results for a specific method.
        
        Args:
            method: Method name ("debate", "direct_qa", "self_consistency")
            
        Returns:
            List of boolean correctness values
        """
        return [r["correct"] for r in self.evaluator.results 
                if r["method"] == method]
    
    def _compute_statistical_tests(self) -> Dict:
        """
        Compute McNemar's test for pairwise method comparisons.
        
        Returns:
            Dictionary with statistical test results
        """
        methods = ["debate", "direct_qa", "self_consistency"]
        method_results = {
            method: self._extract_method_results(method) 
            for method in methods
        }
        
        # Verify all methods have results
        for method, results in method_results.items():
            if not results:
                print(f"Warning: No results for method '{method}'")
        
        # Perform pairwise comparisons
        comparisons = [
            ("debate", "direct_qa"),
            ("debate", "self_consistency"),
            ("direct_qa", "self_consistency")
        ]
        
        statistical_tests = {}
        
        for method1, method2 in comparisons:
            results1 = method_results.get(method1, [])
            results2 = method_results.get(method2, [])
            
            if results1 and results2 and len(results1) == len(results2):
                comparison_key = f"{method1}_vs_{method2}"
                test_result = McnemarsTest.test(results1, results2)
                test_result['significant_at_0.05'] = bool(test_result['significant_at_0.05'])
                test_result['significant_at_0.01'] = bool(test_result['significant_at_0.01'])
                statistical_tests[comparison_key] = test_result
                
                # Print results immediately
                print(f"\nMcNemar's Test: {method1.upper()} vs {method2.upper()}")
                print(f"  χ² statistic: {test_result['statistic']:.4f}")
                print(f"  p-value: {test_result['p_value']:.6f}")
                print(f"  Significant (α=0.05): {test_result['significant_at_0.05']}")
                print(f"  Disagreements: {method2} correct={test_result['b']}, {method1} correct={test_result['c']}")
        
        return statistical_tests
    
    def run_all_experiments(self, questions_data: list, output_dir: str = "logs"):
        """
        Run all experiments and save results.
        
        Args:
            questions_data: List of dicts with 'question' and 'answer'
            output_dir: Directory to save results
        """
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True)
        
        # Update transcript logger if output_dir changed
        if output_dir != self.output_dir:
            self.output_dir = output_dir
            self.transcript_logger = TranscriptLogger(logs_dir=output_dir)
        
        # Run all methods
        debate_results = self.run_debate_method(questions_data)
        qa_results = self.run_direct_qa_method(questions_data)
        sc_results = self.run_self_consistency_method(questions_data)
        
        # Get summary
        summary = self.evaluator.get_results_summary()
        
        # Compute statistical tests
        statistical_tests = self._compute_statistical_tests()
        
        # Save all results
        all_results = {
            "config": {
                "model": self.model,
                "temperature": self.temperature,
                "max_tokens": self.max_tokens,
                "debate_rounds": self.rounds
            },
            "debate": debate_results,
            "direct_qa": qa_results,
            "self_consistency": sc_results,
            "summary": summary,
            "statistical_tests": statistical_tests,
            "transcripts_location": "debates/"
        }
        
        output_file = output_path / "experiment_results.json"
        with open(output_file, 'w') as f:
            json.dump(all_results, f, indent=2)
        
        print(f"\n{'='*60}")
        print("EXPERIMENT SUMMARY")
        print(f"{'='*60}")
        print(json.dumps(summary, indent=2))
        
        # Print detailed statistical results
        self._print_statistical_results(statistical_tests, summary)
        
        # Print transcript location info
        transcripts_count = self.transcript_logger.count_saved_transcripts()
        transcripts_dir = self.transcript_logger.get_transcripts_dir()
        print(f"\n{'='*60}")
        print(f"DEBATE TRANSCRIPTS")
        print(f"{'='*60}")
        print(f"Saved {transcripts_count} debate transcripts to: {transcripts_dir}")
        print(f"Each transcript contains: question, initial positions, per-round")
        print(f"arguments, judge analysis, verdict, and ground truth")
        print(f"See 'transcript_path' field in debate results for individual files")
        
        print(f"\nResults saved to: {output_file}")
        
        return all_results, summary
    
    def _print_statistical_results(self, statistical_tests: Dict, summary: Dict):
        """
        Print detailed statistical test results with formatting.
        
        Args:
            statistical_tests: Results from McNemar's tests
            summary: Overall summary statistics
        """
        print(f"\n{'='*60}")
        print("STATISTICAL SIGNIFICANCE TESTS (McNemar's)")
        print(f"{'='*60}")
        
        if not statistical_tests:
            print("No statistical tests available")
            return
        
        # Print accuracy table
        print("\nAccuracy by Method:")
        print("-" * 60)
        accuracies = summary.get("per_method_accuracy", {})
        
        for method in ["debate", "direct_qa", "self_consistency"]:
            if method in accuracies:
                acc = accuracies[method]
                print(f"  {method.replace('_', ' ').title():20s}: {acc:6.2f}%")
        
        # Print pairwise comparisons
        print("\n" + "-" * 60)
        print("Pairwise McNemar's Tests (χ² test):")
        print("-" * 60)
        
        for comparison, test_result in sorted(statistical_tests.items()):
            method1, method2 = comparison.split("_vs_")
            method1_name = method1.replace('_', ' ').title()
            method2_name = method2.replace('_', ' ').title()
            
            stat = test_result['statistic']
            p_val = test_result['p_value']
            b = test_result['b']  # method1 wrong, method2 correct
            c = test_result['c']  # method1 correct, method2 wrong
            
            print(f"\n  {method1_name.upper()} vs {method2_name.upper()}")
            print(f"    χ² statistic: {stat:.4f}")
            print(f"    p-value:     {p_val:.6f}")
            print(f"    Significant (α=0.05): {'Yes ✓' if test_result['significant_at_0.05'] else 'No ✗'}")
            print(f"    Significant (α=0.01): {'Yes ✓' if test_result['significant_at_0.01'] else 'No ✗'}")
            print(f"    Disagreements:")
            print(f"      - {method2_name} correct, {method1_name} wrong: {b}")
            print(f"      - {method1_name} correct, {method2_name} wrong: {c}")
            
            # Interpretation
            if stat > 0:
                if b > c:
                    print(f"    → {method2_name} tends to be more accurate")
                elif c > b:
                    print(f"    → {method1_name} tends to be more accurate")
                else:
                    print(f"    → Similar performance")
        
        # Summary interpretation
        print("\n" + "=" * 60)
        print("INTERPRETATION GUIDE:")
        print("=" * 60)
        print("  p-value < 0.01:  Very strong evidence of difference")
        print("  p-value < 0.05:  Strong evidence of difference")
        print("  p-value ≥ 0.05:  No significant difference")
        print()
        print("  McNemar's test compares paired predictions.")
        print("  Values 'b' and 'c' show disagreement patterns.")
        print()
        if test_result.get('scipy_available'):
            print("  Note: Using scipy.stats for accurate p-values")
        else:
            print("  Note: Using approximation for p-values (scipy not available)")


def load_strategyqa_dataset(split: str = "train", sample_size: int = 150,
                            balanced: bool = True, seed: int = 42) -> list:
    """
    Load StrategyQA dataset from Hugging Face.
    
    Args:
        split: Dataset split ("train" or "validation")
        sample_size: Number of questions to sample
        balanced: Whether to balance yes/no distribution
        seed: Random seed for reproducibility
        
    Returns:
        List of question-answer dicts
    """
    return load_strategyqa(split=split, sample_size=sample_size,
                          balanced=balanced, seed=seed)


def load_sample_dataset() -> list:
    """
    Load a small sample dataset for quick testing.
    
    Returns:
        List of question-answer dicts
    """
    # Sample questions (StrategyQA style)
    sample_data = [
        {
            "question": "Is the Great Wall of China visible from space?",
            "answer": "no"
        },
        {
            "question": "Can octopuses taste with their arms?",
            "answer": "yes"
        },
        {
            "question": "Is honey essentially bee vomit?",
            "answer": "no"
        }
    ]
    
    return sample_data


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Run LLM Debate experiments")
    parser.add_argument("--dataset", choices=["strategyqa", "sample"],
                       default="sample",
                       help="Dataset to use (default: sample)")
    parser.add_argument("--split", choices=["train", "validation"],
                       default="train",
                       help="StrategyQA split to use (default: train)")
    parser.add_argument("--size", type=int, default=150,
                       help="Number of samples to use (default: 150)")
    parser.add_argument("--balanced", action="store_true", default=True,
                       help="Balance yes/no distribution (default: True)")
    parser.add_argument("--model", choices=["mistral", "mixtral", "llama3"],
                       default="mistral:7b",
                       help="Model to use (default: mistral:7b)")
    parser.add_argument("--rounds", type=int, default=3,
                       help="Debate rounds (default: 3)")
    parser.add_argument("--temperature", type=float, default=0.7,
                       help="Sampling temperature (default: 0.7)")
    parser.add_argument("--output-dir", default="logs",
                       help="Output directory for results (default: logs)")
    
    args = parser.parse_args()
    
    # Load dataset
    print(f"Loading {args.dataset} dataset...")
    if args.dataset == "strategyqa":
        questions = load_strategyqa_dataset(
            split=args.split,
            sample_size=args.size,
            balanced=args.balanced
        )
    else:
        questions = load_sample_dataset()
        print("Note: Using small sample dataset. Use --dataset strategyqa for full StrategyQA")
    
    print(f"Loaded {len(questions)} questions")
    
    # Run experiments
    runner = ExperimentRunner(
        model=args.model,
        temperature=args.temperature,
        max_tokens=512,
        rounds=args.rounds,
        output_dir=args.output_dir
    )
    
    results, summary = runner.run_all_experiments(
        questions,
        output_dir=args.output_dir
    )
