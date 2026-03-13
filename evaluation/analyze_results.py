"""
Utility for analyzing and reporting experiment results.
"""
import json
from pathlib import Path
from typing import Dict


class ResultsAnalyzer:
    """Analyzes and reports experiment results."""
    
    def __init__(self, results_file: str):
        """
        Initialize analyzer with results file.
        
        Args:
            results_file: Path to experiment_results.json
        """
        self.results_file = Path(results_file)
        self.results = self._load_results()
    
    def _load_results(self) -> Dict:
        """Load results from JSON file."""
        if not self.results_file.exists():
            raise FileNotFoundError(f"Results file not found: {self.results_file}")
        
        with open(self.results_file, 'r') as f:
            return json.load(f)
    
    def print_summary(self):
        """Print summary of results."""
        print(f"\n{'='*70}")
        print("EXPERIMENT RESULTS SUMMARY")
        print(f"{'='*70}")
        
        # Configuration
        config = self.results.get("config", {})
        print(f"\nConfiguration:")
        print(f"  Model: {config.get('model', 'N/A')}")
        print(f"  Temperature: {config.get('temperature', 'N/A')}")
        print(f"  Max tokens: {config.get('max_tokens', 'N/A')}")
        print(f"  Debate rounds: {config.get('debate_rounds', 'N/A')}")
        
        # Summary statistics
        summary = self.results.get("summary", {})
        print(f"\nResults:")
        if "total_results" in summary:
            print(f"  Total questions: {summary['total_results']}")
        
        if "per_method_accuracy" in summary:
            print(f"\n  Accuracy by method:")
            for method, acc in summary['per_method_accuracy'].items():
                print(f"    {method.replace('_', ' ').title():20s}: {acc:6.2f}%")
    
    def print_statistical_tests(self):
        """Print statistical test results."""
        tests = self.results.get("statistical_tests", {})
        
        if not tests:
            print("No statistical tests in results")
            return
        
        print(f"\n{'='*70}")
        print("STATISTICAL SIGNIFICANCE (McNemar's Tests)")
        print(f"{'='*70}")
        
        for comparison, test_result in sorted(tests.items()):
            method1, method2 = comparison.split("_vs_")
            method1_name = method1.replace('_', ' ').title()
            method2_name = method2.replace('_', ' ').title()
            
            stat = test_result.get('statistic', 0)
            p_val = test_result.get('p_value', 1)
            b = test_result.get('b', 0)
            c = test_result.get('c', 0)
            
            print(f"\n{method1_name.upper()} vs {method2_name.upper()}")
            print(f"  χ² statistic: {stat:.4f}")
            print(f"  p-value:     {p_val:.6f}")
            
            sig_at_05 = test_result.get('significant_at_0.05', False)
            sig_at_01 = test_result.get('significant_at_0.01', False)
            print(f"  Significant at α=0.05: {'Yes ✓' if sig_at_05 else 'No ✗'}")
            print(f"  Significant at α=0.01: {'Yes ✓' if sig_at_01 else 'No ✗'}")
            
            print(f"  Disagreements: {method2_name} ↑{b}, {method1_name} ↑{c}")
    
    def print_error_analysis(self):
        """Print analysis of errors and errors by method."""
        print(f"\n{'='*70}")
        print("ERROR ANALYSIS")
        print(f"{'='*70}")
        
        # Analyze errors from detailed results
        methods = ["debate", "direct_qa", "self_consistency"]
        method_errors = {method: [] for method in methods}
        
        for method in methods:
            results = self.results.get(method, [])
            for item in results:
                if isinstance(item, dict):
                    if "error" in item:
                        method_errors[method].append(item.get("question", ""))
        
        for method, errors in method_errors.items():
            error_count = len(errors)
            total = len(self.results.get(method, []))
            pct = (error_count / total * 100) if total > 0 else 0
            print(f"\n{method.replace('_', ' ').title()}:")
            print(f"  Errors: {error_count}/{total} ({pct:.1f}%)")
            
            if errors and error_count <= 5:
                print(f"  Examples: {', '.join(e[:40] + '...' if len(e) > 40 else e for e in errors[:3])}")
    
    def generate_report(self):
        """Generate complete report."""
        self.print_summary()
        self.print_statistical_tests()
        self.print_error_analysis()
        
        print(f"\n{'='*70}")
        print("Report generation complete")
        print(f"{'='*70}\n")
    
    def export_to_csv(self, output_file: str):
        """
        Export results to CSV format.
        
        Args:
            output_file: Path to save CSV
        """
        import csv
        
        output_path = Path(output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Extract detailed results
        all_results = []
        
        for method in ["debate", "direct_qa", "self_consistency"]:
            method_results = self.results.get(method, [])
            for item in method_results:
                if isinstance(item, dict) and "correct" in item:
                    all_results.append({
                        "method": method,
                        "question": item.get("question", ""),
                        "ground_truth": item.get("ground_truth", ""),
                        "predicted": item.get("predicted", ""),
                        "correct": "yes" if item.get("correct") else "no",
                        "confidence": item.get("confidence", "")
                    })
        
        if not all_results:
            print(f"No results to export")
            return
        
        # Write CSV
        fieldnames = ["method", "question", "ground_truth", "predicted", "correct", "confidence"]
        with open(output_path, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(all_results)
        
        print(f"Results exported to: {output_path}")

    def generate_accuracy_table(self) -> str:
        """Generate main method comparison table."""
        summary = self.results.get("summary", {})
        accuracies = summary.get("per_method_accuracy", {})

        config = self.results.get("config", {})
        rounds = config.get("debate_rounds", 3)

        # Estimate number of LLM calls
        debate_calls = 2 + (2 * rounds) + 1
        sc_calls = debate_calls

        table = []
        table.append("### Table 1 — Method Comparison\n")
        table.append("| Method | Accuracy | #LLM Calls |")
        table.append("|------|------|------|")

        method_names = {
            "direct_qa": "Direct QA (CoT)",
            "self_consistency": "Self Consistency",
            "debate": "Debate + Judge"
        }

        calls = {
            "direct_qa": 1,
            "self_consistency": sc_calls,
            "debate": debate_calls
        }

        for m in ["direct_qa", "self_consistency", "debate"]:
            acc = accuracies.get(m, 0)
            table.append(f"| {method_names[m]} | {acc:.2f}% | {calls[m]} |")

        return "\n".join(table)
    
    def generate_statistical_table(self) -> str:
        """Generate statistical significance table."""
        tests = self.results.get("statistical_tests", {})

        lines = []
        lines.append("\n### Table 2 — Statistical Significance\n")
        lines.append("| Comparison | χ² | p-value | Significant (0.05) |")
        lines.append("|------|------|------|------|")

        for comparison, res in sorted(tests.items()):
            stat = res.get("statistic", 0)
            p_val = res.get("p_value", 1)
            sig = "Yes" if res.get("significant_at_0.05", False) else "No"

            m1, m2 = comparison.split("_vs_")
            name = f"{m1.replace('_',' ').title()} vs {m2.replace('_',' ').title()}"

            lines.append(f"| {name} | {stat:.3f} | {p_val:.5f} | {sig} |")

        return "\n".join(lines)
    
    def generate_debate_dynamics_table(self) -> str:
        """Analyze debate dynamics."""
        debates = self.results.get("debate", [])

        if not debates:
            return ""

        rounds = []
        judge_overturn = 0

        for d in debates:
            if not isinstance(d, dict):
                continue

            rounds.append(d.get("rounds", 0))

            if d.get("judge_overturned", False):
                judge_overturn += 1

        avg_rounds = sum(rounds) / len(rounds) if rounds else 0
        overturn_rate = judge_overturn / len(debates) * 100 if debates else 0

        lines = []
        lines.append("\n### Table 3 — Debate Dynamics\n")
        lines.append("| Metric | Value |")
        lines.append("|------|------|")
        lines.append(f"| Average rounds | {avg_rounds:.2f} |")
        lines.append(f"| Judge overturn rate | {overturn_rate:.2f}% |")
        lines.append(f"| Total debates | {len(debates)} |")

        return "\n".join(lines)
    
    def export_report_tables(self, output_file: str):
        """Export markdown tables for report."""
        output_path = Path(output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        tables = []
        tables.append("# Experiment Results Tables\n")

        tables.append(self.generate_accuracy_table())
        tables.append(self.generate_statistical_table())
        tables.append(self.generate_debate_dynamics_table())

        with open(output_path, "w") as f:
            f.write("\n\n".join(tables))

        print(f"Report tables written to: {output_path}")

    def generate_accuracy_bar_chart(self, output_file: str):
        """
        Generate bar chart comparing method accuracy.

        Args:
            output_file: Path to save PNG chart
        """
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from pathlib import Path

        summary = self.results.get("summary", {})
        accuracies = summary.get("per_method_accuracy", {})

        if not accuracies:
            print("No accuracy data available for plotting.")
            return

        method_names = {
            "direct_qa": "Direct QA",
            "self_consistency": "Self Consistency",
            "debate": "Debate + Judge"
        }

        methods = []
        values = []

        for key in ["direct_qa", "self_consistency", "debate"]:
            if key in accuracies:
                methods.append(method_names[key])
                values.append(accuracies[key])

        output_path = Path(output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        plt.figure(figsize=(7,5))

        bars = plt.bar(methods, values)

        plt.ylabel("Accuracy (%)")
        plt.title("Accuracy Comparison Across Methods")
        plt.ylim(0, 100)

        # Label bars
        for bar, val in zip(bars, values):
            plt.text(
                bar.get_x() + bar.get_width()/2,
                val + 1,
                f"{val:.1f}%",
                ha='center'
            )

        plt.tight_layout()
        plt.savefig(output_path, dpi=300)
        plt.close()

        print(f"Accuracy chart saved to: {output_path}")


def main():
    """Analyze experiment results from command line."""
    results_file = Path("../logs/experiment_results.json")
    analysis_csv = Path("../logs/analysis.csv")
    chart_path = Path("../logs/accuracy_comparison.png")
    tables_md = Path("../logs/report_tables.md")

    try:
        analyzer = ResultsAnalyzer(results_file)
        analyzer.generate_report()
        analyzer.export_to_csv(analysis_csv)
        analyzer.export_report_tables(tables_md)
        analyzer.generate_accuracy_bar_chart(chart_path)
    
    except FileNotFoundError as e:
        print(f"Error: {e}")
        return 1
    
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
