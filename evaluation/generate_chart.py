#!/usr/bin/env python3
"""
Script to generate comparison chart for the debate system report.
"""
import matplotlib
matplotlib.use('Agg')  # Use non-GUI backend
import matplotlib.pyplot as plt
import numpy as np

# Data from experiments
methods = ['Direct QA\n(CoT)', 'Self\nConsistency', 'Debate +\nJudge']
accuracies = [62.0, 60.0, 65.0]
llm_calls = [1, 9, 9]

# Create figure with two subplots
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

# Accuracy comparison
bars1 = ax1.bar(methods, accuracies, color=['#1f77b4', '#ff7f0e', '#2ca02c'], alpha=0.8)
ax1.set_ylabel('Accuracy (%)', fontsize=12)
ax1.set_title('Method Accuracy Comparison', fontsize=14, fontweight='bold')
ax1.set_ylim(55, 70)
ax1.grid(axis='y', alpha=0.3)

# Add value labels on bars
for bar, acc in zip(bars1, accuracies):
    ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
             f'{acc:.1f}%', ha='center', va='bottom', fontweight='bold')

# LLM calls comparison
bars2 = ax2.bar(methods, llm_calls, color=['#1f77b4', '#ff7f0e', '#2ca02c'], alpha=0.8)
ax2.set_ylabel('LLM API Calls per Question', fontsize=12)
ax2.set_title('Computational Cost Comparison', fontsize=14, fontweight='bold')
ax2.set_ylim(0, 10)
ax2.grid(axis='y', alpha=0.3)

# Add value labels on bars
for bar, calls in zip(bars2, llm_calls):
    ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
             f'{int(calls)}', ha='center', va='bottom', fontweight='bold')

plt.tight_layout()
plt.savefig('/home/kiryn/Projects/NLP/LLM-Debate/logs/method_comparison.png', dpi=300, bbox_inches='tight')
plt.savefig('/home/kiryn/Projects/NLP/LLM-Debate/logs/method_comparison.svg', bbox_inches='tight')
print("Chart saved to logs/method_comparison.png and logs/method_comparison.svg")