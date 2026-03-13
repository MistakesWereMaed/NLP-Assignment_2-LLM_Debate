# LLM Debate System

A comprehensive system for running structured debates between LLM agents with automated judging, statistical evaluation, and full transcript logging.

## Features

- **4-Phase Debate Pipeline**: Independent initialization → multi-round debate → judge evaluation → results recording
- **Statistical Significance Testing**: McNemar's χ² test for comparing debate vs baseline methods
- **Full Transcript Logging**: Complete debate transcripts saved as JSON for every run
- **StrategyQA Dataset Integration**: Direct loading from Hugging Face with balanced sampling
- **Multiple Baselines**: Direct QA and self-consistency methods for comparison
- **Web UI**: Streamlit interface for interactive debate visualization
- **Comprehensive Evaluation**: Accuracy, confidence calibration, and statistical tests

## Project Structure

```
LLM-Debate/
├── agents/
│   ├── debater.py               # Debater agent implementation
│   └── judge.py                 # Judge agent implementation
├── pipeline/
│   ├── debate_orchestrator.py   # Main debate controller
│   ├── transcript.py            # Transcript management
│   └── transcript_logger.py     # Transcript saving to JSON
├── evaluation/
│   ├── evaluate.py              # Evaluation metrics & McNemar's test
│   ├── baselines.py             # Baseline methods (Direct QA, Self-Consistency)
│   └── analyze_results.py       # Results analysis tools
├── dataset/
│   └── loader.py                # StrategyQA dataset loader
├── experiments/
│   └── run_experiments.py       # Experiment runner with CLI
├── prompts/
│   ├── debater_A.txt            # Debater A prompt template
│   ├── debater_B.txt            # Debater B prompt template
│   └── judge.txt                # Judge evaluation prompt
├── ui/
│   └── app.py                   # Streamlit web interface
├── tests/
│   └── test_transcript_logging.py # Transcript logging tests
├── logs/                        # Output directory
│   ├── experiment_results.json  # Main results file
│   └── debates/                 # Individual debate transcripts
├── config/
│   └── config.yaml              # Configuration settings
├── requirements.txt             # Python dependencies
└── README.md                    # This file
```

## Installation

### Prerequisites
- Python 3.8+
- Ollama (for local LLM inference)

### Setup

1. Clone the repository and navigate to the project:
```bash
cd /path/to/LLM-Debate
```

2. Create a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. Install and run Ollama:
```bash
# Download from https://ollama.ai
# Then pull a model:
ollama pull mistral
# Or: ollama pull mixtral
# Or: ollama pull llama3
```

## Quick Start

### Option 1: Quick Test (3 Sample Questions)
```bash
python experiments/run_experiments.py --dataset sample
```
✓ No download needed  
✓ Instant results (~10 seconds)  
✓ Good for checking everything works

### Option 2: StrategyQA Experiments
```bash
# 150 balanced questions from training set (~30-45 minutes)
python experiments/run_experiments.py --dataset strategyqa

# Different sizes
python experiments/run_experiments.py --dataset strategyqa --size 50
python experiments/run_experiments.py --dataset strategyqa --size 300

# From validation set
python experiments/run_experiments.py --dataset strategyqa --split validation

# Different models
python experiments/run_experiments.py --dataset strategyqa --model mixtral
```

### Option 3: Custom Configuration
```bash
python experiments/run_experiments.py \
  --dataset strategyqa \
  --split train \
  --size 200 \
  --model mistral \
  --rounds 3 \
  --temperature 0.7 \
  --output-dir logs/custom
```

### Option 4: Web UI (Interactive)
```bash
streamlit run ui/app.py
```
This opens a web interface where you can:
- Enter questions to debate
- Configure model and debate parameters
- View debate transcripts in real-time
- Download results

## All Available Arguments

```
--dataset {strategyqa, sample}      Which dataset to use (default: sample)
--split {train, validation}         StrategyQA split (default: train)
--size SIZE                          Number of samples (default: 150)
--balanced                           Balance yes/no distribution (default: True)
--model {mistral, mixtral, llama3}  Which model to use (default: mistral)
--rounds ROUNDS                      Debate rounds (default: 3)
--temperature TEMP                   Sampling temperature 0-1 (default: 0.7)
--output-dir DIR                     Where to save results (default: logs)
```

## Debate Pipeline

The system implements a 4-phase debate protocol:

### Phase 1: Initialization
Both debaters answer the question independently.
- If answers match → consensus reached, skip to judge
- If different → proceed to debate rounds

### Phase 2: Multi-Round Debate
For each round (default 3):
1. Debater A presents argument
2. Debater B responds with rebuttal
3. Check for consensus (2 consecutive identical answers)

### Phase 3: Judge Evaluation
Judge receives the full transcript and provides:
- Step-by-step analysis
- Strongest arguments from each debater
- Weakest arguments from each debater
- Final verdict (A or B)
- Confidence score (1-5)

### Phase 4: Evaluation
- Compare verdict against ground truth
- Record all metrics and save transcripts

## Transcript Logging

The system saves **full debate transcripts as JSON files for every run**. Each transcript captures the complete debate lifecycle.

### What's Logged Per Debate

**Core Information:**
- **question**: The debate question
- **ground_truth**: Correct answer label
- **timestamp**: ISO format timestamp

**Debate Information:**
- **initial_positions**: Starting answers from both debaters
- **rounds**: Per-round argument exchange (all rounds)

**Judge Information:**
- **judge_analysis**: Complete analysis and reasoning
- **verdict**: Final verdict chosen by judge
- **confidence**: Judge's confidence level

### File Organization

Transcripts are saved to: `logs/debates/` directory

```
logs/
├── experiment_results.json        # Main results with transcript references
└── debates/
    ├── debate_00000_xyz12345.json # Individual debate transcripts
    ├── debate_00001_abc67890.json
    └── ...
```

### Accessing Transcripts

**From Results File:**
```json
{
  "debate": [
    {
      "question": "Is the Great Wall visible from space?",
      "predicted": "no",
      "ground_truth": "no",
      "correct": true,
      "transcript_path": "debates/debate_00000_xyz12345.json",
      "initial_positions": {"A": "no", "B": "yes"},
      "rounds_count": 3,
      "judge_analysis": "After reviewing both arguments..."
    }
  ]
}
```

**Direct Access:**
```python
from pipeline.transcript_logger import TranscriptLogger

logger = TranscriptLogger(logs_dir="logs")
transcript = logger.load_transcript("debates/debate_00000.json")

print(transcript.question)
print(transcript.rounds)  # All per-round arguments
print(transcript.judge_analysis)
```

## Statistical Testing

The system performs **McNemar's χ² test** to determine if performance differences between methods are statistically significant.

### What is McNemar's Test?

McNemar's test compares two classifiers on the same test set, focusing on disagreement patterns:
- Tests whether two methods have significantly different error rates
- Ideal for paired data (same questions, different methods)

### Formula
```
χ² = (b - c)² / (b + c)

where:
  b = cases where method 1 wrong AND method 2 correct
  c = cases where method 1 correct AND method 2 wrong
```

### Example Output

```
ACCURACY BY METHOD:
  debate:              71.33%
  direct_qa:           62.67%
  self_consistency:    66.00%

PAIRWISE McNemar's TESTS:

  DEBATE vs DIRECT_QA
    χ² statistic: 8.3245
    p-value:     0.003921
    Significant (α=0.05): Yes ✓
    Disagreements: Direct_qa correct=5, Debate correct=18
    → Debate tends to be more accurate
```

### P-Value Interpretation
- **p < 0.01**: Very strong evidence of difference
- **p < 0.05**: Strong evidence of difference
- **p ≥ 0.05**: No significant difference

## Baselines

Two baselines for comparison with the debate method:

### Direct QA Baseline
Single LLM call with reasoning request.
- Fastest and cheapest method
- Single perspective analysis

### Self-Consistency Baseline
Multiple LLM samples with majority voting.
- Matches total LLM calls in debate
- Simple aggregation approach

## Dataset Information

### StrategyQA Dataset
- **Source**: Hugging Face `tahiri/strategyqa`
- **Train split**: ~167k questions
- **Validation split**: ~8k questions
- **Format**: Binary yes/no answers
- **Features**: Multi-step reasoning, decompositions, multiple sources

### Loading in Code

```python
from dataset.loader import load_strategyqa

# Simple loading
questions = load_strategyqa(split="train", sample_size=100)

# With custom options
questions = load_strategyqa(
    split="validation",
    sample_size=200,
    balanced=True,
    seed=42
)

# Access each question
for q in questions:
    print(q["question"])      # The question
    print(q["answer"])        # "yes" or "no"
    print(q["metadata"])      # Reasoning steps, decomposition
```

## Python API

```python
from agents.debater import Debater
from agents.judge import Judge
from pipeline.debate_orchestrator import DebateOrchestrator

# Load prompt templates
with open("prompts/debater_A.txt") as f:
    prompt_A = f.read()
with open("prompts/debater_B.txt") as f:
    prompt_B = f.read()
with open("prompts/judge.txt") as f:
    judge_prompt = f.read()

# Create agents
debater_A = Debater("mistral", prompt_A, "A")
debater_B = Debater("mistral", prompt_B, "B")
judge = Judge("mistral", judge_prompt)

# Create orchestrator and run debate
orchestrator = DebateOrchestrator(debater_A, debater_B, judge, rounds=3)
transcript, results = orchestrator.run_debate("Your question here?")

# Save transcript
with open("logs/debate.json", "w") as f:
    f.write(transcript.to_json())
```

## Configuration

Edit `config/config.yaml` to customize:

```yaml
model:
  name: "mistral"          # Model to use
  temperature: 0.7         # Sampling temperature (0-1)
  num_predict: 512        # Max tokens per response

debate:
  rounds: 3               # Number of debate rounds
  stopping_rule: "consensus"  # Stop on 2 consecutive identical answers

dataset:
  sample_size: 150        # Questions to evaluate on
```

## Output Format

### Main Results File (`logs/experiment_results.json`)

```json
{
  "config": {
    "model": "mistral",
    "temperature": 0.7,
    "max_tokens": 512,
    "debate_rounds": 3
  },
  "debate": [...],
  "direct_qa": [...],
  "self_consistency": [...],
  "summary": {
    "total_results": 150,
    "per_method_accuracy": {
      "debate": 71.33,
      "direct_qa": 62.67,
      "self_consistency": 66.00
    }
  },
  "statistical_tests": {
    "debate_vs_direct_qa": {
      "statistic": 8.32,
      "p_value": 0.004,
      "significant_at_0.05": true
    }
  },
  "transcripts_location": "debates/"
}
```

### Individual Debate Transcripts (`logs/debates/debate_*.json`)

```json
{
  "timestamp": "2024-03-12T10:30:45.123456",
  "question": "Is the Great Wall of China visible from space?",
  "ground_truth": "no",
  "initial_positions": {
    "A": "no",
    "B": "yes"
  },
  "rounds": [
    {
      "round": 1,
      "A": "The Great Wall is large but not wide enough to be visible from space...",
      "B": "Astronauts have reported seeing it with naked eye..."
    }
  ],
  "judge_analysis": "Both debaters presented compelling arguments...",
  "verdict": "no",
  "confidence": 85
}
```

## Models

Recommended models via Ollama:

- **mistral:7b-instruct** (7B params) - Fastest, good quality
- **mixtral:8x7b** (56B params) - High quality, requires GPU
- **llama3:8b** (8B params) - Good balance

## Performance Tips

1. **Speed**: Use mistral:7b-instruct for fastest execution
2. **Quality**: Use mixtral:8x7b for better reasoning
3. **GPU**: Enable GPU in Ollama for 2-3x speedup
4. **Batching**: Run experiments overnight for large datasets

## Troubleshooting

### "ModuleNotFoundError: No module named 'datasets'"
```bash
pip install -r requirements.txt
```

### "ConnectionError: Couldn't reach Hugging Face hub"
- Check internet connection
- First run downloads ~500MB, subsequent runs use cache

### "ollama.ResponseError"
- Ensure Ollama is running: `ollama serve`
- Check model is pulled: `ollama list`

### Slow Performance
- Check GPU usage: `nvidia-smi`
- Reduce max_tokens in config
- Use smaller model (mistral vs mixtral)

## Example Workflows

### Workflow 1: Quick Testing
```bash
# Verify everything works
python experiments/run_experiments.py --dataset sample

# Then run real data quickly
python experiments/run_experiments.py --dataset strategyqa --size 50
```

### Workflow 2: Full Evaluation
```bash
# Run on 150 questions (~45 min with mistral)
python experiments/run_experiments.py --dataset strategyqa --size 150

# Results saved to logs/experiment_results.json
# Contains: debate results, baselines, metrics, accuracy comparison
```

### Workflow 3: Parameter Tuning
```bash
# Test different temperatures
python experiments/run_experiments.py --dataset strategyqa --temperature 0.5 --size 50
python experiments/run_experiments.py --dataset strategyqa --temperature 0.9 --size 50

# Test different debate rounds
python experiments/run_experiments.py --dataset strategyqa --rounds 3 --size 50
python experiments/run_experiments.py --dataset strategyqa --rounds 5 --size 50
```

## Running Tests

```bash
# Test transcript logging
python tests/test_transcript_logging.py

# Expected output: All tests passed!
```

## References

- StrategyQA Dataset: https://allenai.org/data/strategyqa
- Ollama: https://ollama.ai
- Streamlit: https://streamlit.io
- McNemar's Test: Statistical method for paired data comparison