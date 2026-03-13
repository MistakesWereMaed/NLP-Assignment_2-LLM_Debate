"""
Baseline methods for comparison with debate approach.
"""
import ollama
from typing import List, Dict
from collections import Counter


class DirectQABaseline:
    """Baseline 1: Direct question answering without debate."""
    
    def __init__(self, model: str, temperature: float = 0.7, num_predict: int = 512):
        """
        Initialize direct QA baseline.
        
        Args:
            model: Model name (e.g., "mistral")
            temperature: Sampling temperature
            num_predict: Max tokens to generate
        """
        self.model = model
        self.temperature = temperature
        self.num_predict = num_predict
    
    def answer(self, question: str) -> str:
        """
        Answer a question directly.
        
        Args:
            question: The question to answer
            
        Returns:
            The answer (yes/no)
        """
        prompt = f"""Answer the following question with step-by-step reasoning.

Question:
{question}

Provide your reasoning first, then give your final answer (yes or no)."""
        
        response = ollama.chat(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            options={
                "temperature": self.temperature,
                "num_predict": self.num_predict
            }
        )
        
        text = response["message"]["content"]
        return self._extract_answer(text)
    
    def _extract_answer(self, response: str) -> str:
        """Extract yes/no answer from response."""
        response_lower = response.lower()
        
        # Look for "final answer:" pattern
        if "final answer" in response_lower:
            after = response_lower.split("final answer")[-1]
            if "yes" in after[:30]:
                return "yes"
            elif "no" in after[:30]:
                return "no"
        
        # Fallback: search response
        if "yes" in response_lower:
            return "yes"
        elif "no" in response_lower:
            return "no"
        
        return "unknown"


class SelfConsistencyBaseline:
    """Baseline 2: Self-consistency with majority voting."""
    
    def __init__(self, model: str, num_samples: int = 9,
                 temperature: float = 0.7, num_predict: int = 512):
        """
        Initialize self-consistency baseline.
        
        Args:
            model: Model name
            num_samples: Number of samples to generate
            temperature: Sampling temperature
            num_predict: Max tokens to generate
        """
        self.model = model
        self.num_samples = num_samples
        self.temperature = temperature
        self.num_predict = num_predict
    
    def answer(self, question: str) -> str:
        """
        Answer using self-consistency (multiple samples + majority vote).
        
        Args:
            question: The question to answer
            
        Returns:
            Final answer based on majority vote
        """
        answers = []
        
        for _ in range(self.num_samples):
            prompt = f"""Answer the following question with step-by-step reasoning.

Question:
{question}

Provide your reasoning first, then give your final answer (yes or no)."""
            
            response = ollama.chat(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                options={
                    "temperature": self.temperature,
                    "num_predict": self.num_predict
                }
            )
            
            text = response["message"]["content"]
            answer = self._extract_answer(text)
            answers.append(answer)
        
        # Majority vote
        counter = Counter(answers)
        most_common = counter.most_common(1)
        return most_common[0][0] if most_common else "unknown"
    
    def _extract_answer(self, response: str) -> str:
        """Extract yes/no answer from response."""
        response_lower = response.lower()
        
        # Look for "final answer:" pattern
        if "final answer" in response_lower:
            after = response_lower.split("final answer")[-1]
            if "yes" in after[:30]:
                return "yes"
            elif "no" in after[:30]:
                return "no"
        
        # Fallback
        if "yes" in response_lower:
            return "yes"
        elif "no" in response_lower:
            return "no"
        
        return "unknown"
