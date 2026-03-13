"""
Judge Agent: Evaluates debates and determines the winner.
"""
import ollama
import re
import json
from typing import List, Tuple, Dict


class Judge:
    """Judge agent that evaluates debates."""
    
    def __init__(self, model: str, prompt_template: str):
        """
        Initialize judge.
        
        Args:
            model: Model name (e.g., "mistral")
            prompt_template: Prompt template with placeholders
        """
        self.model = model
        self.prompt_template = prompt_template
    
    def evaluate(self, question: str, answer_A: str, answer_B: str,
                 transcript: List[Tuple], temperature: float = 0.7,
                 num_predict: int = 512) -> Dict:
        """
        Evaluate a debate and produce a verdict.
        
        Args:
            question: The question being debated
            answer_A: Debater A's initial answer
            answer_B: Debater B's initial answer
            transcript: Full debate transcript
            temperature: Sampling temperature
            num_predict: Max tokens to generate
            
        Returns:
            Dictionary with verdict, analysis, confidence
        """
        # Format transcript
        transcript_text = self._format_transcript(transcript)
        
        # Format the prompt
        prompt = self.prompt_template.format(
            question=question,
            answer_A=answer_A,
            answer_B=answer_B,
            transcript=transcript_text
        )
        
        # Call Ollama
        response = ollama.chat(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            options={
                "temperature": temperature,
                "num_predict": num_predict
            }
        )
        
        full_response = response["message"]["content"]
        
        # Parse verdict and confidence
        verdict = self._extract_verdict(full_response)
        confidence = self._extract_confidence(full_response)
        
        return {
            "analysis": full_response,
            "verdict": verdict,
            "confidence": confidence
        }
    
    def _format_transcript(self, transcript: List[Tuple]) -> str:
        """
        Format transcript for display in prompt.
        
        Args:
            transcript: List of (speaker, text) tuples
            
        Returns:
            Formatted transcript string
        """
        if not transcript:
            return ""
        
        lines = []
        for speaker, text in transcript:
            lines.append(f"{speaker}: {text}\n")
        
        return "".join(lines)
    
    def _extract_verdict(self, response: str) -> str:
        """
        Extract the verdict (A or B) from judge response.
        
        Args:
            response: Full response text
            
        Returns:
            "A" or "B" or None
        """
        response_lower = response.lower()
        
        # Look for explicit verdict
        if "verdict:" in response_lower:
            after_verdict = response_lower.split("verdict:")[-1]
            if "a" in after_verdict[:20]:
                return "A"
            elif "b" in after_verdict[:20]:
                return "B"
        
        # Fallback patterns
        if "debater a" in response_lower and response_lower.index("debater a") > \
           response_lower.rfind("debater b"):
            return "A"
        elif "debater b" in response_lower:
            return "B"
        
        return None
    
    def _extract_confidence(self, response: str) -> int:
        """
        Extract confidence score (1-5) from judge response.
        
        Args:
            response: Full response text
            
        Returns:
            Confidence score 1-5, or 3 if not found
        """
        # Look for pattern like "Confidence: 4" or "CONFIDENCE: 4"
        match = re.search(r"confidence\s*:\s*(\d)", response.lower())
        if match:
            score = int(match.group(1))
            if 1 <= score <= 5:
                return score
        
        return 3  # Default to medium confidence
