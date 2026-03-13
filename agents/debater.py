"""
Debater Agent: Represents a debater in the debate system.
"""
import ollama
from typing import List, Tuple


class Debater:
    """Base debater agent that uses Ollama for inference."""
    
    def __init__(self, model: str, prompt_template: str, debater_id: str = "A"):
        """
        Initialize debater.
        
        Args:
            model: Model name (e.g., "mistral")
            prompt_template: Prompt template with placeholders
            debater_id: "A" or "B"
        """
        self.model = model
        self.prompt_template = prompt_template
        self.debater_id = debater_id
    
    def respond(self, question: str, previous_answer: str, transcript: List[Tuple] = None,
                temperature: float = 0.7, num_predict: int = 512) -> str:
        """
        Generate a response using the debater's prompt template.
        
        Args:
            question: The question being debated
            previous_answer: This debater's initial answer
            transcript: List of (speaker, text) tuples from debate rounds
            temperature: Sampling temperature
            num_predict: Max tokens to generate
            
        Returns:
            The debater's response
        """
        # Format transcript for prompt
        transcript_text = self._format_transcript(transcript) if transcript else ""
        
        # Format the prompt
        prompt = self.prompt_template.format(
            question=question,
            previous_answer=previous_answer,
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
        
        return response["message"]["content"]
    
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
            lines.append(f"{speaker}: {text}")
        
        return "\n".join(lines)
    
    def extract_answer(self, response: str) -> str:
        """
        Extract the final answer (yes/no) from debater response.
        
        Args:
            response: Full response text
            
        Returns:
            Extracted answer or original response if not found
        """
        response_lower = response.lower()
        
        if "final answer:" in response_lower:
            after_answer = response_lower.split("final answer:")[-1]
            if "yes" in after_answer[:20]:
                return "yes"
            elif "no" in after_answer[:20]:
                return "no"
        
        # Fallback: search for yes/no anywhere
        if "yes" in response_lower:
            return "yes"
        elif "no" in response_lower:
            return "no"
        
        return response
