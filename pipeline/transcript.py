"""
Transcript manager: Handles debate transcript storage and formatting.
"""
import json
from typing import List, Tuple, Dict, Any
from datetime import datetime


class DebateTranscript:
    """Manages debate transcript recording and serialization."""
    
    def __init__(self, question: str, ground_truth: str = None):
        """
        Initialize a debate transcript.
        
        Args:
            question: The debate question
            ground_truth: The correct answer (if known)
        """
        self.question = question
        self.ground_truth = ground_truth
        self.initial_positions = {}
        self.rounds = []
        self.judge_analysis = None
        self.verdict = None
        self.confidence = None
        self.timestamp = datetime.now().isoformat()
    
    def add_initial_positions(self, answer_A: str, answer_B: str):
        """Record initial answers from both debaters."""
        self.initial_positions = {
            "A": answer_A,
            "B": answer_B
        }
    
    def add_round(self, round_num: int, answer_A: str, answer_B: str):
        """
        Add a debate round.
        
        Args:
            round_num: Round number (1-indexed)
            answer_A: Debater A's response
            answer_B: Debater B's response
        """
        self.rounds.append({
            "round": round_num,
            "A": answer_A,
            "B": answer_B
        })
    
    def add_judge_decision(self, analysis: str, verdict: str, confidence: int):
        """Record judge's decision."""
        self.judge_analysis = analysis
        self.verdict = verdict
        self.confidence = confidence
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert transcript to dictionary."""
        return {
            "timestamp": self.timestamp,
            "question": self.question,
            "ground_truth": self.ground_truth,
            "initial_positions": self.initial_positions,
            "rounds": self.rounds,
            "judge_analysis": self.judge_analysis,
            "verdict": self.verdict,
            "confidence": self.confidence
        }
    
    def to_json(self) -> str:
        """Convert transcript to JSON string."""
        return json.dumps(self.to_dict(), indent=2)
    
    def get_flat_transcript(self) -> List[Tuple[str, str]]:
        """
        Get transcript as a flat list of (speaker, text) tuples.
        
        Returns:
            List of tuples in chronological order
        """
        transcript = []
        
        # Add initial positions
        for speaker, text in self.initial_positions.items():
            transcript.append((f"{speaker}_initial", text))
        
        # Add rounds
        for round_data in self.rounds:
            transcript.append(("A", round_data["A"]))
            transcript.append(("B", round_data["B"]))
        
        return transcript
    
    def check_consensus(self) -> bool:
        """
        Check if debaters have reached consensus.
        
        Returns:
            True if last two answers from each debater are identical
        """
        if len(self.rounds) < 2:
            return False
        
        # Get last two rounds
        last_round = self.rounds[-1]
        second_last = self.rounds[-2]
        
        # Check if both debaters gave same answer in last two rounds
        return (last_round["A"] == second_last["A"] and 
                last_round["B"] == second_last["B"])
