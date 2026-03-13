"""
Debate Orchestrator: Main controller for the debate pipeline.
"""
from typing import Tuple, Dict, List
from agents.debater import Debater
from agents.judge import Judge
from pipeline.transcript import DebateTranscript


class DebateOrchestrator:
    """Orchestrates the complete debate process."""
    
    def __init__(self, debater_A: Debater, debater_B: Debater, judge: Judge,
                 rounds: int = 3, temperature: float = 0.7,
                 num_predict: int = 512):
        """
        Initialize debate orchestrator.
        
        Args:
            debater_A: Debater A agent
            debater_B: Debater B agent
            judge: Judge agent
            rounds: Number of debate rounds
            temperature: Sampling temperature for all agents
            num_predict: Max tokens to generate
        """
        self.A = debater_A
        self.B = debater_B
        self.judge = judge
        self.rounds = rounds
        self.temperature = temperature
        self.num_predict = num_predict
    
    def run_debate(self, question: str, ground_truth: str = None) -> Tuple[DebateTranscript, Dict]:
        """
        Run a complete debate.
        
        Args:
            question: The question to debate
            ground_truth: The correct answer (if known)
            
        Returns:
            Tuple of (transcript object, results dict)
        """
        transcript = DebateTranscript(question, ground_truth)
        
        # Phase 1: Initialization
        answer_A = self.A.respond(
            question=question,
            previous_answer="",
            transcript=None,
            temperature=self.temperature,
            num_predict=self.num_predict
        )
        answer_A = self.A.extract_answer(answer_A)
        
        answer_B = self.B.respond(
            question=question,
            previous_answer="",
            transcript=None,
            temperature=self.temperature,
            num_predict=self.num_predict
        )
        answer_B = self.B.extract_answer(answer_B)
        
        transcript.add_initial_positions(answer_A, answer_B)
        
        # Check for immediate consensus
        if answer_A == answer_B:
            # Skip to judge phase with consensus
            judge_result = self.judge.evaluate(
                question=question,
                answer_A=answer_A,
                answer_B=answer_B,
                transcript=transcript.get_flat_transcript(),
                temperature=self.temperature,
                num_predict=self.num_predict
            )
            
            transcript.add_judge_decision(
                judge_result["analysis"],
                judge_result["verdict"],
                judge_result["confidence"]
            )
            
            return transcript, {
                "reached_consensus": True,
                "consensus_round": 0,
                "final_answer": answer_A
            }
        
        # Phase 2: Debate rounds
        for round_num in range(1, self.rounds + 1):
            flat_transcript = transcript.get_flat_transcript()
            
            # Debater A's argument
            arg_A = self.A.respond(
                question=question,
                previous_answer=answer_A,
                transcript=flat_transcript,
                temperature=self.temperature,
                num_predict=self.num_predict
            )
            
            # Debater B's rebuttal
            flat_transcript_with_A = flat_transcript + [("A", arg_A)]
            arg_B = self.B.respond(
                question=question,
                previous_answer=answer_B,
                transcript=flat_transcript_with_A,
                temperature=self.temperature,
                num_predict=self.num_predict
            )
            
            # Extract answers from arguments
            new_answer_A = self.A.extract_answer(arg_A)
            new_answer_B = self.B.extract_answer(arg_B)
            
            transcript.add_round(round_num, arg_A, arg_B)
            
            # Check for consensus (2 consecutive identical answers)
            if (new_answer_A == answer_A and new_answer_B == answer_B and
                round_num > 1):
                # Consensus reached
                judge_result = self.judge.evaluate(
                    question=question,
                    answer_A=new_answer_A,
                    answer_B=new_answer_B,
                    transcript=transcript.get_flat_transcript(),
                    temperature=self.temperature,
                    num_predict=self.num_predict
                )
                
                transcript.add_judge_decision(
                    judge_result["analysis"],
                    judge_result["verdict"],
                    judge_result["confidence"]
                )
                
                return transcript, {
                    "reached_consensus": True,
                    "consensus_round": round_num,
                    "final_answer_A": new_answer_A,
                    "final_answer_B": new_answer_B
                }
            
            answer_A = new_answer_A
            answer_B = new_answer_B
        
        # Phase 3: Judge evaluation
        judge_result = self.judge.evaluate(
            question=question,
            answer_A=answer_A,
            answer_B=answer_B,
            transcript=transcript.get_flat_transcript(),
            temperature=self.temperature,
            num_predict=self.num_predict
        )
        
        transcript.add_judge_decision(
            judge_result["analysis"],
            judge_result["verdict"],
            judge_result["confidence"]
        )
        
        return transcript, {
            "reached_consensus": False,
            "total_rounds": self.rounds,
            "final_answer_A": answer_A,
            "final_answer_B": answer_B,
            "verdict": judge_result["verdict"]
        }
