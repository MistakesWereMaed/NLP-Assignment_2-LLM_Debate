"""
Transcript logger: Saves debate transcripts to JSON files.
"""
import json
import hashlib
from pathlib import Path
from typing import Optional
from .transcript import DebateTranscript


class TranscriptLogger:
    """Manages saving debate transcripts to JSON files."""
    
    def __init__(self, logs_dir: str = "logs", create_subdirs: bool = True):
        """
        Initialize transcript logger.
        
        Args:
            logs_dir: Base directory for logs
            create_subdirs: Whether to organize transcripts in subdirectories
        """
        self.logs_dir = Path(logs_dir)
        self.create_subdirs = create_subdirs
        
        # Create base logs directory
        self.logs_dir.mkdir(exist_ok=True)
        
        # Create debates subdirectory
        self.debates_dir = self.logs_dir / "debates"
        self.debates_dir.mkdir(exist_ok=True)
        
        # Counter for unnamed debates
        self.debate_count = 0
    
    def save_transcript(self, transcript: DebateTranscript, 
                       filename: Optional[str] = None) -> str:
        """
        Save a debate transcript to JSON file.
        
        Args:
            transcript: DebateTranscript object to save
            filename: Optional custom filename (without .json extension).
                     If not provided, uses hash-based naming.
        
        Returns:
            Path to saved transcript file (relative to logs_dir)
        """
        if filename is None:
            # Generate filename from question hash for consistency
            question_hash = hashlib.md5(
                transcript.question.encode()
            ).hexdigest()[:8]
            filename = f"debate_{self.debate_count:05d}_{question_hash}"
            self.debate_count += 1
        
        # Ensure filename doesn't have extension yet
        if filename.endswith('.json'):
            filename = filename[:-5]
        
        # Save to debates subdirectory
        filepath = self.debates_dir / f"{filename}.json"
        
        # Write transcript JSON
        with open(filepath, 'w') as f:
            f.write(transcript.to_json())
        
        # Return relative path from logs_dir
        return f"debates/{filename}.json"
    
    def load_transcript(self, filepath: str) -> DebateTranscript:
        """
        Load a debate transcript from JSON file.
        
        Args:
            filepath: Path to transcript file (relative to logs_dir)
        
        Returns:
            DebateTranscript object
        """
        full_path = self.logs_dir / filepath
        
        with open(full_path, 'r') as f:
            data = json.load(f)
        
        # Reconstruct transcript object
        transcript = DebateTranscript(
            question=data['question'],
            ground_truth=data.get('ground_truth')
        )
        
        if data.get('initial_positions'):
            transcript.initial_positions = data['initial_positions']
        
        if data.get('rounds'):
            transcript.rounds = data['rounds']
        
        if data.get('judge_analysis'):
            transcript.judge_analysis = data['judge_analysis']
            transcript.verdict = data.get('verdict')
            transcript.confidence = data.get('confidence')
        
        transcript.timestamp = data.get('timestamp', transcript.timestamp)
        
        return transcript
    
    def get_transcripts_dir(self) -> Path:
        """Get path to debates directory."""
        return self.debates_dir
    
    def count_saved_transcripts(self) -> int:
        """Count number of saved transcripts."""
        return len(list(self.debates_dir.glob("debate_*.json")))
