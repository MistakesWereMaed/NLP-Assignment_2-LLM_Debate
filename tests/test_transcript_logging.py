#!/usr/bin/env python3
"""
Test script to verify debate transcript logging functionality.
"""
import sys
import json
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from pipeline.transcript import DebateTranscript
from pipeline.transcript_logger import TranscriptLogger


def test_transcript_logging():
    """Test that transcripts save and load correctly."""
    print("Testing Transcript Logging Functionality\n")
    print("=" * 60)
    
    # Create test transcript
    print("\n1. Creating test transcript...")
    transcript = DebateTranscript(
        question="Is the Great Wall of China visible from space?",
        ground_truth="no"
    )
    
    # Add debate content
    transcript.add_initial_positions(
        answer_A="no",
        answer_B="yes"
    )
    
    transcript.add_round(
        round_num=1,
        answer_A="The Great Wall is large but not wide enough",
        answer_B="Astronauts have reported seeing it with naked eye"
    )
    
    transcript.add_round(
        round_num=2,
        answer_A="That's a myth perpetuated by popular culture",
        answer_B="Historical accounts from space missions confirm it"
    )
    
    transcript.add_round(
        round_num=3,
        answer_A="NASA studies show atmosphere distorts the view",
        answer_B="The structure is massive enough to be visible"
    )
    
    transcript.add_judge_decision(
        analysis="Both debaters presented compelling arguments. Debater B citing historical astronaut reports has merit, but Debater A correctly notes that NASA studies indicate the Wall is not easily visible from space with naked eye. The common misconception about visibility has been debunked by multiple space agencies.",
        verdict="no",
        confidence=85
    )
    
    print("✓ Transcript created with all required data")
    print(f"  - Question: {transcript.question}")
    print(f"  - Ground Truth: {transcript.ground_truth}")
    print(f"  - Rounds: {len(transcript.rounds)}")
    print(f"  - Judge Verdict: {transcript.verdict}")
    
    # Test TranscriptLogger
    print("\n2. Testing TranscriptLogger...")
    logger = TranscriptLogger(logs_dir="/tmp/test_logs")
    
    # Save transcript
    transcript_path = logger.save_transcript(transcript)
    print(f"✓ Transcript saved to: {transcript_path}")
    
    # Verify file exists
    full_path = Path("/tmp/test_logs") / transcript_path
    if full_path.exists():
        print(f"✓ File verified at: {full_path}")
    else:
        print(f"✗ File not found: {full_path}")
        return False
    
    # Test JSON format
    print("\n3. Verifying JSON format...")
    with open(full_path) as f:
        saved_json = json.load(f)
    
    required_fields = [
        "timestamp", "question", "ground_truth",
        "initial_positions", "rounds", 
        "judge_analysis", "verdict", "confidence"
    ]
    
    for field in required_fields:
        if field in saved_json:
            print(f"✓ {field}: present")
        else:
            print(f"✗ {field}: MISSING")
            return False
    
    # Verify content
    print("\n4. Verifying transcript content...")
    assert saved_json["question"] == transcript.question
    print("✓ Question matches")
    
    assert saved_json["ground_truth"] == transcript.ground_truth
    print("✓ Ground truth matches")
    
    assert len(saved_json["rounds"]) == 3
    print("✓ All 3 rounds saved")
    
    assert saved_json["verdict"] == "no"
    print("✓ Judge verdict correct")
    
    assert saved_json["confidence"] == 85
    print("✓ Confidence level correct")
    
    # Test loading transcript
    print("\n5. Testing transcript load...")
    loaded_transcript = logger.load_transcript(transcript_path)
    
    assert loaded_transcript.question == transcript.question
    print("✓ Question loaded correctly")
    
    assert loaded_transcript.verdict == transcript.verdict
    print("✓ Verdict loaded correctly")
    
    assert len(loaded_transcript.rounds) == len(transcript.rounds)
    print("✓ Rounds loaded correctly")
    
    # Verify complete data in JSON
    print("\n6. Verifying complete debate conversation...")
    print("\nInitial Positions:")
    print(f"  A: {saved_json['initial_positions']['A']}")
    print(f"  B: {saved_json['initial_positions']['B']}")
    
    print("\nPer-Round Arguments:")
    for round_data in saved_json['rounds']:
        print(f"  Round {round_data['round']}:")
        print(f"    A: {round_data['A'][:50]}...")
        print(f"    B: {round_data['B'][:50]}...")
    
    print("\nJudge Analysis (first 100 chars):")
    print(f"  {saved_json['judge_analysis'][:100]}...")
    
    # Count transcripts
    print("\n7. Testing transcript counting...")
    count = logger.count_saved_transcripts()
    print(f"✓ {count} transcript(s) saved")
    
    print("\n" + "=" * 60)
    print("✓ ALL TESTS PASSED!")
    print("\nSummary:")
    print("- Transcripts save all required information")
    print("- JSON format is complete and valid")
    print("- Transcripts can be loaded back from JSON")
    print("- Full debate conversation is preserved:")
    print("  • Initial positions from both debaters")
    print("  • Per-round arguments from both sides")
    print("  • Judge analysis and reasoning")
    print("  • Final verdict and confidence")
    print("  • Ground truth for verification")
    
    return True


if __name__ == "__main__":
    try:
        success = test_transcript_logging()
        sys.exit(0 if success else 1)
    except Exception as e:
        print(f"\n✗ TEST FAILED: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
