"""
Streamlit UI for LLM Debate System.
"""
import streamlit as st
import json
from pathlib import Path
import sys

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from agents.debater import Debater
from agents.judge import Judge
from pipeline.debate_orchestrator import DebateOrchestrator
from pipeline.transcript import DebateTranscript


def load_prompts():
    """Load prompt templates."""
    prompts_dir = Path(__file__).parent.parent / "prompts"
    
    with open(prompts_dir / "debater_A.txt") as f:
        debater_A_prompt = f.read()
    
    with open(prompts_dir / "debater_B.txt") as f:
        debater_B_prompt = f.read()
    
    with open(prompts_dir / "judge.txt") as f:
        judge_prompt = f.read()
    
    return debater_A_prompt, debater_B_prompt, judge_prompt


def main():
    """Main Streamlit app."""
    st.set_page_config(page_title="LLM Debate Panel", layout="wide")
    st.title("🎭 LLM Debate Panel")
    
    # Sidebar configuration
    st.sidebar.header("Configuration")
    model_name = st.sidebar.selectbox(
        "Model",
        ["mistral", "mixtral", "llama3"]
    )
    temperature = st.sidebar.slider("Temperature", 0.0, 1.0, 0.7)
    num_rounds = st.sidebar.slider("Debate Rounds", 1, 10, 3)
    max_tokens = st.sidebar.number_input("Max Tokens", 100, 2000, 512)
    
    st.sidebar.markdown("---")
    st.sidebar.markdown("### About")
    st.sidebar.markdown(
        "This system runs structured debates between two LLM agents "
        "and has a judge evaluate the arguments."
    )
    
    # Main interface
    col1, col2 = st.columns([2, 1])
    
    with col1:
        question = st.text_area(
            "Enter a question to debate:",
            height=100,
            placeholder="e.g., Is climate change primarily caused by human activities?"
        )
    
    with col2:
        show_example = st.button("📋 Show Example")
        if show_example:
            st.info(
                "Example: Is the moon made of rock?\n\n"
                "This will start a debate between two AI debaters "
                "and have a judge determine the strongest arguments."
            )
    
    # Run debate button
    if st.button("▶️ Run Debate", type="primary", use_container_width=True):
        if not question.strip():
            st.error("Please enter a question!")
        else:
            st.info("Loading models and initializing debate...", icon="⏳")
            
            try:
                # Load prompts
                debater_A_prompt, debater_B_prompt, judge_prompt = load_prompts()
                
                # Initialize agents
                debater_A = Debater(model_name, debater_A_prompt, "A")
                debater_B = Debater(model_name, debater_B_prompt, "B")
                judge = Judge(model_name, judge_prompt)
                
                # Create orchestrator
                orchestrator = DebateOrchestrator(
                    debater_A, debater_B, judge,
                    rounds=num_rounds,
                    temperature=temperature,
                    num_predict=max_tokens
                )
                
                # Run debate
                with st.spinner("Debaters are arguing..."):
                    transcript, results = orchestrator.run_debate(question)
                
                # Display results
                st.success("Debate completed!")
                
                # Display initial positions
                st.subheader("📍 Initial Positions")
                col1, col2 = st.columns(2)
                with col1:
                    st.markdown(f"**Debater A:** {transcript.initial_positions.get('A', 'N/A')}")
                with col2:
                    st.markdown(f"**Debater B:** {transcript.initial_positions.get('B', 'N/A')}")
                
                # Display debate rounds
                if transcript.rounds:
                    st.subheader("🔄 Debate Rounds")
                    for i, round_data in enumerate(transcript.rounds, 1):
                        with st.expander(f"Round {i}"):
                            st.markdown("**Debater A:**")
                            st.write(round_data["A"])
                            st.markdown("**Debater B:**")
                            st.write(round_data["B"])
                
                # Display judge verdict
                st.subheader("⚖️ Judge's Verdict")
                col1, col2, col3 = st.columns([2, 1, 1])
                
                with col1:
                    st.markdown("**Analysis:**")
                    st.write(transcript.judge_analysis)
                
                with col2:
                    st.metric("Verdict", transcript.verdict or "N/A")
                
                with col3:
                    st.metric("Confidence", f"{transcript.confidence}/5" if transcript.confidence else "N/A")
                
                # Save transcript
                st.subheader("💾 Save Transcript")
                transcript_json = transcript.to_json()
                st.download_button(
                    label="Download Transcript (JSON)",
                    data=transcript_json,
                    file_name="debate_transcript.json",
                    mime="application/json"
                )
                
                # Show raw transcript if requested
                if st.checkbox("Show Raw Transcript"):
                    st.json(json.loads(transcript_json))
                
            except Exception as e:
                st.error(f"Error running debate: {str(e)}")
                st.exception(e)


if __name__ == "__main__":
    main()
