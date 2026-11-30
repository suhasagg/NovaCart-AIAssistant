"""
NovaCart Multi-Agent Voice System — main entry point.

Usage:
    uv run python -m src.main                # interactive text mode (default)
    uv run python -m src.main --voice        # interactive voice mode (needs mic)
    uv run python -m src.main --query "..."  # single text query
"""

from __future__ import annotations

import argparse
import uuid

from langgraph.types import Command
from langgraph.errors import GraphRecursionError
from langchain_core.messages import HumanMessage

from src.config import get_logger
from src.graph import novacart_graph

logger = get_logger("main")


class NovaCartAssistant:
    """Wraps the LangGraph multi-agent pipeline with optional voice I/O."""

    def __init__(self, voice: str = "nova", enable_voice: bool = False, max_rounds: int = 3):
        if not 1 <= max_rounds <= 5:
            raise ValueError("max_rounds must be between 1 and 5")
        self.enable_voice = enable_voice
        self.thread_id = uuid.uuid4().hex
        self.max_rounds = max_rounds

        if enable_voice:
            from src.voice import VoiceRecorder, VoiceSpeaker
            self.recorder = VoiceRecorder()
            self.speaker  = VoiceSpeaker(voice=voice, speed=1.1)
        else:
            self.recorder = None
            self.speaker  = None

        logger.info("Assistant ready  (voice=%s)", enable_voice)

    # ── core query (handles HITL interrupt/resume) ───────
    def query(self, text: str, input_fn=None) -> str:
        """Send a text query through the multi-agent graph and evaluator."""
        if input_fn is None:
            input_fn = lambda prompt: input(f"\n🔄 Agent asks: {prompt}\nYou: ").strip()

        config = {"configurable": {"thread_id": self.thread_id}, "recursion_limit": 80}

        # NEW: reset evaluation state per user request, not per supervisor round.
        initial = {"messages": [HumanMessage(content=text)], "user_query": text,
                   "evaluation_round": 0, "max_rounds": self.max_rounds,
                   "evaluation": None, "evaluation_feedback": "", "failed_agents": [],
                   "required_agents": [], "evaluation_status": "pending", "final_answer": ""}
        try:
            result = novacart_graph.invoke(initial, config)

            # Handle HITL: interrupt() surfaces questions in __interrupt__
            while result.get("__interrupt__"):
                question = result["__interrupt__"][0].value
                logger.info("HITL interrupt: %r", question)

                if self.enable_voice and self.speaker and self.recorder:
                    self.speaker.speak(question)
                    _, user_answer = self.recorder.record_and_transcribe(duration=5)
                    if not user_answer:
                        user_answer = "I don't have that information"
                else:
                    user_answer = input_fn(question)

                result = novacart_graph.invoke(Command(resume=user_answer), config)
        except GraphRecursionError:
            # Discard this incomplete graph thread; don't continue from a failed checkpoint.
            self.thread_id = uuid.uuid4().hex
            return "Sorry, I reached the processing limit. Please try again."

        answer = result.get("final_answer", "")
        if result.get("evaluation_status") not in ("accepted", "fallback") or not answer:
            answer = "Sorry, I couldn't verify that answer. Please try again."
        return answer

    # ── interactive loops ────────────────────────────────────────
    def text_loop(self) -> None:
        """REPL-style text interaction."""
        print("\n🛒  NovaCart Assistant  (type 'quit' to exit)\n")
        while True:
            try:
                user_input = input("You: ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not user_input or user_input.lower() in ("quit", "exit", "bye"):
                print("Goodbye!")
                break
            answer = self.query(user_input)
            print(f"\nAssistant: {answer}\n")

    def voice_loop(self, max_turns: int = 10) -> None:
        """Microphone-based conversation loop."""
        if not self.recorder or not self.speaker:
            logger.error("Voice components not initialised")
            return

        welcome = "Hello! I'm your NovaCart assistant. How can I help you today?"
        self.speaker.speak(welcome)

        for turn in range(1, max_turns + 1):
            logger.info("--- voice turn %d / %d ---", turn, max_turns)
            _, transcript = self.recorder.record_and_transcribe(duration=5)
            if not transcript:
                self.speaker.speak("I didn't catch that. Could you repeat?")
                continue
            if transcript.lower().strip() in ("goodbye", "bye", "quit", "exit", "thank you"):
                self.speaker.speak("Goodbye! Have a great day.")
                break
            print(f"\nYou: {transcript}")
            answer = self.query(transcript)
            print(f"Assistant: {answer}\n")
            self.speaker.speak(answer)


# ── CLI ──────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="NovaCart Multi-Agent Voice System")
    parser.add_argument("--voice", action="store_true", help="Use microphone input + TTS output")
    parser.add_argument("--query", type=str, help="Run a single text query and exit")
    parser.add_argument("--max-rounds", type=int, choices=range(1, 6), default=3, help="Maximum supervisor rounds")
    args = parser.parse_args()

    assistant = NovaCartAssistant(enable_voice=args.voice, max_rounds=args.max_rounds)
    if args.query:
        print(assistant.query(args.query))
    elif args.voice:
        assistant.voice_loop()
    else:
        assistant.text_loop()


if __name__ == "__main__":
    main()
