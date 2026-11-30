# 🛒 NovaCart — Multi-Agent Voice-Enabled Shopping Assistant

NovaCart is a **multi-agent voice-enabled shopping assistant** built with LangGraph. It combines product discovery, order support, parallel specialist execution and an **evaluator → orchestrator feedback loop**. Native model ⇄ tools subgraphs, `Send()`, `Command()`, ChromaDB RAG and `MemorySaver` support stateful, iterative execution.

![Architecture](architecture-diagram.svg)

```text
START → orchestrator ─┬─ product_agent ──→ synthesizer → evaluator → END
                      └─ support_agent ──↗                  │
          orchestrator ←──────── feedback / retry ───────────┘
```

The two specialist agents each execute a native LangGraph model ⇄ tools loop. The support subgraph can ask for missing information through `interrupt()` and resume using `Command(resume=...)`.

## Installation

Python 3.11+ and an OpenAI API key are required. Install with `uv sync` or:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# Edit .env and set OPENAI_API_KEY.
```

Text REPL:

```bash
python -m src.main
```

Single query (demo data):

```bash
python -m src.main --query "My order ORD102 is delayed. Recommend wireless earbuds under INR 5000" --max-rounds 3
```

Voice mode (microphone, speakers, PortAudio may be required):

```bash
python -m src.main --voice
```

## Project structure

```text
src/
├── __init__.py
├── config.py       # OpenAI clients and logger
├── data.py         # static catalog, order DB, policies
├── graph.py        # Parent graph; synthesizer now routes to evaluator
├── main.py         # CLI + per-turn evaluation reset
├── nodes.py        # agents + evaluator and retry-aware orchestrator
├── rag.py          # ChromaDB search with renamed collection
├── state.py        # schemas + EvaluationResult and retry state
├── tools.py        # three tools, demo escalation guard
└── voice.py        # Whisper and TTS implementation
```

## Evaluator design

`EvaluationResult` contains relevance, completeness, groundedness (each 0–10), failed agents and specific feedback. Python accepts only if all three scores are at least 8 and no failed agent remains. It also checks required specialist results exist. This is a pedagogical threshold, not a calibrated guarantee of accuracy. The judge compares the draft against tool observations, not just worker text. Numeric budget/price verification is semantic, not a separate deterministic claim validator.

The evaluator returns `Command(goto="orchestrator")` on failure while rounds remain. The orchestrator invokes its structured planner again, constrains the retry to the failed agents, and passes feedback into the worker prompt. A reducer replaces only rerun workers and keeps successful findings. If `failed_agents` is empty, retry synthesis without re-running workers. After the maximum rounds (default 3), replace rejected text with a safe fallback. Only terminal answers and user clarifications enter the parent message history.

### Illustrative mixed query

Round 1: product agent selects Usha fan; support returns ORD102 delayed. Judge rejects the irrelevant product. Round 2: supervisor reruns product only; support result is reused. A suitable response might mention boAt Airdopes 141 TWS (₹1,299 in demo catalog) and the delayed order. This is an example, not a measured live-model trace; a live model may succeed on the first round.

## Tests

```bash
pip install pytest
python -m pytest -q
```

`test_state.py` tests the real Pydantic schemas and reducer; it can run without LangChain using a stub for the imported message type. `test_graph.py` tests native LangGraph routing with scripted model/tool responses, without an API key, when LangGraph and LangChain are installed. No live API is used in these tests.

## Walkthrough and limitations

See [docs/WALKTHROUGH.md](docs/WALKTHROUGH.md) for a file-by-file explanation. This is a teaching application with synthetic data, unauthenticated order lookup, in-memory checkpoints/tickets, prompt-based tool policy and a fallible LLM evaluator. Do not connect it to real customer records without authentication and authorization. The evaluator cannot undo a tool action. Support retries are suppressed after a recorded escalation attempt; the demo ticket tool also reuses an exact open order/issue match. This is not durable transactional idempotency. The demo does not send actual escalation emails. Voice files are temporary and not automatically deleted by the application.

## Usage and redistribution

This educational package contains adapted third-party source code. No new license or ownership claim is made for that material. Verify the necessary permissions before public redistribution or commercial use.
