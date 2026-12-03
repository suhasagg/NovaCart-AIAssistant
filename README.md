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

## Google Ads engineering — repository-specific visual design gallery

Catalog recommendation and evaluator loop. Existing shopping assistant with product/support reasoning and evaluator-oriented design; proposed Merchant Center catalog graph is separate from current retrieval. The ten diagrams below are independent conceptual proposals; they do not claim Google integration, deployment, measured results or affiliation.

### 01. Product recommendation pipeline

![NovaCart-AIAssistant: Product recommendation pipeline](docs/graphics/google-ads/01-system-architecture.svg)

**Concept and architecture.** Resolve product intent before ranking; retain item IDs and retrieved facts for the evaluator.

**How to read it.** Read the ordered stages from left to right; preserve evidence and state. Components: Text request; Intent resolver; Catalog retrieval; Candidate ranking; Evaluated response.

### 02. Compatibility relationship map

![NovaCart-AIAssistant: Compatibility relationship map](docs/graphics/google-ads/02-knowledge-graph.svg)

**Concept and architecture.** A proposed compatibility graph requires explicit product-to-accessory facts, not semantic similarity alone.

**How to read it.** Nodes are domain components; arrows identify proposed dependencies or feedback. Components: Candidate product; Variant; Accessory; Specification; Merchant listing; Support policy.

### 03. Evaluator correction loop

![NovaCart-AIAssistant: Evaluator correction loop](docs/graphics/google-ads/03-agent-workflow.svg)

**Concept and architecture.** The evaluator requests correction only within a fixed attempt budget; unsupported claims are removed.

**How to read it.** Nodes are domain components; arrows identify proposed dependencies or feedback. Components: Supervisor; Product specialist; Support specialist; Evaluator; Bounded correction; Final response.

### 04. Merchant product identity mapping

![NovaCart-AIAssistant: Merchant product identity mapping](docs/graphics/google-ads/04-data-pipeline.svg)

**Concept and architecture.** Distinguish item groups from purchasable variants; retain currency, region and data timestamps.

**How to read it.** Sources are separated from mapping and analysis outputs. Components: Merchant item ID; Store SKU; Variant ID; Canonical mapping; Product evidence; Retrieval index.

### 05. Candidate evidence matrix

![NovaCart-AIAssistant: Candidate evidence matrix](docs/graphics/google-ads/05-governance.svg)

**Concept and architecture.** A candidate must pass independent factual checks; rank does not certify compatibility.

**How to read it.** Compare separate evaluation or decision dimensions; cells are not measurements. Components: Compatibility fact; Stock status; Price source; Policy eligibility; Ranking rationale; Unknown attributes.

### 06. Catalog freshness lifecycle

![NovaCart-AIAssistant: Catalog freshness lifecycle](docs/graphics/google-ads/06-evaluation.svg)

**Concept and architecture.** Use versioned snapshots and invalidate stale availability instead of making purchase claims.

**How to read it.** Read the ordered stages from left to right; preserve evidence and state. Components: Feed import; Schema validation; Inventory refresh; Index promotion; Stale entry expiry.

### 07. Product versus support routing

![NovaCart-AIAssistant: Product versus support routing](docs/graphics/google-ads/07-use-case.svg)

**Concept and architecture.** Separate commercial facts from return or warranty policy; synchronize outputs before synthesis.

**How to read it.** Branches are independent inputs or analyses that converge for a checked result. Components: Mixed request; Product evidence; Support policy evidence; Joined recommendation.

### 08. Shopping campaign relationship

![NovaCart-AIAssistant: Shopping campaign relationship](docs/graphics/google-ads/08-cloud-deployment.svg)

**Concept and architecture.** Ads metadata is read-only context; product ranking is not a bidding or activation action.

**How to read it.** Nodes are domain components; arrows identify proposed dependencies or feedback. Components: Merchant listing; Shopping campaign; Product group; Store variant; Feed status.

### 09. Comparison example

![NovaCart-AIAssistant: Comparison example](docs/graphics/google-ads/09-domain-controls.svg)

**Concept and architecture.** A synthetic recommendation must identify which specification supports each compatibility claim.

**How to read it.** Read the ordered stages from left to right; preserve evidence and state. Components: Compare two laptops; Resolve SKU variants; Check compatible docks; Evaluate evidence; Return comparison.

### 10. Evaluation suite

![NovaCart-AIAssistant: Evaluation suite](docs/graphics/google-ads/10-domain-validation.svg)

**Concept and architecture.** Use labeled catalog fixtures and negative examples; no measured Google benchmark is claimed.

**How to read it.** Compare separate evaluation or decision dimensions; cells are not measurements. Components: Product recall; Compatibility precision; Correction budget; Policy grounding; Freshness refusal; Mixed intent join.
