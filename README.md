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

### Adaptation strategy for the current repository

Reuse the existing typed LangGraph state, Product/Support routing and evaluator correction pattern documented in the repository. Add Merchant processed product metadata, a versioned SKU/variant mapping and explicit compatibility facts; do not imply existing GraphRAG or live Google integrations.

Google integration references: [Google Ads reporting](https://developers.google.com/google-ads/api/docs/reporting/uireports) · [GA4 Data API](https://developers.google.com/analytics/devguides/reporting/data/v1) · [Merchant API](https://developers.google.com/merchant/api/guides/products/overview). These are proposed adapter contracts; live data access and field compatibility must be validated separately.

### 01. Product recommendation pipeline

![NovaCart-AIAssistant: Product recommendation pipeline](docs/graphics/google-ads/01-system-architecture.svg)

**Concept and architecture.** Resolve product intent before ranking; retain item IDs and retrieved facts for the evaluator.

**How to read it.** Read the ordered stages from left to right; preserve evidence and state. Components: Text request; Intent resolver; Catalog retrieval; Candidate ranking; Evaluated response.

**Step-by-step workflow:** Parse the shopping request and resolve exact product intent. Retrieve catalog candidates, rank them, attach evidence IDs and pass proposed response to evaluator before synthesis.

**How to adapt the current repository:** Reuse current product retrieval and typed state; add canonical merchant product identity and source revision fields in retrieval outputs.

**Outputs, failure handling and validation:** Test ambiguous request, missing catalog item and unsupported recommendation; final response must preserve product IDs and evidence.

### 02. Compatibility relationship map

![NovaCart-AIAssistant: Compatibility relationship map](docs/graphics/google-ads/02-knowledge-graph.svg)

**Concept and architecture.** A proposed compatibility graph requires explicit product-to-accessory facts, not semantic similarity alone.

**How to read it.** Nodes are domain components; arrows identify proposed dependencies or feedback. Components: Candidate product; Variant; Accessory; Specification; Merchant listing; Support policy.

**Step-by-step workflow:** Create explicit relationships between product, variant, accessory, specification and listing. Resolve candidate via retrieval then traverse a verified compatibility path.

**How to adapt the current repository:** Add proposed graph projection beside current catalog RAG, with typed edges for mount/connector/specification rather than treating similarity as compatibility.

**Outputs, failure handling and validation:** Reject unknown variant and incompatible accessory; test exact compatibility paths and evidence absence.

### 03. Evaluator correction loop

![NovaCart-AIAssistant: Evaluator correction loop](docs/graphics/google-ads/03-agent-workflow.svg)

**Concept and architecture.** The evaluator requests correction only within a fixed attempt budget; unsupported claims are removed.

**How to read it.** Nodes are domain components; arrows identify proposed dependencies or feedback. Components: Supervisor; Product specialist; Support specialist; Evaluator; Bounded correction; Final response.

**Step-by-step workflow:** Supervisor routes Product/Support tasks, joins required results, evaluates answer and either accepts or requests bounded correction. On exhaustion, return supported subset or abstain.

**How to adapt the current repository:** Reuse existing evaluator routing/state reducer and scripted tests. Extend evaluator output with structured missing facts and source references for Merchant-derived data.

**Outputs, failure handling and validation:** Test repeated rejection, unsupported claims and no infinite loop; corrections must retrieve facts rather than manufacture them.

### 04. Merchant product identity mapping

![NovaCart-AIAssistant: Merchant product identity mapping](docs/graphics/google-ads/04-data-pipeline.svg)

**Concept and architecture.** Distinguish item groups from purchasable variants; retain currency, region and data timestamps.

**How to read it.** Sources are separated from mapping and analysis outputs. Components: Merchant item ID; Store SKU; Variant ID; Canonical mapping; Product evidence; Retrieval index.

**Step-by-step workflow:** Read merchant account and product identity plus variant/store SKU. Map explicit IDs, feed language/label, availability, currency and version before indexing.

**How to adapt the current repository:** Add Merchant API read-only ingestion adapter and mapping table in catalog layer. Treat processed product status separately from internal inventory.

**Outputs, failure handling and validation:** Reject collisions and inconsistent variants; reconcile authoritative price/stock with retailer before transaction-like action.

### 05. Candidate evidence matrix

![NovaCart-AIAssistant: Candidate evidence matrix](docs/graphics/google-ads/05-governance.svg)

**Concept and architecture.** A candidate must pass independent factual checks; rank does not certify compatibility.

**How to read it.** Compare separate evaluation or decision dimensions; cells are not measurements. Components: Compatibility fact; Stock status; Price source; Policy eligibility; Ranking rationale; Unknown attributes.

**Step-by-step workflow:** For each candidate verify compatibility fact, inventory timestamp, price source, support policy and ranking rationale independently. Mark fields unknown rather than filling guesses.

**How to adapt the current repository:** Extend evaluator schema with per-claim evidence and field freshness; product retrieval rank remains only a relevance signal.

**Outputs, failure handling and validation:** Test missing policy, stale stock and contradictory specification; require supported facts before recommendation.

### 06. Catalog freshness lifecycle

![NovaCart-AIAssistant: Catalog freshness lifecycle](docs/graphics/google-ads/06-evaluation.svg)

**Concept and architecture.** Use versioned snapshots and invalidate stale availability instead of making purchase claims.

**How to read it.** Read the ordered stages from left to right; preserve evidence and state. Components: Feed import; Schema validation; Inventory refresh; Index promotion; Stale entry expiry.

**Step-by-step workflow:** Stage feed revision, validate schemas and uniqueness, reconcile inventory, build index, atomically promote version and expire old entries.

**How to adapt the current repository:** Reuse current catalog retrieval boundary; add snapshot versioning and rollback mechanism before live Merchant integration.

**Outputs, failure handling and validation:** Test incomplete import, duplicate update and stale data; do not publish new index until validated.

### 07. Product versus support routing

![NovaCart-AIAssistant: Product versus support routing](docs/graphics/google-ads/07-use-case.svg)

**Concept and architecture.** Separate commercial facts from return or warranty policy; synchronize outputs before synthesis.

**How to read it.** Branches are independent inputs or analyses that converge for a checked result. Components: Mixed request; Product evidence; Support policy evidence; Joined recommendation.

**Step-by-step workflow:** Route mixed product and warranty/returns queries to independent agents; join product facts and policy evidence before evaluator and final synthesis.

**How to adapt the current repository:** Reuse current Product/Support graph; ensure proposed Google catalog data does not replace support KB or authorization.

**Outputs, failure handling and validation:** Test slow branch, incompatible facts and policy uncertainty; no answer before all required branches complete.

### 08. Shopping campaign relationship

![NovaCart-AIAssistant: Shopping campaign relationship](docs/graphics/google-ads/08-cloud-deployment.svg)

**Concept and architecture.** Ads metadata is read-only context; product ranking is not a bidding or activation action.

**How to read it.** Nodes are domain components; arrows identify proposed dependencies or feedback. Components: Merchant listing; Shopping campaign; Product group; Store variant; Feed status.

**Step-by-step workflow:** Map a processed Merchant listing to store variant and permitted Ads Shopping metadata through explicit resource keys. Display association as context, not suitability signal.

**How to adapt the current repository:** Add separate read-only Ads metadata adapter; no ad mutation or bid execution in existing assistant.

**Outputs, failure handling and validation:** Test missing mapping, multiple accounts and region mismatch; do not assume all listed products are advertised.

### 09. Comparison example

![NovaCart-AIAssistant: Comparison example](docs/graphics/google-ads/09-domain-controls.svg)

**Concept and architecture.** A synthetic recommendation must identify which specification supports each compatibility claim.

**How to read it.** Read the ordered stages from left to right; preserve evidence and state. Components: Compare two laptops; Resolve SKU variants; Check compatible docks; Evaluate evidence; Return comparison.

**Step-by-step workflow:** Compare two synthetic laptop variants, resolve exact ports/specs, traverse dock compatibility facts, evaluate availability and policy, present supported comparison.

**How to adapt the current repository:** Reuse existing product specialist and evaluator loop; proposed graph adds deterministic compatibility evidence per candidate.

**Outputs, failure handling and validation:** Test near-identical model IDs and incompatible dock; ask for exact variant if unresolved.

### 10. Evaluation suite

![NovaCart-AIAssistant: Evaluation suite](docs/graphics/google-ads/10-domain-validation.svg)

**Concept and architecture.** Use labeled catalog fixtures and negative examples; no measured Google benchmark is claimed.

**How to read it.** Compare separate evaluation or decision dimensions; cells are not measurements. Components: Product recall; Compatibility precision; Correction budget; Policy grounding; Freshness refusal; Mixed intent join.

**Step-by-step workflow:** Create labeled retrieval, compatibility, policy and mixed-intent fixtures, script model/tool outputs, compare bounded evaluator transitions and refusal behavior.

**How to adapt the current repository:** Extend test_state.py/test_graph.py with mock Merchant data and explicit relationship evidence; no live API required.

**Outputs, failure handling and validation:** Measure product recall, compatibility precision, correction budget and policy grounding; no Google benchmark claimed.

