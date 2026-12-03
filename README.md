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

## Meta / Facebook engineering — repository-specific visual gallery

**Meta catalog recommendation with evaluator corrections.** Reuse current typed LangGraph product/support routing, reducer and evaluator correction loop. Add approved Meta catalog metadata and explicit compatibility facts; do not claim existing GraphRAG.

Independent proposed adaptations; no live Meta integration, official affiliation, internal architecture or measured outcomes claimed. Validate API version, app review, permissions and platform terms before implementing.

### 01. Catalog discovery and ranking

![NovaCart-AIAssistant: Catalog discovery and ranking](docs/graphics/meta-facebook/01-catalog-discovery-and-ranking.svg)

**Concept and step-by-step workflow:** Resolve precise item family, retrieve versioned product candidates, attach source facts and evaluate unsupported claims before synthesis.

**Diagram reading guide:** Text shopping intent → Resolve item family → Retrieve catalog → Rank candidate → Evaluator review. Arrows indicate proposed processing or dependency relationships, not proof of causality.

**How to adapt the current repository:** Reuse product specialist and typed state; add catalog item and variant source keys.

**Expected outputs, failure handling and validation:** Unknown item or stale evidence yields clarification or refusal.

### 02. Product specification graph

![NovaCart-AIAssistant: Product specification graph](docs/graphics/meta-facebook/02-product-specification-graph.svg)

**Concept and step-by-step workflow:** Traverse explicit specification/compatibility relationships after candidate ranking, and separately retrieve warranty policy.

**Diagram reading guide:** Product candidate → Catalog item; Product candidate → Variant; Variant → Connector type; Connector type → Accessory; Product candidate → Warranty policy. Arrows indicate proposed processing or dependency relationships, not proof of causality.

**How to adapt the current repository:** Add proposed graph projection to existing catalog RAG; map Meta catalog identifiers to exact retailer variant.

**Expected outputs, failure handling and validation:** No compatibility inferred from embedding similarity; reject missing model.

### 03. Bounded evaluator feedback loop

![NovaCart-AIAssistant: Bounded evaluator feedback loop](docs/graphics/meta-facebook/03-bounded-evaluator-feedback-loop.svg)

**Concept and step-by-step workflow:** Join required outputs, check each claim, request missing evidence through bounded correction and finalize only supported answer.

**Diagram reading guide:** Supervisor → Product specialist; Supervisor → Support specialist; Product specialist → Evaluator; Support specialist → Evaluator; Evaluator → Correction task; Correction task → Supervisor; Evaluator → Final answer. Arrows indicate proposed processing or dependency relationships, not proof of causality.

**How to adapt the current repository:** Reuse existing evaluator loop and typed reducer; add catalog field-level evidence and attempt count.

**Expected outputs, failure handling and validation:** No infinite correction, invented stock or unsupported warranty; abstain when exhausted.

### 04. Catalog item versioning

![NovaCart-AIAssistant: Catalog item versioning](docs/graphics/meta-facebook/04-catalog-item-versioning.svg)

**Concept and step-by-step workflow:** Normalize item IDs and retailer SKU, compare changed variants, stage complete index and promote only after validation.

**Diagram reading guide:** Authorized catalog feed → Canonical retailer SKU → Validate variant → Index snapshot → Atomic promotion. Arrows indicate proposed processing or dependency relationships, not proof of causality.

**How to adapt the current repository:** Add read-only Meta catalog adapter and versioned index contract; store inventory remains independent.

**Expected outputs, failure handling and validation:** Reject duplicate or incomplete feed, stale price and inconsistent variants.

### 05. Mixed support query join

![NovaCart-AIAssistant: Mixed support query join](docs/graphics/meta-facebook/05-mixed-support-query-join.svg)

**Concept and step-by-step workflow:** Retrieve catalog and support facts independently, synchronize and evaluate each claim against appropriate source.

**Diagram reading guide:** Product and policy request → Catalog facts; Product and policy request → Support policy; Catalog facts → Joined evaluated response; Support policy → Joined evaluated response. Arrows indicate proposed processing or dependency relationships, not proof of causality.

**How to adapt the current repository:** Reuse Product/Support branches and synthesizer; do not use Meta product description as return-policy authority.

**Expected outputs, failure handling and validation:** Missing required evidence prevents full answer; test out-of-order branches.

### 06. Business commerce referral context

![NovaCart-AIAssistant: Business commerce referral context](docs/graphics/meta-facebook/06-business-commerce-referral-context.svg)

**Concept and step-by-step workflow:** Associate authorized referral context when supplied with catalog metadata; do not infer customer identity or rank suitability by advertising association.

**Diagram reading guide:** Catalog item → Business conversation reference; Catalog item → Ad creative reference; Catalog item → Store variant; Source permission → Business conversation reference. Arrows indicate proposed processing or dependency relationships, not proof of causality.

**How to adapt the current repository:** Add optional read-only context adapter; keep catalog ranking independent from referral and ad metadata.

**Expected outputs, failure handling and validation:** Missing context remains unknown; no deterministic attribution or automated targeting.

### 07. Two-product comparison

![NovaCart-AIAssistant: Two-product comparison](docs/graphics/meta-facebook/07-two-product-comparison.svg)

**Concept and step-by-step workflow:** Retrieve exact models, verify explicit compatibility and price/stock evidence, compare policy and produce a supported answer.

**Diagram reading guide:** Compare two laptops → Resolve exact variants → Verify port and dock → Check policy → Evaluated comparison. Arrows indicate proposed processing or dependency relationships, not proof of causality.

**How to adapt the current repository:** Reuse evaluator loop, add deterministic spec-edge checks and provenance to Product Agent output.

**Expected outputs, failure handling and validation:** If port/model ambiguous ask follow-up; no unsupported accessory recommendation.

### 08. Catalog evaluator test matrix

![NovaCart-AIAssistant: Catalog evaluator test matrix](docs/graphics/meta-facebook/08-catalog-evaluator-test-matrix.svg)

**Concept and step-by-step workflow:** Use labeled synthetic catalog items and scripted tool responses to validate correction and branch synchronization.

**Diagram reading guide:** Independent dimensions: Product recall; Variant precision; Compatibility evidence; Correction limit; Policy grounding; Freshness refusal. No measured values are implied.

**How to adapt the current repository:** Extend test_state.py/test_graph.py with mocked Meta catalog records and adversarial near-match variants.

**Expected outputs, failure handling and validation:** No live access, purchase or measured Meta commerce performance claimed.

Official references: [Meta developer docs](https://developers.facebook.com/docs/) · [Graph API](https://developers.facebook.com/docs/graph-api/overview/) · [WhatsApp Business Platform](https://developers.facebook.com/documentation/business-messaging/whatsapp/overview).

## Amazon / AWS engineering — repository-specific visual gallery

**Amazon catalog recommendation with bounded evaluator repair.** Reuse native model/tool subgraphs, Send, Command, ChromaDB, MemorySaver and evaluator feedback loop.

These are independent adaptation designs, not claims of internal Amazon architecture, live account access, deployment or measured outcomes. Verify service region, IAM, permissions, licensing and interface compatibility before implementation.

### 01. Catalog candidate selection

![NovaCart-AIAssistant: Catalog candidate selection](docs/graphics/amazon-aws/01-catalog-candidate-selection.svg)

**Concept and step-by-step workflow:** Resolve precise product family, retrieve catalog candidates, map authorized seller metadata to store variant and attach source IDs.

**Diagram reading guide:** Shopping intent → Exact variant resolution → Chroma retrieval → ASIN mapping → Ranked evidence. Arrows show the conceptual processing order; parallel branches, alternative paths and checks follow the workflow explanation.

**How to adapt the current repository:** Add approved SP-API Catalog Items adapter and optional Bedrock embeddings behind existing Chroma ingestion; preserve baseline.

**Expected outputs, failure handling and validation:** Unknown variant or stale mapping requires clarification; no proprietary ranking claim.

### 02. Evaluator correction cycle

![NovaCart-AIAssistant: Evaluator correction cycle](docs/graphics/amazon-aws/02-evaluator-correction-cycle.svg)

**Concept and step-by-step workflow:** Join required specialist outputs, validate each claim and request missing evidence via evaluator feedback. Stop on budget exhaustion.

**Diagram reading guide:** Orchestrator → Product and support agents → Synthesizer → Evaluator → Bounded correction task. Arrows show the conceptual processing order; parallel branches, alternative paths and checks follow the workflow explanation.

**How to adapt the current repository:** Reuse existing evaluator → orchestrator route and typed state; add per-field evidence for stock, fit, price and policy.

**Expected outputs, failure handling and validation:** No infinite correction or generated evidence; unsupported claims removed or abstained.

### 03. Native tool loop and guarded routing

![NovaCart-AIAssistant: Native tool loop and guarded routing](docs/graphics/amazon-aws/03-native-tool-loop-and-guarded-routing.svg)

**Concept and step-by-step workflow:** Execute native model-to-tool loop with validated tool schemas; tool output remains evidence and cannot grant authority.

**Diagram reading guide:** Specialist model → Typed tool request → Scope and schema gate → Catalog or policy read → Tool result. Arrows show the conceptual processing order; parallel branches, alternative paths and checks follow the workflow explanation.

**How to adapt the current repository:** Retain LangGraph tool subgraphs; optionally expose narrow catalog tools via AgentCore Gateway and use Bedrock model adapter.

**Expected outputs, failure handling and validation:** Unknown tool or scope denied before execution; test malicious tool result.

### 04. Order support interrupt

![NovaCart-AIAssistant: Order support interrupt](docs/graphics/amazon-aws/04-order-support-interrupt.svg)

**Concept and step-by-step workflow:** Pause when required order reference missing, resume same scoped thread after clarification and retrieve only permitted retailer order.

**Diagram reading guide:** Order question → Missing order reference → Interrupt and checkpoint → User provides details → Authorized support lookup. Arrows show the conceptual processing order; parallel branches, alternative paths and checks follow the workflow explanation.

**How to adapt the current repository:** Reuse support subgraph interrupt/Command resume; separate seller order access from personal buyer account access.

**Expected outputs, failure handling and validation:** Wrong user/order or stale checkpoint denied; no guessed order status.

### 05. Catalog version and stock boundary

![NovaCart-AIAssistant: Catalog version and stock boundary](docs/graphics/amazon-aws/05-catalog-version-and-stock-boundary.svg)

**Concept and step-by-step workflow:** Stage catalog updates, normalize variants and source timestamps, then refresh authoritative retailer availability before recommendation.

**Diagram reading guide:** Approved listing snapshot → Normalize SKU and marketplace → Validate index → Retrieve current store stock → Cited comparison. Arrows show the conceptual processing order; parallel branches, alternative paths and checks follow the workflow explanation.

**How to adapt the current repository:** Use Chroma snapshot/version contract and proposed seller catalog adapter; store inventory remains source of truth.

**Expected outputs, failure handling and validation:** Partial update, changed price or missing availability reported explicitly.

### 06. Correction-loop evaluation

![NovaCart-AIAssistant: Correction-loop evaluation](docs/graphics/amazon-aws/06-correction-loop-evaluation.svg)

**Concept and step-by-step workflow:** Test mixed requests and adversarial near-match variants; inspect actual correction count, citations and final answer.

**Diagram reading guide:** Labeled shopping case → Product evidence → Policy evidence → Evaluator transitions → Final supported answer. Arrows show the conceptual processing order; parallel branches, alternative paths and checks follow the workflow explanation.

**How to adapt the current repository:** Extend current graph/state tests with mock Amazon catalog, order-policy and model responses; compare baseline and candidate.

**Expected outputs, failure handling and validation:** No real purchase, platform access or measured Amazon commerce benchmark.

References: [Bedrock AgentCore](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/) · [Nova Act](https://docs.aws.amazon.com/nova-act/latest/userguide/what-is-nova-act.html) · [Selling Partner API](https://developer-docs.amazon.com/sp-api/docs/what-is-the-selling-partner-api).
