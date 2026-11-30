# NovaCart: code walkthrough

## 1. config.py
Loads environment variables, verifies the OpenAI API key and initializes the module-level `llm = ChatOpenAI(model="gpt-4o", temperature=0.3)` and embedding client. Every role uses that shared model through independent invocations. The clients are shared directly by the graph nodes.

## 2. data.py
Eight synthetic products, four orders and shipping/escalation policies. The `ESCALATION_QUEUE` is a mutable in-memory list, not a real ticket service. Prices and dates are demo values.

## 3. rag.py
`_build_documents()` converts catalog records to LangChain `Document` objects. `Chroma.from_documents()` embeds and indexes the catalog. The product vector store remains a module-level singleton; tool calls perform similarity search. Top-k retrieval does not guarantee exact price/category filtering.

## 4. tools.py
The application exposes three `@tool` functions. `search_product_catalog(query)` retrieves three documents, `get_order_status(identifier)` looks up synthetic records by email or order ID, and `escalate_to_human(...)` creates a demo ticket. The tools avoid returning customer names/emails unnecessarily and prevent duplicate open tickets for an exact order/issue pair. No real email is sent. Lookup is not authenticated.

## 5. state.py — new evaluation fields
`AgentTask` and `ClassificationResult` define the structured routing contract. `EvaluationResult` adds relevance, completeness, groundedness, `failed_agents` and `feedback`; `Field(ge=0, le=10)` validates score ranges, and `Literal` restricts valid agent names. `passed()` applies a deterministic threshold of 8 in each dimension and rejects any failed agent. This policy is illustrative and should be calibrated.

`NovaCartState` is a `TypedDict` containing `evaluation_round`, `max_rounds`, `evaluation_feedback`, `required_agents`, `failed_agents`, `evaluation_status` and `evaluation`. `Annotated[..., operator.add]` accumulates messages. The result reducer maps by `source` and replaces a worker's previous result on retry; the empty list resets state on new turns. `WorkerInput` adds feedback and prior user clarifications.

## 6. nodes.py — graph nodes and evaluator

### Product subgraph
`product_llm = llm.bind_tools(product_tools)` gives the model tool definitions, not execution. `product_model()` calls the LLM. `should_continue()` routes to the tools node if `AIMessage.tool_calls` exists. `product_tools()` executes each request and returns a `ToolMessage` correlated using `tool_call_id`. `pb.add_edge("tools", "model")` creates a native iterative loop. `pb.compile()` produces the independently executable subgraph.

### Support subgraph
Same model–tool loop, with `sales_tools`. The clarification interrupt runs in a dedicated `clarify` node so resuming does not regenerate the question. `support_should_continue()` routes to clarification for a question with no previous tool observations. This heuristic is not a general intent classifier and may need tuning. The global recursion limit provides a backstop.

### Orchestrator (supervisor)
The classifier `llm.with_structured_output(ClassificationResult)` returns tasks for product and support agents. On retry, the prompt receives failed agent names, previous results and evaluator feedback. Python selects only the failed agents and ensures a task exists for each; any newly identified missing agent is included. Successful findings remain in parent state. `Send(agent, payload)` fans out the selected tasks independently; `Command(update=..., goto=targets)` updates the parent state and schedules the parallel workers. If no failed specialist exists, the supervisor sends execution directly to synthesis.

### Product and support parent nodes
`product_subgraph.invoke(...)` and `support_subgraph.invoke(...)` implement the parent/child graph pattern. Each worker builds a fresh child message list from role instructions, user history and the task. On retries it includes evaluator feedback. `collect_evidence()` correlates tool call IDs to tool outputs. Both workers return `Command(update={"agent_results": [...]}, goto="synthesizer")`. Only the reducer-managed results field is updated in parallel; other parent state is controlled by single nodes.

### Synthesizer
Single-agent responses pass through on the first round; multi-agent responses are merged by the LLM. On retries it consumes feedback and raw observations, including when the error is synthesis-only. The candidate is held in `final_answer` but is not presented before evaluation finishes.

### Evaluator
`llm.with_structured_output(EvaluationResult)` produces a typed report from a separate invocation using the evaluator's role prompt. It receives the original query, conversation, specialist outputs, tool observations, user clarifications and policies. A conventional Python check detects absent required workers. The threshold policy accepts the result or rejects it.

```python
if report.passed():
    return Command(update={...}, goto=END)
if round_number < max_rounds and results:
    return Command(update={...}, goto="orchestrator")
return Command(update={...}, goto=END)  # safe fallback replaces draft
```

The `...` above denotes omitted update details; refer to the full runnable source. Failed agents and feedback are written into parent state before dispatching to the supervisor. The evaluator is not a proof of factual correctness; arbitrary free-text claims still depend on the LLM judge. It cannot reverse a previously executed side effect. The retry logic refuses to redispatch support once a recorded escalation was attempted.

## 7. graph.py
The parent `StateGraph` registers the supervisor, specialist agents, synthesizer and evaluator as nodes and exposes a module-level compiled singleton. The synthesizer routes to the evaluator. The evaluator returns `Command` for either supervisor or END, so no static edge is needed. `MemorySaver()` maintains graph state across invocations and HITL interrupts.

## 8. main.py
`NovaCartAssistant` wraps text/voice loops and thread IDs. Each new user query resets evaluation state and retry budget, but retains the conversation thread. `Command(resume=user_answer)` resumes clarification interrupts. `--max-rounds` controls bounded supervisor retries. Terminal evaluator updates append the assistant message and user clarifications to conversation history. No failed draft is spoken or printed as a final answer.

## 9. voice.py
`VoiceRecorder` records audio, converts it to WAV and calls Whisper. `VoiceSpeaker` calls OpenAI TTS, saves an MP3 and plays it. The evaluator is in the graph, so voice and text share the same quality gate.

## 10. Tests and extension points
Core tests cover score ranges, agent-name validation, thresholds, result replacement, accumulation and reset. Native integration tests use mock model and tool objects to exercise targeted replanning and fallback. The model/tool subgraphs and parallel scheduling are tested only when the actual dependencies are installed. A real deployment should add a deterministic structured claim validator, proper authorization, durable idempotency, calibrated offline evals and tracing. These are future extensions beyond the current teaching implementation.
