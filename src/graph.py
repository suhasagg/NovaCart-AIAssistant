"""
Build and compile the LangGraph StateGraph.

START → orchestrator ─┬─ product_agent ──→ synthesizer → evaluator → END
                      └─ support_agent ──↗                  │
        orchestrator ←────────── feedback / retry ──────────┘

Each agent is internally a subgraph with a model ⇄ tools loop.
"""

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from src.config import get_logger
from src.nodes import (
    orchestrator_node, product_agent, support_agent, synthesizer_node,
    evaluator_node,
)
from src.state import NovaCartState

logger = get_logger("graph")


def build_graph() -> StateGraph:
    """Create, wire, and compile the NovaCart multi-agent graph."""
    builder = StateGraph(NovaCartState)

    # ── Add nodes ────────────────────────────────────────
    builder.add_node("orchestrator", orchestrator_node)
    builder.add_node("product_agent", product_agent)
    builder.add_node("support_agent", support_agent)
    builder.add_node("synthesizer", synthesizer_node)
    builder.add_node("evaluator", evaluator_node)

    # ── Add edges ────────────────────────────────────────
    builder.add_edge(START, "orchestrator")
    builder.add_edge("synthesizer", "evaluator")
    # Evaluator returns Command(goto=orchestrator or END).
    # Do not add a static evaluator→END edge; it would run on retries too.

    # ── Compile with checkpointer ────────────────────────
    memory = MemorySaver()
    graph = builder.compile(checkpointer=memory)
    logger.info("Graph compiled  (with MemorySaver for conversation persistence)")
    return graph


# Module-level singleton
novacart_graph = build_graph()
