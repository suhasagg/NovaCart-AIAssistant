"""
LangGraph state definitions.

NovaCartState        – main graph state shared by all nodes.
WorkerInput          – payload sent to agent workers via Send().
AgentTask            – structured routing output from orchestrator.
ClassificationResult – orchestrator's full decision.
EvaluationResult     – evaluator's quality report.
"""
from __future__ import annotations

import operator
from typing import Annotated, List, Literal, TypedDict

from langchain_core.messages import AnyMessage
from pydantic import BaseModel, Field

AgentName = Literal["product_agent", "support_agent"]


def agent_results_reducer(current: list[dict], update: list[dict]) -> list[dict]:
    """Empty list resets state; a retry replaces only its own agent result."""
    if not update:
        return []
    by_source = {r["source"]: r for r in current}
    by_source.update({r["source"]: r for r in update})
    return list(by_source.values())


class AgentTask(BaseModel):
    """A single task assigned to a specialist agent."""
    agent: AgentName = Field(description="Which agent handles this task")
    task_description: str = Field(description="What the agent should do")


class ClassificationResult(BaseModel):
    """Orchestrator's routing decision."""
    tasks: List[AgentTask] = Field(description="Tasks to dispatch")
    requires_synthesis: bool = Field(description="True when multiple agents must have their results merged")
    reasoning: str = Field(description="Brief explanation of routing decision")


# NEW: structured LLM-as-a-judge output
class EvaluationResult(BaseModel):
    """Quality scores and actionable feedback for the orchestrator."""
    relevance: int = Field(ge=0, le=10)
    completeness: int = Field(ge=0, le=10)
    groundedness: int = Field(ge=0, le=10)
    failed_agents: list[AgentName] = Field(description="Agents requiring fresh execution; empty for synthesis-only defects")
    feedback: str = Field(description="Specific instructions for correction")

    def passed(self) -> bool:
        """Python, not the judge, makes the final threshold decision."""
        return not self.failed_agents and min(self.relevance, self.completeness, self.groundedness) >= 8


class NovaCartState(TypedDict):
    """Top-level state that flows through the entire graph."""
    messages: Annotated[list[AnyMessage], operator.add]
    user_query: str
    tasks: list[AgentTask]
    requires_synthesis: bool
    agent_results: Annotated[list[dict], agent_results_reducer]
    final_answer: str
    # NEW: supervisor–evaluator feedback loop
    required_agents: list[AgentName]
    evaluation_round: int
    max_rounds: int
    evaluation: dict | None
    evaluation_feedback: str
    failed_agents: list[AgentName]
    evaluation_status: Literal["pending", "accepted", "retry", "fallback"]


class WorkerInput(TypedDict):
    """Flat payload delivered to an agent worker node via Send()."""
    messages: Annotated[list[AnyMessage], operator.add]
    user_query: str
    task_description: str
    evaluation_feedback: str
    prior_clarifications: list[str]
