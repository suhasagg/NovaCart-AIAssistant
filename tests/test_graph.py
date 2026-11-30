"""Native LangGraph integration tests using scripted model responses and tools."""
import importlib
import logging
import sys
import types

import pytest

pytest.importorskip("langgraph")
pytest.importorskip("langchain_core")
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage


class FakeTool:
    def __init__(self, name):
        self.name = name
        self.calls = []

    def invoke(self, args):
        self.calls.append(args)
        if self.name == "search_product_catalog":
            return "boAt Airdopes ₹1299" if "earbuds" in args["query"] else "Usha fan ₹2700"
        return "Order ORD102: Delayed"


class FakeWorker:
    def __init__(self, domain):
        self.domain = domain

    def invoke(self, messages):
        last = messages[-1]
        if isinstance(last, ToolMessage):
            return AIMessage(content=last.content)
        if self.domain == "product":
            args = {"query": "earbuds" if "rerun product" in last.content.lower() else "fan"}
            name = "search_product_catalog"
        else:
            args = {"identifier": "ORD102"}
            name = "get_order_status"
        return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": "call_"+self.domain}])


class FakeLLM:
    def __init__(self, always_bad=False):
        self.always_bad = always_bad
        self.evaluations = 0

    def bind_tools(self, tools):
        return FakeWorker("product" if tools[0].name == "search_product_catalog" else "support")

    def with_structured_output(self, schema):
        def invoke(prompt):
            if schema.__name__ == "ClassificationResult":
                agents = ["product_agent"] if "REPLANNING ROUND" in prompt else ["product_agent", "support_agent"]
                return schema(tasks=[{"agent": a, "task_description": a} for a in agents], requires_synthesis=len(agents)>1, reasoning="scripted")
            self.evaluations += 1
            bad = self.always_bad or self.evaluations == 1
            return schema(relevance=2 if bad else 10, completeness=7 if bad else 10, groundedness=10, failed_agents=["product_agent"] if bad else [], feedback="rerun product" if bad else "good")
        return types.SimpleNamespace(invoke=invoke)

    def invoke(self, prompt):
        return AIMessage(content="boAt Airdopes ₹1299; order ORD102 delayed" if "boAt" in prompt else "Usha fan ₹2700; order ORD102 delayed")


@pytest.fixture
def graph_factory(monkeypatch):
    def build(always_bad=False):
        config = types.ModuleType("src.config")
        config.get_logger = logging.getLogger
        config.llm = FakeLLM(always_bad)
        tools = types.ModuleType("src.tools")
        for name in ("search_product_catalog", "get_order_status", "escalate_to_human"):
            setattr(tools, name, FakeTool(name))
        for name in ("src.nodes", "src.graph"):
            monkeypatch.delitem(sys.modules, name, raising=False)
        monkeypatch.setitem(sys.modules, "src.config", config)
        monkeypatch.setitem(sys.modules, "src.tools", tools)
        graph = importlib.import_module("src.graph").novacart_graph
        return graph, tools
    yield build
    for name in ("src.nodes", "src.graph"):
        sys.modules.pop(name, None)


def run(graph, max_rounds=3):
    q = "Recommend wireless earbuds under 5000 and check order ORD102"
    return graph.invoke({"messages": [HumanMessage(content=q)], "user_query": q,
                         "evaluation_round": 0, "max_rounds": max_rounds,
                         "evaluation_feedback": "", "failed_agents": [], "required_agents": []},
                        {"configurable": {"thread_id": "test"}, "recursion_limit": 80})


def test_evaluator_replans_product_only(graph_factory):
    graph, tools = graph_factory()
    out = run(graph)
    assert out["evaluation_status"] == "accepted"
    assert out["evaluation_round"] == 2
    assert len(tools.search_product_catalog.calls) == 2
    assert len(tools.get_order_status.calls) == 1
    assert "boAt" in out["final_answer"]


def test_bounded_retry(graph_factory):
    graph, tools = graph_factory(always_bad=True)
    out = run(graph, max_rounds=2)
    assert out["evaluation_status"] == "fallback"
    assert out["evaluation_round"] == 2
    assert "couldn't verify" in out["final_answer"]
    assert len(tools.get_order_status.calls) == 1
