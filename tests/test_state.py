"""Core state/evaluator policy tests; no API or graph execution required."""
import importlib.util
import sys
import types
from pathlib import Path

import pytest
from pydantic import ValidationError


@pytest.fixture
def state_module(monkeypatch):
    # State only needs the message type alias. Stub that import if LangChain
    # is unavailable; Pydantic and the reducer are real implementations.
    if importlib.util.find_spec("langchain_core") is None:
        parent = types.ModuleType("langchain_core")
        parent.__path__ = []
        messages = types.ModuleType("langchain_core.messages")
        messages.AnyMessage = object
        monkeypatch.setitem(sys.modules, "langchain_core", parent)
        monkeypatch.setitem(sys.modules, "langchain_core.messages", messages)
    spec = importlib.util.spec_from_file_location("novacart_state_test", Path(__file__).resolve().parents[1] / "src/state.py")
    mod = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, mod)
    spec.loader.exec_module(mod)
    return mod


def test_reducer_merges_parallel_results(state_module):
    a = {"source": "product_discovery", "response": "product"}
    b = {"source": "sales_support", "response": "order"}
    assert state_module.agent_results_reducer([a], [b]) == [a, b]


def test_reducer_replaces_failed_agent_only(state_module):
    a = {"source": "product_discovery", "response": "wrong"}
    b = {"source": "sales_support", "response": "order"}
    c = {"source": "product_discovery", "response": "correct"}
    assert state_module.agent_results_reducer([a, b], [c]) == [c, b]


def test_reset(state_module):
    assert state_module.agent_results_reducer([{"source": "sales_support"}], []) == []


@pytest.mark.parametrize("scores,failed,expected", [
    ((8, 8, 8), [], True), ((10, 10, 10), [], True),
    ((7, 10, 10), [], False), ((10, 7, 10), [], False),
    ((10, 10, 7), [], False), ((10, 10, 10), ["product_agent"], False),
])
def test_acceptance(state_module, scores, failed, expected):
    r = state_module.EvaluationResult(relevance=scores[0], completeness=scores[1], groundedness=scores[2], failed_agents=failed, feedback="test")
    assert r.passed() is expected


def test_invalid_score(state_module):
    with pytest.raises(ValidationError):
        state_module.EvaluationResult(relevance=11, completeness=8, groundedness=8, failed_agents=[], feedback="test")


def test_invalid_agent(state_module):
    with pytest.raises(ValidationError):
        state_module.EvaluationResult(relevance=8, completeness=8, groundedness=8, failed_agents=["unknown"], feedback="test")
