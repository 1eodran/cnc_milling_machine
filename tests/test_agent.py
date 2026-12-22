import sys
from pathlib import Path

import pytest
from groq import GroqError
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import agents.agent as agent


class FakeLLM:
    """정해 둔 응답을 차례로 돌려주고, 받은 메시지를 기록한다."""

    def __init__(self, responses):
        self.responses, self.seen = list(responses), []

    def bind_tools(self, tools):
        return RunnableLambda(self.answer)

    def answer(self, messages):
        self.seen.append(list(messages))
        return self.responses.pop(0)


@pytest.fixture(autouse=True)
def no_db(monkeypatch):
    """GitHub Actions에는 DB가 없어서 재고 도구만 바꿔 둔다."""
    monkeypatch.setitem(agent.TOOLS, "get_inventory_status_tool", RunnableLambda(lambda args: "재고 6개"))


def _call(name, args=None):
    return {"name": name, "args": args or {}, "id": name}


def test_every_tool_has_a_label():
    assert set(agent.LABELS) == set(agent.TOOLS)


def test_uses_both_sides_and_reports_them(monkeypatch):
    llm = FakeLLM([
        AIMessage("", tool_calls=[_call("predict_failure_tool", {"tool_wear": 210}),
                                  _call("get_inventory_status_tool")]),
        AIMessage("답"),
    ])
    monkeypatch.setattr(agent, "ChatGroq", lambda **kw: llm)
    assert agent.ask("마모가 210분인데 새 공구 재고는 있어?") == ("답", ["고장 예측", "재고 현황"])
    results = [m.content for m in llm.seen[1][-2:]]
    assert "고장 확률" in results[0] and "재고" in results[1]


def test_only_recent_history_is_sent(monkeypatch):
    llm = FakeLLM([AIMessage("답")])
    monkeypatch.setattr(agent, "ChatGroq", lambda **kw: llm)
    agent.ask("그럼 언제까지?", [{"role": "user", "content": str(i)} for i in range(10)])
    assert [m[1] for m in llm.seen[0][1:-1]] == ["4", "5", "6", "7", "8", "9"]


def test_gives_up_when_tools_never_end(monkeypatch):
    llm = FakeLLM([AIMessage("", tool_calls=[_call("get_inventory_status_tool")])] * 6)
    monkeypatch.setattr(agent, "ChatGroq", lambda **kw: llm)
    answer, used = agent.ask("재고")
    assert "다시 물어봐" in answer and used == ["재고 현황"]


def test_backup_model_answers_when_first_fails(monkeypatch):
    def fail(messages):
        raise GroqError("한도 초과")

    first, backup = FakeLLM([]), FakeLLM([AIMessage("예비 답")])
    first.answer = fail
    monkeypatch.setattr(agent, "ChatGroq", lambda model, **kw: first if model == agent.MODEL else backup)
    assert agent.ask("재고") == ("예비 답", [])
