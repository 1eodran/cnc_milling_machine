import csv
import pytest
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from groq import GroqError

import agents.router as router
from agents.router import choose_agent, choose_by_keyword

with open(Path(__file__).parent / "routing_questions.csv", encoding="utf-8") as f:
    QUESTIONS = list(csv.DictReader(f))


@pytest.mark.parametrize("q", [q for q in QUESTIONS if q["set"] == "tune"], ids=lambda q: q["question"])
def test_tuned_questions(q):
    assert choose_by_keyword(q["question"]) == q["agent"]


def test_unseen_questions_do_not_get_worse():
    """규칙을 고칠 때 보지 않은 질문. 지금 12개 중 6개만 맞으며, 이보다 나빠지면 실패한다."""
    unseen = [q for q in QUESTIONS if q["set"] == "check"]
    assert sum(choose_by_keyword(q["question"]) == q["agent"] for q in unseen) >= 6


def test_llm_answer_is_used(monkeypatch):
    monkeypatch.setattr(router, "_ask_llm", lambda q: "procurement")
    assert choose_agent("뭐부터 사야 해?") == "procurement"


def _fail(query):
    raise GroqError("연결 실패")


@pytest.mark.parametrize("ask", [_fail, lambda q: "잘 모르겠습니다"], ids=["오류", "엉뚱한 답"])
def test_keyword_is_used_when_llm_fails(monkeypatch, ask):
    monkeypatch.setattr(router, "_ask_llm", ask)
    assert choose_agent("엔드밀 재고 얼마나 남았어?") == "procurement"
    assert choose_agent("최근 고장 사례 보여줘") == "failure"
