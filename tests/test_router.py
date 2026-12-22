import csv
import pytest
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agents.router import choose_agent

with open(Path(__file__).parent / "routing_questions.csv", encoding="utf-8") as f:
    QUESTIONS = list(csv.DictReader(f))


@pytest.mark.parametrize("q", [q for q in QUESTIONS if q["set"] == "tune"], ids=lambda q: q["question"])
def test_tuned_questions(q):
    assert choose_agent(q["question"]) == q["agent"]


def test_unseen_questions_do_not_get_worse():
    """규칙을 고칠 때 보지 않은 질문. 지금 12개 중 6개만 맞으며, 이보다 나빠지면 실패한다."""
    unseen = [q for q in QUESTIONS if q["set"] == "check"]
    assert sum(choose_agent(q["question"]) == q["agent"] for q in unseen) >= 6
