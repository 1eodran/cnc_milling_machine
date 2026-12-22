"""질문마다 맞는 쪽 도구를 고르는지 실제 모델로 확인한다. Groq 키가 필요해서 CI에서는 돌리지 않는다.
실행: python tests/check_agent.py
"""
import csv
import sys
from pathlib import Path

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))
load_dotenv(ROOT_DIR / ".env")

from agents import procurement_tools
from agents.agent import SYSTEM_PROMPT, make_llm

BUYING = {t.name for t in procurement_tools.TOOLS}

with open(Path(__file__).parent / "agent_questions.csv", encoding="utf-8") as f:
    questions = [q for q in csv.DictReader(f) if q["set"] == "check"]

llm, correct = make_llm(), 0
for q in questions:
    response = llm.invoke([("system", SYSTEM_PROMPT), ("human", q["question"])])
    calls = response.tool_calls
    sides = {"procurement" if c["name"] in BUYING else "failure" for c in calls}
    ok = sides == {q["agent"]}
    correct += ok
    print("맞음" if ok else "틀림", q["question"], [c["name"] for c in calls], response.response_metadata["model_name"], flush=True)
print(f"{correct}/{len(questions)}")
