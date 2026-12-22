"""질문을 구매 Agent와 고장 Agent 중 어디로 보낼지 정한다."""

from groq import GroqError
from langchain_groq import ChatGroq

from agents.llm import ROUTER_MODEL

_PROMPT = """질문을 맡을 담당을 골라 한 단어로만 답하세요.
procurement: 공구를 사고 보관하는 일. 재고, 사용량, 가격, 주문 이력, 주문 시기와 수량
failure: 설비를 돌리는 일. 고장, 위험, 점검, 센서 값, 공구 마모, 제품 불량"""

# "공구"는 마모·고장 질문에도 나오므로 넣지 않는다
PROCUREMENT_KEYWORDS = {
    "재고", "주문", "구매", "납기", "발주", "소진", "erp", "부족", "부품", "떨어",
}


def choose_by_keyword(query: str) -> str:
    if any(kw in query.lower() for kw in PROCUREMENT_KEYWORDS):
        return "procurement"
    return "failure"


def _ask_llm(query: str) -> str:
    llm = ChatGroq(model=ROUTER_MODEL, temperature=0, reasoning_effort="low", timeout=10, max_retries=1)
    return llm.invoke([("system", _PROMPT), ("human", query)]).content.strip().lower()


def choose_agent(query: str) -> str:
    """LLM이 고르고, 응답이 없거나 엉뚱하면 키워드로 고른다."""
    try:
        answer = _ask_llm(query)
    except GroqError:
        answer = ""
    return answer if answer in ("procurement", "failure") else choose_by_keyword(query)
