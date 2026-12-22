"""질문을 구매 Agent와 고장 Agent 중 어디로 보낼지 정한다."""

# "공구"는 마모·고장 질문에도 나오므로 넣지 않는다
PROCUREMENT_KEYWORDS = {
    "재고", "주문", "구매", "납기", "발주", "소진", "erp", "부족", "부품", "떨어",
}


def choose_agent(query: str) -> str:
    if any(kw in query.lower() for kw in PROCUREMENT_KEYWORDS):
        return "procurement"
    return "failure"
