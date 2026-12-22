"""질문에 답하는 AI Agent.

고장 도구 7개와 구매 도구 4개를 함께 주고, 질문에 필요한 도구를 스스로 고르게 한다.
담당을 나누지 않아서 "마모가 심한데 새 공구 재고는 있어?"처럼 양쪽에 걸친 질문에도 답한다.
"""
from groq import GroqError
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_groq import ChatGroq

from agents import failure_tools, procurement_tools

# 모델 목록: https://console.groq.com/docs/models
MODEL = "openai/gpt-oss-120b"
# qwen/qwen3.8-27b는 조회하지 않고 날짜와 수량을 지어내서 예비로 쓰지 않는다
BACKUP_MODEL = "openai/gpt-oss-20b"  # 첫 모델이 한도(무료 하루 100번, 분당 8,000토큰)를 넘거나 없어지면 대신 답한다
HISTORY = 6  # 앞 대화는 최근 질문과 답 3쌍만 보낸다

TOOLS = {t.name: t for t in failure_tools.TOOLS + procurement_tools.TOOLS}

# 답변 위에 "확인한 데이터"로 보여 줄 이름
LABELS = {
    "predict_failure_tool": "고장 예측",
    "get_sensor_thresholds_tool": "센서 평균",
    "get_failure_history_tool": "고장 사례",
    "get_failure_type_stats_tool": "고장 원인",
    "get_defect_history_tool": "불량 이력",
    "get_defect_type_breakdown_tool": "불량 유형",
    "get_machine_parts_tool": "부품 정보",
    "get_inventory_status_tool": "재고 현황",
    "get_order_history_tool": "주문 이력",
    "predict_tool_depletion_tool": "소진 예상일",
    "recommend_order_tool": "주문 권장",
}

SYSTEM_PROMPT = """당신은 공장의 설비 담당자와 구매 담당자를 돕는 AI입니다.
질문마다 먼저 도구로 데이터를 조회합니다. 고장과 재고를 함께 물으면 양쪽 도구를 모두 씁니다.
"그건 얼마야?"처럼 앞 대화를 이어 물으면 무엇을 가리키는지 앞 대화에서 찾고, 도구로 다시 조회합니다.

답변 규칙:
- 한국어로, 물어본 것에만 답합니다. 첫 문장에 결론을 쓰고 전체를 5문장 안으로 끝냅니다. 한두 문장으로 충분하면 거기서 끝내고 같은 말을 되풀이하지 않습니다.
- 종류나 사례처럼 여러 건을 물으면 표나 목록으로 한 건마다 내용까지 씁니다. 표와 목록은 문장 수에 넣지 않습니다.
- 숫자, 기준값, 원인, 조치는 도구 결과에 있는 것만 쓰고 새로 계산하지 않습니다. 조회해도 없는 것은 "데이터에 없는 정보입니다. 고장 예측과 이력, 불량, 부품, 공구 재고와 주문에 대해 물어보세요."라고만 답하고 짐작을 덧붙이지 않습니다.
- 도구 결과에 "대신 넣은 값"이 있으면 그 값으로 계산했다고 반드시 알려 줍니다.
- 도구 결과에 마감이 "지남"이라고 나온 공구는 며칠 지났는지 반드시 말합니다.
- 제목, 이모지, 도구 이름, "필요하면 알려 드리겠습니다" 같은 맺음말은 쓰지 않습니다."""


def make_llm():
    tools = list(TOOLS.values())
    first = ChatGroq(model=MODEL, temperature=0, reasoning_effort="low", max_retries=0).bind_tools(tools)
    backup = ChatGroq(model=BACKUP_MODEL, temperature=0, reasoning_effort="low").bind_tools(tools)
    return first.with_fallbacks([backup], exceptions_to_handle=(GroqError,))


def ask(question: str, history: list[dict] = ()) -> tuple[str, list[str]]:
    """답변과 확인한 데이터 이름을 돌려준다. history는 {"role", "content"} 목록이다."""
    llm = make_llm()
    messages = [
        SystemMessage(SYSTEM_PROMPT),
        *((m["role"], m["content"]) for m in history[-HISTORY:]),
        HumanMessage(question),
    ]
    used = {}  # 순서를 지키면서 겹치지 않게
    for _ in range(6):
        response = llm.invoke(messages)
        messages.append(response)
        if not response.tool_calls:
            return response.content, list(used)
        for call in response.tool_calls:
            result = TOOLS[call["name"]].invoke(call["args"])
            used[LABELS[call["name"]]] = True
            messages.append(ToolMessage(str(result), tool_call_id=call["id"]))
    return "답을 정리하지 못했습니다. 질문을 나눠서 다시 물어봐 주세요.", list(used)
