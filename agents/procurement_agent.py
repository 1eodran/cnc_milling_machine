"""
구매수요예측 Agent

도구 4개:
  1. get_inventory_status_tool   — 공구별 재고 현황
  2. get_order_history_tool      — 주문 이력
  3. predict_tool_depletion_tool — 소진 예상일
  4. recommend_order_tool        — 주문 권장
"""
from datetime import date, timedelta
from pathlib import Path

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_groq import ChatGroq
from sqlalchemy import create_engine, text

from agents.llm import AGENT_MODEL, ANSWER_RULES

ROOT_DIR = Path(__file__).resolve().parents[1]
DB_PATH  = ROOT_DIR / "data" / "predictive_maintenance.db"

_LATEST_SQL = """
    SELECT e.tool_id, e.tool_name, e.stock_qty,
           e.avg_daily_usage, e.lead_time_days, e.unit_price
    FROM erp_inventory e
    JOIN (
        SELECT tool_id, MAX(order_date) AS max_date
        FROM erp_inventory
        GROUP BY tool_id
    ) latest ON e.tool_id = latest.tool_id
            AND e.order_date = latest.max_date
"""


def order_plan(today: date, cover_days: int = 30) -> list[dict]:
    """공구별 주문 마감일과 권장 수량(cover_days일 사용량 + 안전재고)을 급한 순서로 계산합니다.
    화면과 Agent가 함께 씁니다."""
    engine = create_engine(f"sqlite:///{DB_PATH}")
    with engine.connect() as conn:
        rows = conn.execute(text(_LATEST_SQL)).mappings().fetchall()

    plan = []
    for r in rows:
        usage, lead = r["avg_daily_usage"], r["lead_time_days"]
        if usage <= 0:
            continue
        days_left = int(r["stock_qty"] / usage)  # 온전히 쓸 수 있는 날만 센다
        deadline = today + timedelta(days=days_left - lead)
        if deadline <= today:
            urgency = "긴급"
        elif deadline <= today + timedelta(days=7):
            urgency = "주의"
        else:
            urgency = "정상"
        qty = int(usage * cover_days + lead * usage * 1.5)
        plan.append({
            **r,
            "days_left": days_left,
            "depletion_date": today + timedelta(days=days_left),
            "order_deadline": deadline,
            "urgency": urgency,
            "order_qty": qty,
            "order_cost": qty * r["unit_price"],
        })
    return sorted(plan, key=lambda p: p["order_deadline"])


def _deadline_text(deadline: date, today: date) -> str:
    late = (today - deadline).days
    text_ = f"주문 마감 {deadline.strftime('%m/%d')}"
    if late > 0:
        return f"{text_} ({late}일 지남, 바로 주문해야 함)"
    return f"{text_} (오늘)" if late == 0 else text_


@tool
def get_inventory_status_tool() -> str:
    """공구별 현재 재고량, 일평균 소모량, 예상 소진일(일수), 납기일을 조회합니다."""
    engine = create_engine(f"sqlite:///{DB_PATH}")
    with engine.connect() as conn:
        rows = conn.execute(text(_LATEST_SQL)).fetchall()

    lines = ["공구별 재고 현황:"]
    for r in rows:
        days_left = int(r[2] / r[3]) if r[3] > 0 else 999
        lines.append(
            f"  {r[0]} {r[1]}: 재고 {r[2]}개 | 일소모 {r[3]}개 | "
            f"소진까지 {days_left}일 | 납기 {r[4]}일 | 단가 {r[5]:,}원"
        )
    return "\n".join(lines)


@tool
def get_order_history_tool(tool_id: str = "") -> str:
    """
    과거 주문 이력을 조회합니다.
    tool_id: 특정 공구 ID 필터 (빈 문자열이면 전체)
    """
    engine = create_engine(f"sqlite:///{DB_PATH}")
    if tool_id:
        sql = """
            SELECT tool_id, tool_name, order_date, order_qty, unit_price
            FROM erp_inventory
            WHERE tool_id = :tid
            ORDER BY order_date DESC
            LIMIT 20
        """
        params: dict = {"tid": tool_id}
    else:
        sql = """
            SELECT tool_id, tool_name, order_date, order_qty, unit_price
            FROM erp_inventory
            ORDER BY order_date DESC
            LIMIT 20
        """
        params = {}

    with engine.connect() as conn:
        rows = conn.execute(text(sql), params).fetchall()

    lines = [f"주문 이력 {len(rows)}건:"]
    for r in rows:
        lines.append(
            f"  {r[0]} {r[1]}: {r[2]} — {r[3]}개 주문 ({r[4]:,}원/개)"
        )
    return "\n".join(lines)


@tool
def predict_tool_depletion_tool() -> str:
    """
    현재 재고와 일소모량으로 각 공구의 소진 예상일을 계산합니다.
    납기일을 고려한 주문 마감일도 포함합니다.
    """
    today = date.today()
    lines = ["재고 소진 예측:"]
    for p in order_plan(today):
        lines.append(
            f"  {p['tool_id']} {p['tool_name']}: {p['days_left']}일 후 소진 "
            f"({p['depletion_date'].strftime('%m/%d')}) | "
            f"{_deadline_text(p['order_deadline'], today)} [{p['urgency']}]"
        )
    return "\n".join(lines)


@tool
def recommend_order_tool() -> str:
    """
    납기일·소진 예상일 기준으로 지금 주문해야 할 공구 목록과 권장 수량을 반환합니다.
    안전재고 기준: 납기일 × 일소모량 × 1.5배
    주문 수량: 30일치 수요 + 안전재고
    """
    today = date.today()
    urgent, safe = [], []
    for p in order_plan(today):
        if p["urgency"] == "정상":
            safe.append(f"  {p['tool_id']} {p['tool_name']}: 여유 있음 ({p['days_left']}일 후 소진)")
        else:
            urgent.append(f"  {p['tool_id']} {p['tool_name']}: {p['order_qty']}개 "
                          f"(총 {p['order_cost']:,}원) — {_deadline_text(p['order_deadline'], today)}")

    lines = ["주문 권장:"]
    if urgent:
        lines.append("[이번 주 주문 필요]")
        lines.extend(urgent)
    else:
        lines.append("  현재 긴급 주문 필요 공구 없음")
    if safe:
        lines.append("[여유 공구]")
        lines.extend(safe)
    return "\n".join(lines)


TOOLS     = [get_inventory_status_tool, get_order_history_tool,
             predict_tool_depletion_tool, recommend_order_tool]
_TOOL_MAP = {t.name: t for t in TOOLS}

_SYSTEM_PROMPT = (
    "당신은 공장 구매 담당자를 돕는 AI입니다. 도구로 재고와 주문 이력을 조회해 언제 얼마나 살지 알려 줍니다.\n"
    + ANSWER_RULES
)


def run_procurement_agent(user_input: str) -> str:
    """구매수요예측 에이전트를 실행합니다."""
    llm = ChatGroq(model=AGENT_MODEL, temperature=0)
    llm_with_tools = llm.bind_tools(TOOLS)
    messages = [SystemMessage(content=_SYSTEM_PROMPT), HumanMessage(content=user_input)]

    for _ in range(10):
        response = llm_with_tools.invoke(messages)
        messages.append(response)
        if not response.tool_calls:
            return response.content
        for tc in response.tool_calls:
            result = _TOOL_MAP[tc["name"]].invoke(tc["args"])
            messages.append(ToolMessage(content=str(result), tool_call_id=tc["id"]))

    return messages[-1].content if messages else ""


if __name__ == "__main__":
    from dotenv import load_dotenv
    load_dotenv(ROOT_DIR / ".env")
    print(run_procurement_agent("현재 재고 현황을 분석하고 주문이 필요한 공구를 알려줘."))
