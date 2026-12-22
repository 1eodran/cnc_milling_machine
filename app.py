"""
CNC 밀링 머신 - 설비 고장 예측 & 구매수요 예측 AI Agent 대시보드
실행: uvicorn api.main:app --port 8000  (고장 예측 API, 다른 터미널)
      streamlit run app.py
"""
import os
import sqlite3
import sys
from datetime import date, timedelta
from html import escape
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import requests
from groq import GroqError
import streamlit as st
from dotenv import load_dotenv
from sqlalchemy import create_engine

ROOT_DIR = Path(__file__).resolve().parent
load_dotenv(ROOT_DIR / ".env", override=True)  # 켜 둔 채 키를 바꿔도 다음 질문부터 쓴다
sys.path.insert(0, str(ROOT_DIR))

from agents.failure_agent import run_failure_agent
from agents.procurement_agent import order_plan, run_procurement_agent
from agents.router import choose_agent
from machine_drawing import machine_html
from tool_drawing import CHART_DAYS, stock_chart_html, tool_icon_html

# ── 페이지 설정 ──────────────────────────────────────────────────────
st.set_page_config(
    page_title="CNC 설비 고장 예측",
    layout="wide",
    initial_sidebar_state="collapsed",
)

DB_PATH = ROOT_DIR / "data" / "predictive_maintenance.db"
# localhost로 두면 Windows에서 IPv6 연결을 먼저 시도해 요청마다 약 2초씩 늦어진다
API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")


# ── 공통 헬퍼 ───────────────────────────────────────────────────────
def _call_api(path: str, sensor: dict):
    """고장 예측 API를 호출합니다. 실패하면 None을 반환합니다."""
    try:
        res = requests.post(f"{API_URL}{path}", json=sensor, timeout=10)
        res.raise_for_status()
        return res.json()
    except requests.RequestException:
        return None


def _risk_class(prob: float) -> str:
    if prob >= 0.8: return "critical"
    if prob >= 0.6: return "warning"
    if prob >= 0.3: return "caution"
    return "normal"


def _get_risk_types(tool_wear: float, air_temp: float, proc_temp: float,
                    torque: float, rpm: float) -> list:
    types = []
    if tool_wear > 200:
        types.append("TWF")
    if (proc_temp - air_temp) < 8.6:
        types.append("HDF")
    power = torque * rpm * (2 * 3.14159 / 60)
    if not (3500 <= power <= 9000):
        types.append("PWF")
    if torque > 60 and rpm > 2000:
        types.append("OSF")
    return types


# ── 고장 예측 결과 화면 ─────────────────────────────────────────────
_FAIL_MAP = {
    "TWF": ["스핀들", "공구"],
    "HDF": ["냉각계통"],
    "PWF": ["모터"],
    "OSF": ["스핀들", "테이블"],
}


def result_html(prediction: dict, risk_types: list) -> str:
    prob = prediction["failure_probability"]
    risky = {part for ft in risk_types for part in _FAIL_MAP[ft]}
    causes = "".join(f"<li>{escape(c)}</li>" for c in prediction["causes"])
    ticks = "".join(f'<span style="left:{p}%">{t}</span>'
                    for p, t in [(30, "주의 30"), (60, "경고 60"), (80, "위험 80")])
    return f'''
<div class="result {_risk_class(prob)}">
  <div class="top">
    <div class="words">
      <div class="level"><i></i>{escape(prediction["risk_level"])}</div>
      <div class="action">{escape(prediction["action"])}</div>
      {f"<ul>{causes}</ul>" if causes else '<div class="note">기준을 벗어난 값이 없습니다.</div>'}
    </div>
    {machine_html(risky, _risk_class(prob))}
  </div>
  <div class="meter">
    <div class="head"><span>고장 확률</span><span class="num">{prob * 100:.1f}%</span></div>
    <div class="track"><b style="width:{prob * 100:.1f}%"></b></div>
    <div class="ticks">{ticks}</div>
  </div>
</div>'''


_RISK_NAMES = {"critical": "위험", "warning": "경고", "caution": "주의", "normal": "정상"}


def _describe_change(changes: dict, sensor: dict) -> tuple[str, str]:
    names, details = [], []
    if "tool_wear" in changes:
        names.append("공구 교체")
        details.append(f"마모 {sensor['tool_wear']:g} → 0분")
    for key, name, unit in [("torque", "토크", "Nm"), ("rotational_speed", "회전속도", "RPM")]:
        if key in changes:
            names.append(f"{name} {'낮추기' if changes[key] < sensor[key] else '높이기'}")
            details.append(f"{name} {sensor[key]:g} → {changes[key]:g} {unit}")
    return " + ".join(names), ", ".join(details)


def suggestions_html(options: list, sensor: dict) -> str:
    rows = ""
    for o in options:
        prob = o["failure_probability"]
        what, detail = _describe_change(o["changes"], sensor)
        rows += (f'<div class="{_risk_class(prob)}"><div class="what">{what}<small>{detail}</small></div>'
                 f'<div class="track"><b style="width:{prob * 100:.1f}%"></b></div>'
                 f'<div class="to"><span class="num">{prob * 100:.1f}%</span><small>{_RISK_NAMES[_risk_class(prob)]} 등급</small></div></div>')
    return f'<div class="options">{rows}</div>'


# ── 설비 현황 히트맵 ─────────────────────────────────────────────────
_HEATMAP_SHAPES = {
    "스핀들":   {"x0": 0.38, "y0": 0.52, "x1": 0.62, "y1": 0.82, "lx": 0.50, "ly": 0.67},
    "공구":     {"x0": 0.43, "y0": 0.36, "x1": 0.57, "y1": 0.52, "lx": 0.50, "ly": 0.44},
    "냉각계통": {"x0": 0.68, "y0": 0.52, "x1": 0.92, "y1": 0.78, "lx": 0.80, "ly": 0.65},
    "모터":     {"x0": 0.08, "y0": 0.52, "x1": 0.32, "y1": 0.78, "lx": 0.20, "ly": 0.65},
    "테이블":   {"x0": 0.18, "y0": 0.12, "x1": 0.82, "y1": 0.36, "lx": 0.50, "ly": 0.24},
}

_FAIL_TO_COMPONENT = {
    "twf": ["스핀들", "공구"],
    "hdf": ["냉각계통"],
    "pwf": ["모터"],
    "osf": ["스핀들", "테이블"],
    "rnf": [],
}


def make_heatmap_figure(fail_counts: dict) -> go.Figure:
    max_count = max(fail_counts.values(), default=1)
    fig = go.Figure()
    fig.add_shape(type="rect", x0=0.02, y0=0.02, x1=0.98, y1=0.98,
                  fillcolor="#ecf0f1", line=dict(color="#7f8c8d", width=2))
    fig.add_annotation(x=0.50, y=0.93, text="<b>부품별 누적 고장 히트맵</b>",
                       showarrow=False, font=dict(size=12, color="#2c3e50"))

    for name, s in _HEATMAP_SHAPES.items():
        count     = fail_counts.get(name, 0)
        intensity = count / max_count
        r = 255
        g = int(255 * (1 - intensity * 0.85))
        b = int(255 * (1 - intensity))
        fill = f"rgb({r},{g},{b})"

        fig.add_shape(type="rect", x0=s["x0"], y0=s["y0"], x1=s["x1"], y1=s["y1"],
                      fillcolor=fill, line=dict(color="#7f8c8d", width=1.5))
        fig.add_annotation(x=s["lx"], y=s["ly"],
                           text=f"<b>{name}</b><br>{count}건",
                           showarrow=False, font=dict(size=10, color="#2c3e50"))

    fig.update_layout(
        xaxis=dict(range=[0, 1], showticklabels=False, showgrid=False, zeroline=False),
        yaxis=dict(range=[0, 1], showticklabels=False, showgrid=False, zeroline=False),
        height=380, margin=dict(t=10, b=10, l=10, r=10),
        plot_bgcolor="#f8f9fa", paper_bgcolor="rgba(0,0,0,0)", showlegend=False,
    )
    return fig


# ── 채팅 이력 DB 헬퍼 ────────────────────────────────────────────────
def _save_chat_message(role: str, content: str, agent: str) -> None:
    try:
        conn = sqlite3.connect(DB_PATH)
        conn.execute(
            "INSERT INTO chat_history (role, content, agent) VALUES (?, ?, ?)",
            (role, content, agent),
        )
        conn.commit()
        conn.close()
    except Exception:
        pass


def _load_saved_history() -> list:
    """DB에 저장된 전체 대화 이력을 시간순으로 불러옵니다."""
    try:
        conn = sqlite3.connect(DB_PATH)
        rows = conn.execute(
            "SELECT role, content, agent, created_at "
            "FROM chat_history ORDER BY id"
        ).fetchall()
        conn.close()
        return [
            {"role": r[0], "content": r[1], "agent": r[2], "created_at": r[3]}
            for r in rows
        ]
    except Exception:
        return []


def _delete_all_history() -> None:
    """저장된 전체 대화 이력을 삭제합니다."""
    try:
        conn = sqlite3.connect(DB_PATH)
        conn.execute("DELETE FROM chat_history")
        conn.commit()
        conn.close()
    except Exception:
        pass


def _delete_history_by_date(day: str) -> None:
    """특정 날짜(YYYY-MM-DD)의 대화 이력을 삭제합니다."""
    try:
        conn = sqlite3.connect(DB_PATH)
        conn.execute(
            "DELETE FROM chat_history WHERE substr(created_at, 1, 10) = ?",
            (day,),
        )
        conn.commit()
        conn.close()
    except Exception:
        pass


def _route_agent(query: str):
    name = choose_agent(query)
    return name, run_procurement_agent if name == "procurement" else run_failure_agent


# ── 탭 구성 ─────────────────────────────────────────────────────────
st.html(ROOT_DIR / "assets" / "style.css")
st.html((ROOT_DIR / "assets" / "header.html").read_text(encoding="utf-8"), unsafe_allow_javascript=True)

tab1, tab2, tab3, tab4 = st.tabs(
    ["고장 예측", "공구 주문", "AI 질의응답", "설비 현황"]
)

# ════════════════════════════════════════════════════════
# Tab 1: 고장 예측 (값을 바꾸면 바로 다시 계산)
# ════════════════════════════════════════════════════════
# ── 공구 주문 화면 ──────────────────────────────────────────────────
_ORDER_CLASS = {"긴급": "critical", "주의": "caution", "정상": "normal"}


def order_rows_html(plan: list) -> str:
    today = date.today()
    rows = ""
    for p in plan:
        late = (today - p["order_deadline"]).days
        when = f"{late}일 지남" if late > 0 else "오늘 마감" if late == 0 else f"{-late}일 남음"
        if p["urgency"] == "정상":
            order = "<small>여유 있음</small>"
        else:
            order = f'<span class="num">{p["order_qty"]:,}개</span><small>{p["order_cost"]:,}원</small>'
        # 마감이 지났으면 오늘, 아니면 마감일에 주문한다고 본다
        arrival_day = max(p["days_left"], p["lead_time_days"])
        dates = f"{p['depletion_date']:%m/%d} 소진"
        if arrival_day <= CHART_DAYS:
            dates += f", {today + timedelta(days=arrival_day):%m/%d} 도착"
        chart = stock_chart_html(p["stock_qty"], p["avg_daily_usage"], p["order_qty"], arrival_day,
                                 f"앞으로 {CHART_DAYS}일 재고: {dates}")
        rows += f'''
<div class="{_ORDER_CLASS[p["urgency"]]}">
  <div class="tool">{tool_icon_html(p["tool_name"])}<div class="what">{escape(p["tool_name"])}<small>재고 {p["stock_qty"]:,}개, {p["days_left"]}일치 남음</small></div></div>
  <div class="stock">{chart}<small><span>{dates}</span><span>{CHART_DAYS}일 뒤</span></small></div>
  <div class="to"><span class="num">{p["order_deadline"]:%m/%d}까지</span><small><i></i>{when}</small></div>
  <div class="to">{order}</div>
</div>'''
    return f'<div class="options orders">{rows}</div>'


def order_card_html(items: list) -> str:
    """지금 주문할 공구를 크게 보여 준다. items의 긴급도는 모두 같다."""
    if not items:
        risk, level, action = "normal", "여유", "지금 주문할 공구가 없습니다"
    elif items[0]["urgency"] == "긴급":
        risk, level, action = "critical", "주문 마감", f"오늘 {len(items)}종을 주문하세요"
    else:
        risk, level, action = "caution", "이번 주 마감", f"이번 주에 {len(items)}종을 주문하세요"

    warnings = "".join(
        f"<li><b>{escape(p['tool_name'])}</b> 오늘 주문해도 약 {p['lead_time_days'] - p['days_left']}일 동안 재고가 없습니다</li>"
        for p in items if p["lead_time_days"] > p["days_left"]
    )
    total = sum(p["order_cost"] for p in items)
    return f'''
<div class="result {risk}">
  <div class="top">
    <div class="words">
      <div class="level"><i></i>{level}</div>
      <div class="action">{action}</div>
      {f"<ul>{warnings}</ul>" if warnings else ""}
    </div>
    {f'<div class="cost">예상 금액<div class="num">{total:,}원</div></div>' if items else ""}
  </div>
  {order_rows_html(items) if items else ""}
</div>'''


def order_sheet(items: list) -> bytes:
    """주문서 CSV. 엑셀에서 한글이 깨지지 않게 BOM을 붙인다."""
    columns = {
        "tool_id": "공구 ID", "tool_name": "공구", "order_qty": "수량",
        "unit_price": "단가(원)", "order_cost": "금액(원)",
        "order_deadline": "주문 마감일", "lead_time_days": "납기(일)",
    }
    return pd.DataFrame(items)[list(columns)].rename(columns=columns).to_csv(index=False).encode("utf-8-sig")


_EXAMPLES = {
    "정상": (298.1, 308.6, 1551, 42.8, 0, "M"),
    "주의": (298.1, 308.6, 1550, 40.0, 215, "M"),
    "위험": (298.1, 308.6, 1300, 70.0, 220, "L"),
}
_SENSOR_KEYS = ["air_temperature", "process_temperature", "rotational_speed",
                "torque", "tool_wear", "machine_type"]


def _load_example(name: str) -> None:
    st.session_state.update(zip(_SENSOR_KEYS, _EXAMPLES[name]))


@st.fragment  # 값을 바꿀 때 다른 탭은 다시 그리지 않는다
def prediction_tab() -> None:
    if "torque" not in st.session_state:
        _load_example("위험")

    input_col, result_col = st.columns([1, 2.1], gap="large")
    with input_col:
        st.html('<div class="section" style="margin-top:0">예시 불러오기</div>')
        with st.container(horizontal=True):
            for name in _EXAMPLES:
                st.button(name, on_click=_load_example, args=(name,), width="stretch")

        st.html('<div class="section">설비 상태</div>'
                '<p class="note">실제 센서 대신 값을 직접 넣습니다. '
                '값을 바꾸며 언제 위험해지는지 확인해 보세요.</p>')
        st.slider("토크 (Nm) :gray[모터, 스핀들, 테이블]", 0.0, 100.0, step=0.1, format="%.1f", key="torque")
        st.slider("회전속도 (RPM) :gray[모터, 스핀들, 테이블]", 1000, 3000, step=1, key="rotational_speed")
        st.slider("공구 마모 (분) :gray[공구, 스핀들]", 0, 300, key="tool_wear")
        st.slider("공기 온도 (K) :gray[냉각계통]", 290.0, 315.0, step=0.1, format="%.1f", key="air_temperature")
        st.slider("공정 온도 (K) :gray[냉각계통]", 300.0, 325.0, step=0.1, format="%.1f", key="process_temperature")
        st.segmented_control("제품 등급", ["L", "M", "H"], key="machine_type", required=True,
                             help="깎는 제품의 품질 등급입니다. L 낮음, M 보통, H 높음")

    sensor = {k: st.session_state[k] for k in _SENSOR_KEYS}
    prediction = _call_api("/predict", sensor)
    with result_col:
        if prediction is None:
            st.error("고장 예측 API에 연결할 수 없습니다. "
                     "`uvicorn api.main:app --port 8000`을 실행했는지 확인하세요.")
        else:
            risk_types = _get_risk_types(
                sensor["tool_wear"], sensor["air_temperature"], sensor["process_temperature"],
                sensor["torque"], sensor["rotational_speed"],
            )
            st.html(result_html(prediction, risk_types))
            options = _call_api("/suggest", sensor)
            if options is None:
                st.html('<p class="note">조건을 바꾼 결과를 계산하지 못했습니다.</p>')
            elif not options:
                st.html('<p class="note">지금 조건에서는 바꿀 것이 없습니다.</p>')
            else:
                st.html('<div class="section">조건을 바꾸면</div>' + suggestions_html(options, sensor)
                        + '<p class="note">모델로 다시 계산한 추정값입니다. '
                          '실제 설비에서 확인한 효과는 아닙니다.</p>')


with tab1:
    prediction_tab()

# ════════════════════════════════════════════════════════
# Tab 2: 구매수요 예측 대시보드
# ════════════════════════════════════════════════════════
@st.fragment
def order_tab() -> None:
    st.session_state.setdefault("cover_days", 30)
    cover_days = st.session_state.cover_days
    try:
        plan = order_plan(date.today(), cover_days)
    except Exception:
        st.warning("erp_inventory 테이블이 없습니다. `python pipeline/etl.py`를 실행하세요.")
        return

    # 오늘 주문할 것, 없으면 이번 주에 주문할 것
    items = ([p for p in plan if p["urgency"] == "긴급"]
             or [p for p in plan if p["urgency"] == "주의"])
    rest = [p for p in plan if p not in items]
    st.html(order_card_html(items))
    if items:
        with st.container(horizontal=True, vertical_alignment="bottom"):
            st.segmented_control("며칠 쓸 양을 주문할까요?", [14, 30, 60], key="cover_days",
                                 format_func=lambda d: f"{d}일", required=True)
            st.download_button("주문서 내려받기", order_sheet(items), f"주문서_{date.today()}.csv",
                               "text/csv", on_click="ignore", icon=":material/download:")
    if rest:
        st.html(f'<div class="section">다음 주문</div>{order_rows_html(rest)}')
    st.html(f'<p class="note">주문 수량은 {cover_days}일 사용량에 안전재고를 더한 값입니다.</p>')


with tab2:
    order_tab()

# ════════════════════════════════════════════════════════
# Tab 3: AI 질의응답 (영구 채팅 이력)
# ════════════════════════════════════════════════════════
_AGENT_NAMES = {"failure": "고장 분석", "procurement": "구매 분석"}
_EXAMPLE_QUESTIONS = [
    "공구 마모가 210분이면 위험한가요?",
    "최근 고장 사례 보여줘",
    "이번 주에 주문해야 할 공구 알려줘",
    "드릴 8mm 재고 얼마나 남았어?",
]


def _show_message(role: str, content: str, agent: str) -> None:
    with st.chat_message(role, avatar=":material/person:" if role == "user" else ":material/smart_toy:"):
        if role == "assistant":
            st.caption(_AGENT_NAMES.get(agent, agent))
        st.markdown(content)


@st.fragment  # 답을 기다리는 동안 다른 탭은 그대로 둔다
def ai_tab() -> None:
    messages = st.session_state.setdefault("chat_messages", [])
    st.session_state.setdefault("save_history", True)
    has_key = bool(os.getenv("GROQ_API_KEY"))

    if not has_key:
        st.info("AI 답변에는 Groq API 키가 필요합니다. `.env` 파일에 `GROQ_API_KEY`를 넣고 "
                "새로고침하세요. 다른 탭은 키 없이도 쓸 수 있습니다.")

    chat = st.container()
    st.html('<div class="section">이렇게 물어보세요</div>')
    question = None
    with st.container(horizontal=True):
        for example in _EXAMPLE_QUESTIONS:
            if st.button(example, disabled=not has_key):
                question = example
    question = st.chat_input("질문을 입력하세요", disabled=not has_key) or question

    with chat:
        for msg in messages:
            _show_message(msg["role"], msg["content"], msg.get("agent", ""))
        if question:
            _show_message("user", question, "")
            messages.append({"role": "user", "content": question, "agent": ""})
            agent_name, agent_fn = _route_agent(question)
            try:
                with st.spinner("데이터를 조회하고 있습니다"):
                    answer = agent_fn(question)
            except GroqError as e:
                st.error(f"Groq에서 답을 받지 못했습니다. 키와 사용 한도를 확인하세요. ({type(e).__name__})")
            else:
                _show_message("assistant", answer, agent_name)
                messages.append({"role": "assistant", "content": answer, "agent": agent_name})
                if st.session_state.save_history:
                    _save_chat_message("user", question, "unknown")
                    _save_chat_message("assistant", answer, agent_name)

    st.html('<div class="section">저장된 대화</div>')
    st.toggle("대화 내용 저장", key="save_history",
              help="켜면 대화 내용이 DB에 저장됩니다. 새로고침하면 항상 새 채팅으로 시작합니다.")
    saved = _load_saved_history()
    with st.expander(f"저장된 대화 보기 ({len(saved)}건)"):
        if not saved:
            st.html('<p class="note">저장된 대화가 없습니다.</p>')
            return
        by_date = {}
        for m in saved:
            by_date.setdefault((m["created_at"] or "")[:10] or "날짜 미상", []).append(m)

        for day, msgs in reversed(by_date.items()):
            with st.container(horizontal=True, vertical_alignment="center"):
                st.markdown(f"**{day}** ({len(msgs)}건)")
                if st.button("이어서 대화", key=f"resume_{day}",
                             help="이 날짜의 대화를 채팅창으로 불러와 이어서 대화합니다."):
                    st.session_state.chat_messages = [
                        {"role": m["role"], "content": m["content"], "agent": m.get("agent", "")}
                        for m in msgs
                    ]
                    st.rerun(scope="fragment")
                if st.button("삭제", key=f"del_{day}"):
                    _delete_history_by_date(day)
                    st.rerun(scope="fragment")
            for m in msgs:
                who = "사용자" if m["role"] == "user" else _AGENT_NAMES.get(m["agent"], "AI")
                st.markdown(f"**{who}** `{(m['created_at'] or '')[11:16]}` {m['content']}")
            st.divider()
        if st.button("전체 삭제", key="del_all"):
            _delete_all_history()
            st.rerun(scope="fragment")


with tab3:
    ai_tab()

# ════════════════════════════════════════════════════════
# Tab 4: 설비 현황
# ════════════════════════════════════════════════════════
with tab4:
    try:
        engine4 = create_engine(f"sqlite:///{DB_PATH}")

        df_fail_types = pd.read_sql("""
            SELECT SUM(twf) as twf, SUM(hdf) as hdf, SUM(pwf) as pwf,
                   SUM(osf) as osf, SUM(rnf) as rnf
            FROM predictive_maintenance
        """, engine4).iloc[0]

        fail_counts = {name: 0 for name in _HEATMAP_SHAPES}
        for ft, components in _FAIL_TO_COMPONENT.items():
            cnt = int(df_fail_types.get(ft, 0) or 0)
            for comp in components:
                fail_counts[comp] += cnt

        col_heat, col_bar = st.columns([1, 1])
        with col_heat:
            st.plotly_chart(make_heatmap_figure(fail_counts), use_container_width=True)

        with col_bar:
            st.subheader("고장 유형 분포")
            labels = ["TWF 공구마모", "HDF 방열불량", "PWF 출력부족",
                      "OSF 과부하", "RNF 랜덤"]
            values = [int(df_fail_types[c] or 0) for c in ["twf", "hdf", "pwf", "osf", "rnf"]]
            fig_b4 = go.Figure(go.Bar(
                x=labels, y=values,
                marker_color=["#4e79a7", "#f28e2b", "#e15759", "#76b7b2", "#59a14f"],
                text=values, textposition="outside",
            ))
            fig_b4.update_layout(height=320, margin=dict(t=20, b=20))
            st.plotly_chart(fig_b4, use_container_width=True)

        st.divider()

        st.subheader("정상 vs 고장 설비 센서 평균 비교")
        df_cmp = pd.read_sql("""
            SELECT
                CASE WHEN machine_failure=1 THEN '고장' ELSE '정상' END as 상태,
                ROUND(AVG(air_temperature), 2)     as 공기온도_K,
                ROUND(AVG(process_temperature), 2) as 공정온도_K,
                ROUND(AVG(rotational_speed), 1)    as 회전속도_RPM,
                ROUND(AVG(torque), 2)              as 토크_Nm,
                ROUND(AVG(tool_wear), 1)           as 공구마모_분,
                COUNT(*)                           as 건수
            FROM predictive_maintenance
            GROUP BY machine_failure
        """, engine4)
        st.dataframe(df_cmp.set_index("상태"), use_container_width=True)

        st.divider()

        st.subheader("최근 고장 사례 (10건)")
        df_recent = pd.read_sql("""
            SELECT type as 등급,
                   ROUND(air_temperature, 1)     as 공기온도,
                   ROUND(process_temperature, 1) as 공정온도,
                   rotational_speed              as RPM,
                   ROUND(torque, 1)              as 토크,
                   tool_wear                     as 공구마모,
                   CASE WHEN twf=1 THEN 'TWF'
                        WHEN hdf=1 THEN 'HDF'
                        WHEN pwf=1 THEN 'PWF'
                        WHEN osf=1 THEN 'OSF'
                        WHEN rnf=1 THEN 'RNF'
                        ELSE '불명' END as 고장유형
            FROM predictive_maintenance
            WHERE machine_failure = 1
            ORDER BY rowid DESC LIMIT 10
        """, engine4)
        st.dataframe(df_recent, use_container_width=True, hide_index=True)

    except Exception as e:
        st.error(f"DB 오류: {e}")
        st.info("`python pipeline/etl.py`를 실행하여 DB를 초기화하세요.")
