"""
CNC 밀링 머신 - 설비 고장 예측 & 구매수요 예측 AI Agent 대시보드
실행: uvicorn api.main:app --port 8000  (고장 예측 API, 다른 터미널)
      streamlit run app.py
"""
import os
import sqlite3
import sys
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
from agents.procurement_agent import run_procurement_agent
from agents.router import choose_agent
from machine_drawing import machine_html, roles_html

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
      {f'<div class="check">확인할 부품</div><ul class="roles">{roles_html(risky)}</ul>' if risky else ""}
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
        st.segmented_control("설비 등급", ["L", "M", "H"], key="machine_type", required=True)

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
with tab2:
    st.subheader("공구 재고 현황 & 주문 권장")

    try:
        engine2 = create_engine(f"sqlite:///{DB_PATH}")
        df_inv = pd.read_sql("""
            SELECT e.tool_id, e.tool_name, e.stock_qty,
                   e.avg_daily_usage, e.lead_time_days, e.unit_price
            FROM erp_inventory e
            JOIN (
                SELECT tool_id, MAX(order_date) AS max_date
                FROM erp_inventory GROUP BY tool_id
            ) l ON e.tool_id = l.tool_id AND e.order_date = l.max_date
        """, engine2)
    except Exception:
        st.warning("erp_inventory 테이블이 없습니다. `python pipeline/etl.py`를 실행하세요.")
        df_inv = None

    if df_inv is not None and not df_inv.empty:
        from datetime import date as _date, timedelta
        today = _date.today()

        df_inv["소진까지(일)"] = (df_inv["stock_qty"] / df_inv["avg_daily_usage"]).round().astype(int)
        df_inv["소진예상일"]   = df_inv["소진까지(일)"].apply(lambda d: today + timedelta(days=d))
        df_inv["주문마감일"]   = df_inv.apply(
            lambda r: today + timedelta(days=r["소진까지(일)"] - r["lead_time_days"]), axis=1
        )
        df_inv["상태"] = df_inv["주문마감일"].apply(
            lambda d: "🔴 긴급" if d <= today else ("🟡 주의" if d <= today + timedelta(days=7) else "🟢 정상")
        )

        display_df = df_inv[["tool_id", "tool_name", "stock_qty", "avg_daily_usage",
                              "소진까지(일)", "소진예상일", "상태"]].copy()
        display_df.columns = ["ID", "공구명", "재고", "일소모", "소진까지(일)", "소진예상일", "상태"]
        display_df["소진예상일"] = display_df["소진예상일"].astype(str)
        st.dataframe(display_df, use_container_width=True, hide_index=True)

        st.divider()
        st.subheader("재고 소진 예상일 (일수)")
        fig_bar2 = go.Figure(go.Bar(
            x=df_inv["소진까지(일)"],
            y=df_inv["tool_name"],
            orientation="h",
            marker_color=df_inv["상태"].map(
                {"🔴 긴급": "#d62728", "🟡 주의": "#ffd700", "🟢 정상": "#2ca02c"}
            ),
            text=df_inv["소진까지(일)"].astype(str) + "일",
            textposition="outside",
        ))
        fig_bar2.add_vline(x=14, line_dash="dash", line_color="orange",
                           annotation_text="2주", annotation_position="top")
        x_max = max(int(df_inv["소진까지(일)"].max()), 14)
        fig_bar2.update_layout(xaxis_title="남은 일수", height=300,
                               margin=dict(t=40, b=40, l=90, r=70))
        fig_bar2.update_xaxes(fixedrange=True, range=[0, x_max * 1.15])
        fig_bar2.update_yaxes(fixedrange=True, automargin=True)
        st.plotly_chart(fig_bar2, use_container_width=True,
                         config={"displayModeBar": False, "scrollZoom": False})

        urgent = df_inv[df_inv["상태"] == "🔴 긴급"]
        if not urgent.empty:
            st.error(f"**즉시 주문 필요 공구 {len(urgent)}종**")
            for _, row in urgent.iterrows():
                recommended = int(row["avg_daily_usage"] * 30 +
                                  row["lead_time_days"] * row["avg_daily_usage"] * 1.5)
                st.markdown(
                    f"- **{row['tool_name']}** ({row['tool_id']}): {recommended}개 주문 권장 "
                    f"— 마감 {row['주문마감일'].strftime('%m/%d')}"
                )
        else:
            st.success("현재 긴급 주문 필요 공구 없음")

# ════════════════════════════════════════════════════════
# Tab 3: AI 질의응답 (영구 채팅 이력)
# ════════════════════════════════════════════════════════
with tab3:
    st.subheader("AI 질의응답")
    st.caption("고장·불량 관련 질문 → 설비고장 Agent | 재고·주문 관련 → 구매수요 예측 Agent")

    save_history = st.toggle("💾 대화 내용 저장", value=True,
                              help="켜면 대화 내용이 DB에 저장됩니다. 새로고침하면 항상 새 채팅으로 시작합니다.")

    if "chat_messages" not in st.session_state:
        st.session_state.chat_messages = []

    for msg in st.session_state.chat_messages:
        with st.chat_message(msg["role"]):
            if msg["role"] == "assistant" and msg.get("agent"):
                st.caption(f"Agent: {msg['agent']}")
            st.markdown(msg["content"])

    has_key = bool(os.getenv("GROQ_API_KEY"))
    if not has_key:
        st.info("AI 답변에는 Groq API 키가 필요합니다. `.env` 파일에 `GROQ_API_KEY`를 넣고 "
                "새로고침하세요. 다른 탭은 키 없이도 쓸 수 있습니다.")

    if user_input := st.chat_input("질문을 입력하세요 (예: 공구 마모가 210분이면 위험한가요?)",
                                   disabled=not has_key):
        st.session_state.chat_messages.append(
            {"role": "user", "content": user_input, "agent": ""}
        )
        if save_history:
            _save_chat_message("user", user_input, "unknown")
        with st.chat_message("user"):
            st.markdown(user_input)

        agent_name, agent_fn = _route_agent(user_input)
        with st.chat_message("assistant"):
            st.caption(f"Agent: {agent_name}")
            with st.spinner("분석 중..."):
                try:
                    answer = agent_fn(user_input)
                except GroqError as e:
                    st.error(f"Groq에서 답을 받지 못했습니다. 키와 사용 한도를 확인하세요. ({type(e).__name__})")
                    st.stop()
            st.markdown(answer)

        st.session_state.chat_messages.append(
            {"role": "assistant", "content": answer, "agent": agent_name}
        )
        if save_history:
            _save_chat_message("assistant", answer, agent_name)

    st.divider()
    saved = _load_saved_history()
    with st.expander(f"📜 저장된 대화 보기 ({len(saved)}건)", expanded=False):
        if not saved:
            st.info("저장된 대화가 없습니다.")
        else:
            _, del_all_col = st.columns([3, 1])
            with del_all_col:
                if st.button("🗑 전체 삭제", key="del_all",
                             use_container_width=True):
                    _delete_all_history()
                    st.rerun()

            from collections import OrderedDict
            by_date = OrderedDict()
            for m in saved:
                day = (m["created_at"] or "")[:10] or "날짜 미상"
                by_date.setdefault(day, []).append(m)

            for day, msgs in reversed(list(by_date.items())):
                hcol, resume_col, del_col = st.columns([3, 1, 1])
                with hcol:
                    st.markdown(f"**🗓 {day}** ({len(msgs)}건)")
                with resume_col:
                    if st.button("▶️ 이어서", key=f"resume_{day}",
                                 use_container_width=True,
                                 help="이 날짜의 대화를 채팅창으로 불러와 이어서 대화합니다."):
                        st.session_state.chat_messages = [
                            {"role": m["role"], "content": m["content"],
                             "agent": m.get("agent", "")}
                            for m in msgs
                        ]
                        st.rerun()
                with del_col:
                    if st.button("🗑 삭제", key=f"del_{day}",
                                 use_container_width=True):
                        _delete_history_by_date(day)
                        st.rerun()

                for m in msgs:
                    ts = (m["created_at"] or "")[11:16]
                    if m["role"] == "user":
                        st.markdown(f"- 🧑 **사용자** `{ts}` — {m['content']}")
                    else:
                        agent = m.get("agent") or "agent"
                        st.markdown(f"- 🤖 **{agent}** `{ts}` — {m['content']}")
                st.divider()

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
