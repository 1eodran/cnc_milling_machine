"""
CNC 밀링 머신 - 설비 고장 예측 & 구매수요 예측 AI Agent 대시보드
실행: streamlit run app.py
"""
import sqlite3
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from dotenv import load_dotenv
from sqlalchemy import create_engine

ROOT_DIR = Path(__file__).resolve().parent
load_dotenv(ROOT_DIR / ".env")
sys.path.insert(0, str(ROOT_DIR))

from agents.failure_agent import predict_failure_tool, run_failure_agent
from agents.procurement_agent import run_procurement_agent

# ── 페이지 설정 ──────────────────────────────────────────────────────
st.set_page_config(
    page_title="CNC 밀링 머신 - AI Agent",
    page_icon="🏭",
    layout="wide",
    initial_sidebar_state="collapsed",
)

DB_PATH = ROOT_DIR / "data" / "predictive_maintenance.db"


# ── 공통 헬퍼 ───────────────────────────────────────────────────────
def _parse_prob(tool_output: str) -> float:
    for line in tool_output.splitlines():
        if "고장 확률" in line:
            try:
                return float(line.split(":")[1].strip().replace("%", "")) / 100
            except (IndexError, ValueError):
                pass
    return 0.0


def _risk_color(prob: float) -> str:
    if prob >= 0.8: return "#d62728"
    if prob >= 0.6: return "#ff7f0e"
    if prob >= 0.3: return "#ffd700"
    return "#2ca02c"


def _risk_label(prob: float) -> str:
    if prob >= 0.8: return "🔴 위험 (CRITICAL)"
    if prob >= 0.6: return "🟠 경고 (HIGH)"
    if prob >= 0.3: return "🟡 주의 (MEDIUM)"
    return "🟢 정상 (LOW)"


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


# ── CNC 다이어그램 (Plotly 벡터) ────────────────────────────────────
_COMPONENT_DEFS = {
    "스핀들":   {"x0": 0.38, "y0": 0.52, "x1": 0.62, "y1": 0.82,
                 "lx": 0.50, "ly": 0.67, "fail": ["TWF", "OSF"]},
    "공구":     {"x0": 0.43, "y0": 0.36, "x1": 0.57, "y1": 0.52,
                 "lx": 0.50, "ly": 0.44, "fail": ["TWF"]},
    "냉각계통": {"x0": 0.68, "y0": 0.52, "x1": 0.92, "y1": 0.78,
                 "lx": 0.80, "ly": 0.65, "fail": ["HDF"]},
    "모터":     {"x0": 0.08, "y0": 0.52, "x1": 0.32, "y1": 0.78,
                 "lx": 0.20, "ly": 0.65, "fail": ["PWF"]},
    "테이블":   {"x0": 0.18, "y0": 0.12, "x1": 0.82, "y1": 0.36,
                 "lx": 0.50, "ly": 0.24, "fail": ["OSF"]},
}

_FAIL_MAP = {
    "TWF": ["스핀들", "공구"],
    "HDF": ["냉각계통"],
    "PWF": ["모터"],
    "OSF": ["스핀들", "테이블"],
}


def make_cnc_figure(risk_types: list, prob: float) -> go.Figure:
    risk_components = {c for ft in risk_types for c in _FAIL_MAP.get(ft, [])}
    fig = go.Figure()
    fig.add_shape(type="rect", x0=0.03, y0=0.03, x1=0.97, y1=0.97,
                  fillcolor="#ecf0f1", line=dict(color="#7f8c8d", width=2))
    fig.add_annotation(x=0.50, y=0.94, text="<b>CNC 밀링 머신</b>",
                       showarrow=False, font=dict(size=13, color="#2c3e50"))

    for name, d in _COMPONENT_DEFS.items():
        at_risk = name in risk_components
        fill    = _risk_color(prob) if at_risk else "#bdc3c7"
        border  = "#c0392b" if at_risk else "#7f8c8d"
        lcolor  = "white" if at_risk else "#2c3e50"

        fig.add_shape(type="rect", x0=d["x0"], y0=d["y0"], x1=d["x1"], y1=d["y1"],
                      fillcolor=fill, line=dict(color=border, width=1.5))
        fig.add_annotation(x=d["lx"], y=d["ly"], text=f"<b>{name}</b>",
                           showarrow=False, font=dict(size=11, color=lcolor))
        if at_risk:
            fig.add_annotation(x=d["lx"], y=d["ly"] - 0.07, text="⚠ 위험",
                               showarrow=False, font=dict(size=9, color="white"))

    fig.update_layout(
        xaxis=dict(range=[0, 1], showticklabels=False, showgrid=False, zeroline=False, fixedrange=True),
        yaxis=dict(range=[0, 1], showticklabels=False, showgrid=False, zeroline=False, fixedrange=True),
        height=400, margin=dict(t=10, b=10, l=10, r=10),
        plot_bgcolor="#f8f9fa", paper_bgcolor="rgba(0,0,0,0)", showlegend=False,
    )
    return fig


def make_gauge(prob: float) -> go.Figure:
    color = _risk_color(prob)
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=round(prob * 100, 1),
        number={"suffix": "%", "font": {"size": 38}},
        gauge={
            "axis": {"range": [0, 100]},
            "bar": {"color": color, "thickness": 0.3},
            "steps": [
                {"range": [0, 30],  "color": "#e8f5e9"},
                {"range": [30, 60], "color": "#fff9c4"},
                {"range": [60, 80], "color": "#ffe0b2"},
                {"range": [80, 100],"color": "#ffcdd2"},
            ],
            "threshold": {"line": {"color": "red", "width": 3},
                          "thickness": 0.75, "value": 80},
        },
        title={"text": "고장 확률", "font": {"size": 16}},
    ))
    fig.update_layout(height=260, margin=dict(t=40, b=0, l=20, r=20))
    return fig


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
    proc_kw = {"재고", "주문", "공구", "구매", "납기", "발주", "소진", "erp"}
    if any(kw in query.lower() for kw in proc_kw):
        return "procurement", run_procurement_agent
    return "failure", run_failure_agent


# ── 탭 구성 ─────────────────────────────────────────────────────────
st.title("🏭 CNC 밀링 머신 - AI Agent")

tab1, tab2, tab3, tab4 = st.tabs(
    ["⚡ 설비고장 예측", "🛒 구매수요 예측", "💬 AI 질의응답", "📊 설비 현황"]
)

# ════════════════════════════════════════════════════════
# Tab 1: 생산불량 예측 (인라인 입력 + CNC 다이어그램)
# ════════════════════════════════════════════════════════
with tab1:
    c1, c2, c3, c4, c5, c6, c7 = st.columns([1.2, 1.2, 1.2, 1.2, 1.2, 1, 1])
    with c1:
        air_temp = st.number_input("공기 온도 (K)", value=298.1,
                                   min_value=290.0, max_value=315.0, step=0.1, format="%.1f")
    with c2:
        proc_temp = st.number_input("공정 온도 (K)", value=308.6,
                                    min_value=300.0, max_value=325.0, step=0.1, format="%.1f")
    with c3:
        rpm = st.number_input("회전속도 (RPM)", value=1551,
                              min_value=1000, max_value=3000, step=10)
    with c4:
        torque = st.number_input("토크 (Nm)", value=42.8,
                                 min_value=0.0, max_value=100.0, step=0.1, format="%.1f")
    with c5:
        tool_wear = st.number_input("공구 마모 (분)", value=0,
                                    min_value=0, max_value=300, step=5)
    with c6:
        machine_type = st.selectbox("설비 등급", ["L", "M", "H"], index=1)
    with c7:
        st.write("")
        analyze_btn = st.button("🔍 분석 실행", type="primary", use_container_width=True)

    st.divider()

    if analyze_btn:
        tool_output = predict_failure_tool.invoke({
            "air_temperature":     air_temp,
            "process_temperature": proc_temp,
            "rotational_speed":    rpm,
            "torque":              torque,
            "tool_wear":           tool_wear,
            "machine_type":        machine_type,
        })
        prob       = _parse_prob(tool_output)
        risk_types = _get_risk_types(tool_wear, air_temp, proc_temp, torque, rpm)

        col_diagram, col_result = st.columns([2, 1])
        with col_diagram:
            st.plotly_chart(make_cnc_figure(risk_types, prob), use_container_width=True,
                             config={"displayModeBar": False, "scrollZoom": False})
        with col_result:
            st.plotly_chart(make_gauge(prob), use_container_width=True)
            label = _risk_label(prob)
            color = _risk_color(prob)
            st.markdown(
                f"<h3 style='text-align:center; color:{color};'>{label}</h3>",
                unsafe_allow_html=True,
            )

        # 분석 결과 — 전체 폭으로 한눈에
        result, causes = {}, []
        for line in tool_output.splitlines():
            s = line.strip()
            if not s:
                continue
            if s.startswith("-"):
                causes.append(s.lstrip("- ").strip())
            elif ":" in s:
                k, _, v = s.partition(":")
                if v.strip():
                    result[k.strip()] = v.strip()

        st.divider()
        st.subheader("분석 결과")
        m1, m2 = st.columns(2)
        m1.metric("고장 확률", result.get("고장 확률", f"{prob * 100:.1f}%"))
        m2.metric("위험 등급", result.get("위험 등급", label))
        st.info(f"**권장 조치** — {result.get('권장 조치', '-')}")
        if causes:
            st.warning("**위험 요인**\n\n" + "\n".join(f"- {c}" for c in causes))
        else:
            st.success("특이 위험 요인 없음 — 정상 범위")
    else:
        col_diagram, col_result = st.columns([2, 1])
        with col_diagram:
            st.plotly_chart(make_cnc_figure([], 0.0), use_container_width=True,
                             config={"displayModeBar": False, "scrollZoom": False})
            st.caption("센서 값 입력 후 **분석 실행**을 클릭하면 위험 부품이 강조됩니다.")
        with col_result:
            st.plotly_chart(make_gauge(0.0), use_container_width=True)
            st.info("분석 결과가 여기에 표시됩니다.")

# ════════════════════════════════════════════════════════
# Tab 2: 구매수요 예측 대시보드
# ════════════════════════════════════════════════════════
with tab2:
    st.subheader("🛒 공구 재고 현황 & 주문 권장")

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
    st.subheader("💬 AI 질의응답")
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

    if user_input := st.chat_input("질문을 입력하세요 (예: 공구 마모가 210분이면 위험한가요?)"):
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
                answer = agent_fn(user_input)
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
