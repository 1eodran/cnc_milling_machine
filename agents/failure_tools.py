"""설비 고장과 불량을 조회하는 도구"""

from pathlib import Path

from langchain_core.tools import tool
from sqlalchemy import create_engine, text

from machine_drawing import CAUSES, FAIL_PARTS, PARTS
from models.predictor import TYPE_CODE_MAP, predict_failure

ROOT_DIR = Path(__file__).resolve().parents[1]
DB_PATH = ROOT_DIR / "data" / "predictive_maintenance.db"


# 질문에 없는 값은 정상 기록 9,661건의 평균으로 채운다
_NORMAL_AVERAGE = {
    "air_temperature": ("공기 온도", 300.0, "K"),
    "process_temperature": ("공정 온도", 310.0, "K"),
    "rotational_speed": ("회전속도", 1540, "RPM"),
    "torque": ("토크", 39.6, "Nm"),
    "tool_wear": ("공구 마모", 107, "분"),
}


@tool
def predict_failure_tool(
    air_temperature: float | None = None,
    process_temperature: float | None = None,
    rotational_speed: float | None = None,
    torque: float | None = None,
    tool_wear: float | None = None,
    machine_type: str = "M",
) -> str:
    """
    센서 값으로 설비 고장 확률을 예측합니다.
    위험한지, 고장 날지, 계속 써도 되는지 물으면 값이 하나뿐이어도 이 도구를 씁니다.
    사용자가 말한 값만 넣으세요. 말하지 않은 값은 비워 두면 정상 설비의 평균으로 계산합니다.
    파라미터:
      - air_temperature      : 공기 온도 (K),    예: 298.1
      - process_temperature  : 공정 온도 (K),    예: 308.6
      - rotational_speed     : 회전속도 (RPM),   예: 1551
      - torque               : 토크 (Nm),        예: 42.8
      - tool_wear            : 공구 마모 (분),    예: 100
      - machine_type         : 제품 등급 'L'/'M'/'H' (기본값: 'M')
    """
    given = {
        "air_temperature": air_temperature, "process_temperature": process_temperature,
        "rotational_speed": rotational_speed, "torque": torque, "tool_wear": tool_wear,
    }
    sensor = {k: _NORMAL_AVERAGE[k][1] if v is None else v for k, v in given.items()}
    machine_type = machine_type.upper()
    if machine_type not in TYPE_CODE_MAP:
        machine_type = "M"
    result = predict_failure(**sensor, machine_type=machine_type)

    lines = [
        f"고장 확률  : {result['failure_probability'] * 100:.1f}%",
        f"위험 등급  : {result['risk_level']}",
        f"권장 조치  : {result['action']}",
    ]
    if result["causes"]:
        lines.append("위험 요인  :")
        lines.extend(f"  - {c}" for c in result["causes"])
    assumed = [f"{name} {value:g}{unit}" for k, (name, value, unit) in _NORMAL_AVERAGE.items() if given[k] is None]
    if assumed:
        lines.append(f"대신 넣은 값 (정상 설비 평균): {', '.join(assumed)}")
    lines.append(f"제품 등급  : {machine_type}")

    return "\n".join(lines)


@tool
def get_sensor_thresholds_tool() -> str:
    """
    DB에서 정상 설비와 고장 설비의 센서 평균/범위를 조회합니다.
    현재 입력값이 정상 범위인지 비교할 때 활용합니다.
    """
    engine = create_engine(f"sqlite:///{DB_PATH}")
    query = """
        SELECT
            machine_failure,
            COUNT(*) as cnt,
            ROUND(AVG(air_temperature), 2)      as avg_air,
            ROUND(MIN(air_temperature), 2)      as min_air,
            ROUND(MAX(air_temperature), 2)      as max_air,
            ROUND(AVG(process_temperature), 2)  as avg_proc,
            ROUND(AVG(rotational_speed), 1)     as avg_rpm,
            ROUND(MIN(rotational_speed), 0)     as min_rpm,
            ROUND(MAX(rotational_speed), 0)     as max_rpm,
            ROUND(AVG(torque), 2)               as avg_torque,
            ROUND(MIN(torque), 2)               as min_torque,
            ROUND(MAX(torque), 2)               as max_torque,
            ROUND(AVG(tool_wear), 1)            as avg_wear,
            ROUND(MAX(tool_wear), 0)            as max_wear
        FROM predictive_maintenance
        GROUP BY machine_failure
    """
    with engine.connect() as conn:
        rows = conn.execute(text(query)).fetchall()

    lines = []
    for row in rows:
        label = "고장 설비" if row[0] == 1 else "정상 설비"
        lines += [
            f"[{label}] ({row[1]}건)",
            f"  공기 온도    : 평균 {row[2]}K  (범위 {row[3]}~{row[4]}K)",
            f"  공정 온도    : 평균 {row[5]}K",
            f"  회전속도     : 평균 {row[6]} RPM  (범위 {row[7]}~{row[8]} RPM)",
            f"  토크         : 평균 {row[9]} Nm  (범위 {row[10]}~{row[11]} Nm)",
            f"  공구 마모    : 평균 {row[12]}분  (최대 {row[13]}분)",
        ]
    return "\n".join(lines)


@tool
def get_failure_history_tool(limit: int = 5) -> str:
    """
    DB에서 실제 고장 사례를 조회합니다.
    limit: 조회 건수 (기본값 5)
    """
    engine = create_engine(f"sqlite:///{DB_PATH}")
    query = text("""
        SELECT air_temperature, process_temperature, rotational_speed,
               torque, tool_wear, type,
               twf, hdf, pwf, osf, rnf
        FROM predictive_maintenance
        WHERE machine_failure = 1
        ORDER BY rowid DESC
        LIMIT :limit
    """)
    with engine.connect() as conn:
        rows = conn.execute(query, {"limit": limit}).fetchall()

    type_map = {
        0: "공구 마모",
        1: "방열 불량",
        2: "출력 이상",
        3: "과부하",
        4: "우연한 고장",
    }

    lines = [f"고장 사례 {len(rows)}건:"]
    for i, row in enumerate(rows, 1):
        causes = [type_map[j] for j in range(5) if row[6 + j] == 1]
        cause_str = ", ".join(causes) if causes else "원인 불명"
        lines.append(
            f"  {i}. 공기온도={row[0]}K  공정온도={row[1]}K  "
            f"RPM={row[2]}  토크={row[3]}Nm  마모={row[4]}분  "
            f"타입={row[5]} → {cause_str}"
        )
    return "\n".join(lines)


@tool
def get_failure_type_stats_tool() -> str:
    """
    전체 데이터에서 고장 유형별(공구 마모/방열 불량/출력 이상/과부하/우연한 고장) 통계를 조회합니다.
    """
    engine = create_engine(f"sqlite:///{DB_PATH}")
    query = """
        SELECT
            SUM(twf)             as twf,
            SUM(hdf)             as hdf,
            SUM(pwf)             as pwf,
            SUM(osf)             as osf,
            SUM(rnf)             as rnf,
            SUM(machine_failure) as total_fail
        FROM predictive_maintenance
        WHERE machine_failure = 1
    """
    with engine.connect() as conn:
        row = conn.execute(text(query)).fetchone()

    total = row[5] or 1
    labels = [
        ("공구 마모", row[0]),
        ("방열 불량", row[1]),
        ("출력 이상", row[2]),
        ("과부하", row[3]),
        ("우연한 고장", row[4]),
    ]
    lines = [f"총 고장 {total}건 - 유형별 분포:"]
    for name, cnt in labels:
        pct = (cnt or 0) / total * 100
        lines.append(f"  {name}: {cnt}건 ({pct:.1f}%)")
    return "\n".join(lines)


@tool
def get_defect_history_tool(machine_id: str = "", limit: int = 10) -> str:
    """
    MES에서 최근 불량 이력을 한 건씩 조회합니다. 건수를 비교할 때는 쓰지 않습니다.
    machine_id: 설비 ID 필터 (빈 문자열이면 전체 조회)
    limit: 조회 건수 (기본값 10)
    """
    engine = create_engine(f"sqlite:///{DB_PATH}")
    if machine_id:
        sql = """
            SELECT p.machine_id, p.production_date, p.produced_qty,
                   d.defect_qty, d.defect_rate, d.defect_type
            FROM mes_production p
            JOIN mes_defect d ON p.batch_id = d.batch_id
            WHERE p.machine_id = :mid
            ORDER BY p.production_date DESC
            LIMIT :limit
        """
        params: dict = {"mid": machine_id, "limit": limit}
    else:
        sql = """
            SELECT p.machine_id, p.production_date, p.produced_qty,
                   d.defect_qty, d.defect_rate, d.defect_type
            FROM mes_production p
            JOIN mes_defect d ON p.batch_id = d.batch_id
            ORDER BY p.production_date DESC
            LIMIT :limit
        """
        params = {"limit": limit}

    with engine.connect() as conn:
        rows = conn.execute(text(sql), params).fetchall()

    lines = [f"불량 이력 {len(rows)}건:"]
    for r in rows:
        lines.append(
            f"  {r[0]} | {r[1]} | 생산 {r[2]}개 | "
            f"불량 {r[3]}개 ({r[4]}%) | {r[5]}"
        )
    return "\n".join(lines)


@tool
def get_defect_type_breakdown_tool() -> str:
    """MES 전체 기록에서 불량 유형별 건수·비율·평균 불량률과 설비별 건수를 조회합니다.
    어느 설비에 어떤 불량이 많은지 물으면 이 도구를 씁니다."""
    engine = create_engine(f"sqlite:///{DB_PATH}")
    with engine.connect() as conn:
        rows = conn.execute(text("""
            SELECT defect_type,
                   COUNT(*) AS cnt,
                   ROUND(AVG(defect_rate), 2) AS avg_rate
            FROM mes_defect
            GROUP BY defect_type
            ORDER BY cnt DESC
        """)).fetchall()
        by_machine = conn.execute(text("""
            SELECT d.defect_type, p.machine_id, COUNT(*) AS cnt
            FROM mes_defect d
            JOIN mes_production p ON p.batch_id = d.batch_id
            GROUP BY d.defect_type, p.machine_id
            ORDER BY cnt DESC, p.machine_id
        """)).fetchall()

    total = sum(r[1] for r in rows) or 1
    lines = ["불량 유형별 분포:"]
    for r in rows:
        pct = r[1] / total * 100
        lines.append(f"  {r[0]}: {r[1]}건 ({pct:.1f}%) — 평균 불량률 {r[2]}%")
        machines = [f"{m} {cnt}건" for kind, m, cnt in by_machine if kind == r[0]]
        lines.append(f"    설비별: {', '.join(machines)}")
    return "\n".join(lines)


@tool
def get_machine_parts_tool() -> str:
    """이 CNC 밀링 머신의 부품 종류와 하는 일, 부품마다 관련된 고장 원인, 제품 등급의 뜻을 조회합니다.
    기계 구조나 부품 설명을 물으면 이 도구를 씁니다. 재고로 사 두는 공구는 재고 도구를 씁니다."""
    lines = [f"부품 {len(PARTS)}종:"]
    for name, (_, _, role) in PARTS.items():
        related = [f"{cause}({when})" for code, (cause, when) in CAUSES.items() if name in FAIL_PARTS[code.upper()]]
        lines.append(f"  {name}: {role} | 관련 고장: {', '.join(related)}")
    lines.append("제품 등급: 깎는 제품의 품질. L 낮음, M 보통, H 높음")
    return "\n".join(lines)


TOOLS = [
    predict_failure_tool,
    get_sensor_thresholds_tool,
    get_failure_history_tool,
    get_failure_type_stats_tool,
    get_defect_history_tool,
    get_defect_type_breakdown_tool,
    get_machine_parts_tool,
]
