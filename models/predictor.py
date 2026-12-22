"""설비 고장 예측 (API와 Agent가 함께 쓰는 계산 부분)"""

from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd

MODEL_PATH = Path(__file__).resolve().parent / "failure_model.pkl"

# type_code: ETL에서 astype('category').cat.codes → 알파벳순 H=0, L=1, M=2
TYPE_CODE_MAP = {"H": 0, "L": 1, "M": 2}


@lru_cache
def _get_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"모델 파일 없음: {MODEL_PATH}\n"
            "python models/train_model.py 를 먼저 실행하세요."
        )
    return joblib.load(MODEL_PATH)


def _risk_label(prob: float) -> str:
    if prob < 0.3:
        return "정상 (LOW)"
    if prob < 0.6:
        return "주의 (MEDIUM)"
    if prob < 0.8:
        return "경고 (HIGH)"
    return "위험 (CRITICAL)"


def _action_guide(prob: float) -> str:
    if prob >= 0.8:
        return "즉시 가동 중단 및 점검 필요"
    if prob >= 0.6:
        return "24시간 내 점검 필요"
    if prob >= 0.3:
        return "이번 주 내 정기 점검 권장"
    return "정상 가동 유지"


# 과부하 한도: 공구 마모(분) × 토크(Nm). 품질이 낮은 등급일수록 낮다
OVERLOAD_LIMIT = {"L": 11000, "M": 12000, "H": 13000}


def check_failure_types(
    air_temperature: float,
    process_temperature: float,
    rotational_speed: float,
    torque: float,
    tool_wear: float,
    machine_type: str,
) -> dict[str, str]:
    """기준을 벗어난 고장 유형과 그 이유. 모델이 아니라 규칙으로 판정한다."""
    found = {}
    if tool_wear > 200:
        found["TWF"] = f"공구 마모 과다 ({tool_wear:g}분, 기준 200분 이하)"

    temp_diff = round(process_temperature - air_temperature, 1)
    if temp_diff < 8.6 and rotational_speed < 1380:
        found["HDF"] = (f"방열 부족 (온도 차이 {temp_diff:.1f}K, 회전속도 {rotational_speed:,.0f}RPM. "
                        "기준 8.6K 이상 또는 1,380RPM 이상)")

    power_w = torque * rotational_speed * (2 * 3.14159 / 60)
    if not (3500 <= power_w <= 9000):
        found["PWF"] = f"출력 이상 ({power_w:,.0f}W, 기준 3,500~9,000W)"

    load, limit = tool_wear * torque, OVERLOAD_LIMIT[machine_type]
    if load > limit:
        found["OSF"] = f"과부하 (공구 마모 × 토크 {load:,.0f}, {machine_type} 등급 기준 {limit:,} 이하)"
    return found


def predict_failure(
    air_temperature: float,
    process_temperature: float,
    rotational_speed: float,
    torque: float,
    tool_wear: float,
    machine_type: str,
) -> dict:
    features = pd.DataFrame([{
        "air_temperature": air_temperature,
        "process_temperature": process_temperature,
        "rotational_speed": rotational_speed,
        "torque": torque,
        "tool_wear": tool_wear,
        "type_code": TYPE_CODE_MAP[machine_type],
    }])
    prob = float(_get_model().predict_proba(features)[0][1])

    found = check_failure_types(air_temperature, process_temperature, rotational_speed,
                                torque, tool_wear, machine_type)

    return {
        "failure_probability": prob,
        "risk_level": _risk_label(prob),
        "action": _action_guide(prob),
        "failure_types": list(found),
        "causes": list(found.values()),
    }


TARGET_PROB = 0.3  # 이보다 낮으면 "정상" 등급


def suggest_changes(
    air_temperature: float,
    process_temperature: float,
    rotational_speed: float,
    torque: float,
    tool_wear: float,
    machine_type: str,
) -> list[dict]:
    """
    위험한 조건일 때, 조건을 바꾸면 고장 확률이 얼마가 되는지 모델로 다시 계산한다.

    - 공구 교체는 효과가 작아도 항상 보여 준다.
    - 토크와 회전속도는 정상 등급이 되는 가장 가까운 값을 찾고, 없으면 뺀다.
    - 하나만 바꿔서는 정상이 되지 않으면 공구 교체와 토크를 함께 바꿔 본다.
    """
    now = {
        "air_temperature": air_temperature,
        "process_temperature": process_temperature,
        "rotational_speed": rotational_speed,
        "torque": torque,
        "tool_wear": tool_wear,
        "type_code": TYPE_CODE_MAP[machine_type],
    }

    def probs(changes: list[dict]) -> list[float]:
        return _get_model().predict_proba(pd.DataFrame([now | c for c in changes]))[:, 1].tolist()

    def nearest_safe(key: str, values: list[float], also: dict) -> list[dict]:
        changes = [also | {key: v} for v in values]
        p = probs(changes)
        # 한 값만 우연히 낮은 경우를 피하려고 앞뒤 값도 정상일 때만 고른다
        safe = [
            {"changes": changes[i], "failure_probability": p[i]}
            for i in range(1, len(p) - 1) if max(p[i - 1:i + 2]) < TARGET_PROB
        ]
        return [min(safe, key=lambda r: abs(r["changes"][key] - now[key]))] if safe else []

    if probs([{}])[0] < TARGET_PROB:
        return []

    # 토크는 출력이 모자랄 때(3,500W 미만)만 올리는 쪽을 찾는다
    power_w = torque * rotational_speed * (2 * 3.14159 / 60)
    torques = [float(t) for t in range(101) if (t > torque) == (power_w < 3500)]
    speeds = [float(r) for r in range(1000, 3001, 25)]
    new_tool = {"tool_wear": 0.0}

    found = [{"changes": new_tool, "failure_probability": probs([new_tool])[0]}]
    found += nearest_safe("torque", torques, {}) + nearest_safe("rotational_speed", speeds, {})
    if min(r["failure_probability"] for r in found) >= TARGET_PROB:
        found += nearest_safe("torque", torques, new_tool)
    return sorted(found, key=lambda r: r["failure_probability"])
