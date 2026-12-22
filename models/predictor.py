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

    causes = []
    if tool_wear > 200:
        causes.append(f"공구 마모 과다 ({tool_wear:g}분 > 200분 임계값)")
    temp_diff = process_temperature - air_temperature
    if temp_diff < 8.6:
        causes.append(f"온도 차이 부족 ({temp_diff:.1f}K — 방열 불량 우려)")
    power_w = torque * rotational_speed * (2 * 3.14159 / 60)
    if not (3500 <= power_w <= 9000):
        causes.append(f"비정상 출력 파워 ({power_w:.0f}W, 정상: 3500~9000W)")

    return {
        "failure_probability": prob,
        "risk_level": _risk_label(prob),
        "action": _action_guide(prob),
        "causes": causes,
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
