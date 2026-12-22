import pytest
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi.testclient import TestClient

from api.main import app

client = TestClient(app)

NORMAL = {
    "air_temperature": 298.1, "process_temperature": 308.6,
    "rotational_speed": 1551, "torque": 42.8, "tool_wear": 0,
    "machine_type": "M",
}


def test_normal_input_is_low_risk():
    res = client.post("/predict", json=NORMAL)
    assert res.status_code == 200
    body = res.json()
    assert body["failure_probability"] < 0.3
    assert body["risk_level"] == "정상 (LOW)"
    assert body["causes"] == []


def test_overloaded_worn_tool_is_high_risk():
    res = client.post("/predict", json=NORMAL | {
        "rotational_speed": 1300, "torque": 68, "tool_wear": 220, "machine_type": "L",
    })
    body = res.json()
    assert body["failure_probability"] >= 0.6
    assert any("공구 마모" in c for c in body["causes"])


@pytest.mark.parametrize("field", NORMAL)
def test_missing_value_is_rejected(field):
    res = client.post("/predict", json={k: v for k, v in NORMAL.items() if k != field})
    assert res.status_code == 422
    assert res.json()["detail"][0]["loc"] == ["body", field]


@pytest.mark.parametrize("change", [
    {"torque": "높음"},          # 숫자가 아님
    {"machine_type": "X"},       # 없는 등급
    {"tool_wear": -1},           # 범위 아래
    {"tool_wear": 300.1},        # 범위 위
])
def test_invalid_value_is_rejected(change):
    assert client.post("/predict", json=NORMAL | change).status_code == 422


@pytest.mark.parametrize("wear", [0, 300])
def test_boundary_value_is_accepted(wear):
    assert client.post("/predict", json=NORMAL | {"tool_wear": wear}).status_code == 200


def test_agent_tool_returns_same_probability():
    from agents.failure_agent import predict_failure_tool
    prob = client.post("/predict", json=NORMAL).json()["failure_probability"]
    assert f"{prob * 100:.1f}%" in predict_failure_tool.invoke(NORMAL)
