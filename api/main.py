"""
설비 고장 예측 API
실행: uvicorn api.main:app --port 8000   (문서: http://localhost:8000/docs)
"""

from typing import Literal

from fastapi import FastAPI
from pydantic import BaseModel, Field

from models.predictor import predict_failure, suggest_changes

app = FastAPI(title="미리밀링 · CNC 밀링머신 고장 예측 API")


class SensorInput(BaseModel):
    # 허용 범위는 Streamlit 입력칸과 같다
    air_temperature: float = Field(ge=290, le=315, description="공기 온도 (K)", examples=[298.1])
    process_temperature: float = Field(ge=300, le=325, description="공정 온도 (K)", examples=[308.6])
    rotational_speed: float = Field(ge=1000, le=3000, description="회전속도 (RPM)", examples=[1551])
    torque: float = Field(ge=0, le=100, description="토크 (Nm)", examples=[42.8])
    tool_wear: float = Field(ge=0, le=300, description="공구 마모 (분)", examples=[100])
    machine_type: Literal["L", "M", "H"] = Field(description="제품 등급 (L 낮음, M 보통, H 높음)", examples=["M"])


class PredictionResult(BaseModel):
    failure_probability: float
    risk_level: str
    action: str
    failure_types: list[Literal["TWF", "HDF", "PWF", "OSF"]]
    causes: list[str]


class Suggestion(BaseModel):
    changes: dict[str, float]
    failure_probability: float


@app.post("/predict")
def predict(sensor: SensorInput) -> PredictionResult:
    return predict_failure(**sensor.model_dump())


@app.post("/suggest")
def suggest(sensor: SensorInput) -> list[Suggestion]:
    return suggest_changes(**sensor.model_dump())
