"""
설비 고장 예측 모델 학습 스크립트

사용할 피처: 5개 센서값 + type_code (총 6개)
제거한 피처: twf, hdf, pwf, osf, rnf (고장 유형 플래그 — 타겟과 직결된 data leakage)
"""

from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sqlalchemy import create_engine

ROOT_DIR = Path(__file__).resolve().parents[1]
DB_PATH = ROOT_DIR / "data" / "predictive_maintenance.db"
MODEL_PATH = ROOT_DIR / "models" / "failure_model.pkl"

FEATURE_COLS = [
    "air_temperature",
    "process_temperature",
    "rotational_speed",
    "torque",
    "tool_wear",
    "type_code",
]
TARGET_COL = "machine_failure"


def train():
    engine = create_engine(f"sqlite:///{DB_PATH}")
    df = pd.read_sql("SELECT * FROM predictive_maintenance", engine)

    X = df[FEATURE_COLS]
    y = df[TARGET_COL]

    print(f"데이터: {len(df)}행  |  고장: {y.sum()}건 ({y.mean()*100:.1f}%)")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    print("\n[분류 리포트]")
    print(classification_report(y_test, y_pred, target_names=["정상", "고장"]))
    print("[혼동 행렬]")
    print(confusion_matrix(y_test, y_pred))

    print("\n[피처 중요도]")
    for feat, imp in sorted(
        zip(FEATURE_COLS, model.feature_importances_), key=lambda x: -x[1]
    ):
        print(f"  {feat:<25} {imp:.4f}")

    joblib.dump(model, MODEL_PATH)
    print(f"\n모델 저장 완료: {MODEL_PATH}")


if __name__ == "__main__":
    train()
