"""
고장 판정 기준값(임계값) 비교

학습 데이터 8,000행을 5겹 교차검증해 기준값별 결과를 본다.
테스트 데이터 2,000행은 기준값을 고르는 데 쓰지 않고 마지막 확인에만 쓴다.
"""

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sqlalchemy import create_engine

from train_model import DB_PATH, FEATURE_COLS, TARGET_COL

THRESHOLDS = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]


def compare(y, prob) -> pd.DataFrame:
    rows = []
    for t in THRESHOLDS:
        tn, fp, fn, tp = confusion_matrix(y, prob >= t).ravel()
        rows.append({
            "기준값": t, "찾은 고장": tp, "놓친 고장": fn, "오경보": fp,
            "Recall": round(tp / (tp + fn), 3), "Precision": round(tp / (tp + fp), 3),
        })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    df = pd.read_sql("SELECT * FROM predictive_maintenance", create_engine(f"sqlite:///{DB_PATH}"))
    X_train, X_test, y_train, y_test = train_test_split(
        df[FEATURE_COLS], df[TARGET_COL], test_size=0.2, random_state=42, stratify=df[TARGET_COL]
    )
    # train_model.py와 같은 설정
    model = RandomForestClassifier(
        n_estimators=200, max_depth=10, class_weight="balanced", random_state=42, n_jobs=-1
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_prob = cross_val_predict(model, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
    print(f"[교차검증] 학습 {len(y_train)}행, 고장 {y_train.sum()}건")
    print(compare(y_train, cv_prob).to_string(index=False))

    test_prob = model.fit(X_train, y_train).predict_proba(X_test)[:, 1]
    print(f"\n[테스트] {len(y_test)}행, 고장 {y_test.sum()}건")
    print(compare(y_test, test_prob).to_string(index=False))
