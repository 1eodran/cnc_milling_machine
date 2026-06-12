# CNC 밀링 머신 AI Agent 시스템 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 합성 ERP/MES 데이터를 생성·적재하고, 생산불량 Agent(6 tools)와 구매수요예측 Agent(4 tools)를 구현한 뒤, Streamlit 4탭 UI(인라인 센서 입력, CNC 다이어그램 마커, 영구 채팅 이력, SVG 히트맵)로 통합한다.

**Architecture:** 합성 CSV → `pipeline/etl.py` → SQLite(5 테이블) → 두 Agent(Groq LLM + LangChain tool-calling) → Streamlit 4탭 앱. ETL 레이어만 교체하면 실제 SAP ERP/MES 연결 가능.

**Tech Stack:** Python 3.10+, pandas, SQLite+SQLAlchemy, LangChain(ChatGroq bind_tools), scikit-learn RandomForest, Streamlit, Plotly, pytest

---

## File Map

| 파일 | 상태 | 역할 |
|---|---|---|
| `data/generate_erp.py` | 신규 | 합성 ERP CSV 생성 |
| `data/generate_mes.py` | 신규 | 합성 MES CSV 생성 |
| `pipeline/etl.py` | 수정 | ERP/MES/chat_history 테이블 추가 |
| `agents/procurement_agent.py` | 신규 | 구매수요예측 Agent (4 tools) |
| `agents/failure_agent.py` | 수정 | MES 도구 2개 추가 |
| `app.py` | 전면 개편 | 4탭 Streamlit UI |
| `assets/` | 신규 디렉토리 | CNC 이미지 저장 위치 |
| `tests/test_etl.py` | 신규 | ETL 테이블 생성 검증 |
| `tests/test_procurement_agent.py` | 신규 | 구매 Agent 도구 검증 |
| `tests/test_failure_agent_mes.py` | 신규 | MES 도구 검증 |
| `requirements.txt` | 수정 | Pillow 추가 |

---

## Task 1: 프로젝트 스캐폴딩

**Files:**
- Create: `assets/.gitkeep`
- Create: `tests/__init__.py`
- Modify: `requirements.txt`

- [ ] **Step 1: assets/ 폴더와 tests/ 폴더 생성**

```
side_project/
├── assets/          ← 신규 (CNC 이미지 보관용)
└── tests/           ← 신규 (pytest 테스트)
```

PowerShell에서 실행:
```powershell
New-Item -ItemType Directory -Force "assets"
New-Item -ItemType Directory -Force "tests"
New-Item -ItemType File -Force "assets\.gitkeep"
New-Item -ItemType File -Force "tests\__init__.py"
```

- [ ] **Step 2: requirements.txt에 Pillow 추가**

`requirements.txt` 전체를 다음으로 교체:
```
pandas
sqlalchemy
requests
pydantic
python-dotenv
jupyter
scikit-learn
joblib
langchain>=0.1.0
langchain-groq
langchain-core
langchain-community
streamlit
plotly
Pillow
pytest
```

(`psycopg2-binary` 제거 — SQLite 사용, PostgreSQL 불필요)

- [ ] **Step 3: 패키지 설치**

```powershell
.venv\Scripts\pip.exe install Pillow pytest
```

Expected: `Successfully installed Pillow-... pytest-...`

- [ ] **Step 4: Commit**

```powershell
git add requirements.txt assets\.gitkeep tests\__init__.py
git commit -m "chore: add assets/ and tests/ scaffold, add Pillow+pytest"
```

---

## Task 2: 합성 ERP 데이터 생성

**Files:**
- Create: `data/generate_erp.py`
- Create: `tests/test_generate_erp.py`

공구 5종의 6개월치 주문 이력을 생성한다. 각 행이 하나의 주문 이벤트이며, `stock_qty`는 해당 주문 후 재고량이다.

- [ ] **Step 1: 테스트 먼저 작성**

`tests/test_generate_erp.py`:
```python
import pandas as pd
import pytest
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def test_generate_erp_schema(tmp_path):
    from data.generate_erp import generate_erp
    generate_erp(output_dir=tmp_path)
    df = pd.read_csv(tmp_path / "erp_inventory.csv")
    required = {"tool_id", "tool_name", "stock_qty", "order_date",
                "order_qty", "unit_price", "avg_daily_usage", "lead_time_days"}
    assert required.issubset(df.columns)
    assert len(df) >= 5          # 최소 5개 공구
    assert (df["stock_qty"] >= 0).all()
    assert (df["order_qty"] > 0).all()
```

- [ ] **Step 2: 테스트 실패 확인**

```powershell
.venv\Scripts\pytest.exe tests/test_generate_erp.py -v
```

Expected: `FAILED` (ModuleNotFoundError — 아직 파일 없음)

- [ ] **Step 3: `data/generate_erp.py` 작성**

```python
"""합성 ERP 재고·주문 데이터 생성"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent

_TOOLS = [
    {"tool_id": "T001", "tool_name": "엔드밀 10mm", "unit_price": 15000,
     "lead_time_days": 7,  "avg_daily_usage": 3.2},
    {"tool_id": "T002", "tool_name": "드릴 8mm",    "unit_price":  8000,
     "lead_time_days": 5,  "avg_daily_usage": 2.8},
    {"tool_id": "T003", "tool_name": "인서트",       "unit_price":  5000,
     "lead_time_days": 3,  "avg_daily_usage": 5.0},
    {"tool_id": "T004", "tool_name": "엔드밀 6mm",  "unit_price": 12000,
     "lead_time_days": 7,  "avg_daily_usage": 2.0},
    {"tool_id": "T005", "tool_name": "드릴 12mm",   "unit_price": 10000,
     "lead_time_days": 5,  "avg_daily_usage": 1.5},
]


def generate_erp(output_dir: Path = ROOT) -> None:
    rng = np.random.default_rng(42)
    rows = []
    start = pd.Timestamp("2024-01-01")
    end   = pd.Timestamp("2024-06-30")

    for t in _TOOLS:
        stock = int(rng.integers(30, 80))
        date  = start

        while date <= end:
            gap   = int(rng.integers(25, 50))          # 주문 간격 (일)
            date += pd.Timedelta(days=gap)
            if date > end:
                break
            order_qty = int(rng.integers(60, 150))
            consumed  = int(t["avg_daily_usage"] * gap)
            stock     = max(0, stock - consumed) + order_qty  # 주문 후 재고

            rows.append({
                **t,
                "stock_qty":  stock,
                "order_date": date.strftime("%Y-%m-%d"),
                "order_qty":  order_qty,
            })

    df = pd.DataFrame(rows)
    df.to_csv(output_dir / "erp_inventory.csv", index=False, encoding="utf-8-sig")
    print(f"ERP 생성 완료: {len(df)}행 → {output_dir / 'erp_inventory.csv'}")


if __name__ == "__main__":
    generate_erp()
```

- [ ] **Step 4: 테스트 통과 확인**

```powershell
.venv\Scripts\pytest.exe tests/test_generate_erp.py -v
```

Expected: `PASSED`

- [ ] **Step 5: 실제 데이터 생성**

```powershell
.venv\Scripts\python.exe data/generate_erp.py
```

Expected: `ERP 생성 완료: XX행 → ...\data\erp_inventory.csv`

- [ ] **Step 6: Commit**

```powershell
git add data/generate_erp.py tests/test_generate_erp.py
git commit -m "feat: add ERP synthetic data generator"
```

---

## Task 3: 합성 MES 데이터 생성

**Files:**
- Create: `data/generate_mes.py`
- Create: `tests/test_generate_mes.py`

6개월(180일) × 설비 3대 × 교대 2회 = 배치 약 1,080건. machine_failure=1인 날짜의 배치는 불량률 3~5배 높게 설정.

- [ ] **Step 1: 테스트 먼저 작성**

`tests/test_generate_mes.py`:
```python
import pandas as pd
import pytest
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def test_generate_mes_schema(tmp_path):
    from data.generate_mes import generate_mes
    generate_mes(output_dir=tmp_path)

    prod = pd.read_csv(tmp_path / "mes_production.csv")
    defect = pd.read_csv(tmp_path / "mes_defect.csv")

    assert {"batch_id", "machine_id", "production_date", "produced_qty", "shift"}.issubset(prod.columns)
    assert {"batch_id", "defect_qty", "defect_rate", "defect_type"}.issubset(defect.columns)
    assert len(prod) == len(defect)
    assert (defect["defect_rate"] >= 0).all()


def test_failure_date_has_higher_defect(tmp_path):
    """고장 날짜의 배치는 정상 날짜보다 평균 불량률이 높아야 한다."""
    from data.generate_mes import generate_mes
    generate_mes(output_dir=tmp_path, sensor_csv=None)   # sensor_csv=None → 모든 날짜 정상 처리

    from data.generate_mes import generate_mes as gm2
    # 고장 날짜 주입: 2024-01-15, 2024-02-20
    gm2(output_dir=tmp_path / "with_fail",
        sensor_csv=None,
        forced_failure_dates={"2024-01-15", "2024-02-20"})

    tmp_path_with = tmp_path / "with_fail"
    prod_w = pd.read_csv(tmp_path_with / "mes_production.csv")
    defect_w = pd.read_csv(tmp_path_with / "mes_defect.csv")
    merged = prod_w.merge(defect_w, on="batch_id")
    fail_avg = merged[merged["production_date"].isin(["2024-01-15", "2024-02-20"])]["defect_rate"].mean()
    normal_avg = merged[~merged["production_date"].isin(["2024-01-15", "2024-02-20"])]["defect_rate"].mean()
    assert fail_avg > normal_avg * 2
```

- [ ] **Step 2: 테스트 실패 확인**

```powershell
.venv\Scripts\pytest.exe tests/test_generate_mes.py -v
```

Expected: `FAILED`

- [ ] **Step 3: `data/generate_mes.py` 작성**

```python
"""합성 MES 생산·불량 데이터 생성"""
from pathlib import Path
from typing import Optional, Set

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
_SENSOR_CSV = ROOT / "predictive_maintenance.csv"

_DEFECT_TYPES = ["치수불량", "표면불량", "파손", "버(burr) 발생", "기타"]
_MACHINES     = ["M001", "M002", "M003"]
_SHIFTS       = ["주간", "야간"]


def _load_failure_dates(sensor_csv: Optional[Path]) -> Set[str]:
    """센서 CSV에서 machine_failure=1인 가상 날짜 집합 반환"""
    if sensor_csv is None or not Path(sensor_csv).exists():
        return set()
    df = pd.read_csv(sensor_csv)
    # 컬럼명 정규화
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
    total = len(df)
    dates = pd.date_range("2024-01-01", periods=total, freq="4h")
    df["vdate"] = dates
    fail = df[df["machine_failure"] == 1]["vdate"].dt.strftime("%Y-%m-%d")
    return set(fail.unique())


def generate_mes(
    output_dir: Path = ROOT,
    sensor_csv: Optional[Path] = _SENSOR_CSV,
    forced_failure_dates: Optional[Set[str]] = None,
) -> None:
    rng = np.random.default_rng(42)
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    failure_dates = forced_failure_dates if forced_failure_dates is not None \
                    else _load_failure_dates(sensor_csv)

    prod_rows: list = []
    defect_rows: list = []

    date = pd.Timestamp("2024-01-01")
    end  = pd.Timestamp("2024-06-30")

    while date <= end:
        date_str = date.strftime("%Y-%m-%d")
        is_fail  = date_str in failure_dates

        for machine_id in _MACHINES:
            for shift in _SHIFTS:
                batch_id    = f"B{date.strftime('%Y%m%d')}-{machine_id}-{shift[0]}"
                produced    = int(rng.integers(400, 601))
                defect_rate = float(
                    rng.uniform(5.0, 15.0) if is_fail else rng.uniform(0.5, 3.0)
                )
                defect_qty  = max(1, int(produced * defect_rate / 100))
                defect_type = str(rng.choice(_DEFECT_TYPES))

                prod_rows.append({
                    "batch_id":        batch_id,
                    "machine_id":      machine_id,
                    "production_date": date_str,
                    "produced_qty":    produced,
                    "shift":           shift,
                })
                defect_rows.append({
                    "batch_id":    batch_id,
                    "defect_qty":  defect_qty,
                    "defect_rate": round(defect_rate, 2),
                    "defect_type": defect_type,
                })

        date += pd.Timedelta(days=1)

    pd.DataFrame(prod_rows).to_csv(output_dir / "mes_production.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(defect_rows).to_csv(output_dir / "mes_defect.csv",   index=False, encoding="utf-8-sig")
    print(f"MES 생성 완료: {len(prod_rows)}배치 → {output_dir}")


if __name__ == "__main__":
    generate_mes()
```

- [ ] **Step 4: 테스트 통과 확인**

```powershell
.venv\Scripts\pytest.exe tests/test_generate_mes.py -v
```

Expected: `2 passed`

- [ ] **Step 5: 실제 데이터 생성**

```powershell
.venv\Scripts\python.exe data/generate_mes.py
```

Expected: `MES 생성 완료: 1080배치 → ...\data`

- [ ] **Step 6: Commit**

```powershell
git add data/generate_mes.py tests/test_generate_mes.py
git commit -m "feat: add MES synthetic data generator"
```

---

## Task 4: ETL 확장 — ERP/MES/chat_history 테이블 추가

**Files:**
- Modify: `pipeline/etl.py` (함수 3개 추가, `__main__` 수정)
- Create: `tests/test_etl.py`

- [ ] **Step 1: 테스트 먼저 작성**

`tests/test_etl.py`:
```python
import sqlite3
from pathlib import Path
import pandas as pd
import pytest
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


@pytest.fixture
def tmp_db(tmp_path):
    """테스트용 임시 SQLite DB 경로"""
    return tmp_path / "test.db"


@pytest.fixture
def erp_csv(tmp_path):
    df = pd.DataFrame([{
        "tool_id": "T001", "tool_name": "엔드밀 10mm", "stock_qty": 50,
        "order_date": "2024-01-15", "order_qty": 100, "unit_price": 15000,
        "avg_daily_usage": 3.2, "lead_time_days": 7,
    }])
    path = tmp_path / "erp_inventory.csv"
    df.to_csv(path, index=False)
    return path


@pytest.fixture
def mes_csvs(tmp_path):
    prod = pd.DataFrame([{
        "batch_id": "B20240115-M001-주", "machine_id": "M001",
        "production_date": "2024-01-15", "produced_qty": 500, "shift": "주간",
    }])
    defect = pd.DataFrame([{
        "batch_id": "B20240115-M001-주", "defect_qty": 10,
        "defect_rate": 2.0, "defect_type": "치수불량",
    }])
    prod.to_csv(tmp_path / "mes_production.csv", index=False)
    defect.to_csv(tmp_path / "mes_defect.csv", index=False)
    return tmp_path


def test_load_erp(tmp_db, erp_csv):
    from pipeline.etl import load_erp
    load_erp(erp_csv, tmp_db)
    conn = sqlite3.connect(tmp_db)
    rows = conn.execute("SELECT * FROM erp_inventory").fetchall()
    conn.close()
    assert len(rows) == 1


def test_load_mes(tmp_db, mes_csvs):
    from pipeline.etl import load_mes
    load_mes(mes_csvs / "mes_production.csv", mes_csvs / "mes_defect.csv", tmp_db)
    conn = sqlite3.connect(tmp_db)
    prod   = conn.execute("SELECT COUNT(*) FROM mes_production").fetchone()[0]
    defect = conn.execute("SELECT COUNT(*) FROM mes_defect").fetchone()[0]
    conn.close()
    assert prod == 1
    assert defect == 1


def test_create_chat_history(tmp_db):
    from pipeline.etl import create_chat_history_table
    create_chat_history_table(tmp_db)
    conn = sqlite3.connect(tmp_db)
    tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
    conn.close()
    assert "chat_history" in tables
```

- [ ] **Step 2: 테스트 실패 확인**

```powershell
.venv\Scripts\pytest.exe tests/test_etl.py -v
```

Expected: `3 FAILED` (ImportError — 함수들 아직 없음)

- [ ] **Step 3: `pipeline/etl.py` 수정**

기존 파일 하단에 다음 함수들을 추가하고 `__main__` 블록을 교체:

```python
# ─── 기존 extract / transform / load 함수는 유지 ───────────────────


def load_erp(erp_csv: Path, sqlite_path: Path = SQLITE_PATH) -> None:
    """ERP 재고/주문 CSV → erp_inventory 테이블"""
    if not Path(erp_csv).exists():
        print(f"[SKIP] ERP CSV 없음: {erp_csv}")
        return
    df = pd.read_csv(erp_csv)
    engine = create_engine(f"sqlite:///{sqlite_path}")
    df.to_sql("erp_inventory", con=engine, if_exists="replace", index=False)
    print(f"erp_inventory: {len(df)}행 적재 완료")


def load_mes(prod_csv: Path, defect_csv: Path, sqlite_path: Path = SQLITE_PATH) -> None:
    """MES 생산/불량 CSV → mes_production, mes_defect 테이블"""
    for csv_path, table in [(prod_csv, "mes_production"), (defect_csv, "mes_defect")]:
        if not Path(csv_path).exists():
            print(f"[SKIP] MES CSV 없음: {csv_path}")
            continue
        df = pd.read_csv(csv_path)
        engine = create_engine(f"sqlite:///{sqlite_path}")
        df.to_sql(table, con=engine, if_exists="replace", index=False)
        print(f"{table}: {len(df)}행 적재 완료")


def create_chat_history_table(sqlite_path: Path = SQLITE_PATH) -> None:
    """chat_history 테이블 생성 (없을 때만)"""
    engine = create_engine(f"sqlite:///{sqlite_path}")
    with engine.connect() as conn:
        conn.execute(__import__("sqlalchemy").text("""
            CREATE TABLE IF NOT EXISTS chat_history (
                id         INTEGER PRIMARY KEY AUTOINCREMENT,
                role       TEXT NOT NULL,
                content    TEXT NOT NULL,
                agent      TEXT NOT NULL DEFAULT 'unknown',
                created_at TEXT NOT NULL DEFAULT (datetime('now', 'localtime'))
            )
        """))
        conn.commit()
    print("chat_history 테이블 준비 완료")


if __name__ == "__main__":
    # 1. 기존 센서 데이터
    raw_df = extract()
    cleaned_df = transform(raw_df)
    load(cleaned_df)
    print(f"predictive_maintenance: {len(cleaned_df)}행 적재 완료")

    # 2. ERP
    load_erp(ROOT_DIR / "data" / "erp_inventory.csv")

    # 3. MES
    load_mes(
        ROOT_DIR / "data" / "mes_production.csv",
        ROOT_DIR / "data" / "mes_defect.csv",
    )

    # 4. 채팅 이력 테이블
    create_chat_history_table()
```

- [ ] **Step 4: 테스트 통과 확인**

```powershell
.venv\Scripts\pytest.exe tests/test_etl.py -v
```

Expected: `3 passed`

- [ ] **Step 5: 전체 파이프라인 실행**

```powershell
.venv\Scripts\python.exe pipeline/etl.py
```

Expected (순서대로 출력):
```
predictive_maintenance: 9999행 적재 완료
erp_inventory: XX행 적재 완료
mes_production: 1080행 적재 완료
mes_defect: 1080행 적재 완료
chat_history 테이블 준비 완료
```

- [ ] **Step 6: Commit**

```powershell
git add pipeline/etl.py tests/test_etl.py
git commit -m "feat: expand ETL with ERP/MES/chat_history tables"
```

---

## Task 5: 구매수요예측 Agent 구현

**Files:**
- Create: `agents/procurement_agent.py`
- Create: `tests/test_procurement_agent.py`

- [ ] **Step 1: 테스트 먼저 작성**

`tests/test_procurement_agent.py`:
```python
import sqlite3
import pytest
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


@pytest.fixture
def erp_db(tmp_path):
    """도구 테스트용 최소 ERP DB"""
    db = tmp_path / "test.db"
    conn = sqlite3.connect(db)
    conn.execute("""
        CREATE TABLE erp_inventory (
            tool_id TEXT, tool_name TEXT, stock_qty INTEGER,
            order_date TEXT, order_qty INTEGER, unit_price INTEGER,
            avg_daily_usage REAL, lead_time_days INTEGER
        )
    """)
    conn.execute("""
        INSERT INTO erp_inventory VALUES
        ('T001','엔드밀 10mm',45,'2024-06-01',100,15000,3.2,7),
        ('T002','드릴 8mm',   12,'2024-06-05', 80, 8000,2.8,5)
    """)
    conn.commit()
    conn.close()
    return db


def _patch_db(monkeypatch, module_name, db_path):
    import importlib, agents.procurement_agent as m
    monkeypatch.setattr(m, "DB_PATH", db_path)


def test_get_inventory_status(monkeypatch, erp_db):
    import agents.procurement_agent as m
    monkeypatch.setattr(m, "DB_PATH", erp_db)
    result = m.get_inventory_status_tool.invoke({})
    assert "T001" in result
    assert "T002" in result
    assert "재고" in result


def test_get_order_history(monkeypatch, erp_db):
    import agents.procurement_agent as m
    monkeypatch.setattr(m, "DB_PATH", erp_db)
    result = m.get_order_history_tool.invoke({"tool_id": "T001"})
    assert "T001" in result
    assert "2024-06-01" in result


def test_predict_depletion(monkeypatch, erp_db):
    import agents.procurement_agent as m
    monkeypatch.setattr(m, "DB_PATH", erp_db)
    result = m.predict_tool_depletion_tool.invoke({})
    assert "소진" in result
    assert "T001" in result or "엔드밀" in result


def test_recommend_order(monkeypatch, erp_db):
    import agents.procurement_agent as m
    monkeypatch.setattr(m, "DB_PATH", erp_db)
    result = m.recommend_order_tool.invoke({})
    assert isinstance(result, str)
    assert len(result) > 0
```

- [ ] **Step 2: 테스트 실패 확인**

```powershell
.venv\Scripts\pytest.exe tests/test_procurement_agent.py -v
```

Expected: `4 FAILED`

- [ ] **Step 3: `agents/procurement_agent.py` 작성**

```python
"""
구매수요예측 Agent

도구 4개:
  1. get_inventory_status_tool   — 공구별 재고 현황
  2. get_order_history_tool      — 주문 이력
  3. predict_tool_depletion_tool — 소진 예상일
  4. recommend_order_tool        — 주문 권장
"""
from datetime import date, timedelta
from pathlib import Path

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_groq import ChatGroq
from sqlalchemy import create_engine, text

ROOT_DIR = Path(__file__).resolve().parents[1]
DB_PATH  = ROOT_DIR / "data" / "predictive_maintenance.db"

_LATEST_SQL = """
    SELECT e.tool_id, e.tool_name, e.stock_qty,
           e.avg_daily_usage, e.lead_time_days, e.unit_price
    FROM erp_inventory e
    JOIN (
        SELECT tool_id, MAX(order_date) AS max_date
        FROM erp_inventory
        GROUP BY tool_id
    ) latest ON e.tool_id = latest.tool_id
            AND e.order_date = latest.max_date
"""


@tool
def get_inventory_status_tool() -> str:
    """공구별 현재 재고량, 일평균 소모량, 예상 소진일(일수), 납기일을 조회합니다."""
    engine = create_engine(f"sqlite:///{DB_PATH}")
    with engine.connect() as conn:
        rows = conn.execute(text(_LATEST_SQL)).fetchall()

    lines = ["공구별 재고 현황:"]
    for r in rows:
        days_left = round(r[2] / r[3]) if r[3] > 0 else 999
        lines.append(
            f"  {r[0]} {r[1]}: 재고 {r[2]}개 | 일소모 {r[3]}개 | "
            f"소진까지 {days_left}일 | 납기 {r[4]}일 | 단가 {r[5]:,}원"
        )
    return "\n".join(lines)


@tool
def get_order_history_tool(tool_id: str = "") -> str:
    """
    과거 주문 이력을 조회합니다.
    tool_id: 특정 공구 ID 필터 (빈 문자열이면 전체)
    """
    engine = create_engine(f"sqlite:///{DB_PATH}")
    sql = """
        SELECT tool_id, tool_name, order_date, order_qty, unit_price
        FROM erp_inventory
        {where}
        ORDER BY order_date DESC
        LIMIT 20
    """
    params: dict = {}
    if tool_id:
        sql = sql.format(where="WHERE tool_id = :tid")
        params["tid"] = tool_id
    else:
        sql = sql.format(where="")

    with engine.connect() as conn:
        rows = conn.execute(text(sql), params).fetchall()

    lines = [f"주문 이력 {len(rows)}건:"]
    for r in rows:
        lines.append(
            f"  {r[0]} {r[1]}: {r[2]} — {r[3]}개 주문 ({r[4]:,}원/개)"
        )
    return "\n".join(lines)


@tool
def predict_tool_depletion_tool() -> str:
    """
    현재 재고와 일소모량으로 각 공구의 소진 예상일을 계산합니다.
    납기일을 고려한 주문 마감일도 포함합니다.
    """
    engine = create_engine(f"sqlite:///{DB_PATH}")
    with engine.connect() as conn:
        rows = conn.execute(text(_LATEST_SQL)).fetchall()

    today = date.today()
    lines = ["재고 소진 예측:"]
    for r in rows:
        if r[3] <= 0:
            continue
        days_left       = r[2] / r[3]
        depletion_date  = today + timedelta(days=days_left)
        order_deadline  = depletion_date - timedelta(days=r[4])
        if order_deadline <= today:
            urgency = "긴급"
        elif order_deadline <= today + timedelta(days=7):
            urgency = "주의"
        else:
            urgency = "정상"
        lines.append(
            f"  {r[0]} {r[1]}: {round(days_left)}일 후 소진 "
            f"({depletion_date.strftime('%m/%d')}) | "
            f"주문 마감 {order_deadline.strftime('%m/%d')} [{urgency}]"
        )
    return "\n".join(lines)


@tool
def recommend_order_tool() -> str:
    """
    납기일·소진 예상일 기준으로 지금 주문해야 할 공구 목록과 권장 수량을 반환합니다.
    안전재고 기준: 납기일 × 일소모량 × 1.5배
    주문 수량: 30일치 수요 + 안전재고
    """
    engine = create_engine(f"sqlite:///{DB_PATH}")
    with engine.connect() as conn:
        rows = conn.execute(text(_LATEST_SQL)).fetchall()

    today = date.today()
    urgent, safe = [], []

    for r in rows:
        if r[3] <= 0:
            continue
        days_left      = r[2] / r[3]
        order_deadline = today + timedelta(days=days_left - r[4])
        safety_stock   = r[4] * r[3] * 1.5
        recommended    = int(r[3] * 30 + safety_stock)
        total_cost     = recommended * r[5]

        line = (f"  {r[0]} {r[1]}: {recommended}개 "
                f"(총 {total_cost:,}원) — 마감 {order_deadline.strftime('%m/%d')}")
        if order_deadline <= today + timedelta(days=7):
            urgent.append(line)
        else:
            safe.append(f"  {r[0]} {r[1]}: 여유 있음 ({round(days_left)}일 후 소진)")

    lines = ["주문 권장:"]
    if urgent:
        lines.append("[이번 주 주문 필요]")
        lines.extend(urgent)
    else:
        lines.append("  현재 긴급 주문 필요 공구 없음")
    if safe:
        lines.append("[여유 공구]")
        lines.extend(safe)
    return "\n".join(lines)


TOOLS    = [get_inventory_status_tool, get_order_history_tool,
            predict_tool_depletion_tool, recommend_order_tool]
_TOOL_MAP = {t.name: t for t in TOOLS}

_SYSTEM_PROMPT = (
    "당신은 제조 공장 구매 담당 AI입니다. "
    "공구 재고 현황, 주문 이력, 소진 예측 도구를 적극 활용하여 "
    "최적 구매 시점과 수량을 권장합니다. 반드시 한국어로 답변합니다."
)


def run_procurement_agent(user_input: str) -> str:
    """구매수요예측 에이전트를 실행합니다."""
    llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0)
    llm_with_tools = llm.bind_tools(TOOLS)
    messages = [SystemMessage(content=_SYSTEM_PROMPT), HumanMessage(content=user_input)]

    for _ in range(10):
        response = llm_with_tools.invoke(messages)
        messages.append(response)
        if not response.tool_calls:
            return response.content
        for tc in response.tool_calls:
            result = _TOOL_MAP[tc["name"]].invoke(tc["args"])
            messages.append(ToolMessage(content=str(result), tool_call_id=tc["id"]))

    return messages[-1].content if messages else ""


if __name__ == "__main__":
    from dotenv import load_dotenv
    load_dotenv(ROOT_DIR / ".env")
    print(run_procurement_agent("현재 재고 현황을 분석하고 주문이 필요한 공구를 알려줘."))
```

- [ ] **Step 4: 테스트 통과 확인**

```powershell
.venv\Scripts\pytest.exe tests/test_procurement_agent.py -v
```

Expected: `4 passed`

- [ ] **Step 5: Commit**

```powershell
git add agents/procurement_agent.py tests/test_procurement_agent.py
git commit -m "feat: add procurement agent with 4 tools"
```

---

## Task 6: failure_agent.py — MES 도구 2개 추가

**Files:**
- Modify: `agents/failure_agent.py`
- Create: `tests/test_failure_agent_mes.py`

- [ ] **Step 1: 테스트 먼저 작성**

`tests/test_failure_agent_mes.py`:
```python
import sqlite3
import pytest
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


@pytest.fixture
def mes_db(tmp_path):
    db = tmp_path / "test.db"
    conn = sqlite3.connect(db)
    conn.execute("""
        CREATE TABLE mes_production (
            batch_id TEXT, machine_id TEXT, production_date TEXT,
            produced_qty INTEGER, shift TEXT
        )
    """)
    conn.execute("""
        CREATE TABLE mes_defect (
            batch_id TEXT, defect_qty INTEGER, defect_rate REAL, defect_type TEXT
        )
    """)
    conn.execute("""
        INSERT INTO mes_production VALUES
        ('B001','M001','2024-01-15',500,'주간'),
        ('B002','M001','2024-01-16',480,'주간')
    """)
    conn.execute("""
        INSERT INTO mes_defect VALUES
        ('B001',25,5.0,'치수불량'),
        ('B002', 5,1.0,'표면불량')
    """)
    conn.commit()
    conn.close()
    return db


def test_get_defect_history(monkeypatch, mes_db):
    import agents.failure_agent as m
    monkeypatch.setattr(m, "DB_PATH", mes_db)
    result = m.get_defect_history_tool.invoke({"machine_id": "M001", "limit": 10})
    assert "M001" in result
    assert "치수불량" in result or "표면불량" in result


def test_get_defect_type_breakdown(monkeypatch, mes_db):
    import agents.failure_agent as m
    monkeypatch.setattr(m, "DB_PATH", mes_db)
    result = m.get_defect_type_breakdown_tool.invoke({})
    assert "치수불량" in result
    assert "표면불량" in result
```

- [ ] **Step 2: 테스트 실패 확인**

```powershell
.venv\Scripts\pytest.exe tests/test_failure_agent_mes.py -v
```

Expected: `2 FAILED`

- [ ] **Step 3: `agents/failure_agent.py` 수정 — 도구 2개 추가**

파일 하단 `TOOLS = [...]` 앞에 다음 두 함수를 추가:

```python
@tool
def get_defect_history_tool(machine_id: str = "", limit: int = 10) -> str:
    """
    MES에서 설비별 불량 이력을 조회합니다.
    machine_id: 설비 ID 필터 (빈 문자열이면 전체 조회)
    limit: 조회 건수 (기본값 10)
    """
    engine = create_engine(f"sqlite:///{DB_PATH}")
    sql = """
        SELECT p.machine_id, p.production_date, p.produced_qty,
               d.defect_qty, d.defect_rate, d.defect_type
        FROM mes_production p
        JOIN mes_defect d ON p.batch_id = d.batch_id
        {where}
        ORDER BY p.production_date DESC
        LIMIT :limit
    """
    params: dict = {"limit": limit}
    if machine_id:
        sql = sql.format(where="WHERE p.machine_id = :mid")
        params["mid"] = machine_id
    else:
        sql = sql.format(where="")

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
    """MES에서 불량 유형별 건수·비율·평균 불량률을 조회합니다."""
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

    total = sum(r[1] for r in rows) or 1
    lines = ["불량 유형별 분포:"]
    for r in rows:
        pct = r[1] / total * 100
        lines.append(f"  {r[0]}: {r[1]}건 ({pct:.1f}%) — 평균 불량률 {r[2]}%")
    return "\n".join(lines)
```

그리고 `TOOLS = [...]` 리스트를 다음으로 교체:
```python
TOOLS = [
    predict_failure_tool,
    get_sensor_thresholds_tool,
    get_failure_history_tool,
    get_failure_type_stats_tool,
    get_defect_history_tool,
    get_defect_type_breakdown_tool,
]
```

- [ ] **Step 4: 테스트 통과 확인**

```powershell
.venv\Scripts\pytest.exe tests/test_failure_agent_mes.py -v
```

Expected: `2 passed`

- [ ] **Step 5: 전체 테스트 통과 확인**

```powershell
.venv\Scripts\pytest.exe tests/ -v
```

Expected: 모두 passed

- [ ] **Step 6: Commit**

```powershell
git add agents/failure_agent.py tests/test_failure_agent_mes.py
git commit -m "feat: add MES defect history tools to failure agent"
```

---

## Task 7: app.py — 4탭 프레임워크 + Tab 1 (생산불량예측)

**Files:**
- Modify: `app.py` (전면 개편)

Tab 1 구조:
- 상단: 센서 6개 입력 가로 한 줄 + 분석 버튼
- 하단 좌(2/3): CNC 다이어그램 + 부품 마커 (Plotly)
- 하단 우(1/3): 게이지 + 위험등급 + 권장 조치

- [ ] **Step 1: `app.py` 전체를 다음으로 교체**

```python
"""
CNC 밀링 머신 - 설비 고장 예측 & 구매수요예측 AI Agent 대시보드
실행: streamlit run app.py
"""
import sqlite3
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from dotenv import load_dotenv
from sqlalchemy import create_engine, text

ROOT_DIR = Path(__file__).resolve().parent
load_dotenv(ROOT_DIR / ".env")
sys.path.insert(0, str(ROOT_DIR))

from agents.failure_agent import predict_failure_tool, run_failure_agent
from agents.procurement_agent import run_procurement_agent

# ── 페이지 설정 ──────────────────────────────────────────────────────
st.set_page_config(
    page_title="CNC 밀링 머신 AI Agent",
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
                    torque: float, rpm: float) -> list[str]:
    """센서 값 → 위험 고장 유형 코드 리스트"""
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


# ── CNC 다이어그램 (Plotly 벡터 스케치) ─────────────────────────────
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


def make_cnc_figure(risk_types: list[str], prob: float) -> go.Figure:
    """CNC 구조 다이어그램 + 부품 마커"""
    risk_components = {c for ft in risk_types for c in _FAIL_MAP.get(ft, [])}

    fig = go.Figure()

    # 기계 외형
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
        xaxis=dict(range=[0, 1], showticklabels=False, showgrid=False, zeroline=False),
        yaxis=dict(range=[0, 1], showticklabels=False, showgrid=False, zeroline=False),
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


# ── 탭 구성 ─────────────────────────────────────────────────────────
st.title("🏭 CNC 밀링 머신 - 설비 고장 예측 & 구매수요예측 Agent")

tab1, tab2, tab3, tab4 = st.tabs(
    ["⚡ 생산불량 예측", "🛒 구매수요예측", "💬 AI 질의응답", "📊 설비 현황"]
)

# ════════════════════════════════════════════════════════
# Tab 1: 생산불량 예측 (인라인 입력 + CNC 다이어그램)
# ════════════════════════════════════════════════════════
with tab1:
    # 상단: 센서 입력 (7열)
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
        st.write("")  # 버튼 세로 정렬용 spacer
        analyze_btn = st.button("🔍 분석 실행", type="primary", use_container_width=True)

    st.divider()

    # 하단: CNC 다이어그램 + 결과
    if analyze_btn:
        tool_output = predict_failure_tool.invoke({
            "air_temperature":     air_temp,
            "process_temperature": proc_temp,
            "rotational_speed":    rpm,
            "torque":              torque,
            "tool_wear":           tool_wear,
            "machine_type":        machine_type,
        })
        prob        = _parse_prob(tool_output)
        risk_types  = _get_risk_types(tool_wear, air_temp, proc_temp, torque, rpm)

        col_diagram, col_result = st.columns([2, 1])

        with col_diagram:
            st.plotly_chart(make_cnc_figure(risk_types, prob),
                            use_container_width=True)

        with col_result:
            st.plotly_chart(make_gauge(prob), use_container_width=True)
            label = _risk_label(prob)
            color = _risk_color(prob)
            st.markdown(
                f"<h3 style='text-align:center; color:{color};'>{label}</h3>",
                unsafe_allow_html=True,
            )
            st.divider()
            st.subheader("분석 결과")
            for line in tool_output.splitlines():
                if not line.strip():
                    continue
                if ":" in line:
                    key, _, val = line.partition(":")
                    st.markdown(f"**{key.strip()}**: {val.strip()}")
                else:
                    st.markdown(line)
    else:
        col_diagram, col_result = st.columns([2, 1])
        with col_diagram:
            st.plotly_chart(make_cnc_figure([], 0.0), use_container_width=True)
            st.caption("센서 값 입력 후 **분석 실행**을 클릭하면 위험 부품이 강조됩니다.")
        with col_result:
            st.plotly_chart(make_gauge(0.0), use_container_width=True)
            st.info("분석 결과가 여기에 표시됩니다.")
```

- [ ] **Step 2: Streamlit 실행 확인 (Tab 1만)**

```powershell
.venv\Scripts\streamlit.exe run app.py
```

브라우저에서 확인:
- ✅ 탭 4개가 상단에 표시됨
- ✅ Tab 1에서 사이드바 없이 상단 행에 센서 입력 6개
- ✅ "분석 실행" 클릭 → CNC 다이어그램 + 게이지 표시
- ✅ 고장 위험 부품이 빨간색으로 강조됨

- [ ] **Step 3: Commit (부분 저장)**

```powershell
git add app.py
git commit -m "feat: redesign app.py - Tab1 with inline inputs and CNC diagram"
```

---

## Task 8: app.py — Tab 2 (구매수요예측 대시보드)

**Files:**
- Modify: `app.py` (Tab 2 구현 추가)

- [ ] **Step 1: Tab 2 코드를 app.py에 추가**

`app.py`의 `tab2` 블록에 다음을 추가 (현재 `pass` 또는 비어있는 with tab2: 블록 교체):

```python
# ════════════════════════════════════════════════════════
# Tab 2: 구매수요예측 대시보드
# ════════════════════════════════════════════════════════
with tab2:
    st.subheader("🛒 공구 재고 현황 & 주문 권장")

    try:
        engine = create_engine(f"sqlite:///{DB_PATH}")
        df_inv = pd.read_sql("""
            SELECT e.tool_id, e.tool_name, e.stock_qty,
                   e.avg_daily_usage, e.lead_time_days, e.unit_price
            FROM erp_inventory e
            JOIN (
                SELECT tool_id, MAX(order_date) AS max_date
                FROM erp_inventory GROUP BY tool_id
            ) l ON e.tool_id = l.tool_id AND e.order_date = l.max_date
        """, engine)
    except Exception:
        st.warning("erp_inventory 테이블이 없습니다. `python pipeline/etl.py`를 실행하세요.")
        st.stop()

    from datetime import date, timedelta
    today = date.today()

    df_inv["소진까지(일)"]  = (df_inv["stock_qty"] / df_inv["avg_daily_usage"]).round().astype(int)
    df_inv["소진예상일"]    = df_inv["소진까지(일)"].apply(lambda d: today + timedelta(days=d))
    df_inv["주문마감일"]    = df_inv.apply(
        lambda r: today + timedelta(days=r["소진까지(일)"] - r["lead_time_days"]), axis=1
    )
    df_inv["상태"] = df_inv["주문마감일"].apply(
        lambda d: "🔴 긴급" if d <= today else ("🟡 주의" if d <= today + timedelta(days=7) else "🟢 정상")
    )

    # 현황 테이블
    display_df = df_inv[["tool_id", "tool_name", "stock_qty", "avg_daily_usage",
                          "소진까지(일)", "소진예상일", "상태"]].copy()
    display_df.columns = ["ID", "공구명", "재고", "일소모", "소진까지(일)", "소진예상일", "상태"]
    display_df["소진예상일"] = display_df["소진예상일"].astype(str)
    st.dataframe(display_df, use_container_width=True, hide_index=True)

    st.divider()

    # 소진 예상일 막대 차트
    st.subheader("재고 소진 예상일 (일수)")
    fig_bar = go.Figure(go.Bar(
        x=df_inv["소진까지(일)"],
        y=df_inv["tool_name"],
        orientation="h",
        marker_color=df_inv["상태"].map(
            {"🔴 긴급": "#d62728", "🟡 주의": "#ffd700", "🟢 정상": "#2ca02c"}
        ),
        text=df_inv["소진까지(일)"].astype(str) + "일",
        textposition="outside",
    ))
    fig_bar.add_vline(x=14, line_dash="dash", line_color="orange",
                      annotation_text="2주", annotation_position="top")
    fig_bar.update_layout(
        xaxis_title="남은 일수",
        height=280,
        margin=dict(t=10, b=20, l=10, r=60),
    )
    st.plotly_chart(fig_bar, use_container_width=True)

    # 이번 주 주문 필요 공구
    urgent = df_inv[df_inv["상태"] == "🔴 긴급"]
    if not urgent.empty:
        st.error(f"**즉시 주문 필요 공구 {len(urgent)}종**")
        for _, row in urgent.iterrows():
            recommended = int(row["avg_daily_usage"] * 30 + row["lead_time_days"] * row["avg_daily_usage"] * 1.5)
            st.markdown(
                f"- **{row['tool_name']}** ({row['tool_id']}): {recommended}개 주문 권장 "
                f"— 마감 {row['주문마감일'].strftime('%m/%d')}"
            )
    else:
        st.success("현재 긴급 주문 필요 공구 없음")
```

- [ ] **Step 2: 브라우저에서 Tab 2 확인**

- ✅ 재고 현황 테이블 표시 (ID, 공구명, 재고, 일소모, 소진까지, 상태)
- ✅ 가로 막대 차트 (색상으로 긴급/주의/정상 구분)
- ✅ 긴급 주문 필요 공구 목록 표시 (또는 "없음" 메시지)

- [ ] **Step 3: Commit**

```powershell
git add app.py
git commit -m "feat: add Tab2 procurement dashboard"
```

---

## Task 9: app.py — Tab 3 (AI 질의응답 + SQLite 채팅 이력)

**Files:**
- Modify: `app.py` (Tab 3 구현 추가)

- [ ] **Step 1: DB 헬퍼 함수를 app.py 상단부(탭 정의 전)에 추가**

```python
# ── 채팅 이력 DB 헬퍼 ────────────────────────────────────────────────
def _load_chat_history() -> list[dict]:
    try:
        conn = sqlite3.connect(DB_PATH)
        rows = conn.execute(
            "SELECT role, content, agent FROM chat_history ORDER BY id"
        ).fetchall()
        conn.close()
        return [{"role": r[0], "content": r[1], "agent": r[2]} for r in rows]
    except Exception:
        return []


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


def _route_agent(query: str) -> tuple[str, object]:
    """키워드 분석으로 Agent 선택. 불명확 시 failure agent 기본값."""
    proc_kw = {"재고", "주문", "공구", "구매", "납기", "발주", "소진", "erp"}
    if any(kw in query.lower() for kw in proc_kw):
        return "procurement", run_procurement_agent
    return "failure", run_failure_agent
```

- [ ] **Step 2: Tab 3 코드 추가**

```python
# ════════════════════════════════════════════════════════
# Tab 3: AI 질의응답 (영구 채팅 이력)
# ════════════════════════════════════════════════════════
with tab3:
    st.subheader("💬 AI 질의응답")
    st.caption("고장·불량 관련 질문 → 생산불량 Agent | 재고·주문 관련 → 구매수요예측 Agent")

    # 세션 초기화 (첫 로드 시 DB에서 이력 불러오기)
    if "chat_messages" not in st.session_state:
        st.session_state.chat_messages = _load_chat_history()

    # 채팅 이력 렌더링
    for msg in st.session_state.chat_messages:
        with st.chat_message(msg["role"]):
            if msg["role"] == "assistant" and msg.get("agent"):
                st.caption(f"Agent: {msg['agent']}")
            st.markdown(msg["content"])

    # 입력창
    if user_input := st.chat_input("질문을 입력하세요 (예: 공구 마모가 210분이면 위험한가요?)"):
        # 사용자 메시지 표시 + 저장
        st.session_state.chat_messages.append(
            {"role": "user", "content": user_input, "agent": ""}
        )
        _save_chat_message("user", user_input, "unknown")
        with st.chat_message("user"):
            st.markdown(user_input)

        # Agent 실행
        agent_name, agent_fn = _route_agent(user_input)
        with st.chat_message("assistant"):
            st.caption(f"Agent: {agent_name}")
            with st.spinner("분석 중..."):
                answer = agent_fn(user_input)
            st.markdown(answer)

        # 응답 저장
        st.session_state.chat_messages.append(
            {"role": "assistant", "content": answer, "agent": agent_name}
        )
        _save_chat_message("assistant", answer, agent_name)
```

- [ ] **Step 3: 브라우저에서 Tab 3 확인**

- ✅ 이전 대화 이력이 앱 시작 시 DB에서 로드됨
- ✅ 질문 입력 → Agent 표시 → 답변 표시
- ✅ 새로고침 후에도 대화 유지

- [ ] **Step 4: Commit**

```powershell
git add app.py
git commit -m "feat: add Tab3 persistent chat UI with SQLite history"
```

---

## Task 10: app.py — Tab 4 (설비 현황 + SVG 히트맵)

**Files:**
- Modify: `app.py` (Tab 4 구현 추가)

- [ ] **Step 1: 히트맵 생성 함수를 app.py 상단부에 추가**

```python
# ── 설비 현황 히트맵 ─────────────────────────────────────────────────
_HEATMAP_SHAPES = {
    "스핀들":   {"x0": 0.38, "y0": 0.52, "x1": 0.62, "y1": 0.82, "lx": 0.50, "ly": 0.67},
    "공구":     {"x0": 0.43, "y0": 0.36, "x1": 0.57, "y1": 0.52, "lx": 0.50, "ly": 0.44},
    "냉각계통": {"x0": 0.68, "y0": 0.52, "x1": 0.92, "y1": 0.78, "lx": 0.80, "ly": 0.65},
    "모터":     {"x0": 0.08, "y0": 0.52, "x1": 0.32, "y1": 0.78, "lx": 0.20, "ly": 0.65},
    "테이블":   {"x0": 0.18, "y0": 0.12, "x1": 0.82, "y1": 0.36, "lx": 0.50, "ly": 0.24},
}

# 고장 유형 → 부품 매핑 (누적 고장 수 집계용)
_FAIL_TO_COMPONENT = {
    "twf": ["스핀들", "공구"],
    "hdf": ["냉각계통"],
    "pwf": ["모터"],
    "osf": ["스핀들", "테이블"],
    "rnf": [],
}


def make_heatmap_figure(fail_counts: dict[str, int]) -> go.Figure:
    """부품별 누적 고장 빈도 히트맵 다이어그램"""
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
```

- [ ] **Step 2: Tab 4 코드 추가**

```python
# ════════════════════════════════════════════════════════
# Tab 4: 설비 현황
# ════════════════════════════════════════════════════════
with tab4:
    try:
        engine4 = create_engine(f"sqlite:///{DB_PATH}")

        # 고장 유형별 카운트
        df_fail_types = pd.read_sql("""
            SELECT SUM(twf) as twf, SUM(hdf) as hdf, SUM(pwf) as pwf,
                   SUM(osf) as osf, SUM(rnf) as rnf
            FROM predictive_maintenance
        """, engine4).iloc[0]

        # 부품별 누적 고장 수 집계
        fail_counts: dict[str, int] = {name: 0 for name in _HEATMAP_SHAPES}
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
            fig_b = go.Figure(go.Bar(
                x=labels, y=values,
                marker_color=["#4e79a7", "#f28e2b", "#e15759", "#76b7b2", "#59a14f"],
                text=values, textposition="outside",
            ))
            fig_b.update_layout(height=320, margin=dict(t=20, b=20))
            st.plotly_chart(fig_b, use_container_width=True)

        st.divider()

        # 정상 vs 고장 센서 평균 비교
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

        # 최근 고장 사례 10건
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
```

- [ ] **Step 3: 브라우저에서 Tab 4 확인**

- ✅ CNC 부품 히트맵 — 고장 많은 부품일수록 진한 빨간색
- ✅ 오른쪽에 고장 유형별 막대 차트
- ✅ 정상 vs 고장 센서 평균 비교 테이블
- ✅ 최근 고장 사례 10건 테이블

- [ ] **Step 4: 전체 기능 최종 확인**

각 탭 순서대로 테스트:
1. Tab 1: 센서 값 입력 → 분석 실행 → 다이어그램 마커 색상 변화 확인
2. Tab 2: 재고 현황 테이블 + 막대 차트 표시 확인
3. Tab 3: 질문 입력 → 응답 확인 → 새로고침 후 이력 유지 확인
4. Tab 4: 히트맵 + 차트 + 테이블 표시 확인

- [ ] **Step 5: 최종 Commit**

```powershell
git add app.py
git commit -m "feat: complete 4-tab Streamlit UI with heatmap and chat history"
```

---

## 전체 실행 순서 요약

처음 설치·실행 시 이 순서대로 진행:

```powershell
# 1. 합성 데이터 생성
.venv\Scripts\python.exe data/generate_erp.py
.venv\Scripts\python.exe data/generate_mes.py

# 2. ETL 실행 (DB에 적재)
.venv\Scripts\python.exe pipeline/etl.py

# 3. 모델 학습 (이미 완료되어 있으면 skip)
.venv\Scripts\python.exe models/train_model.py

# 4. 앱 실행
.venv\Scripts\streamlit.exe run app.py
```
