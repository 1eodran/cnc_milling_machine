import sqlite3
from pathlib import Path
import pandas as pd
import pytest
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


@pytest.fixture
def tmp_db(tmp_path):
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
    tables = {r[0] for r in conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table'"
    ).fetchall()}
    conn.close()
    assert "chat_history" in tables
