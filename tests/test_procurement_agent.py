import sqlite3
import pytest
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


@pytest.fixture
def erp_db(tmp_path):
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
