import sqlite3
from datetime import date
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
    import agents.procurement_tools as m
    monkeypatch.setattr(m, "DB_PATH", erp_db)
    result = m.get_inventory_status_tool.invoke({})
    assert "T001" in result
    assert "T002" in result
    assert "재고" in result


def test_get_order_history(monkeypatch, erp_db):
    import agents.procurement_tools as m
    monkeypatch.setattr(m, "DB_PATH", erp_db)
    result = m.get_order_history_tool.invoke({"tool_id": "T001"})
    assert "T001" in result
    assert "2024-06-01" in result


def test_predict_depletion(monkeypatch, erp_db):
    import agents.procurement_tools as m
    monkeypatch.setattr(m, "DB_PATH", erp_db)
    result = m.predict_tool_depletion_tool.invoke({})
    assert "소진" in result
    assert "T001" in result or "엔드밀" in result


def test_recommend_order(monkeypatch, erp_db):
    import agents.procurement_tools as m
    monkeypatch.setattr(m, "DB_PATH", erp_db)
    result = m.recommend_order_tool.invoke({})
    assert isinstance(result, str)
    assert len(result) > 0


def test_order_plan_sorts_by_deadline_and_calculates_quantity(monkeypatch, erp_db):
    import agents.procurement_tools as m
    monkeypatch.setattr(m, "DB_PATH", erp_db)
    drill, endmill = m.order_plan(date(2026, 1, 10))

    # 드릴: 12 / 2.8 = 4일치, 납기 5일 → 하루 늦음
    assert (drill["tool_id"], drill["days_left"]) == ("T002", 4)
    assert (drill["order_deadline"], drill["urgency"]) == (date(2026, 1, 9), "긴급")
    assert (drill["order_qty"], drill["order_cost"]) == (105, 840_000)

    assert m.order_plan(date(2026, 1, 10), cover_days=14)[0]["order_qty"] == 60

    # 엔드밀: 45 / 3.2 = 14일치, 납기 7일 → 7일 남음
    assert (endmill["tool_id"], endmill["days_left"]) == ("T001", 14)
    assert (endmill["order_deadline"], endmill["urgency"]) == (date(2026, 1, 17), "주의")


def test_passed_deadline_is_marked():
    from datetime import date
    from agents.procurement_tools import _deadline_text
    today = date(2026, 12, 22)
    assert _deadline_text(date(2026, 12, 16), today) == "오늘 바로 주문 (주문 마감 6일 지남, 마감일은 12/16였음)"
    assert _deadline_text(today, today) == "오늘까지 주문 (주문 마감 12/22)"
    assert _deadline_text(date(2026, 12, 27), today) == "주문 마감 12/27"
