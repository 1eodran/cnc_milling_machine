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
    import agents.failure_tools as m
    monkeypatch.setattr(m, "DB_PATH", mes_db)
    result = m.get_defect_history_tool.invoke({"machine_id": "M001", "limit": 10})
    assert "M001" in result
    assert "치수불량" in result or "표면불량" in result


def test_get_defect_type_breakdown(monkeypatch, mes_db):
    import agents.failure_tools as m
    monkeypatch.setattr(m, "DB_PATH", mes_db)
    result = m.get_defect_type_breakdown_tool.invoke({})
    assert "치수불량" in result
    assert "표면불량" in result


def test_missing_sensor_values_are_reported():
    import agents.failure_tools as m
    result = m.predict_failure_tool.invoke({"tool_wear": 210})
    assert "토크 39.6Nm" in result
    assert "공구 마모 107분" not in result  # 사용자가 말한 값은 바꾸지 않는다


def test_machine_parts_match_the_drawing():
    import agents.failure_tools as m
    from machine_drawing import PARTS
    lines = m.get_machine_parts_tool.invoke({}).split("\n")
    assert [line.split(":")[0].strip() for line in lines[1:-1]] == list(PARTS)
    assert "방열 불량" in next(line for line in lines if "냉각계통" in line)
