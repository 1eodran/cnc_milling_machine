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

    forced = {"2024-01-15", "2024-02-20"}
    generate_mes(output_dir=tmp_path, sensor_csv=None, forced_failure_dates=forced)

    prod = pd.read_csv(tmp_path / "mes_production.csv")
    defect = pd.read_csv(tmp_path / "mes_defect.csv")
    merged = prod.merge(defect, on="batch_id")
    fail_avg = merged[merged["production_date"].isin(forced)]["defect_rate"].mean()
    normal_avg = merged[~merged["production_date"].isin(forced)]["defect_rate"].mean()
    assert fail_avg > normal_avg * 2
