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
