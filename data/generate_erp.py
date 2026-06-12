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
            gap   = int(rng.integers(25, 50))
            date += pd.Timedelta(days=gap)
            if date > end:
                break
            order_qty = int(rng.integers(60, 150))
            consumed  = int(t["avg_daily_usage"] * gap)
            stock     = max(0, stock - consumed) + order_qty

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
