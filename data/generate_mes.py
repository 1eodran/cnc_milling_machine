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
