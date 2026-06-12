# ETL(Extract, Transform, Load)  파이프라인: 데이터 추출, 변환, 적재

import pandas as pd
from pathlib import Path
from sqlalchemy import create_engine

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT_DIR / 'data' / 'predictive_maintenance.csv'
SQLITE_PATH = ROOT_DIR / 'data' / 'predictive_maintenance.db'
TABLE_NAME = 'predictive_maintenance'


def extract(csv_path: Path = DATA_PATH) -> pd.DataFrame:
    """CSV 파일을 읽어 데이터프레임을 반환합니다."""
    if not csv_path.exists():
        raise FileNotFoundError(f'CSV 파일을 찾을 수 없습니다: {csv_path}')
    return pd.read_csv(csv_path)


def transform(df: pd.DataFrame) -> pd.DataFrame:
    """데이터 정제 및 기본 변환을 수행합니다."""
    df = df.copy()

    # 컬럼 이름을 snake_case로 변환
    df.columns = [col.strip().lower().replace(' ', '_') for col in df.columns]

    # 중복 제거
    df = df.drop_duplicates()

    # 결측치 처리: 숫자는 중앙값, 문자열은 최빈값 또는 unknown
    numeric_cols = df.select_dtypes(include='number').columns.tolist()
    categorical_cols = df.select_dtypes(include='object').columns.tolist()

    for col in numeric_cols:
        if df[col].isna().any():
            df[col] = df[col].fillna(df[col].median())

    for col in categorical_cols:
        if df[col].isna().any():
            fill_value = df[col].mode().iloc[0] if not df[col].mode().empty else 'unknown'
            df[col] = df[col].fillna(fill_value)

    # type 컬럼을 범주형 코드로 변환
    if 'type' in df.columns:
        df['type'] = df['type'].astype('category')
        df['type_code'] = df['type'].cat.codes

    # 머신 페일리어는 정수형으로 변환
    if 'machine_failure' in df.columns:
        df['machine_failure'] = df['machine_failure'].astype(int)

    return df


def load(df: pd.DataFrame, sqlite_path: Path = SQLITE_PATH, table_name: str = TABLE_NAME) -> None:
    """SQLite 데이터베이스에 정제된 데이터를 저장합니다."""
    sqlite_path.parent.mkdir(parents=True, exist_ok=True)
    engine = create_engine(f'sqlite:///{sqlite_path}')

    # 기존 테이블이 있다면 덮어쓰기
    df.to_sql(table_name, con=engine, if_exists='replace', index=False)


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
    import sqlalchemy
    engine = create_engine(f"sqlite:///{sqlite_path}")
    with engine.connect() as conn:
        conn.execute(sqlalchemy.text("""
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


if __name__ == '__main__':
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
