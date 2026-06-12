# CNC 밀링 머신 - 설비 고장 예측 & 구매수요예측 AI Agent 시스템 설계

## 배경

CNC 밀링 머신을 운영하는 제조 공장을 배경으로 한 AI Agent 시스템.
현재 공장의 문제:
- 공구 교체 타이밍을 경험에 의존 → 공구 파손 시 생산 라인 중단
- 불량 원인을 수작업 엑셀로 추적 → 분석 지연
- ERP/MES/센서 데이터가 연계되지 않아 AI 분석 불가

이 시스템은 합성 ERP/MES 데이터와 실제 CNC 센서 데이터(AI4I 2020 Predictive Maintenance Dataset)를
SQLite로 통합하고, 두 Agent가 각각 고장 예측과 구매 수요 예측을 담당한다.
실제 도입 시 ETL 레이어만 SAP ERP/실제 MES 연결로 교체하면 Agent는 동일하게 동작한다.

---

## 전체 구조

```
[데이터 소스]                [ETL]            [SQLite DB]
────────────────────────────────────────────────────────
센서 CSV (10,000행)  ──→  pipeline/etl.py ──→ predictive_maintenance
ERP CSV (합성)       ──→  pipeline/etl.py ──→ erp_inventory
MES CSV (합성)       ──→  pipeline/etl.py ──→ mes_production
                                               mes_defect
                                               chat_history (앱에서 직접 쓰기)

[SQLite DB] ──→ [Agent 2개: Groq llama-3.3-70b-versatile] ──→ [Streamlit UI]
```

---

## 파일 구조

```
side_project/
├── .env                             # GROQ_API_KEY
├── app.py                           # Streamlit 메인 앱
├── requirements.txt
│
├── data/
│   ├── predictive_maintenance.csv   # CNC 센서 데이터 (기존)
│   ├── predictive_maintenance.db    # SQLite DB
│   ├── generate_erp.py              # 합성 ERP 데이터 생성 스크립트
│   └── generate_mes.py              # 합성 MES 데이터 생성 스크립트
│
├── pipeline/
│   └── etl.py                       # CSV → SQLite (3개 소스 처리)
│
├── models/
│   ├── failure_model.pkl            # 학습된 RandomForest 모델 (기존)
│   └── train_model.py               # 모델 학습 스크립트 (기존)
│
├── agents/
│   ├── failure_agent.py             # 생산불량 예측 Agent (확장)
│   └── procurement_agent.py         # 구매수요예측 Agent (신규)
│
└── notebooks/
    ├── 01_eda.ipynb
    └── 02_model.ipynb
```

---

## DB 테이블 (5개)

### ① predictive_maintenance (기존)
CNC 설비 센서 데이터.

| 컬럼 | 타입 | 설명 |
|---|---|---|
| type | TEXT | 설비 등급 (L/M/H) |
| air_temperature | REAL | 공기 온도 (K) |
| process_temperature | REAL | 공정 온도 (K) |
| rotational_speed | INTEGER | 회전속도 (RPM) |
| torque | REAL | 토크 (Nm) |
| tool_wear | INTEGER | 공구 마모 누적 시간 (분) |
| machine_failure | INTEGER | 고장 여부 (0/1) |
| twf, hdf, pwf, osf, rnf | INTEGER | 고장 유형별 플래그 |
| type_code | INTEGER | 설비 등급 코드 (H=0, L=1, M=2) |

### ② erp_inventory (신규)
공구 구매/재고 이력. 센서의 tool_wear 추세와 논리적으로 연결되어 생성.

| 컬럼 | 타입 | 설명 | 예시 |
|---|---|---|---|
| tool_id | TEXT | 공구 ID | T001 |
| tool_name | TEXT | 공구명 | 엔드밀 10mm |
| stock_qty | INTEGER | 현재 재고 | 45 |
| order_date | TEXT | 주문일 (YYYY-MM-DD) | 2024-01-15 |
| order_qty | INTEGER | 주문 수량 | 100 |
| unit_price | INTEGER | 단가 (원) | 15000 |
| avg_daily_usage | REAL | 일평균 소모량 | 3.2 |
| lead_time_days | INTEGER | 납기 소요일 | 7 |

### ③ mes_production (신규)
생산 배치 이력. machine_failure=1인 날짜와 연동하여 불량 급증 기록 포함.

| 컬럼 | 타입 | 설명 | 예시 |
|---|---|---|---|
| batch_id | TEXT | 배치 ID | B20240115-001 |
| machine_id | TEXT | 설비 ID | M001 |
| production_date | TEXT | 생산일 | 2024-01-15 |
| produced_qty | INTEGER | 생산량 | 500 |
| shift | TEXT | 교대조 | 주간 |

### ④ mes_defect (신규)
불량 이력. mes_production과 batch_id로 연결.

| 컬럼 | 타입 | 설명 | 예시 |
|---|---|---|---|
| batch_id | TEXT | 배치 ID (FK) | B20240115-001 |
| defect_qty | INTEGER | 불량 수량 | 12 |
| defect_rate | REAL | 불량률 (%) | 2.4 |
| defect_type | TEXT | 불량 유형 | 치수불량 |

불량 유형 목록: 치수불량, 표면불량, 파손, 버(burr) 발생, 기타

### ⑤ chat_history (신규)
AI 채팅 대화 영구 저장. 앱 재시작 후에도 대화 복원.

| 컬럼 | 타입 | 설명 |
|---|---|---|
| id | INTEGER | 자동 증가 PK |
| role | TEXT | user / assistant |
| content | TEXT | 메시지 내용 |
| agent | TEXT | failure / procurement / unknown |
| created_at | TEXT | ISO 타임스탬프 |

---

## 합성 데이터 생성 원칙

- ERP: 공구 5종(엔드밀 10mm, 드릴 8mm, 인서트, 엔드밀 6mm, 드릴 12mm) 기준으로 6개월치 주문 이력 생성
- MES: 센서 데이터 날짜(가상)와 machine_id 매핑, machine_failure=1인 행과 같은 날짜는 defect_rate 3배 이상으로 생성
- 두 데이터 모두 실제 SAP ERP / MES 시스템의 컬럼 구조를 참고하여 스키마 설계

---

## Agent 설계 (2개)

### ① 생산불량 예측 Agent (failure_agent.py 확장)

LLM: Groq llama-3.3-70b-versatile
ML 모델: RandomForest (failure_model.pkl) — 6개 피처로 고장 확률 예측

도구 6개:

| 도구 | 역할 |
|---|---|
| predict_failure_tool | 센서 6개 → 고장 확률 + 위험등급 + 물리 기반 원인 분석 |
| get_sensor_thresholds_tool | DB에서 정상/고장 설비 센서 평균·범위 조회 |
| get_failure_history_tool | 실제 고장 사례 N건 조회 |
| get_failure_type_stats_tool | TWF/HDF/PWF/OSF/RNF 유형별 통계 |
| get_defect_history_tool | 설비별·날짜별 불량률 이력 조회 (신규) |
| get_defect_type_breakdown_tool | 불량 유형별 분포 조회 (신규) |

### ② 구매수요예측 Agent (procurement_agent.py 신규)

LLM: Groq llama-3.3-70b-versatile

도구 4개:

| 도구 | 역할 |
|---|---|
| get_inventory_status_tool | 공구별 현재 재고 + 일평균 소모량 조회 |
| get_order_history_tool | 과거 주문 이력 + 주기 패턴 조회 |
| predict_tool_depletion_tool | 현재 소모 속도 기준 재고 소진 예상일 계산 |
| recommend_order_tool | 납기일 고려 주문 수량·시점 권장 |

### 채팅 라우팅 로직 (탭3)

```
질문 키워드 분석
  → "고장", "불량", "센서", "설비", "온도", "RPM" 포함 → 생산불량 Agent
  → "재고", "주문", "공구", "구매", "납기", "발주" 포함 → 구매수요예측 Agent
  → 키워드 불명확 → 생산불량 Agent로 전달 (기본값)
```

---

## Streamlit UI (탭 4개)

### 탭1 — ⚡ 생산불량 예측

사이드바 없음. 탭1 안에 모든 입력과 결과를 배치.

**상단 행**: 센서 6개 입력 + 분석 실행 버튼 (가로 한 줄)
- 공기온도 / 공정온도 / 회전속도 / 토크 / 공구마모 / 설비등급 → 각각 number_input / selectbox
- "분석 실행" 버튼은 같은 행 맨 오른쪽

**하단 좌 (2/3)**: CNC 머신 실제 사진 위에 Plotly 마커 오버레이
- 부품 위치별 마커 (스핀들, 냉각계통, 모터, 공구, 테이블)
- 예측 전: 모든 마커 회색
- 예측 후: 위험 부품 마커가 위험등급 색상(🟢🟡🟠🔴)으로 변화
- 마커에 마우스 올리면 부품명 + 센서값 툴팁

고장 유형 → 마커 위치 매핑:
- TWF (공구마모) → 스핀들/공구 마커
- HDF (방열불량) → 냉각계통 마커
- PWF (출력부족) → 모터/전원 마커
- OSF (과부하) → 스핀들 + 테이블 마커

**하단 우 (1/3)**: Plotly 게이지 + 위험등급 + 권장 조치

### 탭2 — 🛒 구매수요예측

- 공구별 재고 현황 테이블 (재고량, 소모속도, 소진 예상일, 상태)
- 소진 예상일 가로 막대 차트 (가장 빨리 떨어지는 공구 시각화)
- 주문 권장 요약 카드 (이번 주 주문 필요 공구 목록)

### 탭3 — 💬 AI 질의응답

- st.chat_message 기반 채팅 UI
- 앱 시작 시 chat_history DB에서 전체 대화 불러와 렌더링
- 메시지 입력 → 라우팅 → Agent 답변 → DB 저장 → 화면 출력
- 새로고침·재시작 후에도 대화 유지

### 탭4 — 📊 설비 현황

**상단**: CNC 머신 SVG 구조도 + 누적 고장 히트맵
- 각 부품 영역을 고장 빈도에 따라 색상 강도로 표시
- 자주 고장 난 부품일수록 진한 색상

**하단**:
- 고장 유형 분포 막대 차트 (TWF/HDF/PWF/OSF/RNF)
- 정상 vs 고장 설비 센서 평균 비교 테이블
- 최근 고장 사례 10건 테이블

---

## 구현 순서

```
1단계: 합성 데이터 생성
       data/generate_erp.py 작성 + 실행 → ERP CSV 생성
       data/generate_mes.py 작성 + 실행 → MES CSV 생성

2단계: ETL 확장
       pipeline/etl.py에 erp_inventory, mes_production, mes_defect 테이블 적재 추가

3단계: 구매수요예측 Agent
       agents/procurement_agent.py 작성 (도구 4개 + run_procurement_agent 함수)

4단계: 생산불량 Agent 확장
       agents/failure_agent.py에 MES 도구 2개 추가

5단계: Streamlit UI 전면 개편
       탭1: CNC 사진 + Plotly 마커 오버레이 추가
       탭2: 구매수요예측 탭 신규 작성
       탭3: 채팅 UI + chat_history DB 연동
       탭4: SVG 히트맵 + 기존 차트 유지
```

---

## 범위 밖 (Out of scope)

- 실제 SAP ERP / MES 시스템 연결 (ETL 교체 시 가능하도록 설계하지만 구현 안 함)
- PostgreSQL 전환 (SQLite로 동일 구조 구현, 추후 교체 가능)
- 센서 입력을 이미지 위에서 직접 클릭으로 입력 (구현 난이도 과다 — 탭1 상단 인라인 입력으로 대체)
- 사용자 인증 / 로그인
