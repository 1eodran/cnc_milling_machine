# CNC 밀링 머신 — 설비고장 예측 & 구매수요 예측 AI Agent

센서·ERP·MES 데이터를 하나의 대시보드로 모아, 설비 고장 위험을 예측하고 공구 주문 시점을 권장하는 AI Agent 시스템입니다.

| 기간 | 형태 | 담당 |
|---|---|---|
| 2026.06 | 개인 사이드 프로젝트 | 기획·데이터·ML·에이전트·UI 단독 구현 |

![고장 확률과 위험 부위를 보여 주는 화면](docs/images/02-predict-diagram.png)

## 문제

설비 상태(센서), 공구 재고(ERP), 생산·불량(MES) 데이터가 서로 다른 시스템에 흩어져 있는 제조 현장을 가정했습니다.

- **설비 담당자:** 이 설비가 지금 고장 위험이 있는가?
- **구매 담당자:** 어떤 공구를 언제, 얼마나 주문해야 하는가?

실제 현장에서 수집한 데이터나 사용자 조사는 아닙니다.

## 핵심 기능

### 1. 설비고장 예측

센서 값 5개와 설비 등급을 입력하면 고장 확률, 위험 등급, 권장 조치를 보여 줍니다.

- 고장 확률: RandomForest 모델
- 위험 등급: 확률 0.3, 0.6, 0.8을 경계로 4단계
- 위험 요인: 규칙으로 판정 (공구 마모 200분 초과, 공정·공기 온도 차 8.6K 미만, 출력 3,500~9,000W 벗어남)

![센서 입력](docs/images/01-predict-input.png)
![분석 결과](docs/images/03-predict-result.png)

### 2. 구매수요 예측

공구별 재고를 일평균 소모량으로 나눠 소진 예상일을 계산하고, 납기를 고려해 주문 상태를 표시합니다. 머신러닝 모델이 아니라 계산식을 사용합니다.

![공구 재고 현황](docs/images/04-purchase-table.png)
![재고 소진 예상일](docs/images/05-purchase-chart.png)

### 3. AI 질의응답

질문에 재고, 주문, 공구, 구매, 납기, 발주, 소진, ERP 중 하나가 있으면 구매 에이전트가, 그 외에는 고장 에이전트가 답합니다. 대화를 저장하고 이어서 할 수 있습니다.

![AI 질의응답](docs/images/06-chat.png)

### 4. 설비 현황

부품별 누적 고장 히트맵, 고장 유형 분포, 정상과 고장의 센서 평균 비교, 최근 고장 사례를 보여 줍니다. 아래 화면에서 전체 10,000행 중 고장은 339건(3.4%)입니다.

![설비 현황](docs/images/08-status-overview.png)
![최근 고장 사례](docs/images/09-status-cases.png)

## 아키텍처

```
센서 CSV + 합성 ERP/MES CSV → ETL → SQLite → ML 모델 + AI 에이전트 2개 → Streamlit 4탭
```

| 테이블 | 내용 | 규모 |
|---|---|---|
| `predictive_maintenance` | 설비 센서와 고장 라벨 | 10,000행 |
| `erp_inventory` | 공구 5종 주문 이력 | 21행 |
| `mes_production` | 생산 배치 | 1,092행 |
| `mes_defect` | 배치별 불량 | 1,092행 |
| `chat_history` | AI 대화 이력 | 가변 |

## 기술 스택

| 구분 | 기술 |
|---|---|
| 언어 | Python 3.11 |
| AI / LLM | LangChain 1.x, Groq (`llama-3.3-70b-versatile`) |
| ML | scikit-learn (RandomForestClassifier), joblib |
| 데이터 | pandas, numpy, SQLite, SQLAlchemy |
| UI / 시각화 | Streamlit, Plotly |
| 테스트 | pytest |

## AI Agent

### 설비고장 Agent (`agents/failure_agent.py`)

| 도구 | 역할 |
|---|---|
| `predict_failure_tool` | 고장 확률, 위험 등급, 위험 요인 |
| `get_sensor_thresholds_tool` | 정상·고장 설비의 센서 통계 비교 |
| `get_failure_history_tool` | 데이터의 고장 사례 조회 |
| `get_failure_type_stats_tool` | 고장 유형별 통계 |
| `get_defect_history_tool` | 설비별 불량 이력 |
| `get_defect_type_breakdown_tool` | 불량 유형별 분포 |

### 구매수요 예측 Agent (`agents/procurement_agent.py`)

| 도구 | 역할 |
|---|---|
| `get_inventory_status_tool` | 공구별 재고, 소진까지 남은 일수, 납기 |
| `get_order_history_tool` | 주문 이력 조회 |
| `predict_tool_depletion_tool` | 소진 예상일과 주문 마감일 |
| `recommend_order_tool` | 권장 수량 = 30일 수요 + 안전재고(납기 × 일소모량 × 1.5) |

## 핵심 판단

### 정답이 새는 입력값 제거

고장 유형 값(TWF, HDF, PWF, OSF, RNF)은 고장 여부와 직접 연결돼 예측 시점에 알 수 없는 정보입니다. 학습 스크립트(`models/train_model.py`)에서는 이를 빼고 센서 5개와 설비 등급만 사용합니다. 고장 비율이 낮아 `class_weight="balanced"`를 적용했고, 학습·평가 데이터는 고장 비율을 맞춰 8:2로 나눕니다.

> `notebooks/02_model.ipynb`는 이 값들을 제거하기 전의 실험입니다. 해당 노트북의 정확도는 모델 성능으로 볼 수 없습니다.

### 실제 ERP·MES가 없는 상황

사내 시스템에 접근할 수 없어 시드를 고정한 합성 데이터를 만들었습니다(MES: 설비 3대 × 2교대 × 182일). 적재 로직은 `load_erp`, `load_mes`로 분리해 데이터 출처가 바뀌어도 ETL 계층을 교체할 수 있게 했습니다.

## 트러블슈팅

### LangChain 1.x에서 에이전트 API 제거

- **문제:** `AgentExecutor`, `create_react_agent`를 쓰는 기존 예제가 동작하지 않음
- **원인:** LangChain 1.x에서 해당 API 제거
- **해결:** `llm.bind_tools()`로 도구를 연결하고, `tool_calls`를 실행해 `ToolMessage`로 돌려주는 반복문을 직접 구현 (최대 10회)

### 설비 등급 인코딩 맞추기

- **위험:** 학습과 추론에서 등급 코드가 다르면 입력이 어긋남
- **해결:** ETL의 `cat.codes` 결과(H=0, L=1, M=2)와 추론의 `TYPE_CODE_MAP`을 일치시킴

## 결과

- 데이터 생성부터 ETL, ML, LLM 에이전트, 4탭 UI까지 단독 구현
- pytest 12개 작성 (개발 당시 전부 통과)

## 한계

- 센서 데이터는 공개 예지보전 데이터(AI4I 계열)이며 실제 설비 데이터가 아닙니다.
- 합성 MES는 센서 데이터의 고장일(임의로 날짜를 부여)에 불량률을 높게 생성합니다. 따라서 고장과 불량의 관계는 분석 결과가 아닙니다.
- 구매수요 예측은 고정된 일평균 소모량을 사용하며, 센서의 공구 마모 값과 연결돼 있지 않습니다.
- 키워드 라우팅은 표현이 다르면 잘못 연결됩니다. 예를 들어 "지금 부족한 부품있어?"는 재고 질문이지만 고장 에이전트로 전달됐습니다.

## 다음에 바꿀 점

- 키워드 대신 LLM이 질문 의도를 보고 에이전트를 고르게 하기
- 실제 ERP·MES 연동
- 시계열 데이터를 이용한 고장 예측
- 이메일·메신저 알림

## 프로젝트 구조

```
cnc-milling-ai-agent/
├── app.py                   # Streamlit 4탭 앱
├── pipeline/etl.py          # CSV → SQLite 적재
├── agents/
│   ├── failure_agent.py     # 설비고장 Agent
│   └── procurement_agent.py # 구매수요 예측 Agent
├── models/
│   ├── train_model.py       # 모델 학습 스크립트
│   └── failure_model.pkl    # 학습된 모델
├── data/                    # 센서 CSV, 합성 ERP/MES, 생성 스크립트
├── notebooks/               # EDA, 초기 모델 실험
├── docs/                    # 설계 문서, 화면 이미지
└── tests/                   # pytest
```

## 실행 방법

**1. 가상환경과 패키지 설치**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**2. 환경 변수:** `.env.example`을 복사해 `.env`를 만들고 키를 입력합니다.

```text
GROQ_API_KEY=your_groq_api_key
```

**3. DB 만들기** (DB 파일은 저장소에 없어서 처음 한 번 필요합니다)

```powershell
python pipeline/etl.py
```

**4. 앱 실행**

```powershell
streamlit run app.py
```

브라우저에서 `http://localhost:8501`로 접속합니다.

합성 데이터를 다시 만들려면 `python data/generate_erp.py`, `python data/generate_mes.py`를 실행한 뒤 3번을 다시 합니다.

## 테스트

```powershell
pytest -q
```
