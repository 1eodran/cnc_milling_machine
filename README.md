# CNC 밀링 머신 — 설비고장 예측 & 구매수요 예측 AI Agent

센서·ERP·MES 데이터를 하나의 대시보드로 모아, 설비 고장 위험을 예측하고 공구 주문 시점을 권장하는 AI Agent 시스템입니다.

| 기간 | 형태 | 담당 |
|---|---|---|
| 2026.06 (고도화 2026.12) | 개인 사이드 프로젝트 | 기획 · 검토 · 테스트 (코드 작성은 Claude Code) |

![고장 확률과 위험 부위를 보여 주는 화면](docs/images/02-predict-diagram.png)

## 문제

설비 상태(센서), 공구 재고(ERP), 생산·불량(MES) 데이터가 서로 다른 시스템에 흩어져 있는 제조 현장을 가정했습니다.

- **설비 담당자:** 이 설비가 지금 고장 위험이 있는가?
- **구매 담당자:** 어떤 공구를 언제, 얼마나 주문해야 하는가?

실제 현장에서 수집한 데이터나 사용자 조사는 아닙니다.

## 핵심 기능

### 1. 설비고장 예측

센서 값 5개와 제품 등급을 입력하면 고장 확률, 위험 등급, 권장 조치를 보여 줍니다.

- 고장 확률: RandomForest 모델
- 위험 등급: 확률 0.3, 0.6, 0.8을 경계로 4단계
- 위험 요인: 규칙으로 판정 (공구 마모 200분 초과, 공정·공기 온도 차 8.6K 미만이면서 1,380RPM 미만, 출력 3,500~9,000W 벗어남, 공구 마모 × 토크가 등급별 한도 초과)

![센서 입력](docs/images/01-predict-input.png)
![분석 결과](docs/images/03-predict-result.png)

### 2. 구매수요 예측

공구별 재고를 일평균 소모량으로 나눠 소진 예상일을 계산하고, 납기를 고려해 주문 상태를 표시합니다. 머신러닝 모델이 아니라 계산식을 사용합니다.

![공구 재고 현황](docs/images/04-purchase-table.png)
![재고 소진 예상일](docs/images/05-purchase-chart.png)

### 3. AI 질의응답

질문에 재고, 주문, 구매, 납기, 발주, 소진, ERP, 부족, 부품, 떨어 중 하나가 있으면 구매 에이전트가, 그 외에는 고장 에이전트가 답합니다. 대화를 저장하고 이어서 할 수 있습니다.

![AI 질의응답](docs/images/06-chat.png)

### 4. 설비 현황

부품별 누적 고장 히트맵, 고장 유형 분포, 정상과 고장의 센서 평균 비교, 최근 고장 사례를 보여 줍니다. 아래 화면에서 전체 10,000행 중 고장은 339건(3.4%)입니다.

![설비 현황](docs/images/08-status-overview.png)
![최근 고장 사례](docs/images/09-status-cases.png)

## 아키텍처

```
센서 CSV + 합성 ERP/MES CSV → ETL → SQLite → AI 에이전트 2개 → Streamlit 4탭
센서 입력 → Streamlit → POST /predict (FastAPI) → RandomForest → 고장 확률 · 위험 등급 · 권장 조치
```

예측 계산은 `models/predictor.py` 한 곳에 두고 API와 고장 에이전트가 함께 사용합니다.

### 고장 예측 API

| 메서드 | 주소 | 입력 | 응답 |
|---|---|---|---|
| POST | `/predict` | 센서 값 5개, 제품 등급(L · M · H) | 고장 확률, 위험 등급, 권장 조치, 위험 요인 |

값이 빠지거나 형식, 범위, 등급이 맞지 않으면 422로 응답합니다. API 문서는 서버를 켠 뒤 `http://localhost:8000/docs`에서 볼 수 있습니다.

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
| API | FastAPI, uvicorn |
| UI / 시각화 | Streamlit, Plotly |
| 테스트 · CI | pytest, GitHub Actions |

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

고장 유형 값(TWF, HDF, PWF, OSF, RNF)은 고장 여부와 직접 연결돼 예측 시점에 알 수 없는 정보입니다. 학습 스크립트(`models/train_model.py`)에서는 이를 빼고 센서 5개와 제품 등급만 사용합니다. 고장 비율이 낮아 `class_weight="balanced"`를 적용했고, 학습·평가 데이터는 고장 비율을 맞춰 8:2로 나눕니다.

> 처음에는 이 값들을 넣어 정확도가 99.9%로 나왔습니다. `notebooks/02_model.ipynb`도 지금은 이 값들을 빼고 `models/train_model.py`와 같은 설정으로 학습합니다.

### 고장 판정 기준값 비교

고장을 놓치는 일과 잘못 경보하는 일은 한쪽을 줄이면 다른 쪽이 늘어납니다. 학습 데이터 8,000행(고장 271건)은 5겹 교차검증으로, 따로 둔 테스트 2,000행(고장 68건)은 마지막 확인용으로 비교했습니다.

| 기준값 | 교차검증 Recall | 교차검증 Precision | 테스트에서 놓친 고장 | 테스트 오경보 |
|---|---|---|---|---|
| 0.3 | 0.867 | 0.364 | 7건 | 116건 |
| 0.5 | 0.731 | 0.527 | 12건 | 51건 |
| 0.6 | 0.635 | 0.628 | 20건 | 30건 |
| 0.8 | 0.406 | 0.859 | 36건 | 4건 |

화면의 위험 등급은 0.3, 0.6, 0.8을 경계로 씁니다. 비교 결과 0.3은 고장을 넓게 찾아 정기 점검(주의)에, 0.8은 오경보가 적어 가동 중단(위험)에 맞아 기존 경계를 유지했습니다. 비교는 `python models/compare_threshold.py`로 다시 실행할 수 있습니다.

### 실제 ERP·MES가 없는 상황

사내 시스템에 접근할 수 없어 시드를 고정한 합성 데이터를 만들었습니다(MES: 설비 3대 × 2교대 × 182일). 적재 로직은 `load_erp`, `load_mes`로 분리해 데이터 출처가 바뀌어도 ETL 계층을 교체할 수 있게 했습니다.

## 트러블슈팅

### LangChain 1.x에서 에이전트 API 제거

- **문제:** `AgentExecutor`, `create_react_agent`를 쓰는 기존 예제가 동작하지 않음
- **원인:** LangChain 1.x에서 해당 API 제거
- **해결:** `llm.bind_tools()`로 도구를 연결하고, `tool_calls`를 실행해 `ToolMessage`로 돌려주는 반복문을 직접 구현 (최대 10회)

### 제품 등급 인코딩 맞추기

- **위험:** 학습과 추론에서 등급 코드가 다르면 입력이 어긋남
- **해결:** ETL의 `cat.codes` 결과(H=0, L=1, M=2)와 추론의 `TYPE_CODE_MAP`을 일치시킴

### scikit-learn 버전에 따라 달라진 성능 → 버전 고정

- **문제:** 같은 데이터와 설정으로 학습했는데 Recall이 0.691과 0.824로 다르게 나옴
- **원인:** scikit-learn 1.5.2 · 1.7.2와 1.9.0 · 1.9.1에서 `class_weight="balanced"`를 쓴 결과가 다름 (`class_weight`를 쓰지 않으면 네 버전의 결과가 같음)
- **해결:** 저장된 모델을 만든 1.9.0으로 `requirements.txt`에 고정

### 고장 질문이 구매 에이전트로 연결 → 키워드 조정

- **문제:** "공구 마모가 210분이면 위험한가요?"는 구매 에이전트로, "지금 부족한 부품있어?"는 고장 에이전트로 연결됨
- **원인:** 고장 질문에도 나오는 "공구"가 구매 키워드에 있고, "부족"과 "부품"은 없음
- **해결:** "공구"를 빼고 "부족", "부품", "떨어"를 추가
- **확인:** 규칙을 고칠 때 본 질문은 12개 중 7개 → 12개, 보지 않은 질문은 12개 중 5개 → 6개. 키워드를 늘리는 방식으로는 새로운 표현에 대응하기 어렵다는 것을 확인함

## 결과

- 테스트 데이터 2,000행 기준 Precision 0.523, Recall 0.824 (기준값 0.5, 고장 68건 중 56건을 찾음)
- 고장 예측을 화면에서 분리해 다른 프로그램도 호출할 수 있는 API로 제공
- main에 올리거나 PR을 열 때마다 pytest 40개를 GitHub Actions에서 자동 실행

## 한계

- 센서 데이터는 공개 예지보전 데이터(AI4I 계열)이며 실제 설비 데이터가 아닙니다.
- 합성 MES는 센서 데이터의 고장일(임의로 날짜를 부여)에 불량률을 높게 생성합니다. 따라서 고장과 불량의 관계는 분석 결과가 아닙니다.
- 구매수요 예측은 고정된 일평균 소모량을 사용하며, 센서의 공구 마모 값과 연결돼 있지 않습니다.
- 키워드 라우팅은 표현이 다르면 잘못 연결됩니다. 예를 들어 "뭐부터 사야 해?"는 구매 질문이지만 고장 에이전트로 전달됩니다.

## 다음에 바꿀 점

- 키워드 대신 LLM이 질문 의도를 보고 에이전트를 고르게 하기
- 실제 ERP·MES 연동
- 시계열 데이터를 이용한 고장 예측
- 이메일·메신저 알림

## 프로젝트 구조

```
cnc_milling_machine/
├── app.py                   # Streamlit 4탭 앱
├── api/main.py              # 고장 예측 API (FastAPI)
├── pipeline/etl.py          # CSV → SQLite 적재
├── agents/
│   ├── failure_agent.py     # 설비고장 Agent
│   ├── procurement_agent.py # 구매수요 예측 Agent
│   └── router.py            # 질문을 보낼 Agent 선택
├── models/
│   ├── train_model.py       # 모델 학습 스크립트
│   ├── predictor.py         # 고장 예측 계산
│   ├── compare_threshold.py # 판정 기준값 비교
│   └── failure_model.pkl    # 학습된 모델
├── data/                    # 센서 CSV, 합성 ERP/MES, 생성 스크립트
├── notebooks/               # EDA, 모델 학습 과정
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

**4. 고장 예측 API 실행**

```powershell
uvicorn api.main:app --port 8000
```

**5. 앱 실행** (다른 터미널에서)

```powershell
streamlit run app.py
```

브라우저에서 `http://localhost:8501`로 접속합니다.

합성 데이터를 다시 만들려면 `python data/generate_erp.py`, `python data/generate_mes.py`를 실행한 뒤 3번을 다시 합니다.

## 테스트

```powershell
pytest -q
```
