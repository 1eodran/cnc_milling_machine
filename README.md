# CNC 밀링 머신 — 설비고장 예측 & 구매수요 예측 AI Agent

CNC 밀링 머신의 **센서·ERP·MES 데이터를 하나의 AI 에이전트 대시보드로 통합**하여,
설비 고장을 사전 예측하고 공구 구매 시점을 자동 권장하는 제조 데이터 분석 시스템입니다.

## 핵심 기능 — 4탭 Streamlit 대시보드

| 탭 | 기능 |
|---|---|
| ⚡ 설비고장 예측 | 센서 값 입력 → ML 고장 확률·위험 등급·원인 추정, CNC 다이어그램에 위험 부위 강조 |
| 🛒 구매수요 예측 | 공구별 재고 소진 예상일·주문 마감일·권장 수량 (긴급/주의/정상) |
| 💬 AI 질의응답 | 자연어 질문 → 키워드 라우팅으로 적합한 에이전트가 응답 (대화 저장·조회) |
| 📊 설비 현황 | 부품별 고장 히트맵, 고장 유형 분포, 정상 vs 고장 센서 비교 |

## 아키텍처

```
데이터 생성 → ETL 적재 → SQLite(5개 테이블) → ML 모델 + 2개 AI 에이전트 → Streamlit 4탭 UI
```

## 기술 스택

- **Python 3.11**
- **AI/LLM**: LangChain 1.x, Groq (`llama-3.3-70b-versatile`)
- **ML**: scikit-learn (RandomForestClassifier), joblib
- **데이터**: SQLite, SQLAlchemy, pandas, numpy
- **UI/시각화**: Streamlit, Plotly
- **테스트**: pytest (TDD)

## AI Agent

- **설비고장 Agent** (`agents/failure_agent.py`) — 6 tools (ML 예측 + 센서/고장/MES 불량 조회)
- **구매수요 예측 Agent** (`agents/procurement_agent.py`) — 4 tools (재고·주문·소진·권장)

> LangChain 1.x에서 `AgentExecutor`가 제거되어, `llm.bind_tools()` + 수동 tool-calling 루프로 직접 구현했습니다.

## 프로젝트 구조

```
cnc-milling-ai-agent/
├── app.py                   # Streamlit 4탭 앱
├── pipeline/etl.py          # CSV → SQLite 적재 (5개 테이블)
├── agents/
│   ├── failure_agent.py     # 설비고장 예측 Agent (6 tools)
│   └── procurement_agent.py # 구매수요 예측 Agent (4 tools)
├── models/
│   ├── train_model.py       # 모델 학습 스크립트
│   └── failure_model.pkl    # 학습된 RandomForest 모델
├── data/                    # 센서 CSV + 합성 ERP/MES 데이터 + 생성 스크립트
├── notebooks/               # EDA, 모델 실험
└── tests/                   # pytest (12개)
```

## 실행 방법

**1. 가상환경 + 패키지 설치**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**2. 환경 변수** — `.env.example`를 복사해 `.env`를 만들고 키 입력

```text
GROQ_API_KEY=your_groq_api_key
```

**3. (선택) 데이터·DB 재생성**

```powershell
python data/generate_erp.py
python data/generate_mes.py
python pipeline/etl.py
```

**4. 앱 실행**

```powershell
streamlit run app.py
```

브라우저에서 `http://localhost:8501` 로 접속합니다.

## 테스트

```powershell
pytest -q
```

## 데이터셋

- **설비 센서**: AI4I 류 예지보전 데이터셋 (10,000행). 고장 유형 5종 — 공구마모(TWF)·방열불량(HDF)·출력부족(PWF)·과부하(OSF)·랜덤(RNF).
- **ERP/MES**: 실제 시스템 부재로, 현실적인 분포를 반영한 **합성 데이터** (`numpy` 시드 고정으로 재현성 확보). 적재 로직을 `load_erp`/`load_mes`로 분리해 향후 실제 시스템 연동을 염두에 둔 구조.
