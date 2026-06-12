# 설계: 생산불량 예측 Agent의 LLM을 Groq로 전환

## 배경 / 문제

`agents/failure_agent.py`의 `run_failure_agent`(탭2 "AI 종합 분석")는 `ChatOpenAI(model="gpt-4o-mini")`를 사용한다. 현재 OpenAI API 크레딧이 없어 `insufficient_quota` 오류가 발생하며, 이 기능 없이는 프로젝트가 "AI Agent"가 아니라 단순 "ML 예측 모델"에 머문다 (LLM이 도구를 추론·호출·종합하는 과정이 Agent의 핵심이기 때문).

해결책: 무료로 사용 가능한 Groq API로 LLM을 교체해 Agent 기능을 토큰 비용 없이 완성한다.

## 접근 방식

`ChatOpenAI`를 `ChatGroq`로 교체한다. LangChain의 `BaseChatModel` 인터페이스를 따르므로 `bind_tools()` 기반 tool-calling 루프(`run_failure_agent`)는 변경 없이 그대로 동작한다.

- **모델**: `llama-3.3-70b-versatile` (4개 도구의 정확한 호출과 종합 분석문 작성에는 70B급이 더 안정적). 무료 한도(rate limit)에 자주 걸리면 `llama-3.1-8b-instant`로 다운그레이드 가능 — 이 경우 모델명만 한 줄 수정.
- **제공자 전환 기능은 만들지 않는다.** 사용자가 Groq를 고정해서 쓰기로 결정했으므로, 설정 기반 provider 전환 같은 추상화는 추가하지 않는다 (YAGNI). 추후 OpenAI로 되돌리고 싶다면 import와 인스턴스 생성 두 줄을 직접 수정하면 된다.

## 변경 범위

| 파일 | 변경 내용 |
|---|---|
| `.env` | `GROQ_API_KEY=<발급받은 키>` 추가 (사용자가 직접 입력) |
| `requirements.txt` | `langchain-groq` 추가, `langchain-openai` 제거 (grep 확인 결과 `failure_agent.py` 외 사용처 없음 — 나중에 OpenAI로 되돌릴 때 `pip install langchain-openai` 한 줄이면 복구 가능) |
| `agents/failure_agent.py` | `from langchain_openai import ChatOpenAI` → `from langchain_groq import ChatGroq`, `run_failure_agent` 내부의 `ChatOpenAI(...)` 인스턴스 생성을 `ChatGroq(model="llama-3.3-70b-versatile", temperature=0)`로 교체 |
| `app.py` | 변경 없음 — `run_failure_agent` 인터페이스가 동일하게 유지됨 |

## 사전 검증 (구현 전 사용자 액션)

1. [console.groq.com](https://console.groq.com) 가입 — **카드 정보 요구 여부 확인** (요구하면 계획 재검토)
2. API 키 발급 → `.env`에 `GROQ_API_KEY` 추가

이 단계가 선행되어야 구현 단계에서 실제 동작 검증이 가능하다.

## 검증 계획

1. `pip install langchain-groq` 후 `python -c "from langchain_groq import ChatGroq"` import 확인
2. `app.py` 실행 → 사이드바에서 센서 값 입력 → **🤖 AI 종합 분석** 버튼 클릭
3. 4개 도구(`predict_failure_tool`, `get_sensor_thresholds_tool`, `get_failure_history_tool`, `get_failure_type_stats_tool`)가 정상 호출되고, 종합 분석 결과가 한국어로 출력되는지 확인
4. rate limit 오류가 발생하면 `llama-3.1-8b-instant`로 교체 후 재검증

## 범위 밖 (Out of scope)

- LLM 제공자 설정 전환 기능 (사용자가 명시적으로 거절)
