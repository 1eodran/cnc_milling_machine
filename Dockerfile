# 고장 예측 API와 Streamlit 화면이 같이 쓰는 이미지 (docker-compose.yml에서 실행 명령만 다르게 준다)
FROM python:3.11-slim

WORKDIR /app
# 노트북·테스트용 패키지는 서버에 필요 없어 뺀다
COPY requirements.txt .
RUN grep -vE '^(jupyter|pytest|httpx2)' requirements.txt > server.txt \
    && pip install --no-cache-dir -r server.txt

COPY . .

# DB는 /db 볼륨에 두어 컨테이너를 새로 만들어도 대화 기록이 남게 한다
RUN mkdir /db && ln -s /db/predictive_maintenance.db data/predictive_maintenance.db

ENV TZ=Asia/Seoul
