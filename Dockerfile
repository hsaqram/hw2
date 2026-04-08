# 공식 Python 3.11 슬림 이미지를 기반으로 사용하여 용량 최소화
FROM python:3.11-slim

# 작업 디렉토리 설정
WORKDIR /app

# 시스템 의존성 업데이트 및 캐시 정리 (필요 시 유지)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# 요구사항 파일만 먼저 복사 후 패키지 설치 (레이어 캐싱 장점 활용)
COPY requirements.txt .

# 캐시 없이 의존성 설치하여 이미지 사이즈 줄임
RUN pip install --no-cache-dir -r requirements.txt

# 나머지 소스 코드 복사
# 단, .env 파일 등은 .dockerignore에 의해 복사되지 않음
COPY . .

# FastAPI가 실행될 8000번 포트 노출
EXPOSE 8000

# 컨테이너 실행 시 uvicorn을 사용하여 서버 구동
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
