import os
import re
import requests
from typing import List
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import uvicorn
from bs4 import BeautifulSoup
from dotenv import load_dotenv

load_dotenv()

try:
    from huggingface_hub import InferenceClient
except ImportError:
    InferenceClient = None

app = FastAPI(title="Smart Generative URL Summarization API (Hugging Face)")

class SummarizeRequest(BaseModel):
    urls: List[str]

class SummarizeResponse(BaseModel):
    result_markdown: str

def fetch_text_from_url(url: str) -> str:
    if not url.startswith("http"):
        url = "https://" + url
    try:
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/91.0.4472.124'
        }
        response = requests.get(url, headers=headers, timeout=10)
        response.raise_for_status()
        
        soup = BeautifulSoup(response.text, 'html.parser')
        paragraphs = soup.find_all('p')
        text = " ".join([p.get_text(strip=True) for p in paragraphs])
        
        return text
    except Exception as e:
        print(f"URL 파싱 실패 ({url}): {e}")
        return ""

def generate_abstractive_summary(text: str) -> str:
    """HF Inference API를 사용하여 논리 구조화 요약 및 키워드 설명을 생성합니다."""
    api_key = os.environ.get("HF_TOKEN", "").strip()
    
    if not InferenceClient or not api_key:
        return f"""
> **💡 시스템 알림:** 현재 `.env` 파일에 `HF_TOKEN` 환경변수가 등록되지 않아 내부 시뮬레이션 모드로 동작 중입니다. 
> Hugging Face 토큰을 등록하시면 Qwen 2.5 72B 등 고품질의 무료 오픈소스 LLM을 거쳐 아래와 같이 완벽한 구조의 리포트가 실제 기사 바탕으로 쏟아집니다!

### 📝 핵심 구조형 브리핑 (서론/본론/결론)

**1. 배경 및 서론 (도입)**
바쁜 현대인 및 비즈니스 의사결정자를 위해 수많은 문헌(뉴스, 위키 등)을 직관적으로 숙지할 필요성이 높아졌습니다. 

**2. 핵심 인과관계 (본론)**
무료 오픈소스 LLM의 성능이 비약적으로 발전하면서, 비용을 지불해야 하는 상용 API 없이도 Hugging Face의 무료 추론 서버 등을 통해 우수한 한국어 성능과 논리적 추론 능력을 모델로부터 직접 확보할 수 있게 되었습니다.

**3. 시사점 및 전망 (결론)**
결과적으로 비용 부담 없이, 오픈소스 MLOps 파이프라인의 완성도를 높이고 고품질 요약 리포트를 자동으로 제공받게 됩니다.

---

### 🔑 주요 키워드 상세 풀이

- **📌 Hugging Face Inference API**
  오픈소스 모델을 서버 자원 소모 없이, 무료 제공되는 클라우드 API 호출만으로 즉시 테스트 및 연동할 수 있게 해주는 기능입니다.
- **📌 Qwen 2.5 72B**
  최근 출시된 오픈소스 모델 중 한국어 이해 및 작문 성능이 매우 안정적이고 탁월한 모델의 일종입니다. 무료 API로 테스트하기 알맞습니다.

---

### 👥 주요 인물 성별 식별

- **👤 테스트 인물 (남성)**
  새로운 AI 기술의 도입을 논의하던 대표.
- **👤 무명 연구원 (여성)**
  논문 공동 저자로 참여한 핵심 프로젝트 멤버.
        """
    
    try:
        # 무료 API로 한국어 성능이 뛰어난 모델(Qwen 2.5 72B)을 Serverless로 호출합니다.
        client = InferenceClient("Qwen/Qwen2.5-72B-Instruct", token=api_key)
        prompt = f"""
당신은 바쁜 비즈니스맨 및 전문가를 위해 핵심 내용만을 논리정연하게 리포팅해 주는 최고의 AI 데이터 애널리스트입니다. 
다음 제공된 문서 내용들을 심층 분석하여 아래의 '완벽하게 구조화된' 마크다운(Markdown) 리포트를 한국어로 정확히 작성해 주세요. 

[작성 조건 사항]
1. [📝 핵심 구조형 브리핑]: 글의 내용을 '배경 및 서론', '핵심 내용 및 사건의 인과관계(원인과 결과 명시)', '결론 및 핵심 시사점' 의 3단계로 명확히 나누어 작성할 것. 
2. [🔑 주요 키워드 상세 풀이]: 이 문서들에서 핵심이 되는 키워드 3가지를 꼽고, 단순 나열이 아닌 해당 키워드가 "어떤 뜻인지", "이 글에서 왜 중요한지" 상세히 설명할 것. (불릿 포인트 사용)
3. [👥 주요 인물 성별 식별]: 본문에 특정 인물이 등장하는 경우, 해당 이름과 함께 성별(남성/여성/알수없음/해당없음)을 맥락에 따라 유추하거나 명시한 후, 간단한 역할을 기재할 것.

[분석할 문서 원문]:
{text[:8000]}
        """
        
        response = client.chat_completion(
            messages=[
                {"role": "system", "content": "You are a professional report assistant. Always reply in clear Korean."},
                {"role": "user", "content": prompt}
            ],
            max_tokens=2000,
            temperature=0.3
        )
        return response.choices[0].message.content
    except Exception as e:
        return f"**Hugging Face 무료 API 처리 중 서버 오류가 발생했습니다 (API 한도 초과 등 제약이 발생했을 수 있습니다):**\n\n```\n{e}\n```"

@app.post("/api/summarize", response_model=SummarizeResponse)
async def summarize_urls(request: SummarizeRequest):
    if not request.urls:
        raise HTTPException(status_code=400, detail="요약할 URL이 존재하지 않습니다.")
    
    extracted_texts = []
    for url in request.urls:
        scraped_text = fetch_text_from_url(url)
        if scraped_text:
            extracted_texts.append(scraped_text)
            
    combined_text = " ".join(extracted_texts)
    
    if len(combined_text) < 50:
        raise HTTPException(status_code=400, detail="제공된 에러 링크들에서 요약할 본문을 찾기 어려웠습니다.")

    final_markdown_report = generate_abstractive_summary(combined_text)
    
    return SummarizeResponse(
        result_markdown=final_markdown_report
    )

os.makedirs("static", exist_ok=True)
app.mount("/", StaticFiles(directory="static", html=True), name="static")

if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
