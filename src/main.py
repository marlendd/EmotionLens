from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from EmotionLens.src.models.request import ReviewAnalysisRequest
from EmotionLens.src.models.response import ReviewAnalysisResponse
from EmotionLens.src.analysis_service import AnalysisService
import uvicorn

app = FastAPI(
    title="EmotionLens API",
    description="API for analyzing emotions and sentiment in reviews using BERT",
    version="2.0.0"
)
analysis_service = AnalysisService()

# Настройка CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:8080"],  # Разрешите фронтенд
    allow_credentials=True,
    allow_methods=["*"],  # Разрешите все методы
    allow_headers=["*"],  # Разрешите все заголовки
)

@app.post("/analyze", response_model=ReviewAnalysisResponse)
async def analyze_review(request: ReviewAnalysisRequest):
    return await analysis_service.analyze_review(request)

if __name__ == "__main__":
    uvicorn.run("EmotionLens.src.main:app", host="0.0.0.0", port=8000, reload=True)