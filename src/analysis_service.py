from EmotionLens.src.nlp_service import NlpService
from EmotionLens.src.plotter import Plotter
from EmotionLens.src.models.request import ReviewAnalysisRequest
from EmotionLens.src.models.response import ReviewAnalysisResponse

class AnalysisService:
    def __init__(self):
        self.nlp_service = NlpService()
        self.plotter = Plotter()

    async def analyze_review(self, request: ReviewAnalysisRequest) -> ReviewAnalysisResponse:
        # Анализ рецензии
        analysis_result = self.nlp_service.analyze_review(request)
        print("Analysis Result:", analysis_result)  # Отладка

        # Генерация визуализации
        emotion_labels = [list(score.keys())[0] for score in analysis_result["emotion_scores"]]
        emotion_values = [list(score.values())[0] for score in analysis_result["emotion_scores"]]
        visualization = self.plotter.create_emotion_pie_chart(
            labels=emotion_labels,
            values=emotion_values
        )

        # Формирование ответа
        response = ReviewAnalysisResponse(
            emotion=analysis_result["emotion"],
            sentiment=analysis_result["sentiment"],
            confidence=analysis_result["confidence"],
            sarcasm=analysis_result["sarcasm"],
            emotion_scores=analysis_result["emotion_scores"],  # Добавляем emotion_scores
            visualization=visualization
        )

        print("Response:", response.dict())  # Отладка
        return response