from pydantic import BaseModel
from typing import Dict, List

class ReviewAnalysisResponse(BaseModel):
    emotion: str
    sentiment: str
    confidence: float
    sarcasm: bool
    emotion_scores: List[Dict[str, float]]
    visualization: Dict