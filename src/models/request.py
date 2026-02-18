from pydantic import BaseModel

class ReviewAnalysisRequest(BaseModel):
    review: str
    language: str