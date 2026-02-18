from transformers import BertTokenizer, BertForSequenceClassification
import torch
import re

class NlpService:
    def __init__(self, api_key=None):
        # Загружаем модель для эмоций
        self.emotion_tokenizer = BertTokenizer.from_pretrained('../scripts/bert_emotion_finetuned')
        self.emotion_model = BertForSequenceClassification.from_pretrained('../scripts/bert_emotion_finetuned')
        self.emotion_model.eval()
        self.emotion_mapping = {0: 'sadness', 1: 'joy', 2: 'love', 3: 'anger', 4: 'fear', 5: 'surprise'}

        # Загружаем модель для тональности
        self.sentiment_tokenizer = BertTokenizer.from_pretrained('../scripts/bert_imdb_finetuned')
        self.sentiment_model = BertForSequenceClassification.from_pretrained('../scripts/bert_imdb_finetuned')
        self.sentiment_model.eval()
        self.sentiment_mapping = {0: 'negative', 1: 'positive'}

        # Используем MPS, если доступно
        self.device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        self.emotion_model.to(self.device)
        self.sentiment_model.to(self.device)

    def preprocess_text(self, text):
        text = re.sub(r'[^\w\s]', '', text)
        return text.lower()

    def analyze_review(self, request):
        review = self.preprocess_text(request.review)  # Используем .review вместо ["review"]

        # Анализ эмоций
        emotion_inputs = self.emotion_tokenizer(review, return_tensors="pt", padding=True, truncation=True,
                                                max_length=128)
        emotion_inputs = {k: v.to(self.device) for k, v in emotion_inputs.items()}
        with torch.no_grad():
            emotion_outputs = self.emotion_model(**emotion_inputs)
            emotion_probs = torch.softmax(emotion_outputs.logits, dim=1)[0]
            emotion_pred = torch.argmax(emotion_probs, dim=0).item()
            emotion_confidence = emotion_probs[emotion_pred].item()
        emotion = self.emotion_mapping[emotion_pred]
        emotion_scores = [{self.emotion_mapping[i]: score.item()} for i, score in enumerate(emotion_probs)]

        # Анализ тональности
        sentiment_inputs = self.sentiment_tokenizer(review, return_tensors="pt", padding=True, truncation=True,
                                                    max_length=128)
        sentiment_inputs = {k: v.to(self.device) for k, v in sentiment_inputs.items()}
        with torch.no_grad():
            sentiment_outputs = self.sentiment_model(**sentiment_inputs)
            sentiment_probs = torch.softmax(sentiment_outputs.logits, dim=1)[0]
            sentiment_pred = torch.argmax(sentiment_probs, dim=0).item()
            sentiment_confidence = sentiment_probs[sentiment_pred].item()
        sentiment = self.sentiment_mapping[sentiment_pred]

        # Простое правило для сарказма
        sarcasm_phrases = ["yeah right", "said no one ever", "totally not"]
        sarcasm = any(phrase in review.lower() for phrase in sarcasm_phrases)

        return {
            "emotion": emotion,
            "sentiment": sentiment,
            "confidence": max(emotion_confidence, sentiment_confidence),
            "sarcasm": sarcasm,
            "emotion_scores": emotion_scores
        }