import pandas as pd
from transformers import BertTokenizer, BertForSequenceClassification, TrainingArguments, Trainer
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
import torch
import re
import numpy as np
import os
import json

# Установка устройства
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print(f"Using device: {device}")

# Загрузка и предобработка данных
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, './emotions.csv')
df = pd.read_csv(DATA_PATH, sep=',')
emotion_mapping = {'sadness': 0, 'joy': 1, 'love': 2, 'anger': 3, 'fear': 4, 'surprise': 5}
df['label'] = df['label'].map(emotion_mapping)


def preprocess_text(text):
    text = re.sub(r'[^\w\s]', '', text)
    return text.lower()


df['processed_text'] = df['text'].apply(preprocess_text)

# Токенизация
tokenizer_emotion = BertTokenizer.from_pretrained(os.path.join(BASE_DIR, './bert_emotion_finetuned'))
tokenizer_sentiment = BertTokenizer.from_pretrained(os.path.join(BASE_DIR, './bert_imdb_finetuned'))


def tokenize_function(examples, tokenizer):
    return tokenizer(examples['processed_text'].tolist(), padding='max_length', truncation=True, max_length=128)


# Разделение на тренировочный и валидационный наборы
train_data, val_data = train_test_split(df, test_size=0.2, random_state=42)
val_encodings = tokenize_function(val_data, tokenizer_emotion)


class EmotionDataset(torch.utils.data.Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {key: torch.tensor(val[idx]) for key, val in self.encodings.items()}
        item['labels'] = torch.tensor(self.labels[idx])
        return item


val_dataset = EmotionDataset(val_encodings, val_data['label'].tolist())

# Загрузка моделей
model_emotion = BertForSequenceClassification.from_pretrained(os.path.join(BASE_DIR, './bert_emotion_finetuned'))
model_sentiment = BertForSequenceClassification.from_pretrained(os.path.join(BASE_DIR, './bert_imdb_finetuned'))
model_emotion.to(device)
model_sentiment.to(device)

# Настройки для оценки
training_args = TrainingArguments(
    output_dir='./results_eval',
    per_device_eval_batch_size=8,
    eval_strategy="no",
)


# Функция для вычисления метрик
def compute_metrics(pred):
    labels = pred.label_ids
    preds = pred.predictions.argmax(-1)
    precision, recall, f1, _ = precision_recall_fscore_support(labels, preds, average='weighted')
    acc = accuracy_score(labels, preds)
    return {
        'accuracy': acc,
        'f1': f1,
        'precision': precision,
        'recall': recall
    }


# Инициализация Trainer для оценки на валидационном наборе
trainer = Trainer(
    model=model_emotion,
    args=training_args,
    eval_dataset=val_dataset,
    compute_metrics=compute_metrics
)

# Оценка модели на валидационном наборе
eval_results = trainer.evaluate()
print("\nОценка модели эмоций на валидационном наборе:")
print(f"Accuracy: {eval_results['eval_accuracy']:.4f}")
print(f"F1 Score: {eval_results['eval_f1']:.4f}")
print(f"Precision: {eval_results['eval_precision']:.4f}")
print(f"Recall: {eval_results['eval_recall']:.4f}")
print(f"Loss: {eval_results['eval_loss']:.4f}")


# Функция для предсказания на одном примере
def predict(review, language):
    if language != "en":
        return {"error": "Language not supported"}

    # Предобработка текста
    processed_text = preprocess_text(review)

    # Эмоция
    inputs_emotion = tokenizer_emotion(processed_text, return_tensors="pt", padding=True, truncation=True,
                                       max_length=128)
    inputs_emotion = {k: v.to(device) for k, v in inputs_emotion.items()}
    with torch.no_grad():
        outputs_emotion = model_emotion(**inputs_emotion)
        emotion_pred = torch.argmax(outputs_emotion.logits, dim=1).item()
        emotion_scores = torch.softmax(outputs_emotion.logits, dim=1)[0]
    emotion_mapping_reverse = {0: "sadness", 1: "joy", 2: "love", 3: "anger", 4: "fear", 5: "surprise"}
    emotion = emotion_mapping_reverse[emotion_pred]
    confidence = emotion_scores[emotion_pred].item()

    # Сентимент
    inputs_sentiment = tokenizer_sentiment(processed_text, return_tensors="pt", padding=True, truncation=True,
                                           max_length=128)
    inputs_sentiment = {k: v.to(device) for k, v in inputs_sentiment.items()}
    with torch.no_grad():
        outputs_sentiment = model_sentiment(**inputs_sentiment)
        sentiment_pred = torch.argmax(outputs_sentiment.logits, dim=1).item()
    sentiment = "positive" if sentiment_pred == 1 else "negative"

    # Сарказм (простая эвристика)
    sarcasm = "not" in processed_text.lower() or "never" in processed_text.lower() or "said no one ever" in processed_text.lower()

    # Формирование emotion_scores
    emotion_scores_dict = {emotion_mapping_reverse[i]: emotion_scores[i].item() for i in range(len(emotion_scores))}
    emotion_scores_list = [{k: v} for k, v in emotion_scores_dict.items()]

    return {
        "emotion": emotion,
        "sentiment": sentiment,
        "confidence": round(confidence, 4),
        "sarcasm": sarcasm,
        "emotion_scores": emotion_scores_list
    }


# Тестовые примеры
test_cases = [
    {"review": "I absolutely loved this movie, it was a masterpiece!", "language": "en"},
    {"review": "This film was a complete disaster, I’m so angry!", "language": "en"},
    {"review": "I miss the old days of this series, it still feels like home.", "language": "en"},
    {"review": "Oh great, another amazing plot twist... not!", "language": "en"},
    {"review": "I’m not sure if I can handle the suspense in this movie.", "language": "en"},
    {"review": "This movie touched my heart, I adore the characters!", "language": "en"},
    {"review": "The ending broke my heart, I feel so empty now.", "language": "en"},
    {"review": "Wow, such an incredible script... said no one ever!", "language": "en"}
]

# Выполнение тестов
print("\nРезультаты тестов на отдельных примерах:")
for i, test_case in enumerate(test_cases, 1):
    result = predict(test_case["review"], test_case["language"])
    print(f"\nТест {i}: {test_case['review']}")
    print(json.dumps(result, indent=2, ensure_ascii=False))