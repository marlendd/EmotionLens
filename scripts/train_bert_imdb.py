import pandas as pd
from transformers import BertTokenizer, BertForSequenceClassification, TrainingArguments, Trainer
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
import torch
import re
import numpy as np

# Функция для вычисления метрик
def compute_metrics(pred):
    labels = pred.label_ids
    preds = pred.predictions.argmax(-1)
    precision, recall, f1, _ = precision_recall_fscore_support(labels, preds, average='binary')
    acc = accuracy_score(labels, preds)
    return {
        'accuracy': acc,
        'f1': f1,
        'precision': precision,
        'recall': recall
    }

# Загрузка и предобработка данных
df = pd.read_csv("../../ELgitign/imdb/imdb.csv")  # Замените на путь к вашему файлу
sentiment_mapping = {'positive': 1, 'negative': 0}
df['label'] = df['sentiment'].map(sentiment_mapping)

def preprocess_text(text):
    text = re.sub(r'<.*?>', '', text)  # Удаление HTML-тегов
    text = re.sub(r'[^\w\s]', '', text)  # Удаление специальных символов
    return text.lower()

df['processed_review'] = df['review'].apply(preprocess_text)

# Токенизация
tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
def tokenize_function(examples):
    return tokenizer(examples['processed_review'].tolist(), padding='max_length', truncation=True, max_length=128)

train_data, val_data = train_test_split(df, test_size=0.2, random_state=42)
train_encodings = tokenize_function(train_data)
val_encodings = tokenize_function(val_data)

class SentimentDataset(torch.utils.data.Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {key: torch.tensor(val[idx]) for key, val in self.encodings.items()}
        item['labels'] = torch.tensor(self.labels[idx])
        return item

train_dataset = SentimentDataset(train_encodings, train_data['label'].tolist())
val_dataset = SentimentDataset(val_encodings, val_data['label'].tolist())

# Модель и обучение
model = BertForSequenceClassification.from_pretrained('bert-base-uncased', num_labels=2)
training_args = TrainingArguments(
    output_dir='./results_imdb',
    num_train_epochs=3,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=16,
    warmup_steps=500,
    weight_decay=0.01,
    logging_dir='./logs_imdb',
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model='accuracy'
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    compute_metrics=compute_metrics  # Добавляем вычисление метрик
)

# Обучение модели
trainer.train()

# Сохранение модели
model.save_pretrained('./bert_imdb_finetuned')
tokenizer.save_pretrained('./bert_imdb_finetuned')

# Оценка на валидационном наборе
eval_results = trainer.evaluate()
print("\nОценка на валидационном наборе:")
print(f"Accuracy: {eval_results['eval_accuracy']:.4f}")
print(f"F1 Score: {eval_results['eval_f1']:.4f}")
print(f"Precision: {eval_results['eval_precision']:.4f}")
print(f"Recall: {eval_results['eval_recall']:.4f}")
print(f"Loss: {eval_results['eval_loss']:.4f}")