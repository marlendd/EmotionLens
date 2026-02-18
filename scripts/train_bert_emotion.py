import pandas as pd
from torch.optim import AdamW
from transformers import BertTokenizer, BertForSequenceClassification, TrainingArguments, Trainer
from sklearn.model_selection import train_test_split
import torch
import re
from sklearn.metrics import accuracy_score, f1_score

def compute_metrics(pred):
    labels = pred.label_ids
    preds = pred.predictions.argmax(-1)
    f1 = f1_score(labels, preds, average='weighted')
    acc = accuracy_score(labels, preds)
    return {'accuracy': acc, 'f1': f1}

# Загрузка и предобработка данных
df = pd.read_csv("../../ELgitign/emotion/emotions.csv")  # Замените на путь к вашему файлу
emotion_mapping = {'sadness': 0, 'joy': 1, 'love': 2, 'anger': 3, 'fear': 4, 'surprise': 5}
df['label'] = df['label'].map(emotion_mapping)

def preprocess_text(text):
    text = re.sub(r'[^\w\s]', '', text)  # Удаление специальных символов
    return text.lower()

df['processed_text'] = df['text'].apply(preprocess_text)

# Токенизация
tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
def tokenize_function(examples):
    return tokenizer(examples['processed_text'].tolist(), padding='max_length', truncation=True, max_length=128)

train_data, val_data = train_test_split(df, test_size=0.2, random_state=42)
train_encodings = tokenize_function(train_data)
val_encodings = tokenize_function(val_data)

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

train_dataset = EmotionDataset(train_encodings, train_data['label'].tolist())
val_dataset = EmotionDataset(val_encodings, val_data['label'].tolist())

# Модель и обучение
model = BertForSequenceClassification.from_pretrained('bert-base-uncased', num_labels=6)
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
model.to(device)
training_args = TrainingArguments(
    output_dir='./results_emotion',
    num_train_epochs=3,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    warmup_steps=500,
    weight_decay=0.01,
    logging_dir='./logs_emotion',
    eval_strategy="epoch"
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    optimizers=(AdamW(model.parameters(), lr=5e-5), None)
)

trainer.train()
model.save_pretrained('./bert_emotion_finetuned')
tokenizer.save_pretrained('./bert_emotion_finetuned')