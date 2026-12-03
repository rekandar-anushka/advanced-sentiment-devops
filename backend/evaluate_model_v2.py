
import torch
from torch.utils.data import DataLoader
from datasets import load_from_disk
from transformers import AutoModelForSequenceClassification
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

print("Loading balanced model...")

model = AutoModelForSequenceClassification.from_pretrained(
    "models/distilbert-sentiment-balanced"
)

device = torch.device("cpu")
model.to(device)
model.eval()

print("Loading test dataset...")

test_data = load_from_disk("data/processed/test_tokenized")
test_data = test_data.rename_column("label", "labels")

test_loader = DataLoader(
    test_data,
    batch_size=4
)

actual = []
predicted = []

print("\nEvaluating balanced model...")

with torch.no_grad():

    for batch in test_loader:

        labels = batch["labels"]

        outputs = model(
            input_ids=batch["input_ids"].to(device),
            attention_mask=batch["attention_mask"].to(device)
        )

        predictions = torch.argmax(outputs.logits, dim=1)

        actual.extend(labels.tolist())
        predicted.extend(predictions.cpu().tolist())

print("\nBalanced Model Accuracy:")
print(f"{accuracy_score(actual, predicted) * 100:.2f}%")

print("\nClassification Report:")

print(classification_report(
    actual,
    predicted,
    target_names=["Negative", "Neutral", "Positive"],
    digits=4
))

print("\nConfusion Matrix:")
print(confusion_matrix(actual, predicted))

print("\nBalanced model evaluation completed!")
