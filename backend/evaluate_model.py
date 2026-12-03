
import torch
from torch.utils.data import DataLoader
from datasets import load_from_disk
from transformers import AutoModelForSequenceClassification
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

print("Loading trained model...")

model = AutoModelForSequenceClassification.from_pretrained(
    "models/distilbert-sentiment"
)

model.eval()

print("Loading test dataset...")

test_data = load_from_disk("data/processed/test_tokenized")
test_data = test_data.rename_column("label", "labels")

test_loader = DataLoader(
    test_data,
    batch_size=4
)

device = torch.device("cpu")
model.to(device)

actual = []
predicted = []

print("\nEvaluating model...")

with torch.no_grad():

    for batch in test_loader:

        batch = {
            key: value.to(device)
            for key, value in batch.items()
        }

        labels = batch["labels"]

        outputs = model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"]
        )

        predictions = torch.argmax(outputs.logits, dim=1)

        actual.extend(labels.tolist())
        predicted.extend(predictions.tolist())

print("\nAccuracy:", accuracy_score(actual, predicted))

print("\nClassification Report:")

print(classification_report(
    actual,
    predicted,
    target_names=["Negative", "Neutral", "Positive"],
    digits=4
))

print("\nConfusion Matrix:")

print(confusion_matrix(actual, predicted))

print("\nEvaluation completed successfully!")
