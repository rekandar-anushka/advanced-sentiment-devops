
from transformers import AutoModelForSequenceClassification

print("Loading DistilBERT model...")

model = AutoModelForSequenceClassification.from_pretrained(
    "distilbert-base-uncased",
    num_labels=3
)

print("\nModel loaded successfully!")

print("Number of sentiment classes:", model.config.num_labels)
print("Model name:", model.config._name_or_path)
print("Model parameters:", sum(p.numel() for p in model.parameters()))
