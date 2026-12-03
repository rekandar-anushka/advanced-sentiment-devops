
import torch
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)

model_name = "distilbert-base-uncased"

tokenizer = AutoTokenizer.from_pretrained(model_name)

model = AutoModelForSequenceClassification.from_pretrained(
    model_name,
    num_labels=3
)

review = "The food was excellent and the service was amazing!"

inputs = tokenizer(
    review,
    return_tensors="pt",
    truncation=True,
    padding=True,
    max_length=128
)

model.eval()

with torch.no_grad():
    outputs = model(**inputs)

probabilities = torch.softmax(outputs.logits, dim=1)

predicted_class = torch.argmax(probabilities, dim=1).item()

sentiments = ["Negative", "Neutral", "Positive"]

print("\nReview:", review)
print("Prediction:", sentiments[predicted_class])
print("Probabilities:", probabilities.tolist()[0])

print("\nPrediction test completed!")
