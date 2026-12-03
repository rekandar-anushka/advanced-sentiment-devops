
from transformers import AutoTokenizer

print("Loading DistilBERT tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(
    "distilbert-base-uncased"
)

review = "The food was excellent and the service was amazing!"

tokens = tokenizer(
    review,
    padding="max_length",
    truncation=True,
    max_length=128,
    return_tensors="pt"
)

print("\nOriginal Review:")
print(review)

print("\nToken IDs:")
print(tokens["input_ids"])

print("\nAttention Mask:")
print(tokens["attention_mask"])

print("\nTokenizer working successfully!")
