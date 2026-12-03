
from datasets import load_from_disk
from transformers import AutoTokenizer

print("Loading processed dataset...")

dataset = load_from_disk("data/processed/yelp_3class")

print("Loading DistilBERT tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(
    "distilbert-base-uncased"
)

# Take a small sample for testing
small_dataset = dataset["train"].select(range(1000))

def tokenize_function(batch):
    return tokenizer(
        batch["text"],
        padding="max_length",
        truncation=True,
        max_length=128
    )

print("Tokenizing 1000 reviews...")

tokenized_dataset = small_dataset.map(
    tokenize_function,
    batched=True
)

print("\nTokenization completed!")
print("Total reviews:", len(tokenized_dataset))
print("Input IDs:", tokenized_dataset[0]["input_ids"][:15])
print("Attention Mask:", tokenized_dataset[0]["attention_mask"][:15])
print("Label:", tokenized_dataset[0]["label"])
