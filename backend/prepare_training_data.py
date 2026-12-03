
from datasets import load_from_disk
from transformers import AutoTokenizer

print("Loading processed dataset...")

dataset = load_from_disk("data/processed/yelp_3class")

tokenizer = AutoTokenizer.from_pretrained(
    "distilbert-base-uncased"
)

# Select manageable samples
train_data = dataset["train"].shuffle(seed=42).select(range(3000))
test_data = dataset["test"].shuffle(seed=42).select(range(1000))

def tokenize_function(batch):
    return tokenizer(
        batch["text"],
        truncation=True,
        padding="max_length",
        max_length=128
    )

print("Tokenizing training data...")
train_data = train_data.map(tokenize_function, batched=True)

print("Tokenizing testing data...")
test_data = test_data.map(tokenize_function, batched=True)

# Keep only required columns
train_data = train_data.remove_columns(["text"])
test_data = test_data.remove_columns(["text"])

train_data.set_format("torch")
test_data.set_format("torch")

train_data.save_to_disk("data/processed/train_tokenized")
test_data.save_to_disk("data/processed/test_tokenized")

print("\nTraining data prepared successfully!")
print("Training samples:", len(train_data))
print("Testing samples:", len(test_data))
print("Input shape:", train_data[0]["input_ids"].shape)
