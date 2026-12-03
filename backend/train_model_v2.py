
import os
import torch
from torch.utils.data import DataLoader
from datasets import load_from_disk
from transformers import AutoModelForSequenceClassification
from tqdm import tqdm

print("Loading datasets...")

train_data = load_from_disk("data/processed/train_tokenized")
train_data = train_data.rename_column("label", "labels")

train_loader = DataLoader(
    train_data,
    batch_size=4,
    shuffle=True
)

print("Loading DistilBERT...")

model = AutoModelForSequenceClassification.from_pretrained(
    "distilbert-base-uncased",
    num_labels=3
)

device = torch.device("cpu")
model.to(device)

# Calculate class weights from training data
labels = torch.tensor(train_data["labels"])

class_counts = torch.bincount(labels, minlength=3).float()

class_weights = len(labels) / (3 * class_counts)

class_weights = class_weights.to(device)

print("Class counts:", class_counts.tolist())
print("Class weights:", class_weights.tolist())

# Weighted loss function
criterion = torch.nn.CrossEntropyLoss(
    weight=class_weights
)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=2e-5
)

epochs = 1

print("\nStarting balanced training...")

for epoch in range(epochs):

    model.train()
    total_loss = 0

    for batch in tqdm(train_loader, desc=f"Epoch {epoch + 1}"):

        batch = {
            key: value.to(device)
            for key, value in batch.items()
        }

        optimizer.zero_grad()

        outputs = model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"]
        )

        loss = criterion(
            outputs.logits,
            batch["labels"]
        )

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    average_loss = total_loss / len(train_loader)

    print(f"Epoch {epoch + 1} Loss: {average_loss:.4f}")

# Save improved model
save_path = "models/distilbert-sentiment-balanced"

os.makedirs(save_path, exist_ok=True)

model.save_pretrained(save_path)

print("\nBalanced training completed!")
print("Improved model saved at:", save_path)
