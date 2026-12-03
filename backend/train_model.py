
import os
import torch
from torch.utils.data import DataLoader
from datasets import load_from_disk
from transformers import AutoModelForSequenceClassification
from tqdm import tqdm

# 1. Load datasets
print("Loading training data...")

train_data = load_from_disk("data/processed/train_tokenized")
test_data = load_from_disk("data/processed/test_tokenized")

# FIX: DistilBERT expects the column name 'labels'
train_data = train_data.rename_column("label", "labels")
test_data = test_data.rename_column("label", "labels")

train_loader = DataLoader(
    train_data,
    batch_size=4,
    shuffle=True
)

test_loader = DataLoader(
    test_data,
    batch_size=4
)

# 2. Load model
print("Loading DistilBERT model...")

model = AutoModelForSequenceClassification.from_pretrained(
    "distilbert-base-uncased",
    num_labels=3
)

device = torch.device("cpu")
model.to(device)

# 3. Optimizer
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=2e-5
)

epochs = 1

# 4. Training
print("\nStarting training...")

for epoch in range(epochs):

    model.train()
    total_loss = 0

    progress_bar = tqdm(train_loader, desc=f"Epoch {epoch + 1}")

    for batch in progress_bar:

        batch = {
            key: value.to(device)
            for key, value in batch.items()
        }

        optimizer.zero_grad()

        outputs = model(**batch)

        loss = outputs.loss
        loss.backward()

        optimizer.step()

        total_loss += loss.item()

        progress_bar.set_postfix(loss=f"{loss.item():.4f}")

    average_loss = total_loss / len(train_loader)

    print(f"\nEpoch {epoch + 1} completed")
    print(f"Average Training Loss: {average_loss:.4f}")

# 5. Evaluation
print("\nEvaluating model...")

model.eval()

correct = 0
total = 0

with torch.no_grad():

    for batch in tqdm(test_loader, desc="Testing"):

        batch = {
            key: value.to(device)
            for key, value in batch.items()
        }

        outputs = model(**batch)

        predictions = torch.argmax(outputs.logits, dim=1)
        labels = batch["labels"]

        correct += (predictions == labels).sum().item()
        total += labels.size(0)

accuracy = (correct / total) * 100

print(f"\nTest Accuracy: {accuracy:.2f}%")

# 6. Save model
save_path = "models/distilbert-sentiment"

os.makedirs(save_path, exist_ok=True)

model.save_pretrained(save_path)

print("\nTraining completed successfully!")
print("Model saved at:", save_path)
