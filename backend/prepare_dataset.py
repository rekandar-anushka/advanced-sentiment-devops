
from datasets import load_from_disk
from collections import Counter
import os

print("Loading saved Yelp dataset...")

dataset = load_from_disk("data/raw/yelp_review_full")

def convert_labels(batch):
    batch["label"] = [
        0 if label <= 1 else 1 if label == 2 else 2
        for label in batch["label"]
    ]
    return batch

print("Converting 5-star ratings into 3 sentiment classes...")

dataset = dataset.map(convert_labels, batched=True)

save_path = "data/processed/yelp_3class"
os.makedirs("data/processed", exist_ok=True)

dataset.save_to_disk(save_path)

print("\nDataset preparation completed!")

for split in dataset:
    print(f"\n{split.upper()} distribution:")
    print(Counter(dataset[split]["label"]))

print("\nLabels:")
print("0 = Negative")
print("1 = Neutral")
print("2 = Positive")

print("\nChecking dataset quality...")

for split in dataset:
    labels = dataset[split]["label"]
    total = len(labels)

    print(f"\n{split.upper()} DATASET")
    print("Total reviews:", total)

    for label, name in [(0, "Negative"), (1, "Neutral"), (2, "Positive")]:
        count = labels.count(label)
        percentage = (count / total) * 100

        print(f"{name}: {count} ({percentage:.2f}%)")

