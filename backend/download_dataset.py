
from datasets import load_dataset

print("Loading Yelp dataset...")

dataset = load_dataset("Yelp/yelp_review_full")

save_path = "data/raw/yelp_review_full"

dataset.save_to_disk(save_path)

print("\nDataset saved successfully!")
print("Location:", save_path)
print("Training records:", len(dataset["train"]))
print("Testing records:", len(dataset["test"]))
