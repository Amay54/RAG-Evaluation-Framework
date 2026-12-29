
from datasets import load_dataset
import pandas as pd
from pathlib import Path

# Create dataset directory
DATA_DIR = Path("datasets")
DATA_DIR.mkdir(exist_ok=True)

print("Downloading Amnesty QA dataset...")

# Load English v3 dataset
dataset = load_dataset(
    "explodinggradients/amnesty_qa",
    "english_v3"
)

# Load evaluation split
df = dataset["eval"].to_pandas()

# Save original dataset
df.to_json(
    DATA_DIR / "amnesty_qa.json",
    orient="records",
    indent=2,
    force_ascii=False
)

print("\nDownload completed!")
print("Total records:", len(df))
print("Columns:", df.columns.tolist())
print("\nFirst 5 records:")
print(df.head())
