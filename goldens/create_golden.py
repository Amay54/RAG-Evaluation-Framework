
import json
from pathlib import Path

# File paths
INPUT_FILE = Path("datasets/amnesty_qa.json")
OUTPUT_FILE = Path("goldens/amnesty_golden.json")

OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

# Load Amnesty QA dataset
with open(INPUT_FILE, "r", encoding="utf-8") as f:
    dataset = json.load(f)

golden_dataset = []

for index, sample in enumerate(dataset):

    golden_sample = {
        "id": f"amnesty_{index + 1:03d}",
        "user_input": sample["user_input"],
        "reference": sample["reference"],
        "reference_contexts": sample["retrieved_contexts"]
    }

    golden_dataset.append(golden_sample)

# Save golden dataset
with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
    json.dump(
        golden_dataset,
        f,
        indent=4,
        ensure_ascii=False
    )

print("Golden dataset created successfully!")
print("Total questions:", len(golden_dataset))
print("Saved at:", OUTPUT_FILE)
