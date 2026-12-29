import json
from pathlib import Path
from retriever import RAGRetriever

# Load Amnesty dataset
dataset_path = Path("datasets/amnesty_qa.json")

with open(dataset_path, "r", encoding="utf-8") as f:
    dataset = json.load(f)

documents = []

for sample in dataset:
    contexts = sample.get("retrieved_contexts", [])

    if isinstance(contexts, list):
        documents.extend(contexts)

# Remove duplicates
documents = list(set(
    doc.strip()
    for doc in documents
    if isinstance(doc, str) and doc.strip()
))

print("Total unique documents:", len(documents))

# Initialize retriever
retriever = RAGRetriever()

# Create Qdrant collection
retriever.create_collection()

# Index documents
retriever.index_documents(documents)

print("Indexing completed successfully!")

retriever.client.close()