
import sys
from importlib import import_module

try:
    sentence_transformers = import_module("sentence_transformers")
    SentenceTransformer = sentence_transformers.SentenceTransformer
except ModuleNotFoundError:
    print(
        "Missing dependency 'sentence-transformers'. Install it with:\n"
        f"  {sys.executable} -m pip install sentence-transformers",
        file=sys.stderr,
    )
    raise SystemExit(1)

print("Downloading BGE-small model...")

model = SentenceTransformer(
    "BAAI/bge-small-en-v1.5"
)

print("Model downloaded successfully!")

# Test embedding
text = "What is Retrieval Augmented Generation?"

embedding = model.encode(
    text,
    normalize_embeddings=True
)

print("Embedding dimensions:", len(embedding))
print("Model loaded and tested successfully!")
