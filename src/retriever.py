
from sentence_transformers import SentenceTransformer
from importlib import import_module

try:
    _qdrant_client = import_module("qdrant_client")
except ModuleNotFoundError as exc:
    if exc.name != "qdrant_client":
        raise
    raise ImportError(
        "qdrant-client is required; install it with 'pip install qdrant-client'."
    ) from exc

QdrantClient = _qdrant_client.QdrantClient
models = _qdrant_client.models
from pathlib import Path
import uuid
import hashlib


class RAGRetriever:

    def __init__(
        self,
        model_name="BAAI/bge-small-en-v1.5",
        collection_name="rag_documents",
        db_path="data/qdrant_db"
    ):

        # Load embedding model
        self.model = SentenceTransformer(model_name)

        # Initialize local Qdrant
        Path(db_path).mkdir(parents=True, exist_ok=True)
        self.client = QdrantClient(path=db_path)

        self.collection_name = collection_name
        self.vector_size = 384

    def create_collection(self):

        # Recreate collection for a fresh indexing run
        if self.client.collection_exists(self.collection_name):
            self.client.delete_collection(self.collection_name)

        self.client.create_collection(
            collection_name=self.collection_name,
            vectors_config=models.VectorParams(
                size=self.vector_size,
                distance=models.Distance.COSINE
            )
        )

        print("Qdrant collection created!")

    def index_documents(self, documents):

        if not documents:
            raise ValueError("No documents provided for indexing.")

        points = []

        # Generate embeddings
        embeddings = self.model.encode(
            documents,
            batch_size=32,
            normalize_embeddings=True,
            show_progress_bar=True
        )

        for doc, embedding in zip(documents, embeddings):

            # Stable ID based on document content
            doc_id = str(
                uuid.uuid5(
                    uuid.NAMESPACE_URL,
                    hashlib.sha256(doc.encode("utf-8")).hexdigest()
                )
            )

            points.append(
                models.PointStruct(
                    id=doc_id,
                    vector=embedding.tolist(),
                    payload={
                        "text": doc
                    }
                )
            )

        self.client.upsert(
            collection_name=self.collection_name,
            points=points
        )

        print(f"Successfully indexed {len(points)} documents!")

    def retrieve(self, query, top_k=5):

        # Convert query into embedding
        query_embedding = self.model.encode(
            query,
            normalize_embeddings=True
        )

        # Search relevant documents
        results = self.client.query_points(
            collection_name=self.collection_name,
            query=query_embedding.tolist(),
            limit=top_k,
            with_payload=True
        ).points

        retrieved_documents = []

        for result in results:

            retrieved_documents.append({
                "text": result.payload["text"],
                "score": result.score
            })

        return retrieved_documents
