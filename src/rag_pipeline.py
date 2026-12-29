import time
from retriever import RAGRetriever
from generator import RAGGenerator


class RAGPipeline:

    def __init__(self, top_k=5):

        self.top_k = top_k

        # Initialize Retriever
        self.retriever = RAGRetriever()

        # Initialize Generator
        self.generator = RAGGenerator()

    def run(self, question):

        total_start = time.perf_counter()

        # Step 1: Retrieval timing
        retrieval_start = time.perf_counter()

        retrieved_results = self.retriever.retrieve(
            query=question,
            top_k=self.top_k
        )

        retrieval_latency = (
            time.perf_counter() - retrieval_start
        )

        # Step 2: Extract contexts
        contexts = [
            item["text"] for item in retrieved_results
        ]

        # Step 3: Generation timing
        generation_start = time.perf_counter()

        generation_result = self.generator.generate_answer(
            question=question,
            contexts=contexts
        )

        generation_latency = (
            time.perf_counter() - generation_start
        )

        # Step 4: Total latency
        total_latency = (
            time.perf_counter() - total_start
        )

        return {
            "question": question,
            "retrieved_contexts": contexts,
            "answer": generation_result["answer"],

            "retrieval_latency": round(retrieval_latency, 4),
            "generation_latency": round(generation_latency, 4),
            "total_latency": round(total_latency, 4),

            "input_tokens": generation_result["input_tokens"],
            "output_tokens": generation_result["output_tokens"],
            "total_tokens": generation_result["total_tokens"],

            "retry_count": generation_result["retry_count"]
        }

    def close(self):
        self.retriever.client.close()


if __name__ == "__main__":

    pipeline = RAGPipeline(top_k=5)

    try:
        question = input("\nEnter your question: ")

        result = pipeline.run(question)

        print("\n========== RAG PIPELINE ==========")

        print("\nQuestion:")
        print(result["question"])

        print("\nRetrieved Contexts:")

        for i, context in enumerate(
            result["retrieved_contexts"], 1
        ):
            print(f"\nContext {i}:")
            print(context)

        print("\nGenerated Answer:")
        print(result["answer"])

    finally:
        pipeline.close()
