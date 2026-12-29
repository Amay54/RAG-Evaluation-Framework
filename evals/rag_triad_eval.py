
import sys
import csv
import json

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(ROOT_DIR / "src"))
sys.path.insert(0, str(ROOT_DIR / "evals"))

from rag_pipeline import RAGPipeline
from generation_judge import (
    judge_generation,
    calculate_generation_metrics
)
from llm_judge import judge_retrieval


GOLDEN_FILE = ROOT_DIR / "goldens" / "amnesty_golden.json"
RESULT_FILE = ROOT_DIR / "evals" / "rag_triad_results.csv"

TOP_K = 5


def evaluate_rag_triad():

    with open(GOLDEN_FILE, "r", encoding="utf-8") as f:
        golden_data = json.load(f)

    # Initial testing: only 2 questions
    golden_data = golden_data[:2]

    pipeline = RAGPipeline(top_k=TOP_K)

    results = []

    try:
        for sample in golden_data:

            question = sample["user_input"]
            reference = sample["reference"]

            print("\nEvaluating:", sample["id"])

            # Step 1: Run complete RAG pipeline
            output = pipeline.run(question)

            contexts = output["retrieved_contexts"]
            answer = output["answer"]

            # Step 2: Context Relevance
            retrieval_judgment = judge_retrieval(
                question=question,
                reference=reference,
                retrieved_contexts=contexts
            )

            relevance_labels = retrieval_judgment[
                "context_relevance"
            ]

            context_relevance = (
                sum(relevance_labels) / len(relevance_labels)
                if relevance_labels else 0
            )

            # Step 3: Faithfulness + Answer Relevance
            generation_judgment = judge_generation(
                question=question,
                contexts=contexts,
                answer=answer
            )

            generation_metrics = calculate_generation_metrics(
                generation_judgment
            )

            # Step 4: Store results
            row = {
                "id": sample["id"],
                "question": question,
                "generated_answer": answer,
                "context_relevance": round(context_relevance, 4),
                "faithfulness": generation_metrics["faithfulness"],
                "answer_relevancy": generation_metrics["answer_relevancy"]
            }

            results.append(row)

            print("\nContext Relevance:", row["context_relevance"])
            print("Faithfulness:", row["faithfulness"])
            print("Answer Relevance:", row["answer_relevancy"])

            # Save results after every question
            with open(
                RESULT_FILE,
                "w",
                newline="",
                encoding="utf-8"
            ) as f:

                writer = csv.DictWriter(
                    f,
                    fieldnames=results[0].keys()
                )

                writer.writeheader()
                writer.writerows(results)

        # Step 5: Average scores
        if results:

            print("\n========== RAG TRIAD RESULTS ==========")

            for metric in [
                "context_relevance",
                "faithfulness",
                "answer_relevancy"
            ]:

                average = sum(
                    row[metric] for row in results
                ) / len(results)

                print(f"Average {metric}: {average:.4f}")

            print("\nResults saved at:", RESULT_FILE)

    finally:
        pipeline.close()


if __name__ == "__main__":
    evaluate_rag_triad()
