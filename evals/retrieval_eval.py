import csv
import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(ROOT_DIR / "src"))
sys.path.insert(0, str(ROOT_DIR / "evals"))

from retriever import RAGRetriever
from llm_judge import judge_retrieval, calculate_metrics

GOLDEN_FILE = ROOT_DIR / "goldens" / "amnesty_golden.json"
RESULT_FILE = ROOT_DIR / "evals" / "retrieval_results.csv"

TOP_K = 5


def evaluate_retriever():

    with open(GOLDEN_FILE, "r", encoding="utf-8") as f:
        golden_data = json.load(f)

    retriever = RAGRetriever()

    results = []

    for sample in golden_data:

        question = sample["user_input"]
        reference = sample["reference"]

        retrieved = retriever.retrieve(
            query=question,
            top_k=TOP_K
        )

        contexts = [
            item["text"] for item in retrieved
        ]

        # LLM as a Judge
        judgment = judge_retrieval(
            question=question,
            reference=reference,
            retrieved_contexts=contexts
        )

        metrics = calculate_metrics(judgment)

        row = {
            "id": sample["id"],
            "question": question,
            "context_precision": metrics["context_precision"],
            "context_recall": metrics["context_recall"]
        }

        results.append(row)

        print("\nQuestion:", question)
        print("Context Precision:", metrics["context_precision"])
        print("Context Recall:", metrics["context_recall"])

    if results:
        with open(
            RESULT_FILE, "w", newline="", encoding="utf-8"
        ) as f:

            writer = csv.DictWriter(
                f,
                fieldnames=results[0].keys()
            )

            writer.writeheader()
            writer.writerows(results)

        print("\n========== FINAL RESULTS ==========")

        print(
            "Average Context Precision:",
            round(
                sum(r["context_precision"] for r in results)
                / len(results), 4
            )
        )

        print(
            "Average Context Recall:",
            round(
                sum(r["context_recall"] for r in results)
                / len(results), 4
            )
        )

        print("\nResults saved:", RESULT_FILE)

    retriever.client.close()


if __name__ == "__main__":
    evaluate_retriever()
