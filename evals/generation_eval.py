
import json
import csv
import sys

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(ROOT_DIR / "src"))
sys.path.insert(0, str(ROOT_DIR / "evals"))

from retriever import RAGRetriever
from generator import RAGGenerator

from generation_judge import (
    judge_generation,
    calculate_generation_metrics
)


GOLDEN_FILE = ROOT_DIR / "goldens" / "amnesty_golden.json"

RESULT_FILE = (
    ROOT_DIR / "evals" / "generation_results.csv"
)

TOP_K = 5


def evaluate_generation():

    with open(GOLDEN_FILE, "r", encoding="utf-8") as f:
        golden_data = json.load(f)

    golden_data = golden_data[:2]
    retriever = RAGRetriever()
    generator = RAGGenerator()

    results = []

    try:
        for sample in golden_data:

            question = sample["user_input"]

            # Step 1: Retrieve contexts
            retrieved = retriever.retrieve(
                query=question,
                top_k=TOP_K
            )

            contexts = [
                item["text"] for item in retrieved
            ]

            # Step 2: Generate answer
            answer = generator.generate_answer(
                question=question,
                contexts=contexts
            )

            # Step 3: LLM Judge
            judgment = judge_generation(
                question=question,
                contexts=contexts,
                answer=answer
            )

            # Step 4: Calculate metrics
            metrics = calculate_generation_metrics(judgment)

            row = {
                "id": sample["id"],
                "question": question,
                "generated_answer": answer,
                "faithfulness": metrics["faithfulness"],
                "answer_relevancy": metrics["answer_relevancy"],
                "relevancy_reason": metrics["relevancy_reason"]
            }

            results.append(row)

            print("\nQuestion:", question)
            print("Generated Answer:", answer)
            print("Faithfulness:", metrics["faithfulness"])
            print("Answer Relevancy:", metrics["answer_relevancy"])

            # Save after every sample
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

        if results:
            print("\n========== GENERATION EVALUATION ==========")

            print(
                "Average Faithfulness:",
                round(
                    sum(r["faithfulness"] for r in results)
                    / len(results), 4
                )
            )

            print(
                "Average Answer Relevancy:",
                round(
                    sum(r["answer_relevancy"] for r in results)
                    / len(results), 4
                )
            )

            print("Results saved:", RESULT_FILE)

    finally:
        retriever.client.close()


if __name__ == "__main__":
    evaluate_generation()
