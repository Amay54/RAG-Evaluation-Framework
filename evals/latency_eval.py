
import sys
import csv
import json
import statistics

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(ROOT_DIR / "src"))

from rag_pipeline import RAGPipeline


GOLDEN_FILE = ROOT_DIR / "goldens" / "amnesty_golden.json"

RESULT_FILE = ROOT_DIR / "evals" / "latency_results.csv"


def calculate_percentile(values, percentile):

    sorted_values = sorted(values)

    if len(sorted_values) == 1:
        return sorted_values[0]

    index = (len(sorted_values) - 1) * percentile

    lower = int(index)
    upper = min(lower + 1, len(sorted_values) - 1)

    weight = index - lower

    return (
        sorted_values[lower] * (1 - weight)
        + sorted_values[upper] * weight
    )


def evaluate_latency():

    with open(GOLDEN_FILE, "r", encoding="utf-8") as f:
        golden_data = json.load(f)

    # Initial testing
    golden_data = golden_data[:2]

    pipeline = RAGPipeline(top_k=5)

    results = []

    try:

        for sample in golden_data:

            question = sample["user_input"]

            print("\nEvaluating:", sample["id"])

            output = pipeline.run(question)

            row = {
                "id": sample["id"],
                "question": question,
                "retrieval_latency": output["retrieval_latency"],
                "generation_latency": output["generation_latency"],
                "total_latency": output["total_latency"]
            }

            results.append(row)

            print("Retrieval:", row["retrieval_latency"], "seconds")
            print("Generation:", row["generation_latency"], "seconds")
            print("Total:", row["total_latency"], "seconds")

        if results:

            retrieval = [r["retrieval_latency"] for r in results]
            generation = [r["generation_latency"] for r in results]
            total = [r["total_latency"] for r in results]

            print("\n========== LATENCY RESULTS ==========")

            print("Average Retrieval:", round(statistics.mean(retrieval), 4))
            print("Average Generation:", round(statistics.mean(generation), 4))
            print("Average Total:", round(statistics.mean(total), 4))

            print("Minimum Total:", round(min(total), 4))
            print("Maximum Total:", round(max(total), 4))

            print(
                "P95 Total Latency:",
                round(calculate_percentile(total, 0.95), 4)
            )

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

            print("\nResults saved:", RESULT_FILE)

    finally:
        pipeline.close()


if __name__ == "__main__":
    evaluate_latency()
