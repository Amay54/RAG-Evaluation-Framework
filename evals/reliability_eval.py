
import sys
import csv
import json
import time

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(ROOT_DIR / "src"))

from rag_pipeline import RAGPipeline


GOLDEN_FILE = ROOT_DIR / "goldens" / "amnesty_golden.json"
RESULT_FILE = ROOT_DIR / "evals" / "reliability_results.csv"

MAX_RETRIES = 4


def evaluate_reliability():

    with open(GOLDEN_FILE, "r", encoding="utf-8") as f:
        golden_data = json.load(f)

    # Initial testing
    golden_data = golden_data[:2]

    pipeline = RAGPipeline(top_k=5)

    results = []

    successful = 0
    failed = 0
    total_retries = 0

    try:

        for sample in golden_data:

            question = sample["user_input"]

            print("\nEvaluating:", sample["id"])

            start_time = time.perf_counter()

            try:

                output = pipeline.run(question)

                execution_time = time.perf_counter() - start_time

                retry_count = output["retry_count"]

                successful += 1
                total_retries += retry_count

                row = {
                    "id": sample["id"],
                    "status": "SUCCESS",
                    "execution_time": round(execution_time, 4),
                    "retry_count": retry_count,
                    "error": ""
                }

                print("Status: SUCCESS")
                print("Retry Count:", retry_count)
                print("Execution Time:", round(execution_time, 4))

            except Exception as e:

                execution_time = time.perf_counter() - start_time

                failed += 1

                row = {
                    "id": sample["id"],
                    "status": "FAILED",
                    "execution_time": round(execution_time, 4),
                    "retry_count": "",
                    "error": str(e)[:500]
                }

                print("Status: FAILED")
                print("Error:", str(e))

            results.append(row)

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

        total_requests = len(results)

        if total_requests:

            success_rate = (
                successful / total_requests
            ) * 100

            error_rate = (
                failed / total_requests
            ) * 100

            print("\n========== RELIABILITY RESULTS ==========")

            print("Total Requests:", total_requests)
            print("Successful Requests:", successful)
            print("Failed Requests:", failed)

            print("Success Rate:", round(success_rate, 2), "%")
            print("Error Rate:", round(error_rate, 2), "%")

            print("Total Retries:", total_retries)
            print("Configured Maximum Retries:", MAX_RETRIES)

            print("\nResults saved:", RESULT_FILE)

    finally:
        pipeline.close()


if __name__ == "__main__":
    evaluate_reliability()
