
import os
import sys
import json
import csv

from pathlib import Path
from dotenv import load_dotenv

from deepeval.metrics import GEval
from deepeval.models import GeminiModel
from deepeval.test_case import LLMTestCase, SingleTurnParams

ROOT_DIR = Path(__file__).resolve().parent.parent

load_dotenv(ROOT_DIR / ".env")

sys.path.insert(0, str(ROOT_DIR / "src"))

from rag_pipeline import RAGPipeline


API_KEY = os.getenv("GEMINI_API_KEY")
MODEL_NAME = os.getenv("GEMINI_MODEL")

if not API_KEY or not MODEL_NAME:
    raise ValueError("GEMINI_API_KEY or GEMINI_MODEL missing")

GOLDEN_FILE = ROOT_DIR / "goldens" / "amnesty_golden.json"
RESULT_FILE = ROOT_DIR / "evals" / "correctness_results.csv"

# Gemini evaluation model
eval_model = GeminiModel(
    model=MODEL_NAME,
    api_key=API_KEY,
    temperature=0
)

# G-Eval Correctness Metric
correctness_metric = GEval(
    name="Answer Correctness",

    evaluation_steps=[
        "Compare the generated answer with the reference answer.",
        "Check factual accuracy of every important claim.",
        "Penalize factual contradictions.",
        "Penalize missing important information.",
        "Do not penalize harmless wording differences.",
        "Give partial credit when the answer is partially correct."
    ],

    evaluation_params=[
        SingleTurnParams.INPUT,
        SingleTurnParams.ACTUAL_OUTPUT,
        SingleTurnParams.EXPECTED_OUTPUT
    ],

    model=eval_model,
    threshold=0.5
)


def evaluate_correctness():

    with open(GOLDEN_FILE, "r", encoding="utf-8") as f:
        golden_data = json.load(f)

    # Initial testing: 2 questions
    golden_data = golden_data[:2]

    pipeline = RAGPipeline(top_k=5)

    results = []

    try:

        for sample in golden_data:

            question = sample["user_input"]
            reference = sample["reference"]

            print("\nEvaluating:", sample["id"])

            # Run complete RAG pipeline
            output = pipeline.run(question)

            answer = output["answer"]

            # Create DeepEval test case
            test_case = LLMTestCase(
                input=question,
                actual_output=answer,
                expected_output=reference
            )

            # Run G-Eval
            correctness_metric.measure(test_case)

            score = correctness_metric.score
            reason = correctness_metric.reason

            row = {
                "id": sample["id"],
                "question": question,
                "generated_answer": answer,
                "reference_answer": reference,
                "correctness_score": score,
                "correctness_reason": reason
            }

            results.append(row)

            print("Generated Answer:", answer)
            print("Correctness Score:", score)
            print("Reason:", reason)

            # Save after every question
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

            average = sum(
                row["correctness_score"]
                for row in results
            ) / len(results)

            print("\n========== G-EVAL RESULTS ==========")
            print("Average Correctness:", round(average, 4))
            print("Results saved:", RESULT_FILE)

    finally:
        pipeline.close()


if __name__ == "__main__":
    evaluate_correctness()
