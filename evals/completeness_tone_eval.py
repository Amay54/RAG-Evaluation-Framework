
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
RESULT_FILE = ROOT_DIR / "evals" / "completeness_tone_results.csv"


# Gemini evaluation model
eval_model = GeminiModel(
    model=MODEL_NAME,
    api_key=API_KEY,
    temperature=0
)


# Metric 1: Completeness
completeness_metric = GEval(
    name="Answer Completeness",

    evaluation_steps=[
        "Identify the important aspects of the user's question.",
        "Compare the generated answer with the reference answer.",
        "Check whether all important information is covered.",
        "Identify important missing details.",
        "Do not penalize harmless wording differences.",
        "Give partial credit for partially complete answers."
    ],

    evaluation_params=[
        SingleTurnParams.INPUT,
        SingleTurnParams.ACTUAL_OUTPUT,
        SingleTurnParams.EXPECTED_OUTPUT
    ],

    model=eval_model,
    threshold=0.5
)


# Metric 2: Tone and Style
tone_style_metric = GEval(
    name="Tone and Style",

    evaluation_steps=[
        "Evaluate whether the answer uses clear and professional language.",
        "Check whether the tone is appropriate for the user's question.",
        "Check whether the writing is coherent and easy to understand.",
        "Check whether the style is consistent throughout the answer.",
        "Penalize unnecessary jargon, confusing wording and inappropriate tone.",
        "Do not penalize factual content or harmless differences in wording."
    ],

    evaluation_params=[
        SingleTurnParams.INPUT,
        SingleTurnParams.ACTUAL_OUTPUT
    ],

    model=eval_model,
    threshold=0.5
)


def evaluate_completeness_tone():

    with open(GOLDEN_FILE, "r", encoding="utf-8") as f:
        golden_data = json.load(f)

    # Initial testing: only 2 questions
    golden_data = golden_data[:2]

    pipeline = RAGPipeline(top_k=5)

    results = []

    try:

        for sample in golden_data:

            question = sample["user_input"]
            reference = sample["reference"]

            print("\nEvaluating:", sample["id"])

            # Run RAG pipeline
            output = pipeline.run(question)

            answer = output["answer"]

            # Create test case
            test_case = LLMTestCase(
                input=question,
                actual_output=answer,
                expected_output=reference
            )

            # Evaluate Completeness
            completeness_metric.measure(test_case)

            completeness_score = completeness_metric.score
            completeness_reason = completeness_metric.reason

            # Evaluate Tone and Style
            tone_style_metric.measure(test_case)

            tone_style_score = tone_style_metric.score
            tone_style_reason = tone_style_metric.reason

            row = {
                "id": sample["id"],
                "question": question,
                "generated_answer": answer,
                "completeness_score": completeness_score,
                "completeness_reason": completeness_reason,
                "tone_style_score": tone_style_score,
                "tone_style_reason": tone_style_reason
            }

            results.append(row)

            print("Completeness:", completeness_score)
            print("Completeness Reason:", completeness_reason)

            print("Tone & Style:", tone_style_score)
            print("Tone & Style Reason:", tone_style_reason)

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

            print("\n========== EVALUATION RESULTS ==========")

            print(
                "Average Completeness:",
                round(
                    sum(r["completeness_score"] for r in results)
                    / len(results), 4
                )
            )

            print(
                "Average Tone & Style:",
                round(
                    sum(r["tone_style_score"] for r in results)
                    / len(results), 4
                )
            )

            print("\nResults saved:", RESULT_FILE)

    finally:
        pipeline.close()


if __name__ == "__main__":
    evaluate_completeness_tone()
