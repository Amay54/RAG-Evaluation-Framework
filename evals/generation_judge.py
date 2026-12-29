
import os
import json
import time

from pathlib import Path
from dotenv import load_dotenv
from google import genai
from google.genai import types
from google.genai import errors


ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env")

API_KEY = os.getenv("GEMINI_API_KEY")
MODEL_NAME = os.getenv("GEMINI_MODEL")

if not API_KEY:
    raise ValueError("GEMINI_API_KEY missing")

client = genai.Client(api_key=API_KEY)


def judge_generation(question, contexts, answer):

    prompt = f"""
You are an expert RAG evaluation judge.

Evaluate the generated answer on two metrics.

QUESTION:
{question}

RETRIEVED CONTEXTS:
{json.dumps(contexts, ensure_ascii=False)}

GENERATED ANSWER:
{answer}

TASK 1: FAITHFULNESS

Break the generated answer into distinct factual claims.
For every claim, determine whether it is supported
by the retrieved contexts.

Use:
supported = true or false.

Do not use external knowledge.

TASK 2: ANSWER RELEVANCY

Evaluate how well the generated answer addresses
the user's actual question.

Give a score from 1 to 5:

1 = Completely irrelevant
2 = Mostly irrelevant
3 = Partially relevant
4 = Relevant
5 = Highly relevant

Do not reward unsupported information.
Judge relevance to the question, not factual correctness.
"""

    schema = {
        "type": "OBJECT",
        "properties": {
            "claims": {
                "type": "ARRAY",
                "items": {
                    "type": "OBJECT",
                    "properties": {
                        "claim": {"type": "STRING"},
                        "supported": {"type": "BOOLEAN"}
                    },
                    "required": ["claim", "supported"]
                }
            },
            "answer_relevancy": {
                "type": "INTEGER"
            },
            "relevancy_reason": {
                "type": "STRING"
            }
        },
        "required": [
            "claims",
            "answer_relevancy",
            "relevancy_reason"
        ]
    }

    for attempt in range(5):
        try:
            response = client.models.generate_content(
                model=MODEL_NAME,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=0,
                    response_mime_type="application/json",
                    response_schema=schema
                )
            )

            return json.loads(response.text)

        except errors.APIError as e:
            if e.code not in (429, 500, 503) or attempt == 4:
                raise

            wait_time = min(2 ** (attempt + 1), 30)
            print(f"Judge busy. Retrying in {wait_time}s...")
            time.sleep(wait_time)


def calculate_generation_metrics(judgment):

    claims = judgment["claims"]

    total_claims = len(claims)

    supported_claims = sum(
        1 for claim in claims
        if claim["supported"]
    )

    faithfulness = (
        supported_claims / total_claims
        if total_claims else 0
    )

    relevancy = judgment["answer_relevancy"] / 5

    return {
        "faithfulness": round(faithfulness, 4),
        "answer_relevancy": round(relevancy, 4),
        "relevancy_reason": judgment["relevancy_reason"]
    }
