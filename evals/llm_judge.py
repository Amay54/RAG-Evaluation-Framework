
import os
import json
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")
MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-flash-latest")

if not API_KEY:
    raise ValueError("GEMINI_API_KEY missing in .env")

client = genai.Client(api_key=API_KEY)


def judge_retrieval(question, reference, retrieved_contexts):

    prompt = f"""
You are an expert RAG retrieval evaluator.

Evaluate the retrieved contexts using the question
and the reference answer.

QUESTION:
{question}

REFERENCE ANSWER:
{reference}

RETRIEVED CONTEXTS:
{json.dumps(retrieved_contexts, ensure_ascii=False)}

TASK 1: CONTEXT PRECISION
For each retrieved context, determine whether it
contains information relevant to answering the question
and supporting the reference answer.

Return a relevance label:
1 = Relevant
0 = Not relevant

Preserve the original ranking order.

TASK 2: CONTEXT RECALL
Break the reference answer into distinct factual claims.
Determine whether each claim is supported by at least
one of the retrieved contexts.

Return each claim with:
- claim
- supported (true/false)

Judge semantic meaning, not exact wording.
Do not assume information that is absent from contexts.
"""

    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=prompt,
        config=types.GenerateContentConfig(
            temperature=0,
            response_mime_type="application/json",
            response_schema={
                "type": "OBJECT",
                "properties": {
                    "context_relevance": {
                        "type": "ARRAY",
                        "items": {"type": "INTEGER"}
                    },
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
                    }
                },
                "required": ["context_relevance", "claims"]
            }
        )
    )

    return json.loads(response.text)


def calculate_metrics(judgment):

    relevance = judgment["context_relevance"]
    claims = judgment["claims"]

    # Ranking-aware Context Precision
    relevant_count = 0
    precision_sum = 0

    for rank, label in enumerate(relevance, start=1):
        if label == 1:
            relevant_count += 1
            precision_sum += relevant_count / rank

    context_precision = (
        precision_sum / relevant_count
        if relevant_count else 0
    )

    # Context Recall
    total_claims = len(claims)

    supported_claims = sum(
        1 for claim in claims if claim["supported"]
    )

    context_recall = (
        supported_claims / total_claims
        if total_claims else 0
    )

    return {
        "context_precision": round(context_precision, 4),
        "context_recall": round(context_recall, 4)
    }
