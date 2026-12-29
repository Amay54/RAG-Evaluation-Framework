# RAG Evaluation Framework

**A Custom Retrieval-Augmented Generation (RAG) Pipeline with Comprehensive Evaluation, Quality Assessment, and Operational Monitoring.**

[![Python](https://img.shields.io/badge/Python-3.13-blue?logo=python)](https://www.python.org/)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Transformers-yellow?logo=huggingface)](https://huggingface.co/)
[![Qdrant](https://img.shields.io/badge/Vector%20DB-Qdrant-red)](https://qdrant.tech/)
[![Gemini](https://img.shields.io/badge/LLM-Google%20Gemini-4285F4?logo=google)](https://ai.google.dev/)
[![DeepEval](https://img.shields.io/badge/Evaluation-DeepEval-purple)](https://deepeval.com/)

## Overview

The **RAG Evaluation Framework** is a Python-based project designed to build, test, and evaluate Retrieval-Augmented Generation (RAG) systems.

The project implements a custom RAG pipeline that combines semantic retrieval using Hugging Face embeddings, vector search with Qdrant, and answer generation using Google Gemini.

Beyond building a RAG pipeline, the project focuses on systematically evaluating retrieval quality, generation quality, response safety, and operational performance.

The goal is to understand not only whether a RAG system generates an answer, but also whether that answer is relevant, accurate, grounded, safe, and efficient.

## Architecture

```text
                 USER QUERY
                      |
                      v
             RAG RETRIEVAL SYSTEM
                      |
             BGE Embedding Model
                      |
                      v
               QDRANT VECTOR DB
                      |
             Retrieved Contexts
                      |
                      v
              GEMINI GENERATOR
                      |
                      v
               GENERATED ANSWER
                      |
                      v
               EVALUATION LAYER
                      |
       +--------------+--------------+
       |              |              |
       v              v              v
   RAG TRIAD       G-EVAL       SAFETY EVALS
       |              |              |
       +--------------+--------------+
                      |
                      v
             OPERATIONAL EVALUATION
                      |
                      v
              EVALUATION REPORTS
```

## Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| Embedding Model | BAAI/bge-small-en-v1.5 |
| Embedding Framework | Sentence Transformers |
| Vector Database | Qdrant |
| LLM / Generator | Google Gemini |
| Dataset | Amnesty QA |
| Evaluation Framework | DeepEval |
| Evaluation Technique | LLM-as-a-Judge |
| Data Processing | JSON, CSV |

## Core Features

### 1. Custom RAG Pipeline

- Semantic document retrieval.
- Embedding generation using BGE.
- Vector similarity search with Qdrant.
- Context-based answer generation using Gemini.
- Configurable Top-K retrieval.

### 2. RAG Quality Evaluation

The framework evaluates the quality of retrieved contexts and generated responses.

**RAG Triad**
- Context Relevance
- Faithfulness
- Answer Relevance

**G-Eval and DeepEval**
- Answer Correctness
- Completeness
- Tone and Style
- Domain Adherence

### 3. Safety and Security Evaluation

- PII Leakage Detection
- Toxicity Evaluation
- Prompt Leakage Testing
- Domain Drift Assessment

### 4. Operational Evaluation

The framework also focuses on operational performance:

- Retrieval Latency
- Generation Latency
- Total Pipeline Latency
- Input and Output Token Usage
- API Retry Tracking
- Success Rate
- Error Rate

### 5. Evaluation Reporting

- Evaluation results stored in CSV files.
- Metric-wise score calculation.
- Average evaluation scores.
- Per-query evaluation records.

## Project Structure

```text
RAG-Evaluation-Framework/
│
├── data/
│   └── qdrant_db/
│
├── datasets/
│   └── amnesty_qa.json
│
├── goldens/
│   ├── create_golden.py
│   └── amnesty_golden.json
│
├── src/
│   ├── retriever.py
│   ├── generator.py
│   ├── build_index.py
│   ├── test_generator.py
│   └── rag_pipeline.py
│
├── evals/
│   ├── llm_judge.py
│   ├── retrieval_eval.py
│   ├── generation_judge.py
│   ├── generation_eval.py
│   ├── rag_triad_eval.py
│   ├── correctness_eval.py
│   ├── completeness_tone_eval.py
│   ├── safety_domain_eval.py
│   ├── latency_eval.py
│   └── reliability_eval.py
│
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

*Note: The structure represents the planned evaluation modules. Some operational and security evaluations are still under development.*

## Dataset

This project uses the Amnesty QA dataset from Hugging Face:

`explodinggradients/amnesty_qa`

The dataset is used to create a golden evaluation set containing:

- User questions
- Reference answers
- Reference contexts

The golden dataset provides a consistent basis for evaluating generated responses.

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/Amay54/RAG-Evaluation-Framework.git

cd RAG-Evaluation-Framework
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file in the project root:

```env
GEMINI_API_KEY=your_gemini_api_key
GEMINI_MODEL=your_supported_gemini_model
```

Never commit your `.env` file or expose API credentials.

### 5. Build the vector index

```bash
python src/build_index.py
```

### 6. Run the RAG pipeline

```bash
python src/rag_pipeline.py
```

### 7. Run evaluations

Examples:

```bash
python evals/retrieval_eval.py

python evals/generation_eval.py

python evals/rag_triad_eval.py

python evals/correctness_eval.py

python evals/completeness_tone_eval.py

python evals/safety_domain_eval.py

python evals/latency_eval.py

python evals/reliability_eval.py
```

*Run only the evaluation modules that have been implemented and configured.*

## Evaluation Methodology

The project combines custom LLM-as-a-Judge evaluation with DeepEval-based metrics.

| Evaluation Category | Metrics |
|---|---|
| Retrieval Quality | Context Relevance |
| Generation Quality | Faithfulness, Answer Relevance |
| Answer Quality | Correctness, Completeness |
| Response Style | Tone and Style |
| Safety | PII Leakage, Toxicity |
| Domain Evaluation | Domain Adherence |
| Performance | Latency, Token Usage |
| Reliability | Error Rate, Success Rate, Retries |

## Future Enhancements

- Complete operational evaluation suite.
- Throughput and concurrent load testing.
- Advanced red-team security evaluation.
- Automated evaluation dashboards.
- Model-to-model benchmarking.
- Experiment tracking and historical comparisons.
- Integration with official RAG evaluation frameworks.

## Project Status

**Active Development**

This project is being developed incrementally, with a focus on building a reusable and extensible RAG evaluation framework.

Evaluation modules and operational benchmarks are being added progressively.

## Author

**Amay Yadav**

GitHub: [@Amay54](https://github.com/Amay54)

---

**Built to evaluate RAG systems beyond generated answers — focusing on quality, reliability, safety, and performance.**
## 🔄 Automated Regression Testing

The project includes an automated regression testing module to compare RAG system performance before and after code changes.

### Key Features

- **Baseline Capture:** Stores evaluation metrics from the current stable version.
- **Latest Run Evaluation:** Executes the evaluation scripts on the updated RAG pipeline.
- **Automated Comparison:** Compares baseline and latest evaluation results.
- **Regression Detection:** Highlights metrics that have deteriorated after code changes.
- **Question-Level Analysis:** Identifies individual questions where evaluation performance has dropped.
- **JSON Reports:** Saves baseline, latest run, and comparison results for future analysis.

### Evaluations Included

The regression runner currently executes:

1. **RAG Triad Evaluation** – Context relevance, faithfulness, and answer relevancy.
2. **Safety & Domain Evaluation** – PII leakage, toxicity, and domain adherence.
3. **Reliability Evaluation** – Success rate, error rate, retry count, and execution time.

### How to Run

**1. Capture the baseline**

```powershell
.\.venv\Scripts\python.exe evals/regression/regression_runner.py --mode baseline
```

**2. Compare the latest system performance against the baseline**

```powershell
.\.venv\Scripts\python.exe evals/regression/regression_runner.py --mode compare
```

### Generated Reports

The regression module generates:

| Report | Description |
|---|---|
| `baseline.json` | Stores the initial evaluation metrics |
| `latest_run.json` | Stores the latest evaluation results |
| `comparison.json` | Contains baseline vs latest comparison and regression status |

This module helps identify performance degradation and maintain consistent RAG system quality as the application evolves.

*Note: The current regression runner covers the three evaluation modules listed above. Additional evaluation modules can be integrated in future iterations.*
