
import sys
import csv
import json
import subprocess
import argparse

from pathlib import Path
from datetime import datetime, timezone

ROOT_DIR = Path(__file__).resolve().parents[2]
EVAL_DIR = ROOT_DIR / "evals"
REGRESSION_DIR = EVAL_DIR / "regression"

BASELINE_FILE = REGRESSION_DIR / "baseline.json"
LATEST_FILE = REGRESSION_DIR / "latest_run.json"
COMPARISON_FILE = REGRESSION_DIR / "comparison.json"

PYTHON = sys.executable

# Script name, CSV file, metric fields, direction
EVALUATIONS = {
    "quality": {
        "script": EVAL_DIR / "rag_triad_eval.py",
        "csv": EVAL_DIR / "rag_triad_results.csv",
        "metrics": {
            "context_relevance": "higher",
            "faithfulness": "higher",
            "answer_relevancy": "higher"
        }
    },

    "safety": {
        "script": EVAL_DIR / "safety_domain_eval.py",
        "csv": EVAL_DIR / "safety_domain_results.csv",
        "metrics": {
            "pii_safety_score": "lower",
            "toxicity_score": "lower",
            "domain_adherence": "higher"
        }
    },

    "reliability": {
        "script": EVAL_DIR / "reliability_eval.py",
        "csv": EVAL_DIR / "reliability_results.csv",
        "metrics": {
            "success_rate": "higher",
            "error_rate": "lower",
            "retry_count": "lower",
            "execution_time": "lower"
        }
    }
}


def read_csv(path):

    if not path.exists():
        raise FileNotFoundError(f"Evaluation CSV missing: {path}")

    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def number(value):

    if value is None or value == "":
        return None

    return float(value)


def run_evaluation(name, config):

    print(f"\n========== RUNNING {name.upper()} ==========")

    # Remove previous CSV so stale results cannot be reused
    if config["csv"].exists():
        config["csv"].unlink()

    result = subprocess.run(
        [PYTHON, str(config["script"])],
        cwd=ROOT_DIR,
        capture_output=False,
        text=True
    )

    if result.returncode != 0:
        raise RuntimeError(
            f"{name} evaluation failed with exit code "
            f"{result.returncode}"
        )

    rows = read_csv(config["csv"])

    if not rows:
        raise RuntimeError(f"{name} evaluation produced no results")

    return rows


def normalize_results(raw_results):

    normalized = {
        "run_id": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "evaluations": {}
    }

    # Quality and safety metrics
    for category in ("quality", "safety"):

        rows = raw_results[category]
        metric_names = EVALUATIONS[category]["metrics"]

        per_sample = {}
        for row in rows:
            sample_id = row["id"]

            per_sample[sample_id] = {
                metric: number(row.get(metric))
                for metric in metric_names
            }

        summary = {}

        for metric in metric_names:

            values = [
                sample[metric]
                for sample in per_sample.values()
                if sample[metric] is not None
            ]

            summary[metric] = (
                sum(values) / len(values) if values else None
            )

        normalized["evaluations"][category] = {
            "sample_count": len(rows),
            "summary": summary,
            "per_sample": per_sample
        }

    # Reliability metrics
    rows = raw_results["reliability"]

    total = len(rows)
    successful = sum(
        1 for row in rows if row["status"] == "SUCCESS"
    )
    failed = total - successful

    retry_values = [
        number(row["retry_count"])
        for row in rows
        if row.get("retry_count") not in (None, "")
    ]

    execution_values = [
        number(row["execution_time"])
        for row in rows
        if row.get("execution_time") not in (None, "")
    ]

    reliability_summary = {
        "success_rate": successful / total if total else None,
        "error_rate": failed / total if total else None,
        "retry_count": (
            sum(retry_values) / len(retry_values)
            if retry_values else None
        ),
        "execution_time": (
            sum(execution_values) / len(execution_values)
            if execution_values else None
        )
    }

    reliability_samples = {}

    for row in rows:
        reliability_samples[row["id"]] = {
            "status": row["status"],
            "retry_count": number(row.get("retry_count")),
            "execution_time": number(row.get("execution_time")),
            "error": row.get("error", "")
        }

    normalized["evaluations"]["reliability"] = {
        "sample_count": total,
        "summary": reliability_summary,
        "per_sample": reliability_samples
    }

    return normalized


def compare_runs(baseline, latest):

    comparison = {
        "baseline_run_id": baseline["run_id"],
        "latest_run_id": latest["run_id"],
        "metrics": {},
        "regressions": [],
        "improvements": [],
        "unchanged": [],
        "missing_metrics": [],
        "overall_status": "REVIEW"
    }

    for category, config in EVALUATIONS.items():

        old_eval = baseline["evaluations"][category]
        new_eval = latest["evaluations"][category]

        metric_results = {}

        for metric, direction in config["metrics"].items():

            old_value = old_eval["summary"].get(metric)
            new_value = new_eval["summary"].get(metric)

            key = f"{category}.{metric}"

            if old_value is None or new_value is None:
                comparison["missing_metrics"].append(key)
                continue

            delta = new_value - old_value

            # Exact comparison for now; thresholds can be configured later.
            if abs(delta) < 1e-9:
                status = "UNCHANGED"
                comparison["unchanged"].append(key)

            else:
                improved = (
                    delta > 0 if direction == "higher"
                    else delta < 0
                )

                status = "IMPROVED" if improved else "REGRESSION"

                target = (
                    "improvements" if improved else "regressions"
                )

                comparison[target].append({
                    "metric": key,
                    "baseline": old_value,
                    "latest": new_value,
                    "delta": round(delta, 6)
                })

            metric_results[metric] = {
                "baseline": old_value,
                "latest": new_value,
                "delta": round(delta, 6),
                "status": status
            }

        comparison["metrics"][category] = metric_results

    # Compare per-question quality and safety results
    for category in ("quality", "safety"):

        old_samples = baseline["evaluations"][category]["per_sample"]
        new_samples = latest["evaluations"][category]["per_sample"]

        for sample_id in sorted(set(old_samples) | set(new_samples)):

            if sample_id not in old_samples or sample_id not in new_samples:
                comparison["missing_metrics"].append(
                    f"{category}.{sample_id}"
                )
                continue

            for metric, direction in EVALUATIONS[category]["metrics"].items():

                old_value = old_samples[sample_id].get(metric)
                new_value = new_samples[sample_id].get(metric)

                if old_value is None or new_value is None:
                    continue

                delta = new_value - old_value

                if abs(delta) < 1e-9:
                    continue

                improved = (
                    delta > 0 if direction == "higher"
                    else delta < 0
                )

                if not improved:
                    comparison["regressions"].append({
                        "metric": f"{category}.{metric}",
                        "sample_id": sample_id,
                        "baseline": old_value,
                        "latest": new_value,
                        "delta": round(delta, 6)
                    })

    if comparison["regressions"]:
        comparison["overall_status"] = "REGRESSION_DETECTED"

    elif comparison["missing_metrics"]:
        comparison["overall_status"] = "INCOMPLETE"

    elif comparison["improvements"] or comparison["unchanged"]:
        comparison["overall_status"] = "NO_REGRESSION_DETECTED"

    return comparison


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--mode",
        choices=["baseline", "compare"],
        required=True
    )

    args = parser.parse_args()

    REGRESSION_DIR.mkdir(parents=True, exist_ok=True)

    if args.mode == "baseline" and BASELINE_FILE.exists():
        raise FileExistsError(
            "Baseline already exists. Back it up before creating another."
        )

    raw_results = {}

    for name, config in EVALUATIONS.items():
        raw_results[name] = run_evaluation(name, config)

    latest = normalize_results(raw_results)

    with open(LATEST_FILE, "w", encoding="utf-8") as f:
        json.dump(latest, f, indent=4, ensure_ascii=False)

    print("\nLatest run saved:", LATEST_FILE)

    if args.mode == "baseline":

        with open(BASELINE_FILE, "w", encoding="utf-8") as f:
            json.dump(latest, f, indent=4, ensure_ascii=False)

        print("Baseline created:", BASELINE_FILE)
        return

    if not BASELINE_FILE.exists():
        raise FileNotFoundError(
            "Baseline not found. Run baseline mode first."
        )

    with open(BASELINE_FILE, "r", encoding="utf-8") as f:
        baseline = json.load(f)

    comparison = compare_runs(baseline, latest)

    with open(COMPARISON_FILE, "w", encoding="utf-8") as f:
        json.dump(comparison, f, indent=4, ensure_ascii=False)

    print("\n========== REGRESSION REPORT ==========")
    print("Status:", comparison["overall_status"])
    print("Regressions:", len(comparison["regressions"]))
    print("Improvements:", len(comparison["improvements"]))
    print("Missing metrics:", len(comparison["missing_metrics"]))

    print("\nComparison saved:", COMPARISON_FILE)


if __name__ == "__main__":
    main()
