"""
baselines/compare_results.py — Compare all experiment results and generate a summary table.

Reads experiments/{ShinovaAI,resnet50,mobilenet_b2,vgg16}/results.json and prints
a formatted comparison. Also saves outputs/tables/comparison.csv.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import csv

from config import EXPERIMENTS_ROOT, TABLES_DIR

MODELS = ["ShinovaAI", "resnet50", "mobilenet_b2", "vgg16"]
METRICS = ["accuracy", "precision", "sensitivity", "specificity", "f1", "auc"]


def load_results() -> dict:
    results = {}
    for model_name in MODELS:
        results_path = EXPERIMENTS_ROOT / model_name / "results.json"
        if not results_path.exists():
            print(f"  [WARN] No results.json found for {model_name}. Run training first.")
            continue
        import json
        with results_path.open() as f:
            data = json.load(f)
        if not data:
            print(f"  [SKIP] Empty results for {model_name}.")
            continue
        results[model_name] = data
    return results


def print_table(results: dict) -> None:
    if not results:
        print("No results to compare.")
        return

    header = f"{'Model':<20}" + "".join(f"{m:>14}" for m in METRICS)
    print("\n" + "=" * (20 + 14 * len(METRICS)))
    print(header)
    print("=" * (20 + 14 * len(METRICS)))
    for model_name, data in results.items():
        row = f"{model_name:<20}" + "".join(
            f"{data.get(m, float('nan')):>14.4f}" for m in METRICS
        )
        print(row)
    print("=" * (20 + 14 * len(METRICS)))


def save_csv(results: dict) -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = TABLES_DIR / "comparison.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["model"] + METRICS)
        for model_name, data in results.items():
            writer.writerow([model_name] + [data.get(m, "") for m in METRICS])
    print(f"\nSaved comparison table → {csv_path}")


def main():
    print("Loading experiment results...")
    results = load_results()
    print_table(results)
    if results:
        save_csv(results)


if __name__ == "__main__":
    main()
