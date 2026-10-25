"""
libero_plus_analysis.py

Summarize LIBERO-plus results by perturbation category and difficulty level.

Reads one or more EVAL-*.txt logs written by run_libero_eval_bridge_stage2.py (with
num_trials_per_task=1) and LIBERO-plus's task_classification.json, where the entry with
id = task_id + 1 describes task_id of the suite.

Usage:
    python experiments/robot/libero/libero_plus_analysis.py \
        --classification /path/to/LIBERO-plus/libero/libero/benchmark/task_classification.json \
        --logs experiments/logs/EVAL-libero_spatial-*.txt experiments/logs/EVAL-libero_object-*.txt ...
"""

import argparse
import json
import re
from collections import defaultdict

SUITE_RE = re.compile(r"^Task suite: (\S+)")
TASK_RE = re.compile(r"^Task (\d+) success rate: ([\d.]+)%")


def parse_log(path):
    """Return (suite, {task_id: success_rate in [0, 1]}) from one eval log."""
    suite, results = None, {}
    with open(path) as f:
        for line in f:
            if suite is None and (m := SUITE_RE.match(line)):
                suite = m.group(1)
            elif m := TASK_RE.match(line):
                results[int(m.group(1))] = float(m.group(2)) / 100
    return suite, results


def summarize(rows, key):
    """rows: list of dicts with 'success' and key -> {value: (successes, total)}."""
    acc = defaultdict(lambda: [0.0, 0])
    for r in rows:
        acc[r[key]][0] += r["success"]
        acc[r[key]][1] += 1
    # difficulty_level can be None (e.g. libero_goal Light Conditions); list those last
    return {k: (s, n) for k, (s, n) in sorted(acc.items(), key=lambda kv: (kv[0] is None, kv[0] or 0))}


def print_table(title, table):
    print(f"\n{title}")
    print(f"  {'':28s} {'tasks':>6s} {'success':>8s}")
    for k, (s, n) in table.items():
        print(f"  {str(k):28s} {n:6d} {100 * s / n:7.1f}%")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--classification", required=True, help="LIBERO-plus task_classification.json")
    parser.add_argument("--logs", nargs="+", required=True, help="EVAL-*.txt logs (any suites, any task ranges)")
    parser.add_argument("--output_json", default=None, help="Optional path to save the summary as JSON")
    args = parser.parse_args()

    classification = json.load(open(args.classification))

    rows = []
    for path in args.logs:
        suite, results = parse_log(path)
        entries = classification[suite]
        for task_id, success in results.items():
            entry = entries[task_id]
            assert entry["id"] == task_id + 1, f"{suite}: unexpected id {entry['id']} for task {task_id}"
            rows.append({
                "suite": suite,
                "category": entry["category"],
                "difficulty": entry["difficulty_level"],
                "success": success,
            })

    total = sum(r["success"] for r in rows)
    print(f"Evaluated tasks: {len(rows)} | overall success: {100 * total / max(len(rows), 1):.1f}%")
    by_suite = summarize(rows, "suite")
    by_category = summarize(rows, "category")
    by_difficulty = summarize(rows, "difficulty")
    print_table("By suite", by_suite)
    print_table("By perturbation category", by_category)
    print_table("By difficulty level", by_difficulty)

    if args.output_json:
        out = {
            "num_tasks": len(rows),
            "overall": total / max(len(rows), 1),
            **{name: {str(k): {"tasks": n, "success_rate": s / n} for k, (s, n) in table.items()}
               for name, table in [("by_suite", by_suite), ("by_category", by_category),
                                   ("by_difficulty", by_difficulty)]},
        }
        with open(args.output_json, "w") as f:
            json.dump(out, f, indent=2)
        print(f"\nSaved summary to {args.output_json}")


if __name__ == "__main__":
    main()
