"""Re-grade saved suite results with the CURRENT checks. No model calls.

    python -m evals.rescore results/suites/v5*.json results/suites/v6*.json

Use it whenever only the grader changed: it compares graders on identical model outputs,
instead of comparing two noisy model runs.
"""
import json
import sys

from evals.quick_suite import CASES

CHECKS = {c["id"]: c["check"] for c in CASES}


def main() -> None:
    if len(sys.argv) < 2:
        sys.exit("usage: python -m evals.rescore <suite.json> [...]")
    for path in sys.argv[1:]:
        traces = json.load(open(path))["traces"]
        new = [CHECKS[t["case_id"]]((t.get("model_answer") or t.get("answer") or "").lower()) for t in traces]
        flips = [f"{t['case_id']} {'✓→✗' if t['correct'] else '✗→✓'}"
                 for t, n in zip(traces, new) if n != t["correct"]]
        print(f"{path}: {sum(t['correct'] for t in traces)}/{len(traces)} -> {sum(new)}/{len(traces)}"
              f"   changed: {', '.join(flips) or '-'}")


if __name__ == "__main__":
    main()