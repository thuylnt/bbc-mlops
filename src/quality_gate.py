"""Stage `quality_gate`: fail when the best test accuracy is under the threshold."""

import sys

import hydra

from common import HYDRA, path, read_json, write_json


@hydra.main(**HYDRA)
def main(cfg) -> None:
    reports = path(cfg.evaluation.reports_dir)
    metrics = read_json(reports / "metrics.json")
    best = max(metrics, key=lambda name: metrics[name]["accuracy"])
    accuracy, minimum = metrics[best]["accuracy"], cfg.evaluation.min_accuracy
    passed = accuracy >= minimum
    write_json(reports / "quality_gate.json",
               {"best_model": best, "accuracy": accuracy, "minimum": minimum, "passed": passed})
    print(f"{'PASSED' if passed else 'FAILED'}: {best} {accuracy:.4f}, minimum {minimum}")
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
