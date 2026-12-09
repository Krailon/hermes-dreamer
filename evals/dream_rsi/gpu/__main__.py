"""Run the opt-in Dream-RSI CUDA benchmark."""

import argparse
import json
from pathlib import Path
import sys

from .benchmark import run
from .workloads import TASK_IDS


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New JSON report file")
    parser.add_argument("--task", choices=TASK_IDS, help="Evaluate one workload (default is both)")
    parser.add_argument("--device", type=int, default=0, help="CUDA device index (default 0)")
    args = parser.parse_args(argv)
    tasks = (args.task,) if args.task else tuple(TASK_IDS)
    try:
        with args.output.open("x", encoding="utf-8") as output:
            report = run(tasks, args.device)
            json.dump(report, output, indent=2, allow_nan=False)
            output.write("\n")
    except OSError as error:
        print(f"Could not write benchmark report to {args.output} ({error})", file=sys.stderr)
        return 1
    if "error" in report:
        print(report["error"], file=sys.stderr)
    for task, result in report["results"].items():
        if "error" in result:
            print(f"{task} failed ({result['error']})", file=sys.stderr)
    print(f"{report['status']} ({args.output})")
    return 0 if report["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
