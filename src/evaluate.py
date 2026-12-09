"""Score a prediction file with the challenge's public evaluator."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

CHALLENGE_ROOT = Path(r"C:\Users\user\Qwen35_08B_Multimodal_Challenge\Qwen35_08B_Multimodal_Challenge_Candidate")
EVALUATOR = CHALLENGE_ROOT / "tools" / "public_evaluate.py"


def score(task: str, gold: Path, predictions: Path) -> dict:
    completed = subprocess.run(
        [
            sys.executable,
            str(EVALUATOR),
            "--task",
            task,
            "--gold",
            str(gold),
            "--predictions",
            str(predictions),
        ],
        cwd=str(CHALLENGE_ROOT),
        check=True,
        capture_output=True,
        text=True,
    )
    return json.loads(completed.stdout)


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=["caption", "qa"], required=True)
    parser.add_argument("--gold", required=True)
    parser.add_argument("--predictions", required=True)
    args = parser.parse_args()
    result = score(args.task, Path(args.gold), Path(args.predictions))
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
