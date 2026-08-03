import argparse
import json
from pathlib import Path

import yaml


def load_gate_config(path: Path) -> dict:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    gate = data.get("quality_gate") if isinstance(data, dict) else None
    required = {"metric", "minimum", "require_completed_run", "maximum_error_cases"}
    if not isinstance(gate, dict) or required - gate.keys():
        raise ValueError(f"Invalid quality_gate configuration in {path}")
    if not isinstance(gate["metric"], str) or not gate["metric"].strip():
        raise ValueError("quality_gate.metric must be a non-empty string")
    minimum = gate["minimum"]
    if isinstance(minimum, bool) or not isinstance(minimum, (int, float)):
        raise ValueError("quality_gate.minimum must be numeric")
    if not 0 <= minimum <= 1:
        raise ValueError("quality_gate.minimum must be between 0 and 1")
    if not isinstance(gate["require_completed_run"], bool):
        raise ValueError("quality_gate.require_completed_run must be boolean")
    maximum_errors = gate["maximum_error_cases"]
    if isinstance(maximum_errors, bool) or not isinstance(maximum_errors, int) or maximum_errors < 0:
        raise ValueError("quality_gate.maximum_error_cases must be a non-negative integer")
    return gate


def find_latest_summary(results_dir: Path) -> Path:
    summaries = sorted(results_dir.glob("*_summary.json"))
    if not summaries:
        raise FileNotFoundError(f"No completed summary found in {results_dir}")
    return summaries[-1]


def check_quality(summary: dict, gate: dict) -> list[str]:
    failures = []
    if gate["require_completed_run"] and summary.get("status") != "completed":
        failures.append(f"run status is {summary.get('status')!r}, not 'completed'")
    if summary.get("completed_cases") != summary.get("total_cases"):
        failures.append("not every requested evaluation case completed")
    error_cases = summary.get("error_cases")
    if not isinstance(error_cases, int):
        failures.append("error_cases is missing or non-numeric")
    elif error_cases > gate["maximum_error_cases"]:
        failures.append(f"error_cases is {error_cases}")

    metric = gate["metric"]
    score = summary.get(metric)
    if isinstance(score, bool) or not isinstance(score, (int, float)):
        failures.append(f"{metric} is missing or non-numeric")
    elif score < gate["minimum"]:
        failures.append(f"{metric} {score:.4f} is below {gate['minimum']:.4f}")
    return failures


def main() -> int:
    parser = argparse.ArgumentParser(description="Check an evaluation quality gate")
    parser.add_argument("--config", type=Path, default=Path("eval/eval_config.yaml"))
    parser.add_argument("--results-dir", type=Path, default=Path("eval/results"))
    args = parser.parse_args()

    try:
        summary_path = find_latest_summary(args.results_dir)
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        gate = load_gate_config(args.config)
        failures = check_quality(summary, gate)
    except (OSError, ValueError, json.JSONDecodeError) as error:
        print(f"QUALITY GATE FAILED: {error}")
        return 1

    if failures:
        print("QUALITY GATE FAILED: " + "; ".join(failures))
        return 1
    print(f"QUALITY GATE PASSED: {gate['metric']}={summary[gate['metric']]:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
