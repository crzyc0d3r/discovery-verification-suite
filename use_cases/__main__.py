"""Run the practical use cases offline and print a summary or JSON."""
import argparse
import json

from use_cases import run_all


def _text(report):
    lines = []
    for case in report["use_cases"]:
        lines.append(f"== {case['title']} ({case['slug']}, seed {case['seed']})")
        lines.append(f"   {case['summary']}")
        for name, value in case["metrics"].items():
            if isinstance(value, dict):
                value = ", ".join(f"{k}={v}" for k, v in value.items())
            lines.append(f"   - {name}: {value}")
    lines.append("Use --json for leaderboards, calibration details and per-policy audits.")
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m use_cases", description=__doc__)
    parser.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    parser.add_argument("--seed", type=int, default=None,
                        help="override every use case's default seed (non-negative)")
    args = parser.parse_args(argv)
    try:
        report = run_all(args.seed)
    except ValueError as exc:
        parser.error(str(exc))
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=False, allow_nan=False, ensure_ascii=True))
    else:
        print(_text(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
