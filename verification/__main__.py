"""Compare built-in experiments or verify a local JSON file."""
import argparse
import json
from pathlib import Path
from .schema import parse_tasks
from .evaluate import compare

FIXTURES = Path(__file__).with_name("fixtures")


def unique_keys(pairs):
    data = dict(pairs)
    if len(data) != len(pairs):
        raise ValueError("duplicate JSON key")
    return data


def read(path):
    return json.loads(path.read_text(encoding="utf8"), object_pairs_hook=unique_keys)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--json", action="store_true")
    p.add_argument("--measurements", type=Path, help="JSON list of additional methods")
    args = p.parse_args()
    try:
        tasks = parse_tasks(read(FIXTURES / "rubric.json"))
        methods = read(FIXTURES / "results.json")
        extra = read(args.measurements) if args.measurements else []
        rows = compare(tasks, methods + extra, {"baseline", "balanced"})
    except (ValueError, TypeError, OverflowError, OSError) as exc:
        p.error(str(exc))
    if args.json:
        print(json.dumps(rows, indent=2, allow_nan=False))
        return
    print(f"{'Method':<16} {'All settings':>14} {'Best only':>12}")
    for row in rows:
        print(f"{row['method']:<16} {row['score']:>14.2f} {row['naive']:>12.2f}")
        for name, detail in row["tasks"].items():
            print(f"  {name}: {detail['score']:.2f} ({detail['margin']:+.2f} vs best reference)")
    print("Use --json to inspect each measurement, penalty and review flag.")


if __name__ == "__main__":
    main()
