"""Extract the evaluate summary metrics from an eval log into a metrics.json.

The GOLF `evaluate` pipeline prints its summary as a pretty JSON object via
`print(json.dumps(summary_metrics, indent=2))`. This scans the log for the last
JSON object that contains "success_pct" and writes it out.
"""
import argparse
import json
import re
import sys


def extract_summary(text: str):
    results = []
    for start in (m.start() for m in re.finditer(r"\{", text)):
        depth = 0
        for i in range(start, len(text)):
            c = text[i]
            if c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    blob = text[start : i + 1]
                    if '"success_pct"' in blob:
                        try:
                            results.append(json.loads(blob))
                        except Exception:
                            pass
                    break
    return results[-1] if results else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--exp-id", default="")
    args = ap.parse_args()

    with open(args.log, "r", errors="replace") as f:
        text = f.read()

    summary = extract_summary(text)
    if summary is None:
        print("ERROR: no summary metrics found in log", file=sys.stderr)
        sys.exit(1)

    if args.exp_id:
        summary["exp_id"] = args.exp_id

    with open(args.out, "w") as f:
        json.dump(summary, f, indent=2)

    keys = ("exp_id", "success_pct", "avg_pct_optimized_energy", "divergence_pct")
    print(json.dumps({k: summary.get(k) for k in keys}, indent=2))


if __name__ == "__main__":
    main()
