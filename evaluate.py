"""Measure triage accuracy on the hand-labeled tickets.

    python evaluate.py                    # use the LLM if ANTHROPIC_API_KEY is set, else the offline engine
    python evaluate.py --engine offline   # force the rule-based engine
    python evaluate.py --engine llm       # require the LLM
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time

from triage import build_client_from_env, triage_ticket

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FIELDS = ("category", "priority", "sentiment", "team")


def load(path):
    with open(path, newline="", encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", default=os.path.join(BASE_DIR, "data", "labeled_tickets.csv"))
    ap.add_argument("--engine", choices=("auto", "offline", "llm"), default="auto")
    ap.add_argument("--out", default=os.path.join(BASE_DIR, "results"))
    args = ap.parse_args()

    client = None if args.engine == "offline" else build_client_from_env()
    if args.engine == "llm" and client is None:
        print("ANTHROPIC_API_KEY is not set, so the LLM engine can't run.", file=sys.stderr)
        return 2

    rows = load(args.file)
    per_ticket, engines = [], {}
    for row in rows:
        out = triage_ticket(row["subject"], row["body"], llm=client)
        pred = out["result"]
        engines[out["engine"]] = engines.get(out["engine"], 0) + 1
        per_ticket.append({
            "id": row["id"],
            "engine": out["engine"],
            "attempts": out["attempts"],
            **{f"gold_{f}": row[f] for f in FIELDS},
            **{f"pred_{f}": getattr(pred, f) for f in FIELDS},
        })
        if client is not None:
            time.sleep(0.1)

    n = len(per_ticket)
    acc = {f: sum(t[f"gold_{f}"] == t[f"pred_{f}"] for t in per_ticket) / n for f in FIELDS}
    exact = sum(all(t[f"gold_{f}"] == t[f"pred_{f}"] for f in FIELDS) for t in per_ticket) / n
    within_one = sum(abs(int(t["gold_priority"][1]) - int(t["pred_priority"][1])) <= 1 for t in per_ticket) / n
    first_try = sum(t["attempts"] <= 1 for t in per_ticket if t["engine"] == "llm")
    llm_n = engines.get("llm", 0)

    summary = {
        "tickets": n,
        "engines_used": engines,
        "accuracy": {**acc, "all_four_fields_correct": exact, "priority_within_one_level": within_one},
        "llm_valid_json_first_try": (first_try / llm_n) if llm_n else None,
    }

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "eval_report.json"), "w", encoding="utf-8") as fh:
        json.dump({"summary": summary, "tickets": per_ticket}, fh, indent=2, ensure_ascii=False)

    lines = [f"# Accuracy on {n} hand-labeled tickets", "", f"Engine(s): {engines}", "",
             "| Field | Accuracy |", "|---|---|"]
    lines += [f"| {f} | {acc[f]:.0%} ({round(acc[f] * n)}/{n}) |" for f in FIELDS]
    lines += [f"| all four fields correct | {exact:.0%} ({round(exact * n)}/{n}) |",
              f"| priority within one level | {within_one:.0%} |", "", "## Misses", ""]
    for t in per_ticket:
        bad = [f for f in FIELDS if t[f"gold_{f}"] != t[f"pred_{f}"]]
        if bad:
            lines.append(f"- {t['id']}: " + ", ".join(f"{f} (gold {t[f'gold_{f}']}, got {t[f'pred_{f}']})" for f in bad))
    report = "\n".join(lines) + "\n"
    with open(os.path.join(args.out, "eval_report.md"), "w", encoding="utf-8") as fh:
        fh.write(report)
    print(report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
