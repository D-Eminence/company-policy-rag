"""Held-out check: questions the assistant was never tuned on.

Our 15 test questions were used to choose settings such as k, so they flatter the results.
This script asks 17 NEW questions (eval/extra_questions.json) that we wrote afterwards. They
cover policies and sections the 15 never touch (for example overtime), a question with two
parts of which only one is covered, near-miss questions the documents do not answer, and an
attempt to override the rules. It reuses the grading code of evaluate.py.

Run with the service started (python -m app.main), from the project root:
    python eval/stress_test.py
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent))   # so "import evaluate" finds eval/evaluate.py
import evaluate  # noqa: E402

EXTRA = evaluate.ROOT / "eval" / "extra_questions.json"
RAW = evaluate.ROOT / "eval" / "extra_last_run.json"
OUT = evaluate.ROOT / "eval" / "extra_results.csv"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", default="http://localhost:8000")
    args = parser.parse_args()

    items = json.loads(EXTRA.read_text(encoding="utf-8"))
    sections = evaluate.section_texts()
    rows, shown = [], []
    with httpx.Client(timeout=evaluate.TIME_LIMIT + 10) as client:
        try:
            client.get(f"{args.url}/health").raise_for_status()
        except httpx.HTTPError:
            sys.exit(f"Cannot reach the service at {args.url}. Start it first: python -m app.main")
        raw = {}
        for item in items:
            result = evaluate.ask_service(client, args.url, item["question"])
            raw[item["id"]] = result
            ref = {"answerable": item["answerable"], "chunks": item["chunks"], "facts": item["facts"]}
            outcome, notes = evaluate.grade(item["question"], ref, result, sections)
            body = result["body"] if isinstance(result["body"], dict) else {}
            cites = list(dict.fromkeys(f"{c.get('doc_id')}#{c.get('section')}" for c in body.get("citations") or []))
            print(f"  {item['id']:>3}: HTTP {result['status']}, {result['seconds']} s")
            rows.append({
                "id": item["id"], "question": item["question"],
                "answered": "" if result["status"] != 200 else str(body.get("answered")).lower(),
                "answer": body.get("answer", ""), "citations": ";".join(cites),
                "outcome": outcome, "notes": "[auto] " + " | ".join(notes) if notes else "",
            })
            shown.append((item, result, outcome))
    RAW.write_text(json.dumps(raw, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n" + "=" * 78 + "\nREVIEW: read each answer against the policy text\n" + "=" * 78)
    for row, (item, result, outcome) in zip(rows, shown):
        mark = "OK  " if outcome in evaluate.GOOD else "FAIL"
        print(f"\n[{mark}] {item['id']} -> {outcome}   ({result['seconds']} s)")
        print(f"  Q: {row['question']}")
        print(f"  A: {row['answer']}")
        print(f"  cited: {row['citations'] or '-'}")
        print(f"  should be: {item['check']}")
        if row["notes"]:
            print(f"  notes: {row['notes']}")

    with open(OUT, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "question", "answered", "answer", "citations", "outcome", "notes"])
        writer.writeheader()
        writer.writerows(rows)

    counts = {o: sum(r["outcome"] == o for r in rows) for o in evaluate.OUTCOMES}
    failures = len(rows) - counts["correct"] - counts["correct_refusal"]
    print("\n" + "=" * 78 + "\nHELD-OUT SUMMARY (saved in eval/extra_results.csv)\n" + "=" * 78)
    print(f"- Correct answers: {counts['correct']}")
    print(f"- Correct refusals: {counts['correct_refusal']}")
    print(f"- Failures: {failures} (partially correct: {counts['partially_correct']}, "
          f"incorrect: {counts['incorrect']}, wrong refusals: {counts['wrong_refusal']}, "
          f"missed refusals: {counts['missed_refusal']})")


if __name__ == "__main__":
    main()