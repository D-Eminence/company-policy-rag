"""Ask one of the 15 test questions several times and print every answer.

Claude's replies can vary between runs, so one answer proves little. Use this to see how stable
an answer is. The service must be running (python -m app.main):

    python eval/repeat_question.py 11 5        # question id 11, five times
"""
import csv
import os
import sys
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
URL = os.getenv("API_URL", "http://localhost:8000")


def main():
    if len(sys.argv) != 3:
        sys.exit("Usage: python eval/repeat_question.py <question id> <times>")
    qid, times = sys.argv[1], int(sys.argv[2])
    with open(ROOT / "eval" / "test_questions.csv", newline="", encoding="utf-8-sig") as f:
        questions = {row["id"].strip(): row["question"] for row in csv.DictReader(f)}
    if qid not in questions:
        sys.exit(f"No question with id {qid}")
    print("Q:", questions[qid], "\n")
    with httpx.Client(timeout=70) as client:
        for n in range(1, times + 1):
            body = client.post(f"{URL}/ask", json={"question": questions[qid]}).json()
            cited = ";".join(f"{c['doc_id'][:2]}#{c['section']}" for c in body.get("citations", []))
            print(f"--- run {n}: answered={body.get('answered')} cited={cited or '-'}")
            print(body.get("answer", body))
            print()


if __name__ == "__main__":
    main()