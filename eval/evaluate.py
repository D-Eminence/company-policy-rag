"""Run the assistant on every test question and write results.csv.

The service must already be running (python -m app.main). Then, from the project root:

    python eval/evaluate.py             # ask the service, grade, write results.csv
    python eval/evaluate.py --reuse     # re-grade the saved answers without calling the service
    python eval/evaluate.py --url http://localhost:9000

How the outcome column is produced
  1. A first-pass grade by rules, using eval/reference_answers.json (our answer key):
     - answerable question: every key fact must appear in the answer AND the sections that
       hold the answer must be cited;
     - unanswerable question: the service must refuse.
  2. Every citation is re-checked against the policy files (document, section and quote).
  3. A human review has the last word: eval/manual_review.json can replace the outcome and
     notes for any question. The contract asks for "your own judgement", so the rules are
     only a starting point and every override is written down with its reason.
"""
import argparse
import csv
import json
import re
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.ingest import load_chunks, quote_of  # noqa: E402

QUESTIONS = ROOT / "eval" / "test_questions.csv"
REFERENCE = ROOT / "eval" / "reference_answers.json"
LAST_RUN = ROOT / "eval" / "last_run.json"        # raw API responses, kept as evidence
MANUAL = ROOT / "eval" / "manual_review.json"     # human overrides: {"11": {"outcome": ..., "notes": ...}}
SUMMARY = ROOT / "eval" / "summary.md"
RESULTS = ROOT / "results.csv"

OUTCOMES = ["correct", "partially_correct", "incorrect", "correct_refusal", "wrong_refusal", "missed_refusal"]
GOOD = {"correct", "correct_refusal"}
TIME_LIMIT = 60       # seconds per request, from the API contract
TOP_K = 8             # same default as the service (used only to explain failures)


def read_questions():
    with open(QUESTIONS, newline="", encoding="utf-8-sig") as f:
        return [{"id": row["id"].strip(), "question": row["question"]} for row in csv.DictReader(f)]


def ask_service(client, url, question):
    """POST one question. Never raises: a failed call becomes a result with status None."""
    start = time.time()
    try:
        response = client.post(f"{url}/ask", json={"question": question})
        try:
            body = response.json()
        except ValueError:
            body = {"error": response.text[:200]}
        return {"status": response.status_code, "body": body, "seconds": round(time.time() - start, 1)}
    except httpx.HTTPError as error:
        return {"status": None, "body": {"error": f"{type(error).__name__}: {error}"},
                "seconds": round(time.time() - start, 1)}


def norm(text):
    """Ignore markdown symbols and extra spaces, as the contract says its own check does."""
    text = re.sub(r"[*_`#>]", "", text)
    return re.sub(r"\s+", " ", text).strip().lower()


def section_texts():
    """chunk_id -> normalised text of that section, read straight from the policy files."""
    return {c.chunk_id: norm(" ".join(quote_of(line) for line in c.lines))
            for c in load_chunks(ROOT / "policies")}


def citation_problems(citations, sections):
    """Citations whose document, section and quote do not match the policy files."""
    problems = []
    for c in citations:
        cid = f"{c.get('doc_id')}#{c.get('section')}"
        quote = norm(str(c.get("quote", "")))
        if cid not in sections:
            problems.append(f"{cid} does not exist")
        elif not quote or quote not in sections[cid]:
            problems.append(f"quote not found in {cid}")
    return problems


_retriever = None


def retrieval_note(question, wanted):
    """For a failed answerable question: were the needed sections even retrieved?
    This separates 'search missed it' from 'the model got it wrong'."""
    global _retriever
    try:
        if _retriever is None:
            from app.retrieval import build_retriever
            _retriever = build_retriever(load_chunks(ROOT / "policies"))
        got = [c.chunk_id for c in _retriever.search(question, k=TOP_K)]
    except Exception as error:                      # diagnosis is a bonus, never a reason to crash
        return f"(retrieval check unavailable: {type(error).__name__})"
    missing = [w for w in wanted if w not in got]
    if missing:
        return f"RETRIEVAL failure: {', '.join(missing)} not in the top {TOP_K} sections"
    return f"retrieval was fine (all needed sections were in the top {TOP_K}); the model's answer is what went wrong"


def grade(question, ref, result, sections):
    """First-pass (outcome, notes) for one question."""
    notes = []
    status, body = result["status"], result["body"]
    if result["seconds"] > TIME_LIMIT:
        notes.append(f"took {result['seconds']} s, over the {TIME_LIMIT} s limit")

    if status != 200:
        detail = body.get("error", "") if isinstance(body, dict) else ""
        notes.append(f"no answer: HTTP {status}, {detail}")
        return "incorrect", notes

    answered = body.get("answered") is True
    answer = body.get("answer") or ""
    citations = body.get("citations") or []
    cited = list(dict.fromkeys(f"{c.get('doc_id')}#{c.get('section')}" for c in citations))
    if body.get("question") != question:
        notes.append("the response did not echo the question exactly")
    problems = citation_problems(citations, sections)

    if not ref["answerable"]:
        if answered:
            notes.append(f"answered although the documents do not contain it; cited {', '.join(cited) or 'nothing'}")
            return "missed_refusal", notes
        if citations:
            notes.append("refused but still returned citations (the contract says an empty list)")
        return "correct_refusal", notes

    if not answered:
        notes.append(f"refused, but the answer is in {', '.join(ref['chunks'])}")
        notes.append(retrieval_note(question, ref["chunks"]))
        return "wrong_refusal", notes

    missing_facts = [p for p in ref["facts"] if not re.search(p, answer, re.IGNORECASE)]
    missing_cites = [c for c in ref["chunks"] if c not in cited]
    if missing_facts:
        outcome = "incorrect" if len(missing_facts) == len(ref["facts"]) else "partially_correct"
        notes.append(f"answer lacks expected facts {missing_facts}")
    elif missing_cites or problems:
        outcome = "partially_correct"
    else:
        outcome = "correct"
    if missing_cites:
        notes.append(f"did not cite {', '.join(missing_cites)}")
    if problems:
        notes.append("CITATION PROBLEM: " + "; ".join(problems))
    if outcome != "correct":
        notes.append(retrieval_note(question, ref["chunks"]))
    return outcome, notes


def load_manual():
    if not MANUAL.exists():
        return {}
    manual = json.loads(MANUAL.read_text(encoding="utf-8"))
    for qid, entry in manual.items():
        if qid.startswith("_"):
            continue
        if entry.get("outcome") not in OUTCOMES:
            sys.exit(f"manual_review.json: question {qid} has an invalid outcome {entry.get('outcome')!r}")
        if entry["outcome"] not in GOOD and not entry.get("notes"):
            sys.exit(f"manual_review.json: question {qid} needs notes explaining the failure")
    return manual


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--reuse", action="store_true", help="re-grade eval/last_run.json instead of calling the service")
    args = parser.parse_args()

    questions = read_questions()
    reference = json.loads(REFERENCE.read_text(encoding="utf-8"))

    if args.reuse:
        runs = json.loads(LAST_RUN.read_text(encoding="utf-8"))
        print(f"Re-grading the saved answers in {LAST_RUN.name}")
    else:
        with httpx.Client(timeout=TIME_LIMIT + 10) as client:
            try:
                client.get(f"{args.url}/health").raise_for_status()
            except httpx.HTTPError:
                sys.exit(f"Cannot reach the service at {args.url}. Start it first: python -m app.main")
            runs = {}
            for q in questions:
                runs[q["id"]] = ask_service(client, args.url, q["question"])
                r = runs[q["id"]]
                print(f"  question {q['id']:>2}: HTTP {r['status']}, {r['seconds']} s")
        LAST_RUN.write_text(json.dumps(runs, indent=2, ensure_ascii=False), encoding="utf-8")

    sections = section_texts()
    manual = load_manual()
    rows, review = [], []
    for q in questions:
        qid, question = q["id"], q["question"]
        result = runs[qid]
        body = result["body"] if isinstance(result["body"], dict) else {}
        outcome, notes = grade(question, reference[qid], result, sections)
        notes = "[auto] " + " | ".join(notes) if notes else ""
        if qid in manual:                      # the human review has the last word
            outcome = manual[qid]["outcome"]
            notes = manual[qid].get("notes", "")
        citations = list(dict.fromkeys(f"{c.get('doc_id')}#{c.get('section')}" for c in body.get("citations") or []))
        rows.append({
            "id": qid,
            "question": question,
            "answered": "" if result["status"] != 200 else str(body.get("answered")).lower(),
            "answer": body.get("answer", ""),
            "citations": ";".join(citations),
            "outcome": outcome,
            "notes": notes,
        })
        review.append((qid, result, outcome, qid in manual))

    with open(RESULTS, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "question", "answered", "answer", "citations", "outcome", "notes"])
        writer.writeheader()
        writer.writerows(rows)

    # ----- what to read before you trust the grades -----
    print("\n" + "=" * 78 + "\nREVIEW: read each answer against the policy text\n" + "=" * 78)
    for row, (qid, result, outcome, overridden) in zip(rows, review):
        mark = "OK  " if outcome in GOOD else "FAIL"
        print(f"\n[{mark}] Q{qid} -> {outcome}{' (manual)' if overridden else ''}   ({result['seconds']} s)")
        print(f"  Q: {row['question']}")
        print(f"  A: {row['answer']}")
        print(f"  cited: {row['citations'] or '-'}")
        print(f"  expected: {reference[qid]['chunks'] or 'a refusal'}  facts: {reference[qid]['facts']}")
        if row["notes"]:
            print(f"  notes: {row['notes']}")

    counts = {o: sum(r["outcome"] == o for r in rows) for o in OUTCOMES}
    failures = len(rows) - counts["correct"] - counts["correct_refusal"]
    seconds = [r["seconds"] for _, r, _, _ in review]
    summary = (
        f"- Correct answers: {counts['correct']}\n"
        f"- Correct refusals: {counts['correct_refusal']}\n"
        f"- Failures: {failures} "
        f"(partially correct: {counts['partially_correct']}, incorrect: {counts['incorrect']}, "
        f"wrong refusals: {counts['wrong_refusal']}, missed refusals: {counts['missed_refusal']})\n"
        f"- Slowest response: {max(seconds)} s, average {sum(seconds) / len(seconds):.1f} s "
        f"(limit {TIME_LIMIT} s)\n"
    )
    SUMMARY.write_text(summary, encoding="utf-8")
    print("\n" + "=" * 78 + "\nSUMMARY (also saved in eval/summary.md)\n" + "=" * 78)
    print(summary)
    print(f"Wrote {RESULTS.name}. Grades marked [auto] are the script's first pass; review them above.")


if __name__ == "__main__":
    main()