"""Does retrieval find the right sections? (No Claude needed, so it is free and fast.)

For every answerable test question we look at where the sections that hold the
answer land in the search results. recall@k = the share of questions for which
ALL the needed sections are inside the top k results.

Run from the project root:  python eval/retrieval_check.py
"""
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.ingest import load_chunks
from app.retrieval import build_retriever

chunks = load_chunks(ROOT / "policies")
retriever = build_retriever(chunks)
reference = json.loads((ROOT / "eval" / "reference_answers.json").read_text())
questions = list(csv.DictReader(open(ROOT / "eval" / "test_questions.csv", encoding="utf-8")))

print("Search mode:", retriever.mode, "|", len(chunks), "sections\n")
all_ranks = {}
for row in questions:
    answer_key = reference[row["id"]]
    if not answer_key["answerable"]:
        continue
    order = [c.chunk_id for c in retriever.search(row["question"], k=len(chunks))]
    ranks = {}
    for needed in answer_key["chunks"]:
        ranks[needed] = order.index(needed) + 1 if needed in order else None
    all_ranks[row["id"]] = ranks
    shown = "   ".join(f"{cid.split('_')[0]}#{cid.split('#')[1]} -> rank {r}" for cid, r in ranks.items())
    print(f"Q{row['id']:>2}  {shown}")

print()
for k in (3, 4, 5, 6, 8, 10, 12):
    ok = sum(all(r is not None and r <= k for r in ranks.values()) for ranks in all_ranks.values())
    print(f"recall@{k:<2}: {ok}/{len(all_ranks)} questions have every needed section in the top {k}")