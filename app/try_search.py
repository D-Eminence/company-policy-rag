from app.ingest import load_chunks
from app.retrieval import BM25

chunks = load_chunks("policies")
bm25 = BM25([c.search_text() for c in chunks])

for question in [
    "How much paternity leave do I get?",
    "I lost my work laptop. What should I do?",
    "Can I bring my dog to the office?",
]:
    scores = bm25.scores(question)
    top = sorted(range(len(chunks)), key=lambda i: scores[i], reverse=True)[:3]
    print(question)
    for i in top:
        print(f"   {scores[i]:5.2f}  {chunks[i].chunk_id}")