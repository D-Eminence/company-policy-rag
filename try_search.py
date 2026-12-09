from app.ingest import load_chunks
from app.retrieval import build_retriever

chunks = load_chunks("policies")
retriever = build_retriever(chunks)
print("Mode:", retriever.mode)

for question in [
    "How much paternity leave do I get?",
    "I lost my work laptop. What should I do?",
    "What is my yearly budget for training and courses?",
    "Can I bring my dog to the office?",
]:
    print(question)
    for chunk in retriever.search(question, k=6):
        print("   ", chunk.chunk_id)