import json

from dotenv import load_dotenv

load_dotenv()   # reads the key from .env before anything else

from app.ingest import load_chunks
from app.retrieval import build_retriever
from app.assistant import Assistant

assistant = Assistant(build_retriever(load_chunks("policies")))
for question in [
    "How much paternity leave do I get?",
    "Can I bring my dog to the office?",
    "I stayed in a hotel costing NGN 70,000 per night on a domestic work trip. Is that within the limit, and who needs to approve my claim?",
]:
    print(json.dumps(assistant.ask(question), indent=2, ensure_ascii=False))