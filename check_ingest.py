from pathlib import Path
from app.ingest import load_chunks, quote_of

chunks = load_chunks("policies")
print(len(chunks))
c = next(c for c in chunks if c.chunk_id == "04_business_travel_policy#4")
print(c.policy_title, "|", c.section_title)
print(quote_of(c.lines[0]))
bad = [c.chunk_id for c in chunks for line in c.lines
       if quote_of(line) not in Path("policies", c.doc_id + ".md").read_text()]
print("bad quotes:", bad)