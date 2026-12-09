from pathlib import Path

from app.ingest import load_chunks, quote_of

POLICIES = Path(__file__).resolve().parent.parent / "policies"


def test_every_policy_file_is_split_into_sections():
    chunks = load_chunks(POLICIES)
    assert len(list(POLICIES.glob("*.md"))) == 10
    assert len(chunks) == 48


def test_known_section_is_found_with_its_titles():
    chunks = {c.chunk_id: c for c in load_chunks(POLICIES)}
    chunk = chunks["04_business_travel_policy#4"]
    assert chunk.policy_title == "Business Travel Policy"
    assert chunk.section_title == "Accommodation"
    assert quote_of(chunk.lines[0]) == "Domestic hotels: maximum **NGN 80,000 per night**."


def test_every_quote_is_literal_text_from_its_source_file():
    """Citations must be real text from the policy, so each line (minus a leading '- ') must be in the file."""
    for chunk in load_chunks(POLICIES):
        source = (POLICIES / f"{chunk.doc_id}.md").read_text(encoding="utf-8")
        for line in chunk.lines:
            assert quote_of(line) in source, (chunk.chunk_id, line)