import re
from dataclasses import dataclass
from pathlib import Path

# Pattern for a section heading such as "## 4. Accommodation"
SECTION_RE = re.compile(r"^##\s+(\d+)\.\s+(.*\S)\s*$")
# Pattern for the policy title such as "# Business Travel Policy"
TITLE_RE = re.compile(r"^#\s+(.*\S)\s*$")


def quote_of(line):
    """The text we return as a citation: only the leading bullet is removed."""
    if line.startswith("- "):
        return line[2:].strip()
    return line.strip()


def clean_line(line):
    """Plain text for searching: no bullet and no **bold** marks."""
    return quote_of(line).replace("**", "")


@dataclass
class Chunk:
    doc_id: str          # file name without ".md", e.g. "04_business_travel_policy"
    policy_title: str    # e.g. "Business Travel Policy"
    section: str         # section number as text, e.g. "4"
    section_title: str   # e.g. "Accommodation"
    lines: list          # the section's lines exactly as written in the file

    @property
    def chunk_id(self):
        return f"{self.doc_id}#{self.section}"

    def search_text(self):
        body = " ".join(clean_line(line) for line in self.lines)
        return f"{self.policy_title} - {self.section_title}. {body}"


def load_chunks(policy_dir):
    chunks = []
    for path in sorted(Path(policy_dir).glob("*.md")):
        doc_id = path.stem
        policy_title = doc_id
        current = None
        for raw in path.read_text(encoding="utf-8").splitlines():
            line = raw.rstrip()
            if not line.strip():
                continue
            section_match = SECTION_RE.match(line)
            title_match = TITLE_RE.match(line)
            if section_match:
                current = Chunk(doc_id, policy_title,
                                section_match.group(1), section_match.group(2), [])
                chunks.append(current)
            elif title_match:
                policy_title = title_match.group(1)
            elif current is not None:
                current.lines.append(line)
    return chunks