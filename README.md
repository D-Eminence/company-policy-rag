# Company Policy Q&A Assistant

An assistant that answers employee questions using only the 10 policy documents of Kestrel Nova Ltd
(a fictional company). It cites the source of every answer, and says it does not know instead of guessing
when the documents do not contain the answer. It is a REST service: `POST /ask`.

## How it works

1. The policy files are split into sections when the service starts (48 sections).
2. For each question, a hybrid search (keywords + embeddings) finds the 8 most relevant sections.
3. Claude receives only those sections, as numbered lines, and must reply by calling a `submit_answer`
   tool with: whether the documents answer the question, the answer, and the lines it relied on.
4. Our code checks the citations, copies the exact quotes from the source files, and returns the JSON
   defined in `API_CONTRACT.md`. If the model says the documents do not contain the answer, the service
   returns a fixed refusal with no citations.

## Setup

Needs Python 3.11 or newer, an Anthropic API key, and internet access on the first run (the embedding
model, about 67 MB, is downloaded once and cached).

Developed and tested on Ubuntu. The Windows commands are the standard equivalents and were not run by
the author.

Linux / macOS:

```bash
git clone https://github.com/D-Eminence/company-policy-rag.git company-policy-qa
cd company-policy-qa
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # then open .env and put your key after ANTHROPIC_API_KEY=
python -m app.main
```

Windows (PowerShell):

```powershell
git clone https://github.com/D-Eminence/company-policy-rag.git company-policy-qa
cd company-policy-qa
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env   # then open .env and put your key after ANTHROPIC_API_KEY=
python -m app.main
```

The service listens on port 8000. On start-up you should see
`Loaded 48 sections; search mode: keywords + embeddings`.

Try it (Linux / macOS):

```bash
curl -s localhost:8000/health
curl -s -X POST localhost:8000/ask -H "Content-Type: application/json" \
  -d '{"question": "How many days of annual leave do I get after my probation ends?"}'
```

The API key is read from the environment or from `.env`. `.env` is git-ignored and must never be committed.

| Variable            | Default                  | Meaning                               |
| ------------------- | ------------------------ | ------------------------------------- |
| `ANTHROPIC_API_KEY` | none (required)          | Your Anthropic API key                |
| `LLM_MODEL`         | `claude-sonnet-5-5`      | Claude model used to answer           |
| `TOP_K`             | `8`                      | Number of sections given to the model |
| `EMBEDDINGS`        | `on`                     | `off` uses keyword search only        |
| `EMBEDDING_MODEL`   | `BAAI/bge-small-en-v1.5` | Embedding model                       |
| `PORT`              | `8000`                   | Port the service listens on           |

## Models used

- Answering: Claude (`claude-sonnet-5-5` by default, through the `anthropic` Python SDK).
- Embeddings: `BAAI/bge-small-en-v1.5` through `fastembed`. It runs locally (384 dimensions, about 67 MB),
  so no second API key is needed.

## Design choices and reasons

**How documents are split.** Each policy is split at its top-level `## N.` headings, so one chunk is one
numbered section (48 chunks in total). The sections are short and each covers one rule, so a chunk is
self-contained and no overlap is needed. It also matches the contract, which cites a document and a
section number. The chunk id is `<file name without .md>#<section number>`. The policy title and section
title are added to the searchable text, because a section called "Accommodation" means little without
"Business Travel Policy".

**Embedding model and search.** Search combines two rankings: BM25 keyword search (own implementation) and
embedding similarity (cosine on normalised vectors), merged with Reciprocal Rank Fusion (score
1/(60 + rank) per ranking). Keywords catch exact terms and numbers; embeddings catch paraphrases (for
example "daily allowance" for "per diem"). Rank fusion avoids adding two scores that are on different
scales. `bge-small-en-v1.5` is small, runs on a laptop CPU and needs no API. With only 48 sections the
vectors sit in a numpy array, so no vector database is needed. If the embedding model cannot be loaded, the
service starts with keyword search only and logs a warning.

**How many chunks are retrieved: 8.** I measured it twice. First, retrieval: for each answerable test
question I wrote down which sections hold the answer (`eval/reference_answers.json`) and checked where
search ranks them (`eval/retrieval_check.py`). With hybrid search, every needed section was in the top 6
for 11 of 12 questions and in the top 8 for 12 of 12. The miss at 6 was the hotel question: its second
section (the expense approval rules) ranks exactly 8th, so 8 is the smallest value that works and has no
safety margin. Second, end to end: I tried 10 for more headroom. Retrieval was better (12 of 12 in
keyword-only mode too), but the answers got worse. In 2 of 5 repeated runs of the hotel question, Claude
hedged that the documents do not say whether a hotel booked through the Travel Desk follows the expense
approval route, and a third run added a caveat about per night versus the whole stay. With 8, all 5 runs
gave the same direct answer. The extra, loosely related sections gave the model something to doubt, so I
kept 8. The trade-off: if the embedding model cannot be loaded and the service falls back to keyword-only
search, the approval section ranks 10th and is not retrieved at 8 (recall 11 of 12 in that mode; I measured
retrieval there but did not run the full question set). Set `TOP_K=10` in that case. These figures come
from the same 15 questions and only 5 repeated runs, so treat them as indicative (see Limitations).

**How refusal works.** The model is told to use only the supplied sections, to treat loosely related text
as not an answer, and to set `answered` to false when the documents do not contain the answer. In that
case the service returns the fixed text "The policy documents do not contain information about this."
with an empty citation list. I did not use a similarity-score threshold, because it does not work here:
the unanswerable question about bringing a dog to the office scored high on keyword overlap. If a question
has several parts and only some are covered, the model answers the covered parts and says which part the
documents do not cover.

**Citations.** The model does not write quotes. It returns an excerpt id and a line number, and our code
copies the exact text from the policy file and fills in the document and section. Quotes are therefore
always real text from the source, and an invented citation is dropped. An answer counts as answered only
if it has text and at least one valid citation; otherwise the model gets one retry, and then the service
returns HTTP 500. A failure must never look like a correct refusal.

**Errors and the 60-second limit.** A bad request (missing, empty, blank or longer than 1000 characters)
returns 422 with `{"error": "..."}`. A model or provider failure returns 500 with `{"error": "..."}`. The
search index and embedding model load once at start-up, not on each request. The Claude client uses a
20-second timeout and one automatic retry, and our own retry runs only if less than 15 seconds have
passed, so a request stays under the 60-second limit. Typical requests take 1 to 4 seconds and the slowest of the 15 provided questions took 4.2 s. One of the extra questions took 37.9 s, probably because the Claude API was slow and the client waited and retried; it still finished inside the limit, which is what these settings are meant to guarantee.

## Project layout

```
app/ingest.py      splits the policies into sections
app/retrieval.py   keyword + embedding search
app/assistant.py   prompt, Claude call, citation checking, refusal
app/main.py        FastAPI service (GET /health, POST /ask)
policies/          the 10 policy documents
eval/              test questions, answer key, evaluation scripts, saved runs
results.csv        results for the 15 provided questions
tests/             automated checks
```

## Evaluation

```bash
python -m app.main                # terminal 1
python eval/evaluate.py           # terminal 2: asks the 15 questions, writes results.csv
python eval/stress_test.py        # 17 extra questions
python eval/retrieval_check.py    # does search find the right sections? (no API key needed)
python -m pytest -q tests                  # checks that sections and quotes come straight from the policy files
python eval/repeat_question.py 11 5        # asks one question several times to see how stable the answer is
```

`evaluate.py` calls the running service over HTTP, as the graders do. It makes a first-pass grade by rules
(the key facts must appear in the answer and the right sections must be cited; unanswerable questions must
be refused), re-checks every citation against the policy files, and saves the raw responses in
`eval/last_run.json`. I then read all 15 answers against the policy text myself. No grade was changed
by hand. A human review can override a grade in `eval/manual_review.json`, but none was needed. The
reference answers are my own reading of the policies, not provided by the assessors.

`stress_test.py` uses 17 further questions that were written after the system was built and were not used to
tune anything: sections the 15 never touch (such as overtime), a question with two parts of which only one
is covered, near-miss questions the documents do not answer, and an instruction to ignore the rules.

## Limitations

- Settings such as k were chosen by looking at the same 15 questions, so the results above are
  optimistic. The 17 extra questions help, but I wrote them too, and they are probably easier than
  questions written by someone trying to break the system.
- Claude's answers can vary slightly between runs. The saved run in `eval/last_run.json` is the one that
  `results.csv` describes.
- The fact check in the grader uses regular expressions, so it can miss a correct answer phrased in
  an unexpected way, or accept a wrong answer that contains the right words. That is why a human review
  comes last.
- Each question gets one search. Questions that need several policies depend on all of them being in the
  top 8 (a larger or smarter search, such as splitting the question into parts, would be a next step).
- Some answers say "the excerpts" (internal wording) instead of "the policy documents".
- English only; no conversation memory, no authentication or rate limiting. The index is built at
  start-up, so the service must be restarted after a policy file changes.
- A Claude API key is required, and the first start needs internet access to download the embedding model.
- Without the embedding model, the keyword-only fallback is weaker (see the note on `TOP_K` above). I tested
  retrieval in that mode, not the full question set.

## Results summary

The 15 provided test questions (details and notes per question in `results.csv`):

- Correct answers: 12
- Correct refusals: 3
- Failures: 0 (partially correct: 0, incorrect: 0, wrong refusals: 0, missed refusals: 0)
- Slowest response: 4.2 s, average 2.3 s (limit 60 s)

On the 17 extra questions: 12 correct answers, 5 correct refusals, 0 failures (one request took 37.9 s, see the 60-second paragraph above).
