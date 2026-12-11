# Company Policy Q&A Assistant: write-up

Ibrahim Umar  |  Repository: https://github.com/D-Eminence/company-policy-rag

## 1. What was built and how it did

A service that answers employee questions from the 10 Kestrel Nova policy documents, cites the exact source text, and refuses when the documents do not cover the question. Search is hybrid (BM25 keywords plus embeddings), the model is Claude, and the code builds the citations from line numbers so every quote is literal text from the policy files.

| Question set | Correct | Correct refusals | Failures |
|---|---|---|---|
| 15 provided questions | 12 | 3 | 0 |
| 17 extra questions I wrote afterwards | 12 | 5 | 0 |

Slowest response on the 15 provided questions: 4.2 s (average 2.3 s; the limit is 60 s). Zero failures is a weaker claim than it sounds: I tuned the number of retrieved sections and the prompt while looking at the 15 questions, I wrote the extra 17 myself, and Claude's answers vary a little between runs. The more useful findings are the problems below.

## 2. Where the assistant failed or came close

- **Retrieval miss on a two-policy question.** The hotel question needs the travel policy (limit NGN 80,000) and the expense policy (approval above NGN 50,000). With 6 sections retrieved, the expense section was not among them, so the model could not have cited the approval rule. A recall check against my own answer key showed it: with hybrid search every needed section was in the top 6 for 11 of 12 answerable questions and in the top 8 for 12 of 12. I set k to 8.
- **No safety margin.** That expense section ranks exactly 8th with hybrid search, and 10th in keyword-only mode (the fallback if the embedding model cannot load), where only 11 of 12 questions are fully covered at k=8.
- **More context made an answer worse.** Trying k=10 for headroom, the hotel answer hedged in 2 of 5 repeated runs instead of stating the limit and the approval rule directly. With k=8 all 5 runs were direct, so I kept 8. This is 5 runs of one question: a signal, not proof. My rule-based grader marked the hedged answer correct, because all facts and citations were present. That is why a human review is the last step.
- **One slow response.** One request in the extra set took 37.9 s against a typical 1 to 4 s, I did not investigate the cause; a slow Claude API call followed by the client's automatic retry would explain it. It stayed inside the 60 s limit, which the settings are designed to guarantee (20 s timeout, one automatic retry, worst case about 41 s).
- **Wording leak.** Some answers say "the excerpts", an internal term, instead of "the policy documents".
- **Development error.** Forcing the model to call the answer tool returned an HTTP 400 error on the chosen model. The prompt now requires the tool call, the code retries once, and then returns HTTP 500 instead of a fake refusal.

## 3. What I would improve first

1. A larger test set written by someone else, with each question asked several times and a pass rate reported, so tuning bias and run-to-run variance are visible.
2. Split multi-part questions into sub-questions and search for each one, instead of relying on a single search to find every needed section. Add a reranker.
3. Choose k per search mode, or rerank, so I do not have to trade recall against distraction.
4. Fix the wording and test refusals and hedging on more near-miss questions and prompt-injection attempts.
5. Production basics: a fallback model or provider for outages, caching, authentication and rate limiting, request logging with latency, tests in CI, and refreshing the index without a restart.

## 4. Known limitations

- Settings were tuned on the same 15 questions. The answer key is my own reading of the policies, and the extra 17 questions are mine too.
- The first-pass grader checks key facts with regular expressions, so it can miss a correct answer in unexpected words or accept a wrong one. Final grades come from reading each answer against the policy text.
- Claude's answers vary between runs. results.csv matches the saved run in eval/last_run.json.
- Needs an Anthropic API key and internet access (the embedding model, about 67 MB, downloads on first start). There is no local-model fallback for answering.
- Tested on Ubuntu with Python 3.12 only. The Windows commands in the README were not run.
- English only, no conversation memory, no authentication.

## 5. Reproduce

Follow the README setup, start the service with `python -m app.main`, then run `python eval/evaluate.py` (15 questions, writes results.csv), `python eval/stress_test.py` (17 extra questions) and `python eval/retrieval_check.py` (recall at k, no API key needed).
