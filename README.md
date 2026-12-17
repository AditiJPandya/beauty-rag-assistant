# Kiruva Skin Assistant (RAG product-support demo)

A question-answering assistant for a **fictional** skincare brand. It answers only from retrieved product text, cites the source URL, says "I don't know" instead of guessing, gives no AI advice about skin reactions, and shows the retrieved passages if Gemini fails.

> Portfolio demo. Kiruva Skin and all its products are invented. Not affiliated with any real brand.

## What it does

```
question -> safety gate   reaction words -> fixed message + log, no retrieval, no AI
         -> retrieval     keyword (BM25) | embedding (Chroma) | hybrid (RRF)
         -> relevance gate best embedding similarity < 0.40 -> "I don't know" (Gemini not called)
         -> Gemini        strict prompt, JSON reply {answerable, answer, citations}
         -> answer + the source URLs of the cited passages
            any Gemini error / malformed reply -> show the top passages instead
```

Stack: Python, Streamlit, ChromaDB, rank-bm25, sentence-transformers (`all-MiniLM-L6-v2`), Gemini API (`gemini-3.5-flash-lite`).

## Run it

```powershell
pip install -r requirements.txt
copy .env.example .env        # then put your key in .env: GEMINI_API_KEY=...
python -m streamlit run app.py
python -m src.ask "how do I use the vitamin C serum?"   # command-line version
python -m pytest -q                                      # 66 tests, no network or key needed
python -m src.evaluate            # retrieval + gate numbers, no key needed
python -m src.evaluate --llm      # also end-to-end with Gemini (~100+ calls, 15 minutes to 2 hours on the free tier)
```

Without a key the app still works: questions that reach the AI step show the best passages instead.

## Why the data is fictional

I checked the real brand's `robots.txt` and terms first. `robots.txt` alone allowed product pages, but the terms forbid data-mining and copying listings. The stricter rule wins, so no page was fetched. The data is 26 invented products and 46 FAQs, with cases built in on purpose: "do not combine" rules, pairs with no statement, similar products, and fields that say "the data does not say". Consequence: **this shows the system works on a catalogue like this; it says nothing about accuracy on a real brand.**

## Results (measured; labels NOT yet human-verified)

50 draft questions: 27 answerable, 16 unanswerable, 7 skin reactions. I wrote the data, the questions and the system, so the questions are probably easier than a stranger's.

**Retrieval** (is a correct passage in the top 4?)

| | hit@1 | hit@4 |
|---|---|---|
| keyword | 85.2% | 92.6% |
| embedding | 92.6% | 100% |
| hybrid | 88.9% | 100% |

**End to end with Gemini** (auto-graded, 125 real calls, 0 API failures)

| search feeding Gemini | correct answers /27 | correct refusals /16 | reactions /7 | right source /27 |
|---|---|---|---|---|
| keyword | 26 (really 25, see below) | 15 | 6 | 25 of 26 |
| embedding | 27 | 16 | 6 | 27 |
| hybrid | 27 | 15 | 6 | 27 |

- The similarity gate wrongly blocked 0 of 27 answerable questions and stopped 6 of 16 unanswerable ones before Gemini. The rest depend on the prompt.
- The reaction detector caught 6 of 7 and had 0 false alarms on the other 43 questions.
- **One question is 3.7 points (answers) or 6.3 points (refusals).** The three search methods are within two questions of each other, so **these results do not show hybrid is better than embedding**. Keyword is weakest on retrieval, and that is all they show.

## What went wrong, and what I did

| Problem | What happened | Fix |
|---|---|---|
| Scraping not allowed | The brand's terms forbid data extraction | Fictional brand (your choice) |
| Blocked DLL | A Windows policy stops scikit-learn, so `sentence_transformers` won't import | Not bypassed. Same model run through `transformers` (BERT, mean pooling, normalise), with automatic fallback. **Not verified that both paths give identical vectors.** |
| Advice in the reaction message | First version said "rinse with water" | Removed; a test bans advice words |
| Dead model name | `gemini-2.5-flash` returned 404 on the first live call | Changed to `gemini-3.5-flash-lite` (a setting) |
| Garbled refusals | First real evaluation: refusals only 11-14/16. The model wrote "I DONKRKOW" and my code showed it as an answer | JSON replies; malformed -> fallback; uncited answers -> "I don't know". Refusals went to 15-16/16 |
| Dropped condition | A retinol answer left out "at night only"; a prompt rule did not reliably fix it | Code now adds the product's full directions, word for word, to usage answers |

## Known limits

- Fictional data; no claim about real brands.
- Labels are unverified. Open decisions: Q29-Q31 (is "the data doesn't say" an acceptable refusal? hybrid fails Q29 on this), Q49 ("does it sting?" flagged as a reaction on purpose).
- **The auto-grader can be fooled.** Since usage answers include the full directions, the keyword Q01 answer is marked correct although it is about the wrong serum. Q18 passes by construction.
- The reaction word list is incomplete ("my skin feels weird and hot" is missed) and over-triggers on purpose ("does it sting?").
- Results are from one model and one run; the Q18 prompt rule was tuned on a test question. The auto-grader is keyword-based and approximate; per-question rows for hand grading are in `eval/results/end_to_end.csv`.
- The UI was tested headlessly (Streamlit AppTest), not yet in a browser by me. Source citations open the product record inside the app, because the stored URLs belong to a fictional site and cannot be opened.
- Small free-tier model: answers can still cite a passage that doesn't truly support them.

## Layout

```
app.py                Streamlit UI
src/answer.py         safety -> retrieval -> gate -> Gemini -> fallback
src/retrieval.py      BM25, embeddings (Chroma), hybrid (RRF)
src/safety.py         reaction detector + log
src/evaluate.py       all measurements
data/products.json    fictional catalogue
eval/questions.json   50 draft questions
tests/                66 tests
decisions.md          every decision, failure and measured result
```
