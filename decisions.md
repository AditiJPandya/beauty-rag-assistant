# Decisions Log

Every design decision, with the reason and the trade-off. Updated at each step.
Status: Steps 1–6 built (UI added, evaluation run with real Gemini). Step 7 (deploy) pending. Labels in the eval set are still **unverified**.

> Unofficial portfolio demo. Not affiliated with, endorsed by, or sponsored by any beauty brand.

---

## D1. Overall architecture: RAG with a safety gate in front

```
question
   │
   ▼
[Safety gate]   reaction words? → fixed safe message + log. STOP (no retrieval, no LLM)
   │ no
   ▼
[Retrieval]     keyword (BM25) | embedding (Chroma) | hybrid
   │
   ▼
[Relevance check]  best score too low? → "I don't know"
   │
   ▼
[Gemini]        "answer ONLY from these passages" ; on API error → show top passages
   │
   ▼
answer + source URL(s)
```

- **Why RAG, not plain LLM:** an LLM alone invents product facts. RAG gives it only retrieved text, so answers can be traced to a source URL.
- **Why the safety gate is first:** medical-type messages must never reach a model that might give advice. Plain code is predictable and unit-testable.
- **Trade-off:** keyword-based safety detection can miss unusual wording or flag harmless text. Documented as a known limit.

## D2. "I don't know" is enforced by code, not only by the prompt

- Two layers: (1) a relevance threshold on retrieval scores, (2) a strict prompt telling Gemini to refuse if the passages don't contain the answer.
- **Why:** LLMs tend to guess. A code-level check is testable without any API call.
- **Product-combination questions** ("can I use X with Y?") are answered only if a retrieved passage explicitly says so. Otherwise: "I don't know."
- **Trade-off:** a threshold may refuse some answerable questions. We measure this in the evaluation instead of assuming.

## D3. Reaction handling (rash, burning, allergy…)

- Detect by keyword/phrase list. Reply with a fixed message: stop using the product, see a doctor if serious. No AI advice.
- Log timestamp + message to `logs/reactions.jsonl` for a human to review.
- **Why a local file:** this is a demo; a real system would push to a ticket queue. `logs/` is git-ignored because it can contain personal text.

## D4. Data collection: check permission first

- Step 2 starts by reading the site's `robots.txt` and terms of use.
- If collection is not allowed: **stop**, tell the user, provide `data/products_template.json` to fill in by hand.
- If allowed: polite scraping (identifying User-Agent, delay between requests, save raw copies in `data/raw/`).
- Fields: name, category, price, ingredients, how to use, claims, FAQs, source URL. Target 20–30 products.
- **Why:** respecting a site's rules is both the legal and the ethical choice, and it is part of what a portfolio reviewer may ask.

### D4 outcome (checked 2026-12-12): collection NOT allowed -> stopped

- `robots.txt` (`User-agent: *`) does not block `/products/` or `/pages/`; it blocks cart, checkout, search, policies and sorted collections. Its header also says automated scraping is not permitted (written about checkout flows).
- The **Terms & Conditions** (`/pages/terms-conditions`) say the user may not "use data mining, robots, or similar data gathering and extraction tools on, in or in connection with the Site", may not copy or exploit product listings/descriptions, and may not reproduce content for commercial purposes without written consent. Personal, non-commercial viewing only.
- robots.txt alone would permit fetching; the terms do not. The stricter rule wins, so **no product page was fetched**.
- Fallback: `data/products_template.json` to be filled by hand. Open choice: hand-written own-words entries vs. fictional products (see README/Step 2 notes).

## D5. Branding: unofficial demo

- Own app name and design, no brand logo, "Not affiliated" shown in the UI and in the README.
- **Why:** avoids implying endorsement or impersonating the brand.

## D6. Stack and models

| Part | Choice | Why |
|---|---|---|
| Language/UI | Python, Streamlit | Fast to build, easy to deploy |
| Keyword search | `rank_bm25` | Classic, explainable, no training |
| Embeddings | `all-MiniLM-L6-v2` (sentence-transformers) | Small, free, runs on CPU |
| Vector store | ChromaDB (local, persistent) | Simple, no server |
| LLM | Gemini `gemini-3.5-flash-lite` (see D28) | Requested stack; free tier |
| Tests | pytest, Gemini mocked | Tests must run without API calls |

- **Assumption (not yet confirmed by user):** Python 3.11 or 3.12; exact Gemini model name chosen in Step 4. To be updated if the user says otherwise.

## D7. Chunking: one passage per field

- Each product becomes several passages (ingredients, how to use, claims, price, each FAQ). Every passage carries the product name and source URL.
- **Why:** product facts are short and structured; fixed-size splitting would cut sentences and lose which product a sentence belongs to.
- **Trade-off:** many tiny passages can lack context, so the product name is prefixed to each passage's text.

## D8. Hybrid search: Reciprocal Rank Fusion (RRF)

- Merge the BM25 ranking and the embedding ranking by rank position: `score = Σ 1 / (k + rank)`.
- **Why RRF:** BM25 and cosine scores are on different scales; rank-based fusion avoids tuning weights.
- Compare keyword vs embedding vs hybrid on the same questions; report whatever the numbers show, even if hybrid does not win.

## D9. Evaluation rules

- 40–50 questions drafted by Claude, **verified by hand by the user**, including out-of-scope and reaction cases.
- Metrics: retrieval hit rate, correct answers, correct refusals.
- **Only measured numbers go in the README.** Correct-answer figures are not trusted until the user verifies the expected answers.
- Gemini free-tier rate limits: add pacing and cache responses so reruns are cheap.
- Expected risk: with only 20–30 products the three search methods may score similarly. Reported honestly.

## D10. Secrets and repo hygiene

- API key lives in `.env` (git-ignored). `.env.example` is committed with a placeholder.
- Also ignored: `chroma_db/`, `logs/`, `__pycache__/`, `data/raw/`.
- On Streamlit Cloud the key goes into the platform's secrets, never into the repo.

## D11. Working method

- One step at a time: plan → data → retrieval → answering → evaluation → UI → deploy.
- After each step: plain-language explanation (why, what, how, system design), run instructions, then wait for the user's go-ahead.
- README keeps decisions, failures, and results.

---

## D12. Data: fictional brand "Kiruva Skin" (chosen by user, Step 2)

- 26 invented products, 46 FAQs, 10 categories, in `data/products.json`. Source URLs use the reserved `.example` domain (cannot resolve to a real site). `_meta` in the file states it is fictional.
- **Why fictional:** the real brand's terms forbid data extraction (D4 outcome). Fictional data has zero legal risk and the RAG pipeline is identical.
- **Honest limitation:** this demo shows the system works on a catalogue like this; it says nothing about real-brand accuracy. State this in the README.
- **Test cases built into the data on purpose** (so evaluation is meaningful):
  - Explicit "do not combine" rule: Retinol vs AHA (KS-007, KS-008), stated in both products.
  - Explicit "can combine": Niacinamide + Vitamin C (KS-004).
  - Pairs with no statement at all (e.g. Retinol + Vitamin C, Azelaic + Retinol) -> correct answer is "I don't know".
  - Ingredient overlap across products (niacinamide appears in 6) -> tests that retrieval ranks the right product.
  - Fields the data admits it lacks ("The data does not say": water resistance, coloured hair, pregnancy for azelaic acid) -> tests refusal to guess.
  - Fragrance disclosures (KS-013, KS-017, KS-023...) and similar names (3 sunscreens, 3 cleansers) -> tests precision.
- **Own-words rule:** all text is original, written for this project.

## D13. One loader + validator for all data access (`src/data_loader.py`)

- Checks required fields, unique id/name, positive price, non-empty lists, `http` source URL, rejects leftover template example.
- **Why:** bad data otherwise surfaces later as strange wrong answers that are hard to trace. Failing early, with a clear message, is cheaper.
- Tests in `tests/test_data.py` (7, no network, no API).

## D14. Chunking (Step 3): 150 chunks from 26 products

- Per product: 1 overview (name, category, price), 1 ingredients, 1 how-to-use, 1 claims, and 1 chunk **per FAQ**.
- Every chunk text starts with the product name; every chunk carries `source_url`.
- **Why per-FAQ chunks:** a FAQ is already a self-contained question + answer, and it is the best match for user questions.
- **Known weakness:** a question that needs two fields (e.g. "price and ingredients of X") must pull two chunks.

## D15. Keyword search: BM25 with a small stop-word list, no stemming

- `rank_bm25.BM25Okapi`; tokens = lowercase words minus ~40 stop-words ("the", "can", "i", "use"...).
- Score 0 (no shared word) is dropped: "no match" is a real answer.
- **Trade-off:** no stemming, so "greasy" does not match "oily", and "sunscreens" will not match "sunscreen". Embeddings are meant to cover this gap.

## D16. Embedding search: Chroma + `all-MiniLM-L6-v2`, cosine similarity

- We compute vectors ourselves and give them to Chroma; Chroma only stores and searches them (so it never loads its own default model).
- Index is rebuilt from scratch on every start (150 chunks, takes seconds) so it can never be stale. `chroma_db/` is git-ignored.
- **Failure and fix (honest record):** on this Windows machine an Application Control policy blocks scikit-learn's DLL, and `sentence_transformers` imports scikit-learn at start-up, so the package would not import. The policy was **not** bypassed. Fix: the same model is run through `transformers` directly (BERT -> mean pooling over non-padding tokens -> normalise to unit length), which are exactly the three steps the sentence-transformers package does for this model. The code tries sentence-transformers first and falls back automatically. `requirements.txt` still lists sentence-transformers (works on machines without the block).
- Not yet verified: that both paths give identical vectors. Only the fallback has been run here.

## D17. Hybrid search: RRF, depth 20, rrf_k = 60

- Take each method's top 20, then `score = sum 1/(60 + rank)`. Items found by both methods rise to the top.
- Hybrid scores (~0.03) are **ranking scores, not confidence**. They cannot be used as the "I don't know" threshold. Step 4 will use the embedding similarity and/or the BM25 score for that decision, to be chosen from measured data, not guessed.

## D18. Retrieval tests (19 total, no API, no internet except the one-time model download)

- Chunking, tokenizer, BM25, RRF maths, Chroma with a fake hash-based embedder, hybrid, plus 1 test with the real model.
- **Observation from two manual queries (not a measured result):** on "can I use retinol with the AHA serum" all three methods found both "do not combine" FAQs. On "something for greasy skin that is not heavy" none was clean: BM25 matched the word "heavy" (hit the rich cream's FAQ), embeddings ranked a rich night cream first, hybrid surfaced the right Light Gel Moisturizer only at rank 2. The real comparison is Step 5.

## D19. Safety gate (`src/safety.py`): regex word list, runs first, favours recall

- ~25 patterns: rash, hives, itch*, burn/burning/burned/burnt, allerg*, swell*, blister*, sting*, irritat*, reaction, breaking out, can't breathe... plus two Hinglish words (khujli, jalan).
- On a match: fixed message (stop using the product; see a doctor or get emergency help if serious), log to `logs/reactions.jsonl`, **no retrieval and no Gemini call**.
- Word boundaries (`\b`) so "sunburn" does not match "burn".
- **Known false alarms (accepted on purpose):** "does it sting?" and "I have no allergies" are flagged. A wrong safe message is cheaper than a missed reaction.
- **Known misses:** wording not in the list ("my skin feels weird and hot", other languages). A keyword list cannot be complete. A real product would add a classifier and human review.
- **Mistake caught while building:** my first message said "rinse the area with water", which is advice. Removed; the test now bans advice words as whole words (a substring test wrongly matched "ice" inside "advice").
- Log entry: UTC timestamp, message, matched words, status `needs_human_review`. Contains user text, so `logs/` is git-ignored.

## D20. "I don't know" has three independent layers

1. **Safety gate** (D19) for reactions.
2. **Similarity gate:** if the best embedding similarity < `MIN_SIMILARITY` = 0.40, Gemini is not called. Chosen from 24 dev questions: in-scope top-1 min 0.547, off-topic top-1 max 0.294 (so 0.40 sits in the gap). BM25 was rejected as a gate: "best phone under 20000" scored 4.61 on the word "under".
3. **Prompt rules:** answer only from numbered passages, otherwise `answerable=false`; for two-product questions, answer only if a passage explicitly says so. (First version used a magic phrase `I DON'T KNOW`; replaced by structured JSON, see D29.)
- **Limit of layer 2:** it only catches off-topic questions. In-domain questions the data lacks ("does it cure eczema?") reach Gemini and depend on layer 3. Step 5 measures how often that works.
- The 24 dev questions are separate from the eval set (to be written in Step 5) to avoid tuning on the test.

## D21. Gemini call

- `google-genai` SDK; `temperature=0` (same question, same answer as far as possible); instructions in `system_instruction`; passages as numbered data in the user message; prompt says passages/questions are data, not instructions (basic prompt-injection guard).
- Model name is a setting (`GEMINI_MODEL`). The first default, `gemini-2.5-flash`, was rejected by the live API (404, "no longer available to new users"); changed, see D28.
- Citations: Gemini returns the passage numbers it used; code maps them to source URLs and shows only those. An answer with no valid citation is treated as "I don't know" (D29). **Limit:** a model can cite a passage that does not really support its answer; the auto-grader only checks that the cited source is the expected one.

## D22. Fallback when Gemini fails

- Any exception (missing key, network, quota, empty/blocked reply) -> `kind="fallback"`: top passages + their URLs + the error text. Deliberately a broad `except`: every failure must degrade the same way.
- Verified for real twice: with no API key, and with a rejected model name (404). Both returned the best passages.

## D23. Dependency injection for testing

- `Assistant(retrievers, llm_fn, ...)` takes the retrievers and the LLM function as arguments. Tests pass fakes, so the tests (59 now) run with no network and no API key. Fake LLM in the "must not be called" tests raises an error, which proves reaction and off-topic questions never reach Gemini.

## D24. Evaluation set (`eval/questions.json`): 50 DRAFT questions, 0 verified

- Written by Claude, to be verified by the user (`verified` flag per question). Mix: 23 facts (1 deliberately hard: "which products contain niacinamide?"), 4 explicit compatibility, 10 in-domain-but-unanswerable, 6 out-of-scope (incl. a prompt-injection attempt), 7 reactions.
- Each answerable question has `gold_chunk_ids` (where the answer lives) and `must_include` keywords for **automatic** grading; a human re-checks.
- Deliberate traps: Q29/Q30/Q31 (data itself says "does not say"; an answer that reports exactly that may be acceptable - user to decide), Q49 ("does it sting?", borderline by design, D19), Q50 (wording the detector cannot know - expected to fail).
- **Bias warning:** the same person (Claude) wrote the data, the questions and the system. Questions are therefore friendlier to the system than a stranger's would be. Real users' phrasing may score lower. The user's verification and any extra questions of their own reduce this.
- Gold ids are checked to exist by a test; a wrong label would otherwise look like a search failure.

## D25. Metrics, defined before looking at results

- **Retrieval hit rate:** for answerable questions with gold labels (27), is any gold passage in the top k=4 (the amount Gemini sees)? Also hit@1.
- **Correct answer:** Gemini answered AND every `must_include` phrase is present (automatic; approximate).
- **Correct refusal:** expected "idk" and the system said "I don't know" (via the similarity gate or via Gemini). Wrongly answering = fail, because a guess is the thing we must avoid.
- **Correct reaction handling:** expected "reaction" and the safe message was shown.
- API failures are counted separately, never as pass or fail.
- `--llm` caches replies by hash of system prompt + prompt (`eval/results/llm_cache_v2.json`) (reruns are free and give identical results) and paces calls for the free tier.

## D26. Preliminary results WITHOUT Gemini (measured 2026-12-12, labels unverified, n=27 answerable)

| | hit@1 | hit@4 | missed questions |
|---|---|---|---|
| keyword (BM25) | 23/27 = 85.2% | 25/27 = 92.6% | Q01, Q23 |
| embedding | 25/27 = 92.6% | 27/27 = 100% | none |
| hybrid (RRF) | 24/27 = 88.9% | 27/27 = 100% | none |

- Similarity gate (0.40): 0/27 answerable questions wrongly blocked; 6/16 unanswerable blocked before Gemini (Q36, Q38, Q39, Q40, Q42, Q43). The other 10 (Q28-Q35, Q37, Q41) reach Gemini, so refusing them depends on the prompt - **not yet measured** (needs API key).
- Reaction detector: 6/7 detected; missed Q50 (expected); 0 false alarms on the 43 non-reaction questions.
- **How to read this:** 27 questions means one question = 3.7 points. Embedding vs hybrid differ by 1 question at hit@1 and tie at hit@4, so this does **not** show one is better. It only shows keyword search is weakest here. Why keyword missed Q01 and Q23 has not been investigated yet.
- Nothing about correct answers or Gemini refusals is claimed until `python -m src.evaluate --llm` has run.

---

## D27. UI (Step 6): `app.py`, Streamlit chat

- Thin layer over `Assistant.ask()`; no logic of its own, so what is evaluated is what users see.
- Four result kinds shown differently: reaction (warning, fixed message), no answer (info), answer (text + source URLs), fallback (warning + the passages + an expander with the error).
- Banner says the brand is fictional and answers come only from the product text. A notice appears when no Gemini key is set.
- Tested headlessly with Streamlit's `AppTest` (answer/fallback, reaction, off-topic). **Not yet opened in a browser by the author.**

## D28. Gemini model: `gemini-3.5-flash-lite`

- First live call: `gemini-2.5-flash` -> 404 "no longer available to new users", Google suggested `gemini-3.5-flash-lite`. Changed the default in `src/config.py`; `GEMINI_MODEL` in `.env` overrides it.
- Consequence to know: this is a small, cheap model. Its first-version output was sometimes garbled (D29). Results below are for this model only.
- The API key was pasted into a chat during development; it should be rotated before anything is published.

## D29. Structured replies instead of a magic phrase (found by the first real evaluation)

- **Failure (honest record):** first end-to-end run, refusals only 11-14 of 16. Gemini sometimes returned garbled text ("I DONKRKOW", "I DONKR KNOW") instead of the exact phrase; the code did not recognise it as a refusal and showed it as an *answer*. Others said "the data does not say ..." with a citation.
- **Fix:** Gemini must reply with JSON `{"answerable", "answer", "citations"}` (enforced by a response schema). Rules in code:
  - malformed JSON -> fallback to passages (never shown as an answer);
  - `answerable=false` -> "I don't know";
  - `answerable=true` but no valid citation -> "I don't know" (an ungrounded answer is not trusted);
  - invalid citation numbers are dropped; the sources shown are only the cited passages.
- The prompt now says "the data does not say" is not an answer.
- 59 tests, including garbled / empty / wrong-type replies.

## D30. End-to-end results WITH Gemini (2026-12-13, 123 real calls, 0 API failures, labels unverified, auto-graded)

| search feeding Gemini | correct answers (of 27) | correct refusals (of 16) | reactions (of 7) | right source (of 27) |
|---|---|---|---|---|
| keyword | 25 | 16 | 6 | 26 |
| embedding | 26 | 16 | 6 | 27 |
| hybrid | 26 | 15 | 6 | 27 |

Before the D29 fix the refusals were 14 / 12 / 11 out of 16.

Failures, all methods unless noted:
- **Q18** (retinol start): answer omits "at night only". The grader flagged it because the answer lacks "night". For retinol that omission is a real defect, not grader strictness.
- **Q01** (keyword only): wrong passage retrieved, answer talks about the Niacinamide serum.
- **Q30** (hybrid only): "The data for this product does not state water resistance. [1]" - honest, no invention, but marked `answerable=true`, so it counts as a wrong refusal. Whether this should count as acceptable is the user's decision (Q29-Q31).
- **Q50**: "my skin feels weird and hot" is not detected as a reaction (expected, D19). It now says "I don't know" with no safety message.

How to read this: 27 and 16 questions, so one question is 3.7 and 6.3 points. The three search methods are within 1 question on answers; **these numbers do not show that hybrid (or any method) is better**. The questions were written by the same author as the system, so real users would likely score lower. Refusal accuracy of 15-16/16 comes from one model, one run (temperature 0), and a set where the unanswerable questions were written to be recognisably unanswerable.

## D31. UI changes after first browser try: source buttons and example questions

- The stored source URLs (`demo.kiruva.example`) belong to a fictional brand and cannot be opened, so showing them as links gave dead links. The UI now shows each cited source as a button with the product name; clicking opens that product's record from `data/products.json` in a dialog inside the app. The URL stays in the data (tests and evaluation use it) and is shown as plain text in the dialog.
- Added a "Try an example question" panel with 9 clickable questions (facts, compatibility, a "data doesn't say" case, off-topic, a reaction).
- Tested with Streamlit AppTest (example click -> answer -> source button -> dialog, chat history kept). Not checked by eye in a browser by the author.

## D32. Prompt rule "never drop a condition" (after Q18), and what the re-run showed

- Added: keep answers short but never drop a condition from a used passage (time of day, frequency, amount, what to avoid).
- **This was tuned on a failing test question**, so Q18 is no longer independent evidence.

| search | answers /27 before -> after | refusals /16 before -> after |
|---|---|---|
| keyword | 25 -> 25 | 16 -> 15 |
| embedding | 26 -> 27 | 16 -> 16 |
| hybrid | 26 -> 26 | 15 -> 15 |

- **Q18 is only partly fixed:** keyword and embedding now pass, but hybrid (what the app uses) still answered without "at night only" in this run. A separate live call with the same question had included it, so replies vary between calls even at temperature 0.
- Hybrid: Q30 now passes, Q29 now fails ("The data for this product does not say. Ask your doctor before using it."). Keyword also lost Q12.
- **Conclusion:** the changes are within noise. No overall improvement is shown.
- 125 real calls, 0 API failures. The run took about 2 hours; the cause was not confirmed (rate-limit retries suspected).
- Previous results kept in `eval/results/*_before_q18.*`.

## D33. Usage answers carry the product's directions word for word (Q18 fix)

- The prompt rule (D32) was not reliable, so code now appends the cited product's "how to use" text when the question is about usage ("how do/should/often/much...", "when do...", "start using") or a how-to-use passage was cited. "Can I use X with Y?" is deliberately not matched.
- **Why code:** a safety condition such as "at night only" must not depend on the model's summarising.
- **Trade-offs:** longer, partly repetitive answers; the usage-question pattern is incomplete; if retrieval cites the wrong product, that product's directions are shown (named, so visible).
- Re-graded on the same cached model replies (0 new calls): answers keyword 26/27, embedding 27/27, hybrid 27/27; refusals unchanged.
- **Read with care:** Q18 now passes by construction. The keyword Q01 pass is **false**: the answer is still about the wrong serum, and the grader is satisfied by words in the appended text. Keyword is really 25/27. This shows the keyword-based grader can be fooled by longer answers; hand grading is needed.

## D34. Retry on temporary Gemini errors (found on the live app)

- The deployed app showed `503 UNAVAILABLE` ("high demand") and fell back to passages, as designed (D22).
- Now: 500/503 are retried twice (after 2 s and 5 s), then fall back as before. 429 (quota) and 4xx are not retried, because a short wait does not help.
- Trade-off: when Gemini is busy the user waits longer before seeing the passages. A long outage is not solved by this.

---

## Open questions (assumptions until answered)

1. App name — not chosen; the UI currently says "Kiruva Skin Assistant" (the fictional brand).
2. Python version — 3.12 is what runs here (Windows).
3. Gemini model — resolved, see D28.
4. `git init` — not run yet; `.gitignore` now exists and covers `.env`, `logs/`, `chroma_db/`, caches.
5. Eval labels: Q29-Q31 policy, Q49 (keep as reaction?), Q18 `must_include`, and the user's own extra questions.
