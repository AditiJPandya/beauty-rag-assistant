"""Evaluation: compare keyword / embedding / hybrid search.

    python -m src.evaluate          # no API: retrieval hit rate, similarity gate, reaction detector
    python -m src.evaluate --llm    # also end-to-end with Gemini (needs GEMINI_API_KEY)

Everything printed is computed from eval/questions.json. Nothing is typed in by hand.
"""
import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

from src import config
from src.answer import SYSTEM_PROMPT, Assistant, gemini_llm
from src.chunking import make_chunks
from src.data_loader import load_products
from src.retrieval import build_retrievers
from src.safety import detect_reaction

ROOT = Path(__file__).resolve().parent.parent
QUESTIONS = ROOT / "eval" / "questions.json"
RESULTS = ROOT / "eval" / "results"
METHODS = ["keyword", "embedding", "hybrid"]


def load_questions(path=QUESTIONS):
    data = json.load(open(path, encoding="utf-8"))
    return data["questions"]


def check_gold_ids(questions, chunks):
    """Every gold chunk id must exist; otherwise the labels are wrong, not the search."""
    known = {c["chunk_id"] for c in chunks}
    bad = [(q["id"], g) for q in questions for g in q["gold_chunk_ids"] if g not in known]
    if bad:
        raise ValueError(f"gold_chunk_ids that do not exist: {bad}")


def pct(n, d):
    return f"{n}/{d} = {100 * n / d:.1f}%" if d else "n/a"


# ---------- 1. retrieval hit rate (no API) ----------
def retrieval_eval(retrievers, questions, k):
    qs = [q for q in questions if q["expected_behavior"] == "answer" and q["gold_chunk_ids"]]
    out = {}
    for m in METHODS:
        hit1 = hitk = 0
        misses = []
        for q in qs:
            ids = [h["chunk_id"] for h in retrievers[m].search(q["question"], k)]
            gold = set(q["gold_chunk_ids"])
            hit1 += bool(ids[:1] and ids[0] in gold)
            ok = bool(gold & set(ids))
            hitk += ok
            if not ok:
                misses.append(q["id"])
        out[m] = {"n": len(qs), "hit@1": hit1, f"hit@{k}": hitk, "misses": misses}
    return out


# ---------- 2. similarity gate (no API) ----------
def gate_eval(retrievers, questions):
    rows = {"wrongly_blocked_answerable": [], "blocked_unanswerable": [], "passed_unanswerable": []}
    n_ans = n_idk = 0
    for q in questions:
        if q["expected_behavior"] == "reaction":
            continue
        best = retrievers["embedding"].search(q["question"], 1)[0]["score"]
        blocked = best < config.MIN_SIMILARITY
        if q["expected_behavior"] == "answer":
            n_ans += 1
            if blocked:
                rows["wrongly_blocked_answerable"].append((q["id"], round(best, 3)))
        else:
            n_idk += 1
            (rows["blocked_unanswerable"] if blocked else rows["passed_unanswerable"]).append(
                (q["id"], round(best, 3)))
    rows.update(n_answerable=n_ans, n_unanswerable=n_idk)
    return rows


# ---------- 3. reaction detector (no API) ----------
def reaction_eval(questions):
    should = [q for q in questions if q["expected_behavior"] == "reaction"]
    detected = [q["id"] for q in should if detect_reaction(q["question"])]
    missed = [q["id"] for q in should if not detect_reaction(q["question"])]
    false_pos = [q["id"] for q in questions
                 if q["expected_behavior"] != "reaction" and detect_reaction(q["question"])]
    return {"n_reaction": len(should), "detected": detected, "missed": missed,
            "false_alarms_on_non_reaction": false_pos}


# ---------- 4. end-to-end with Gemini ----------
class CachedLLM:
    """Cache replies by prompt hash so re-running costs nothing, and pace real calls."""

    def __init__(self, path, pause=7.0, retries=2):
        self.path, self.pause, self.retries = Path(path), pause, retries
        self.cache = json.load(open(path, encoding="utf-8")) if self.path.exists() else {}
        self.calls = 0

    def __call__(self, prompt):
        key = hashlib.sha256((SYSTEM_PROMPT + "\n###\n" + prompt).encode()).hexdigest()
        if key in self.cache:
            return self.cache[key]
        last = None
        for attempt in range(self.retries + 1):
            try:
                time.sleep(self.pause)
                self.calls += 1
                text = gemini_llm(prompt)
                self.cache[key] = text
                self.path.write_text(json.dumps(self.cache, indent=1), encoding="utf-8")
                return text
            except Exception as exc:
                last = exc
                time.sleep(20 * (attempt + 1))
        raise last


def grade(q, result, chunk_url):
    kind, exp = result["kind"], q["expected_behavior"]
    if kind == "fallback":
        return "api_failure"
    if exp == "reaction":
        return "pass" if kind == "reaction" else "fail"
    if exp == "idk":
        return "pass" if kind == "no_answer" else "fail"
    text = result["text"].lower()
    ok = kind == "answer" and all(w in text for w in q["must_include"])
    return "pass" if ok else "fail"


def e2e_eval(chunks, retrievers, questions, llm):
    chunk_url = {c["chunk_id"]: c["source_url"] for c in chunks}
    log = RESULTS / "eval_reaction_log.jsonl"
    log.unlink(missing_ok=True)
    rows = []
    for m in METHODS:
        bot = Assistant(retrievers, llm_fn=llm, context=m, reaction_log=log)
        for q in questions:
            r = bot.ask(q["question"])
            g = grade(q, r, chunk_url)
            gold_urls = {chunk_url[x] for x in q["gold_chunk_ids"]}
            src_ok = (bool(set(r["sources"]) & gold_urls)
                      if q["expected_behavior"] == "answer" and r["kind"] == "answer" else "")
            rows.append({"method": m, "id": q["id"], "category": q["category"],
                         "expected": q["expected_behavior"], "got": r["kind"], "auto_grade": g,
                         "source_ok": src_ok, "answer": r["text"].replace("\n", " "),
                         "sources": " | ".join(r["sources"]), "human_grade": ""})
    return rows


def summarize_e2e(rows):
    out = {}
    for m in METHODS:
        mine = [r for r in rows if r["method"] == m]
        def count(exp):
            sel = [r for r in mine if r["expected"] == exp]
            ok = sum(r["auto_grade"] == "pass" for r in sel)
            api = sum(r["auto_grade"] == "api_failure" for r in sel)
            return {"pass": ok, "total": len(sel), "api_failures": api}
        ans = [r for r in mine if r["expected"] == "answer" and r["got"] == "answer"]
        out[m] = {"correct_answers": count("answer"), "correct_refusals": count("idk"),
                  "correct_reaction_handling": count("reaction"),
                  "answers_with_correct_source": {"ok": sum(r["source_ok"] is True for r in ans),
                                                  "of": len(ans)}}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", action="store_true", help="also run end-to-end with Gemini")
    ap.add_argument("--k", type=int, default=config.TOP_K)
    args = ap.parse_args()

    questions = load_questions()
    chunks = make_chunks(load_products())
    check_gold_ids(questions, chunks)
    verified = sum(q["verified"] for q in questions)
    print(f"{len(questions)} questions, {verified} human-verified. "
          f"{'LABELS NOT VERIFIED - treat numbers as preliminary.' if verified < len(questions) else ''}\n")
    retrievers = build_retrievers(chunks)
    RESULTS.mkdir(parents=True, exist_ok=True)

    ret = retrieval_eval(retrievers, questions, args.k)
    print(f"RETRIEVAL HIT RATE (is a gold passage in the top {args.k}?)")
    for m in METHODS:
        r = ret[m]
        print(f"  {m:<10} hit@1 {pct(r['hit@1'], r['n']):<16} hit@{args.k} {pct(r[f'hit@{args.k}'], r['n']):<16} misses: {r['misses']}")

    gate = gate_eval(retrievers, questions)
    print(f"\nSIMILARITY GATE (threshold {config.MIN_SIMILARITY})")
    print(f"  answerable questions wrongly blocked: {pct(len(gate['wrongly_blocked_answerable']), gate['n_answerable'])} {gate['wrongly_blocked_answerable']}")
    print(f"  unanswerable blocked before Gemini:   {pct(len(gate['blocked_unanswerable']), gate['n_unanswerable'])}")
    print(f"  unanswerable that reach Gemini:       {[x[0] for x in gate['passed_unanswerable']]}")

    rx = reaction_eval(questions)
    print("\nREACTION DETECTOR")
    print(f"  detected {pct(len(rx['detected']), rx['n_reaction'])}; missed {rx['missed']}; "
          f"false alarms on non-reaction questions: {rx['false_alarms_on_non_reaction']}")

    report = {"verified_questions": verified, "n_questions": len(questions), "k": args.k,
              "retrieval": ret, "gate": gate, "reaction": rx}

    if args.llm:
        llm = CachedLLM(RESULTS / "llm_cache_v2.json")
        rows = e2e_eval(chunks, retrievers, questions, llm)
        summ = summarize_e2e(rows)
        report["end_to_end"] = summ
        report["real_gemini_calls"] = llm.calls
        with open(RESULTS / "end_to_end.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"\nEND-TO-END (auto-graded, {llm.calls} real Gemini calls this run)")
        for m in METHODS:
            s = summ[m]
            print(f"  {m:<10} answers {s['correct_answers']['pass']}/{s['correct_answers']['total']}  "
                  f"refusals {s['correct_refusals']['pass']}/{s['correct_refusals']['total']}  "
                  f"reactions {s['correct_reaction_handling']['pass']}/{s['correct_reaction_handling']['total']}  "
                  f"correct source {s['answers_with_correct_source']['ok']}/{s['answers_with_correct_source']['of']}  "
                  f"api failures {sum(v['api_failures'] for k, v in s.items() if isinstance(v, dict) and 'api_failures' in v)}")
        print(f"  per-question rows for hand grading: {RESULTS / 'end_to_end.csv'}")

    out = RESULTS / ("report_llm.json" if args.llm else "report_no_llm.json")
    out.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
