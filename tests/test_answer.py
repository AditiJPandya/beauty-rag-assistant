"""Assistant tests. No network, no real model: retrievers and Gemini are fakes."""
import json

import pytest

from src import answer, config
from src.answer import SYSTEM_PROMPT, Assistant, build_prompt, gemini_llm


def passage(n, url=None):
    return {"chunk_id": f"P{n}", "text": f"Passage text {n}",
            "source_url": url or f"https://demo.kiruva.example/products/p{n}"}


class FakeRetriever:
    def __init__(self, results):
        self.results = results

    def search(self, query, k=5):
        return self.results[:k]


def make(llm, best_similarity=0.8, tmp_path=None, passages=None):
    passages = passages or [passage(1), passage(2), passage(3)]
    retrievers = {
        "hybrid": FakeRetriever(passages),
        "embedding": FakeRetriever([dict(passage(1), score=best_similarity)]),
    }
    return Assistant(retrievers, llm_fn=llm, min_similarity=0.4,
                     reaction_log=(tmp_path / "r.jsonl") if tmp_path else None)


def reply(answerable=True, answer="ok", citations=(1,)):
    return json.dumps({"answerable": answerable, "answer": answer, "citations": list(citations)})


def must_not_call(prompt):
    raise AssertionError("Gemini must not be called here")


# ---- feature 3: reactions ----
def test_reaction_skips_everything_and_is_logged(tmp_path):
    a = make(must_not_call, tmp_path=tmp_path)
    r = a.ask("I got a rash from the retinol serum")
    assert r["kind"] == "reaction"
    assert "doctor" in r["text"].lower()
    assert r["passages"] == [] and r["sources"] == []
    assert "rash" in (tmp_path / "r.jsonl").read_text(encoding="utf-8")


# ---- feature 2: I don't know ----
def test_off_topic_question_never_reaches_gemini(tmp_path):
    r = make(must_not_call, best_similarity=0.1, tmp_path=tmp_path).ask("capital of France?")
    assert r["kind"] == "no_answer" and "don't know" in r["text"].lower()


def test_gemini_refusal_becomes_no_answer(tmp_path):
    r = make(lambda p: reply(False, "", []), tmp_path=tmp_path).ask("can I use retinol with vitamin C?")
    assert r["kind"] == "no_answer"
    assert r["sources"] == []


def test_answerable_true_but_no_valid_citation_is_not_trusted(tmp_path):
    for cites in ([], [9]):
        r = make(lambda p: reply(True, "Yes, safe.", cites), tmp_path=tmp_path).ask("is it ok?")
        assert r["kind"] == "no_answer"


@pytest.mark.parametrize("raw", ["I DONKRKOW", "", "{}", "[1]", '{"answerable": "yes", "answer": "a", "citations": []}'])
def test_malformed_reply_falls_back_to_passages(raw, tmp_path):
    r = make(lambda p: raw, tmp_path=tmp_path).ask("how to use?")
    assert r["kind"] == "fallback" and len(r["passages"]) == 3


def test_prompt_forbids_guessing_on_product_combinations():
    s = SYSTEM_PROMPT.lower()
    assert "together" in s and "explicitly" in s and "never guess" in s


# ---- feature 1: answer with source ----
def test_answer_shows_only_cited_sources(tmp_path):
    r = make(lambda p: reply(True, "Use 3-4 drops in the morning.", [2]), tmp_path=tmp_path).ask("how to use?")
    assert r["kind"] == "answer"
    assert r["sources"] == ["https://demo.kiruva.example/products/p2"]
    assert r["text"].endswith("[2]")


def test_invalid_citation_numbers_are_dropped(tmp_path):
    r = make(lambda p: reply(True, "Yes.", [1, 9]), tmp_path=tmp_path).ask("is it ok?")
    assert r["sources"] == ["https://demo.kiruva.example/products/p1"]


def test_prompt_contains_numbered_passages_and_question():
    p = build_prompt("how to use?", [passage(1), passage(2)])
    assert "[1] Passage text 1" in p and "[2] Passage text 2" in p and "how to use?" in p


# ---- feature 4: Gemini failure ----
def test_gemini_error_shows_top_passages(tmp_path):
    def boom(prompt):
        raise ConnectionError("network down")
    r = make(boom, tmp_path=tmp_path).ask("how to use the serum?")
    assert r["kind"] == "fallback"
    assert len(r["passages"]) == 3 and len(r["sources"]) == 3
    assert "ConnectionError" in r["error"]


def test_missing_api_key_raises_so_fallback_triggers(monkeypatch):
    monkeypatch.setattr(config, "GEMINI_API_KEY", "")
    with pytest.raises(RuntimeError):
        gemini_llm("hi")


# ---- usage answers carry the product's directions word for word ----
DIRECTIONS = {"X": {"text": "Night Serum - how to use: Use at night only."}}


def usage_bot(field, tmp_path):
    p = dict(passage(1), product_id="X", field=field)
    retrievers = {"hybrid": FakeRetriever([p]),
                  "embedding": FakeRetriever([dict(p, score=0.8)])}
    return Assistant(retrievers, llm_fn=lambda _: reply(True, "Start twice a week."),
                     min_similarity=0.4, reaction_log=tmp_path / "r.jsonl",
                     directions=DIRECTIONS)


@pytest.mark.parametrize("question,field", [
    ("How should I start using the serum?", "faq"),
    ("Is it for the evening?", "how to use"),
])
def test_usage_answer_includes_full_directions(question, field, tmp_path):
    assert "Use at night only." in usage_bot(field, tmp_path).ask(question)["text"]


def test_compatibility_answer_gets_no_directions(tmp_path):
    r = usage_bot("faq", tmp_path).ask("Can I use it with the AHA serum?")
    assert "Full directions" not in r["text"]


# ---- retry on temporary Gemini errors ----
class ApiError(Exception):
    def __init__(self, code):
        self.code = code


def failing(codes):
    calls = []
    def call():
        calls.append(1)
        if len(calls) <= len(codes):
            raise ApiError(codes[len(calls) - 1])
        return "ok"
    return call, calls


def test_busy_server_is_retried():
    call, calls = failing([503, 503])
    assert answer.with_retry(call, delays=(0, 0)) == "ok" and len(calls) == 3


@pytest.mark.parametrize("codes,n_calls", [([503, 503, 503], 3), ([429], 1), ([400], 1)])
def test_retry_gives_up(codes, n_calls):
    call, calls = failing(codes)
    with pytest.raises(ApiError):
        answer.with_retry(call, delays=(0, 0))
    assert len(calls) == n_calls
