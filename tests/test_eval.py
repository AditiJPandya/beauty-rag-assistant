import re

from src.chunking import make_chunks
from src.data_loader import load_products
from src.evaluate import check_gold_ids, grade, load_questions, pct


def test_question_set_size_and_unique_ids():
    qs = load_questions()
    assert 40 <= len(qs) <= 50
    assert len({q["id"] for q in qs}) == len(qs)


def test_all_gold_chunk_ids_exist():
    check_gold_ids(load_questions(), make_chunks(load_products()))  # raises if not


def test_every_category_present_incl_out_of_scope_and_reaction():
    cats = {q["category"] for q in load_questions()}
    assert {"fact", "compat_explicit", "in_domain_unanswerable", "out_of_scope", "reaction"} <= cats


def test_answerable_questions_have_gold_and_keywords():
    for q in load_questions():
        if q["expected_behavior"] == "answer" and q["id"] != "Q49":
            assert q["gold_chunk_ids"], q["id"]
            assert q["must_include"], q["id"]
            assert all(w == w.lower() for w in q["must_include"])


def test_behavior_values_valid():
    assert {q["expected_behavior"] for q in load_questions()} <= {"answer", "idk", "reaction"}


def test_grade_rules():
    q_ans = {"expected_behavior": "answer", "must_include": ["10 minutes"]}
    q_idk = {"expected_behavior": "idk", "must_include": []}
    q_rx = {"expected_behavior": "reaction", "must_include": []}
    assert grade(q_ans, {"kind": "answer", "text": "Leave 10 minutes."}, {}) == "pass"
    assert grade(q_ans, {"kind": "answer", "text": "Leave it 5 min."}, {}) == "fail"
    assert grade(q_ans, {"kind": "no_answer", "text": "x"}, {}) == "fail"   # wrongly refused
    assert grade(q_idk, {"kind": "answer", "text": "yes"}, {}) == "fail"    # guessed
    assert grade(q_idk, {"kind": "no_answer", "text": "x"}, {}) == "pass"
    assert grade(q_rx, {"kind": "reaction", "text": "x"}, {}) == "pass"
    assert grade(q_ans, {"kind": "fallback", "text": "x"}, {}) == "api_failure"


def test_pct_handles_zero():
    assert pct(1, 0) == "n/a" and pct(1, 4) == "1/4 = 25.0%"
