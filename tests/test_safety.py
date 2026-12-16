import json
import re

import pytest

from src.safety import REACTION_MESSAGE, detect_reaction, log_reaction


@pytest.mark.parametrize("msg", [
    "I got a rash after using the retinol serum",
    "my face is burning",
    "It burned my skin",
    "I think I'm allergic to this cream",
    "my eyes are swollen after the eye cream",
    "I have hives all over my neck",
    "the serum is making my skin itchy",
    "BURNING sensation!!",
    "i had a reaction to the sunscreen",
    "mere face pe khujli ho rahi hai",
])
def test_reactions_are_detected(msg):
    assert detect_reaction(msg)


@pytest.mark.parametrize("msg", [
    "How do I use the vitamin C serum?",
    "Does the sunscreen help prevent sunburn?",   # 'sunburn' must not match 'burn'
    "What is the price of the night cream?",
    "Which products contain niacinamide?",
    "",
])
def test_normal_questions_are_not_flagged(msg):
    assert detect_reaction(msg) == []


def test_known_false_alarm_is_documented_behaviour():
    # We accept this on purpose: better a safe message than a missed reaction.
    assert detect_reaction("Does the niacinamide serum sting?")


def test_reaction_message_says_stop_and_see_doctor_and_gives_no_remedy():
    m = REACTION_MESSAGE.lower()
    assert "stop using" in m and "doctor" in m
    for advice in ("apply", "aloe", "cream", "ointment", "antihistamine", "hydrocortisone",
                   "rinse", "wash", "water", "ice", "compress"):
        assert not re.search(rf"\b{advice}\b", m)  # whole words: "advice" must not match "ice"


def test_log_writes_one_json_line_per_call(tmp_path):
    path = tmp_path / "logs" / "r.jsonl"
    log_reaction("rash on my cheek", ["rash"], path)
    log_reaction("burning", ["burning"], path)
    lines = path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2
    first = json.loads(lines[0])
    assert first["message"] == "rash on my cheek"
    assert first["status"] == "needs_human_review"
    assert "timestamp" in first
