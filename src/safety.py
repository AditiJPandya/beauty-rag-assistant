"""Reaction gate. Plain code, no AI, runs BEFORE anything else.

If a message sounds like a skin reaction, the assistant gives a fixed message
(no advice, no retrieval, no model) and writes the message to a log for a human.

Design choice: favour recall. A false alarm shows a safe message; a miss could
mean an AI answering a person who is having a reaction. Known false alarms:
"does it sting?" (a pre-purchase question) and "I have no allergies" are both
flagged.
"""
import json
import re
from datetime import datetime, timezone
from pathlib import Path

# \b = word boundary, so "burn" matches "burning" but not "sunburn".
REACTION_PATTERNS = [
    r"\brash(es)?\b", r"\bhives?\b", r"\bitch\w*", r"\bburn(s|ing|ed|t)?\b",
    r"\ballerg\w*", r"\bswell\w*", r"\bswollen\b", r"\bblister\w*",
    r"\bsting(s|ing)?\b", r"\birritat\w*", r"\binflam\w*", r"\bbreaking out\b",
    r"\bbroke out\b", r"\bpain(ful)?\b", r"\bbleed\w*", r"\breaction\b",
    r"\bswelling\b", r"\bpeeling off\b", r"\banaphyla\w*", r"\bcan'?t breathe\b",
    r"\bdifficulty breathing\b", r"\bshort(ness)? of breath\b",
    # a few common Hinglish words, since the brand audience is Indian
    r"\bkhujli\b", r"\bjalan\b",
]
_REACTION_RE = re.compile("|".join(REACTION_PATTERNS), re.IGNORECASE)

REACTION_MESSAGE = (
    "I'm sorry you're dealing with this. I can't give advice about skin reactions.\n\n"
    "- Please stop using the product.\n"
    "- If it is serious (severe pain, spreading redness, swelling of the face, lips or "
    "throat, blisters, or trouble breathing), see a doctor or get emergency help right away.\n"
    "- Your message has been passed to our team for follow-up."
)


def detect_reaction(text):
    """Return the list of matched words (empty list = no reaction detected)."""
    return [m.group(0).lower() for m in _REACTION_RE.finditer(text or "")]


def log_reaction(message, matched, path):
    """Append one JSON line for a human to review. Returns the entry."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "message": message,
        "matched": matched,
        "status": "needs_human_review",
    }
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    return entry
