"""Character vocabulary and text <-> index conversion.

index 0      -> <blank>  (CTC blank)
index 1      -> ' '      (space)
index 2      -> '        (apostrophe)
index 3..28  -> A-Z
"""
import re

BLANK_IDX = 0
VOCAB = ["<blank>", " ", "'"] + [chr(c) for c in range(ord("A"), ord("Z") + 1)]
NUM_CLASSES = len(VOCAB)  # 29

CHAR2IDX = {c: i for i, c in enumerate(VOCAB)}
IDX2CHAR = {i: c for i, c in enumerate(VOCAB)}
IDX2CHAR[BLANK_IDX] = ""

_INVALID = re.compile(r"[^A-Z' ]")


def normalize_text(text: str) -> str:
    """Upper-case, drop characters outside the vocabulary, collapse spaces."""
    text = _INVALID.sub(" ", text.upper())
    return " ".join(text.split())


def encode(text: str) -> list:
    return [CHAR2IDX[c] for c in normalize_text(text)]


def decode(indices) -> str:
    return "".join(IDX2CHAR[int(i)] for i in indices if int(i) != BLANK_IDX)
