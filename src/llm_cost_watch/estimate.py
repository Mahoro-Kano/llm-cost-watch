"""Zero-dependency heuristic token estimator for English/code and CJK text."""
from __future__ import annotations

import math
import unicodedata


def _is_cjk(ch: str) -> bool:
    cp = ord(ch)
    return (
        0x4E00 <= cp <= 0x9FFF  # CJK Unified Ideographs
        or 0x3400 <= cp <= 0x4DBF  # Extension A
        or 0x20000 <= cp <= 0x2FA1F  # Extensions B-F, compatibility
        or 0xF900 <= cp <= 0xFAFF  # Compatibility ideographs
        or 0x3040 <= cp <= 0x30FF  # Hiragana, Katakana
        or 0x31F0 <= cp <= 0x31FF
        or 0xAC00 <= cp <= 0xD7AF  # Hangul syllables
        or 0x1100 <= cp <= 0x11FF
    )


def estimate_tokens(text: str) -> int:
    """Estimate the number of tokens in *text*.

    Heuristic (close to GPT-style BPE tokenizers on typical text):

    * ASCII letters: a word is roughly one token per 4 characters (min 1),
      plus the leading space is usually merged into the word.
    * Digits: about one token per 3 digits.
    * ASCII punctuation / symbols: about one token each; runs of whitespace
      and newlines count as roughly one token per 2 characters.
    * CJK characters: about 1 token each (some tokenizers use 0.6-1.5).
    * Other non-ASCII letters (accented Latin, Cyrillic, Arabic, ...): about
      one token per 2 characters.
    * Emoji and other symbols: about 2 tokens each.
    """
    if not text:
        return 0
    total = 0.0
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch.isascii() and ch.isalpha():
            j = i
            while j < n and text[j].isascii() and text[j].isalpha():
                j += 1
            total += max(1, math.ceil((j - i) / 4.0))
            i = j
        elif ch.isascii() and ch.isdigit():
            j = i
            while j < n and text[j].isascii() and text[j].isdigit():
                j += 1
            total += max(1, math.ceil((j - i) / 3.0))
            i = j
        elif ch == " ":
            # A single space before a word is merged with it; count longer runs.
            j = i
            while j < n and text[j] == " ":
                j += 1
            run = j - i
            if run > 1:
                total += math.ceil((run - 1) / 2.0) if j < n else math.ceil(run / 2.0)
            elif j >= n:
                total += 1
            i = j
        elif ch in "\n\r\t":
            j = i
            while j < n and text[j] in "\n\r\t ":
                j += 1
            total += max(1, math.ceil((j - i) / 2.0))
            i = j
        elif ch.isascii():
            total += 1
            i += 1
        elif _is_cjk(ch):
            total += 1.0
            i += 1
        else:
            cat = unicodedata.category(ch)
            if cat.startswith("L"):
                total += 0.5
            elif cat.startswith("M"):
                total += 0.0
            elif cat.startswith("N"):
                total += 0.5
            elif cat.startswith("Z"):
                total += 0.5
            elif 0x3000 <= ord(ch) <= 0x303F or 0xFF00 <= ord(ch) <= 0xFFEF:
                total += 1.0  # CJK punctuation / full-width forms
            elif cat.startswith("S") or ord(ch) > 0xFFFF:
                total += 2.0
            else:
                total += 1.0
            i += 1
    return max(1, int(math.ceil(total - 1e-9)))
