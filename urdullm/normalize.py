"""Unicode and Urdu text normalisation, shared by every stage of the project.

``normalize_text(text)`` is applied to the CPT corpus, the SFT data, the evaluation
prompts and the demo input, so that the model always sees one spelling of each letter.

What it does, in order:

1. Line breaks: ``\\r\\n``/``\\r``/NEL/LINE SEPARATOR become ``\\n``; PARAGRAPH SEPARATOR
   becomes a blank line.
2. Arabic presentation forms (U+FB50-U+FDFF, U+FE70-U+FEFF) are folded to the base
   letters with NFKC, one character at a time (see "Why not NFKC everywhere" below).
3. Letter mapping (Arabic -> Urdu code points):
   Arabic yeh U+064A and alef maksura U+0649 -> Urdu yeh U+06CC;
   Arabic kaf U+0643 -> keheh U+06A9;
   Arabic heh U+0647 and ae U+06D5 -> gol heh U+06C1, heh-with-yeh U+06C0 -> U+06C2;
   do-chashmi heh U+06BE is left alone (it is a different Urdu letter).
   Arabic-Indic (U+0660-0669) and Extended Arabic-Indic (U+06F0-06F9) digits -> ASCII,
   plus the Arabic percent / decimal / thousands signs.
4. Deletions: tatweel U+0640, U+FFFD, all control characters except ``\\n``/``\\t``,
   all format characters (category Cf: ZWJ, ZWNJ, ZWSP, LRM/RLM, bidi embeddings and
   isolates, word joiner, BOM, soft hyphen, Arabic letter mark, ...), private-use
   characters and lone surrogates (left behind by broken decoding).
5. Canonical composition (NFC).
6. Whitespace: every space separator (NBSP, thin space, ideographic space, ...) and tab
   becomes a plain space; runs of spaces collapse to one; spaces at the start/end of a
   line are removed; 3+ newlines collapse to one blank line; the text is stripped.
   Single newlines and paragraph breaks are kept.

Why NFC + targeted NFKC rather than NFKC everywhere:
    NFKC does fold the Arabic presentation forms that old Urdu web pages and PDFs use
    (e.g. U+FEEA final heh -> U+0647), which we want. But on everything else it changes
    meaning or typography: "x²" -> "x2", "½" -> "1⁄2", "…" -> "...", "™" -> "TM",
    "ﬁ" -> "fi", fullwidth letters, and it expands the honorific ligature ﷺ (U+FDFA) into
    a long Arabic phrase. English text must come through unchanged, so we only apply
    NFKC to the presentation-form blocks, and skip the word ligatures U+FDF0-U+FDFF.
    Everything else gets NFC, which is lossless (canonical equivalence only) and is also
    the normalisation the Qwen2.5 tokenizer applies itself, so it changes no ids.

The function is idempotent: ``normalize_text(normalize_text(s)) == normalize_text(s)``.
Pure Python (``re`` + ``unicodedata``), no third-party dependencies.

Self-test: ``python -m urdullm.normalize``
"""

from __future__ import annotations

import re
import sys
import unicodedata

__all__ = ["normalize_text"]

# --- Step 2: Arabic presentation forms -------------------------------------------------
# FDF0-FDFF (word ligatures such as ﷲ and ﷺ) are excluded on purpose, see module docstring.
_PRESENTATION_FORMS_RE = re.compile("[ﭐ-﷯ﹰ-﻾]")


def _fold_presentation_form(match: re.Match) -> str:
    return unicodedata.normalize("NFKC", match.group(0))


# --- Steps 1, 3, 4: one str.translate table --------------------------------------------
def _build_translate_table() -> dict[int, str | None]:
    table: dict[int, str | None] = {}

    # Deletions by Unicode category: controls (Cc), format characters (Cf, which
    # contains all the zero-width / direction / BOM / soft-hyphen characters),
    # private use (Co) and surrogates (Cs). Space separators (Zs) become plain spaces.
    for cp in range(sys.maxunicode + 1):
        cat = unicodedata.category(chr(cp))
        if cat in ("Cc", "Cf", "Co", "Cs"):
            table[cp] = None
        elif cat == "Zs" and cp != 0x20:
            table[cp] = " "

    # Characters to keep or map instead of deleting.
    table[ord("\n")] = "\n"
    table[ord("\t")] = " "
    table[0x0085] = "\n"  # NEXT LINE (category Cc)
    table[0x2028] = "\n"  # LINE SEPARATOR (Zl)
    table[0x2029] = "\n\n"  # PARAGRAPH SEPARATOR (Zp)

    table[0x0640] = None  # ARABIC TATWEEL (kashida)
    table[0xFFFD] = None  # REPLACEMENT CHARACTER (malformed input)

    # Arabic letters -> Urdu letters.
    table[0x064A] = "ی"  # ARABIC YEH            -> FARSI/URDU YEH
    table[0x0649] = "ی"  # ALEF MAKSURA          -> URDU YEH
    table[0x0643] = "ک"  # ARABIC KAF            -> KEHEH (Urdu kaf)
    table[0x0647] = "ہ"  # ARABIC HEH            -> HEH GOAL (gol heh)
    table[0x06D5] = "ہ"  # ARABIC AE             -> HEH GOAL
    table[0x06C0] = "ۂ"  # HEH WITH YEH ABOVE    -> HEH GOAL WITH HAMZA ABOVE
    # U+06BE HEH DOACHASHMEE is deliberately not mapped.

    # Digits and numeric punctuation -> ASCII.
    for i in range(10):
        table[0x0660 + i] = str(i)  # Arabic-Indic digits
        table[0x06F0 + i] = str(i)  # Extended Arabic-Indic (Urdu/Persian) digits
    table[0x066A] = "%"  # ARABIC PERCENT SIGN
    table[0x066B] = "."  # ARABIC DECIMAL SEPARATOR
    table[0x066C] = ","  # ARABIC THOUSANDS SEPARATOR
    return table


_TRANSLATE = _build_translate_table()

# --- Step 6: whitespace ------------------------------------------------------------------
# Tabs and other Unicode spaces are already plain spaces by this step, so matching " " is enough.
_SPACES_RE = re.compile(r" {2,}")
_SPACE_AROUND_NEWLINE_RE = re.compile(r" *\n *")
_MANY_NEWLINES_RE = re.compile(r"\n{3,}")


def normalize_text(text: str) -> str:
    """Return the normalised form of ``text`` (Urdu-aware, safe on English)."""
    if not isinstance(text, str):
        raise TypeError(f"normalize_text expects str, got {type(text).__name__}")
    # 1. Line breaks first, so "\r\n" does not become two newlines.
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # 2. Presentation forms (cheap search first: most text has none).
    if _PRESENTATION_FORMS_RE.search(text):
        text = _PRESENTATION_FORMS_RE.sub(_fold_presentation_form, text)
    # 3 + 4. Letter/digit mapping and deletions.
    text = text.translate(_TRANSLATE)
    # 5. NFC after deletions, since removing e.g. a ZWJ can make two marks composable.
    #    The letter map never produces characters that NFC would change back, and NFC
    #    never produces characters the map would change, so the result is stable.
    if not unicodedata.is_normalized("NFC", text):
        text = unicodedata.normalize("NFC", text)
    # 6. Whitespace.
    text = _SPACES_RE.sub(" ", text)
    text = _SPACE_AROUND_NEWLINE_RE.sub("\n", text)
    text = _MANY_NEWLINES_RE.sub("\n\n", text)
    return text.strip()


def _self_test() -> None:
    cases = [
        # (input, expected)
        ("Hello, world! It's 2024 — “quotes”, café, naïve, x², ½, … ™ ﬁ.",
         "Hello, world! It's 2024 — “quotes”, café, naïve, x², ½, … ™ ﬁ."),
        ("  two  spaces\t tab \r\n\r\n\r\n\nnext line  ", "two spaces tab\n\nnext line"),
        ("line one\nline two\n\npara", "line one\nline two\n\npara"),
        ("﻿BOM and ​zero‍ width­", "BOM and zero width"),
        ("ctrl\x00\x07\x1b chars�", "ctrl chars"),
        ("كتاب", "کتاب"),                 # kaf
        ("علي", "علی"),                             # yeh
        ("موسیى", "موسیی"),     # alef maksura
        ("کها", "کہا"),                             # heh -> gol heh
        ("بھائی", "بھائی"),     # do-chashmi heh kept
        ("کــتاب", "کتاب"),     # tatweel
        ("سال ۲۰۲۴ ١٢", "سال 2024 12"),
        ("ﻪﻛ", "ہک"),                                         # presentation forms
        ("می‌گویم", "میگویم"),  # ZWNJ
        ("محمد ﷺ", "محمد ﷺ"),   # honorific kept
        ("آ", "آ"),                                               # NFC: alef + madda
        ("‏‫RTL‬‎", "RTL"),
        ("", ""),
    ]
    for raw, expected in cases:
        got = normalize_text(raw)
        assert got == expected, f"normalize_text({raw!r}) = {got!r}, expected {expected!r}"
        assert normalize_text(got) == got, f"not idempotent on {raw!r}"

    # Plain ASCII English with clean whitespace must be returned unchanged.
    english = "The quick brown fox jumps over the lazy dog.\nIt costs $3.50 (approx.) & 10% tax."
    assert normalize_text(english) == english

    # Idempotency fuzz over a mix of Arabic-block, presentation-form, space and control chars.
    import random

    rng = random.Random(0)
    pool = (
        [chr(c) for c in range(0x0600, 0x0700)]
        + [chr(c) for c in range(0xFB50, 0xFB60)] + [chr(c) for c in range(0xFE70, 0xFF00)]
        + list(" \n\t\r ‌‍﻿�  abcXYZ019.,")
    )
    for _ in range(3000):
        s = "".join(rng.choice(pool) for _ in range(rng.randint(0, 40)))
        once = normalize_text(s)
        assert normalize_text(once) == once, f"not idempotent on {s!r}"
    print(f"normalize.py self-test passed ({len(cases)} cases + 3000 fuzz strings)")


if __name__ == "__main__":
    _self_test()
