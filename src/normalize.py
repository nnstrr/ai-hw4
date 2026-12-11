"""Canonical answer extraction and normalization for Ukrainian grade-5 math problems."""

from __future__ import annotations

import csv
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from pathlib import Path
import re

PROJECT_ROOT = Path(__file__).resolve().parent.parent

_SPACE_CHARS = "\u00a0\u202f\u2009"
_FRAC_LATEX_RE = re.compile(r"\\d?frac\s*\{\s*([+-]?\d+)\s*\}\s*\{\s*([+-]?\d+)\s*\}")
_BOXED_RE = re.compile(r"\\boxed\s*\{([^{}]+(?:\{[^{}]*\}[^{}]*)*)\}")
_ANSWER_LINE_RE = re.compile(
    r"(?:відповідь|answer)\s*[:=\-—]\s*(.+)",
    flags=re.IGNORECASE,
)

# Mixed number, e.g. "20 7/10" or "2 цілих 1/3"
_MIXED_FRAC_RE = re.compile(
    r"^([+-]?\d+)\s+(?:ціл\w*\s+)?(\d+)\s*[/⁄]\s*(\d+)$",
    flags=re.IGNORECASE,
)
# Simple fraction, e.g. "6/8"
_SIMPLE_FRAC_RE = re.compile(r"^([+-]?\d+)\s*[/⁄]\s*([+-]?\d+)$")
# Decimal or integer (after space removal), e.g. "17,7", "17.70", "1220", ".5"
_DECIMAL_OR_INT_RE = re.compile(r"^[+-]?(?:\d+(?:[.,]\d+)?|[.,]\d+)$")

# Candidate numeric span inside free-form text (ordered from most specific to least)
_CANDIDATE_SPAN_RE = re.compile(
    r"(?<![\w/])"
    r"(?:"
    r"[+-]?\d+\s+(?:ціл\w*\s+)?\d+\s*[/⁄]\s*\d+"  # mixed fraction
    r"|[+-]?\d+\s*[/⁄]\s*\d+"                      # simple fraction
    r"|[+-]?\d{1,3}(?:[\s\u00a0\u202f]\d{3})+(?:[.,]\d+)?"  # space-grouped number
    r"|[+-]?\d+[.,]\d+"                            # decimal
    r"|[+-]?\d+"                                   # integer
    r")"
    r"(?![\w/])",
    flags=re.IGNORECASE,
)


def _preprocess_latex_and_spaces(text: str) -> str:
    for ch in _SPACE_CHARS:
        text = text.replace(ch, " ")
    text = text.replace("−", "-").replace("–", "-")
    text = _FRAC_LATEX_RE.sub(r"\1/\2", text)
    text = text.replace("$", "")
    return text.strip()


def _format_fraction(frac: Fraction) -> str:
    if frac.denominator == 1:
        return str(frac.numerator)
    return f"{frac.numerator}/{frac.denominator}"


def _format_decimal(raw: str) -> str | None:
    cleaned = raw.replace(" ", "").replace(",", ".")
    if not _DECIMAL_OR_INT_RE.match(cleaned):
        return None
    try:
        dec = Decimal(cleaned)
    except InvalidOperation:
        return None

    if dec == 0:
        return "0"

    normalized = dec.normalize()
    # Avoid scientific notation like '1.2E+3' from Decimal.normalize()
    fixed = format(normalized, "f")
    if "." in fixed:
        fixed = fixed.rstrip("0").rstrip(".")
    return fixed


def normalize_answer(raw: str) -> str | None:
    """Normalize a raw numeric string to canonical competition format, or return None."""
    if raw is None:
        return None

    s = _preprocess_latex_and_spaces(str(raw))
    s = s.strip(" \t\r\n\"'`()[]{}")
    s = s.rstrip(".;:!?")
    if not s:
        return None

    # 1. Mixed fraction: "2 1/3" -> "7/3"
    m_mixed = _MIXED_FRAC_RE.match(s)
    if m_mixed:
        whole = int(m_mixed.group(1))
        num = int(m_mixed.group(2))
        den = int(m_mixed.group(3))
        if den == 0:
            return None
        sign = -1 if whole < 0 else 1
        frac = Fraction(sign * (abs(whole) * den + num), den)
        return _format_fraction(frac)

    # 2. Simple fraction: "6/8" -> "3/4", "6/3" -> "2"
    m_frac = _SIMPLE_FRAC_RE.match(s)
    if m_frac:
        num = int(m_frac.group(1))
        den = int(m_frac.group(2))
        if den == 0:
            return None
        return _format_fraction(Fraction(num, den))

    # 3. Integer or decimal (including space-separated thousands like "1 220")
    if re.match(r"^[+-]?[\d\s]+(?:[.,]\d+)?$", s) or re.match(r"^[+-]?[.,]\d+$", s):
        return _format_decimal(s)

    return None


def extract_answer(response: str, fallback: str = "0") -> str:
    """Extract and normalize the final numeric answer from a model response."""
    if not response:
        return fallback

    cleaned = _preprocess_latex_and_spaces(response)

    # 1. Prefer \boxed{...} if present (take last occurrence)
    boxed_matches = _BOXED_RE.findall(cleaned)
    if boxed_matches:
        for candidate in reversed(boxed_matches):
            norm = normalize_answer(candidate)
            if norm is not None:
                return norm
            spans = _CANDIDATE_SPAN_RE.findall(candidate)
            if spans:
                norm = normalize_answer(spans[-1])
                if norm is not None:
                    return norm

    # 2. Prefer explicit "Відповідь: ..." / "Answer: ..." (take last occurrence)
    ans_matches = _ANSWER_LINE_RE.findall(cleaned)
    if ans_matches:
        for tail in reversed(ans_matches):
            first_line = tail.splitlines()[0].strip()
            norm = normalize_answer(first_line)
            if norm is not None:
                return norm
            spans = _CANDIDATE_SPAN_RE.findall(first_line)
            if spans:
                # Take the first numeric value right after "Відповідь:" (before units/explanations)
                norm = normalize_answer(spans[0])
                if norm is not None:
                    return norm

    # 3. Fallback: last numeric candidate in the entire output
    spans = _CANDIDATE_SPAN_RE.findall(cleaned)
    for span in reversed(spans):
        norm = normalize_answer(span)
        if norm is not None:
            return norm

    return fallback


def _self_test() -> None:
    cases = [
        ("1 220", "1220"),
        ("17,7", "17.7"),
        ("3.50", "3.5"),
        ("3,00", "3"),
        (".5", "0.5"),
        ("-0.0", "0"),
        ("6/8", "3/4"),
        ("6/3", "2"),
        ("20 7/10", "207/10"),
        ("2 цілих 1/3", "7/3"),
        ("988300", "988300"),
    ]
    for raw, expected in cases:
        got = normalize_answer(raw)
        assert got == expected, f"normalize_answer({raw!r}) = {got!r}, expected {expected!r}"

    extraction_cases = [
        ("Обчислимо крок за кроком: 10 * 60 = 600.\nВідповідь: 600 хв.", "600"),
        ("Тому площа дорівнює 17,50 см².\nВідповідь: 17,50", "17.5"),
        (r"Скоротимо дріб: \boxed{\frac{6}{8}}", "3/4"),
        ("Мішане число: Відповідь: 20 7/10.", "207/10"),
        ("", "0"),
    ]
    for text, expected in extraction_cases:
        got = extract_answer(text)
        assert got == expected, f"extract_answer({text!r}) = {got!r}, expected {expected!r}"

    train_csv = PROJECT_ROOT / "data" / "train.csv"
    if train_csv.exists():
        with train_csv.open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        mismatches = [
            (r["id"], r["answer"], normalize_answer(r["answer"]))
            for r in rows
            if normalize_answer(r["answer"]) != r["answer"]
        ]
        assert not mismatches, f"Ground-truth mismatches: {mismatches[:5]}"
        print(f"Verified normalizer: {len(rows)}/{len(rows)} train.csv answers match identically.")
    print("All unit assertions passed.")


if __name__ == "__main__":
    _self_test()
