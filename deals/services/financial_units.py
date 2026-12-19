"""Parse explicit source units without deriving a scale from a printed amount."""
import re

CURRENCY_PATTERNS = {
    "INR": r"₹|\b(?:INR|Rs|rupees?)\b",
    "USD": r"\$|\bUSD\b",
    "GBP": r"£|\bGBP\b",
    "EUR": r"€|\bEUR\b",
}
SCALE_PATTERNS = {
    "Cr": (10000000, r"\b(?:crores?|cr)\b"),
    "lakh": (100000, r"\b(?:lakhs?|lacs?)\b"),
    "Mn": (1000000, r"\b(?:millions?|mn|mln)\b|\b(?:INR|USD|GBP|EUR|Rs)\s+m\b"),
    "Bn": (1000000000, r"\b(?:billions?|bn)\b"),
    "thousand": (1000, r"\bthousands?\b|(?<![\w.,])000s?\b"),
}


def amount_units(text):
    currencies = {code for code, pattern in CURRENCY_PATTERNS.items() if re.search(pattern, text, re.I)}
    scales = {name for name, (_, pattern) in SCALE_PATTERNS.items() if re.search(pattern, text, re.I)}
    return currencies, scales
