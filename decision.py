"""Separate confidence and vocabulary coverage gates for text classification."""

import math

LABELS = ("world", "sports", "business", "science and technology")


def decide(probabilities, coverage, *, minimum_confidence=0.75, minimum_coverage=0.30):
    values = list(probabilities)
    thresholds = (coverage, minimum_confidence, minimum_coverage)
    if len(values) != len(LABELS) or any(not 0 <= x <= 1 for x in [*values, *thresholds]):
        raise ValueError("expected four probabilities and coverage gates in [0, 1]")
    if not math.isclose(math.fsum(values), 1.0, abs_tol=1e-5):
        raise ValueError("probabilities must sum to one")
    winner = max(range(len(values)), key=values.__getitem__)
    reasons = []
    if values[winner] < minimum_confidence:
        reasons.append("low_confidence")
    if coverage < minimum_coverage:
        reasons.append("unusual_vocabulary")
    return {
        "category": LABELS[winner] if not reasons else None,
        "candidate": LABELS[winner],
        "confidence": values[winner],
        "vocabulary_coverage": coverage,
        "review_reasons": reasons,
    }
