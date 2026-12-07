"""Game-agnostic weighted evaluation of numerical state features."""
from __future__ import annotations

import math
from collections.abc import Mapping


class StateEvaluator:
    """Evaluate numerical feature mappings using configurable feature weights."""

    def __init__(self, weights: Mapping[str, float]) -> None:
        """Initialize the evaluator with a copy of feature weights."""
        self._weights: dict[str, float] = {}
        self.update_weights(weights)

    @property
    def weights(self) -> dict[str, float]:
        """Return a copy of the current feature weights."""
        return self._weights.copy()

    @staticmethod
    def _finite_values(values: Mapping[str, float], kind: str) -> dict[str, float]:
        """Convert values to floats and reject NaN or infinite numbers."""
        converted: dict[str, float] = {}
        for name, value in values.items():
            try:
                numeric_value = float(value)
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError(f"{kind} for {name!r} must be a finite number.") from exc
            if not math.isfinite(numeric_value):
                raise ValueError(f"{kind} for {name!r} must be finite.")
            converted[name] = numeric_value
        return converted

    def update_weights(self, weights: Mapping[str, float]) -> None:
        """Merge new or replacement feature weights into the evaluator."""
        validated = self._finite_values(weights, "Weight")
        self._weights.update(validated)

    def evaluate(self, features: Mapping[str, float]) -> float:
        """Return the weighted sum; missing weighted features count as zero."""
        validated = self._finite_values(features, "Feature value")
        score = sum(
            validated.get(name, 0.0) * weight
            for name, weight in self._weights.items()
        )
        if not math.isfinite(score):
            raise ValueError("Weighted feature score must be finite.")
        return score
