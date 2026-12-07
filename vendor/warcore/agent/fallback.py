"""Fallback behaviour for legal-action safety."""
from collections.abc import Sequence
from typing import TypeVar

Action = TypeVar("Action")


class NoLegalActionsError(ValueError):
    """Raised when no legal action is available."""


def choose_fallback(legal_actions: Sequence[Action]) -> Action:
    """Return the first supplied legal action.

    This is intentionally simple and deterministic. It never manufactures an
    action. The official game adapter must supply the true legal-action list.
    """
    if not legal_actions:
        raise NoLegalActionsError("Cannot choose a fallback: no legal actions.")
    return legal_actions[0]
