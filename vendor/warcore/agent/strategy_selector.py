"""Policy-driven strategy selection with legal-action safety."""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Generic, TypeVar

from .fallback import NoLegalActionsError, choose_fallback

Action = TypeVar("Action")
Observation = TypeVar("Observation")


class StrategySelector(Generic[Observation, Action]):
    """Select a named strategy and ensure its result is a legal action."""

    def __init__(
        self,
        strategies: Mapping[
            str, Callable[[Observation, Sequence[Action]], Action]
        ],
        selection_policy: Callable[[Observation], str],
    ) -> None:
        self.strategies = dict(strategies)
        self.selection_policy = selection_policy

    def choose_action(
        self, observation: Observation, legal_actions: Sequence[Action]
    ) -> Action:
        if not legal_actions:
            raise NoLegalActionsError("The caller supplied no legal actions.")

        try:
            strategy_name = self.selection_policy(observation)
            strategy = self.strategies[strategy_name]
            action = strategy(observation, legal_actions)
            if action in legal_actions:
                return action
        except Exception:
            # Fail closed to a known legal action rather than crashing the caller.
            pass

        return choose_fallback(legal_actions)
