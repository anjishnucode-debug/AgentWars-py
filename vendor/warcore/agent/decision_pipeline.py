"""Composable, game-agnostic decision pipeline for WARCORE."""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Generic, Protocol, TypeVar

from .strategy_selector import StrategySelector
from ..evaluation.state_evaluator import StateEvaluator

Observation = TypeVar("Observation")
Action = TypeVar("Action")
Observation_contra = TypeVar("Observation_contra", contravariant=True)
Action_contra = TypeVar("Action_contra", contravariant=True)


class OpponentContext(Protocol):
    """Read-only query interface expected from an opponent model."""

    def get_total_observations(self, opponent_id: str) -> int:
        """Return the number of actions observed for an opponent."""
        ...

    def get_action_frequency(self, opponent_id: str, action_label: str) -> int:
        """Return the observed frequency of an opponent action label."""
        ...

    def get_action_probability(self, opponent_id: str, action_label: str) -> float:
        """Return the observed probability of an opponent action label."""
        ...

    def get_action_distribution(self, opponent_id: str) -> Mapping[str, float]:
        """Return an opponent's observed action distribution."""
        ...

    def get_most_frequent_action(self, opponent_id: str) -> str | None:
        """Return an opponent's most frequently observed action label."""
        ...


class FeatureExtractor(Protocol[Observation_contra, Action_contra]):
    """Extract game-specific numerical features for one candidate action."""

    def __call__(
        self,
        observation: Observation_contra,
        action: Action_contra,
        opponent_context: OpponentContext | None,
    ) -> Mapping[str, float]:
        """Return features for this observation/action pair."""
        ...


class PipelineStrategy(Protocol[Observation_contra, Action]):
    """Select an action using ordered legal candidates and their scores."""

    def __call__(
        self,
        observation: Observation_contra,
        legal_actions: Sequence[Action],
        scores: Sequence[float],
        opponent_context: OpponentContext | None,
    ) -> Action:
        """Return an action, with scores aligned by index to legal actions."""
        ...


class SelectionPolicy(Protocol[Observation_contra]):
    """Choose a registered strategy using observation and optional context."""

    def __call__(
        self,
        observation: Observation_contra,
        opponent_context: OpponentContext | None,
    ) -> str:
        """Return the name of a registered strategy."""
        ...


class DecisionPipeline(Generic[Observation, Action]):
    """Compose feature extraction, evaluation, strategy selection, and safety.

    The pipeline does not interpret observations or actions. Feature extraction
    and strategy behavior are supplied by the caller. Opponent context is passed
    to callbacks for reading; this pipeline never updates it.
    """

    def __init__(
        self,
        strategies: Mapping[str, PipelineStrategy[Observation, Action]],
        selection_policy: SelectionPolicy[Observation],
        feature_extractor: FeatureExtractor[Observation, Action],
        state_evaluator: StateEvaluator,
        opponent_context: OpponentContext | None = None,
    ) -> None:
        """Create a pipeline using caller-provided strategies and components."""
        self._selection_policy = selection_policy
        self._feature_extractor = feature_extractor
        self._state_evaluator = state_evaluator
        self._opponent_context = opponent_context

        adapted_strategies = {
            name: self._adapt_strategy(strategy)
            for name, strategy in strategies.items()
        }
        self._selector: StrategySelector[Observation, Action] = StrategySelector(
            adapted_strategies,
            self._select_strategy,
        )

    def choose_action(
        self, observation: Observation, legal_actions: Sequence[Action]
    ) -> Action:
        """Return the selected legal action or the selector's safe fallback.

        An empty legal-action sequence is delegated to StrategySelector, which
        raises the shared NoLegalActionsError before policy or strategy execution.
        """
        action_snapshot = tuple(legal_actions)
        return self._selector.choose_action(observation, action_snapshot)

    def _select_strategy(self, observation: Observation) -> str:
        """Adapt the two-input pipeline policy to StrategySelector's interface."""
        return self._selection_policy(observation, self._opponent_context)

    def _adapt_strategy(
        self, strategy: PipelineStrategy[Observation, Action]
    ) -> Callable[[Observation, Sequence[Action]], Action]:
        """Adapt a pipeline strategy to StrategySelector's callback signature."""

        def execute(
            observation: Observation, legal_actions: Sequence[Action]
        ) -> Action:
            actions = tuple(legal_actions)
            scores = tuple(
                self._state_evaluator.evaluate(
                    self._feature_extractor(
                        observation, action, self._opponent_context
                    )
                )
                for action in actions
            )
            return strategy(
                observation,
                actions,
                scores,
                self._opponent_context,
            )

        return execute
