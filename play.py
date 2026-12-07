"""AgentWars competition entry point backed by the WARCORE decision pipeline."""

from __future__ import annotations

from typing import Any

from client import Action, EndInfo, StartInfo, TurnState, run_agent
from vendor.warcore.agent.fallback import NoLegalActionsError
from warcore_integration import (
    OpponentBelief,
    build_decision_pipeline,
    choose_action,
    parse_observation,
)

tournament_state: dict[str, Any] = {
    "matches": 0,
    "wins": 0,
    "draws": 0,
    "losses": 0,
    "decision_errors": 0,
    "fallback_actions": 0,
}


def setup_match(
    start: StartInfo,
    tournament_state: dict[str, Any],
) -> dict[str, Any]:
    """Create per-match strategy state and opponent belief."""

    for key, default in (
        ("matches", 0),
        ("wins", 0),
        ("draws", 0),
        ("losses", 0),
        ("decision_errors", 0),
        ("fallback_actions", 0),
    ):
        tournament_state.setdefault(key, default)

    belief = OpponentBelief(
        start_position=start.opp_start,
        obstacles=start.obstacles,
    )
    pipeline = build_decision_pipeline(opponent_context=belief)

    return {
        "match_id": start.match_id,
        "you": start.you,
        "opponent_belief": belief,
        "pipeline": pipeline,
        "turns_decided": 0,
    }


def _safe_fallback(state: TurnState) -> Action:
    """Return a known candidate if strategy evaluation unexpectedly fails."""

    _, candidates = parse_observation(state)
    if candidates:
        return candidates[0]

    raise NoLegalActionsError(
        "No legal action exists; the SDK defines no pass action."
    )


def on_turn(
    state: TurnState,
    match_state: dict[str, Any],
    tournament_state: dict[str, Any],
) -> Action:
    """Update opponent belief and return a WARCORE-selected action."""

    belief: OpponentBelief = match_state["opponent_belief"]
    pipeline = match_state["pipeline"]
    belief.update(state)

    # Preserve a large margin under the server's 3-second deadline.
    if 0 < state.deadline_ms <= 100:
        tournament_state["fallback_actions"] += 1
        return _safe_fallback(state)

    try:
        action = choose_action(state, pipeline)
        match_state["turns_decided"] += 1
        return action
    except NoLegalActionsError:
        raise
    except Exception:
        tournament_state["decision_errors"] += 1
        tournament_state["fallback_actions"] += 1
        return _safe_fallback(state)


def on_match_end(
    end: EndInfo,
    match_state: dict[str, Any],
    tournament_state: dict[str, Any],
) -> None:
    """Update session-level match statistics."""

    tournament_state["matches"] += 1
    if end.is_draw:
        tournament_state["draws"] += 1
    elif end.is_win:
        tournament_state["wins"] += 1
    else:
        tournament_state["losses"] += 1


if __name__ == "__main__":
    run_agent(setup_match, on_turn, on_match_end, tournament_state)
