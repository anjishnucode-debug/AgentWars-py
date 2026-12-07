"""AgentWars survival-aware WARCORE integration."""
from __future__ import annotations

from collections import deque
from typing import Any

from client import (
    Action,
    DIRECTIONS,
    DIR_DELTAS,
    TurnState,
    move,
    place_bomb,
)
from vendor.warcore.agent.decision_pipeline import DecisionPipeline
from vendor.warcore.agent.fallback import NoLegalActionsError
from vendor.warcore.evaluation.state_evaluator import StateEvaluator


WEIGHTS = {
    "reachable_area": 1.0,
    "escape_routes": 2.5,
    "mobility": 0.65,
    "territory_advantage": 0.9,
    "pickup_progress": 2.0,
    "opponent_pressure": -1.4,
    "dead_end": -5.0,
    "bomb_threat": 8.0,
    "bomb_escape": 1.5,
    "bomb_waste": -100.0,
}


def destination(state: TurnState, action: Action):
    """Return a movement destination if legal under known board constraints."""
    if action.kind != "MOVE" or action.dir not in DIR_DELTAS:
        return None

    dr, dc = DIR_DELTAS[action.dir]
    r, c = state.pos
    target = (r + dr, c + dc)
    board = state.board

    if not board.in_bounds(*target):
        return None
    if target in board.obstacles or target in board.trails:
        return None
    if state.opp is not None and target == state.opp:
        return None
    if state.placed is not None and target == state.placed.pos:
        return None

    return target


def neighbors(board, pos, blocked):
    r, c = pos
    for direction in DIRECTIONS:
        dr, dc = DIR_DELTAS[direction]
        nxt = (r + dr, c + dc)
        if board.in_bounds(*nxt) and nxt not in blocked:
            yield nxt


def flood_fill(board, start, blocked):
    if not board.in_bounds(*start) or start in blocked:
        return {}

    distances = {start: 0}
    queue = deque([start])

    while queue:
        current = queue.popleft()
        for nxt in neighbors(board, current, blocked):
            if nxt not in distances:
                distances[nxt] = distances[current] + 1
                queue.append(nxt)

    return distances


def chebyshev(a, b):
    return max(abs(a[0] - b[0]), abs(a[1] - b[1]))


def find_bomb_escape_path(
    state: TurnState,
    countdown: int,
) -> tuple[str, ...] | None:
    """Find a movement sequence that survives a hypothetical bomb explosion.

    The bomb is placed at the current position. Placement consumes this turn.
    The agent then gets exactly `countdown` movement opportunities before the
    explosion, according to the supplied game timing.

    Each movement leaves a permanent trail on the previous square, except the
    initial bomb square, which is occupied by the bomb.

    Obstacles, existing trails, the bomb square, and the currently visible
    opponent position are treated as blocked. Obstacles are never removed.

    Returns a safe path of directions, or None if no path is found.
    """
    if countdown not in (2, 3, 4, 5):
        raise ValueError("Countdown must be between 2 and 5.")

    board = state.board
    bomb_pos = state.pos

    # Do not plan a second bomb while another bomb is already active.
    if state.placed is not None:
        return None

    initial_trails = frozenset(board.trails)
    initial_path: tuple[str, ...] = ()

    # State: (position, trails created/known, path).
    queue = deque([(bomb_pos, initial_trails, initial_path)])

    # Avoid revisiting identical position/trail configurations at the same
    # depth. The depth is part of the key because the deadline is exact.
    visited = set()

    permanent_blocked = set(board.obstacles)
    if state.opp is not None:
        permanent_blocked.add(state.opp)

    while queue:
        pos, trails, path = queue.popleft()
        steps_taken = len(path)

        if steps_taken == countdown:
            if chebyshev(pos, bomb_pos) > 1:
                return path
            continue

        blocked = permanent_blocked | set(trails) | {bomb_pos}

        if state.placed is not None:
            blocked.add(state.placed.pos)

        for direction in DIRECTIONS:
            dr, dc = DIR_DELTAS[direction]
            target = (pos[0] + dr, pos[1] + dc)

            if not board.in_bounds(*target):
                continue
            if target in blocked:
                continue

            # Moving away leaves a permanent trail on the previous square.
            # The initial square is occupied by the bomb, not a player trail.
            next_trails = trails
            if pos != bomb_pos:
                next_trails = frozenset((*trails, pos))

            next_path = path + (direction,)
            next_depth = steps_taken + 1

            if next_depth == countdown:
                if chebyshev(target, bomb_pos) > 1:
                    return next_path
                continue

            key = (target, next_trails, next_depth)
            if key in visited:
                continue

            visited.add(key)
            queue.append((target, next_trails, next_path))

    return None


def extract_features(
    state: TurnState,
    action: Action,
    opponent_context: Any = None,
):
    del opponent_context
    board = state.board

    if action.kind == "BOMB":
        countdown = action.cd
        if countdown not in (2, 3, 4, 5):
            return {
                "bomb_threat": 0.0,
                "bomb_escape": 0.0,
                "bomb_waste": 1.0,
            }

        path = find_bomb_escape_path(state, countdown)
        safe = path is not None

        opponent_near = (
            state.opp is not None
            and chebyshev(state.pos, state.opp) <= 1
        )

        return {
            "bomb_threat": float(opponent_near and safe),
            "bomb_escape": float(len(path)) if safe else 0.0,
            "bomb_waste": float(not (opponent_near and safe)),
        }

    target = destination(state, action)
    if target is None:
        return {"dead_end": 1.0}

    blocked = set(board.obstacles) | set(board.trails) | {state.pos}

    if state.opp is not None:
        blocked.add(state.opp)
    if state.placed is not None:
        blocked.add(state.placed.pos)

    own_blocked = blocked - {target}
    distances = flood_fill(board, target, own_blocked)

    exits = sum(
        1 for _ in neighbors(board, target, own_blocked | {target})
    )

    if distances:
        mobility = sum(
            sum(1 for _ in neighbors(board, cell, own_blocked | {cell}))
            for cell in distances
        ) / len(distances)
    else:
        mobility = 0.0

    territory = 0.0

    if state.opp is not None:
        opp_blocked = (
            set(board.obstacles)
            | set(board.trails)
            | {state.pos, target}
        )
        if state.placed is not None:
            opp_blocked.add(state.placed.pos)

        opp_distances = flood_fill(board, state.opp, opp_blocked)
        own_wins = 0
        opp_wins = 0

        for cell, own_distance in distances.items():
            other_distance = opp_distances.get(cell)
            if other_distance is None or own_distance < other_distance:
                own_wins += 1
            elif other_distance < own_distance:
                opp_wins += 1

        territory = float(own_wins - opp_wins)

    pickup_progress = 0.0
    if board.pickup:
        pickup_progress = float(
            chebyshev(state.pos, (4, 4))
            - chebyshev(target, (4, 4))
        )

    opponent_pressure = 0.0
    if state.opp is not None:
        distance_to_opponent = chebyshev(target, state.opp)
        if distance_to_opponent <= 1:
            opponent_pressure = 2.0
        elif distance_to_opponent == 2:
            opponent_pressure = 1.0

    return {
        "reachable_area": float(len(distances)),
        "escape_routes": float(exits),
        "mobility": mobility,
        "territory_advantage": territory,
        "pickup_progress": pickup_progress,
        "opponent_pressure": opponent_pressure,
        "dead_end": float(exits <= 1),
    }


def balanced_strategy(observation, legal_actions, scores, opponent_context):
    del observation, opponent_context

    if not legal_actions:
        raise NoLegalActionsError("No legal actions available.")
    if len(legal_actions) != len(scores):
        raise ValueError("Action and score counts differ.")

    index = max(range(len(scores)), key=lambda i: scores[i])
    return legal_actions[index]


def parse_observation(state: TurnState):
    actions = []

    for direction in state.board.legal_moves():
        candidate = move(direction)
        if destination(state, candidate) is not None:
            actions.append(candidate)

    # Only offer countdowns for which the evaluator finds a complete
    # escape path. A bomb is never added merely because the agent owns one.
    if state.has_bomb and state.placed is None:
        for countdown in (2, 3, 4, 5):
            if find_bomb_escape_path(state, countdown) is not None:
                actions.append(place_bomb(countdown))

    return state, actions


def format_action(action: Action) -> Action:
    if not isinstance(action, Action):
        raise TypeError("Expected a client.types.Action.")
    return action


def build_decision_pipeline(rng=None) -> DecisionPipeline[TurnState, Action]:
    del rng

    return DecisionPipeline(
        strategies={"balanced": balanced_strategy},
        selection_policy=lambda observation, context: "balanced",
        feature_extractor=extract_features,
        state_evaluator=StateEvaluator(WEIGHTS),
    )


def choose_action(
    state: TurnState,
    pipeline: DecisionPipeline[TurnState, Action],
) -> Action:
    observation, legal_actions = parse_observation(state)

    if not legal_actions:
        raise NoLegalActionsError(
            "No legal movement or safe bomb action exists; SDK has no pass action."
        )

    return format_action(pipeline.choose_action(observation, legal_actions))
