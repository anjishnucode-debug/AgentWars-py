"""AgentWars SDK bridge to WARCORE with bounded tactical evaluation."""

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


# Scores are deliberately conservative: survival and collision avoidance
# matter more than short-term pickup progress.
WEIGHTS = {
    # Static area is retained as a weak tie-breaker; it can overstate
    # usable territory when the current square is a trail bottleneck.
    "reachable_area": 5.0,           # normalized to [0, 1]
    "post_trail_area": 22.0,         # best region after leaving candidate square
    "bottleneck_risk": -16.0,        # normalized to [0, 1]
    "escape_routes": 1.5,
    "mobility": 0.25,
    "territory_advantage": 8.0,      # normalized to [-1, 1]
    "pickup_progress": 0.65,
    "opponent_pressure": -0.75,
    "opponent_proximity": -1.25,
    "collision_risk": -18.0,
    "dead_end": -18.0,
    "survival_depth": 2.5,
    "future_exits": 0.5,
    "survival_resilience": 1.0,
    "active_bomb_risk": -100.0,
    "bomb_threat": 35.0,
    "bomb_escape": 0.15,
    "bomb_waste": -100.0,
}

SURVIVAL_SEARCH_DEPTH = 5
SURVIVAL_BEAM_WIDTH = 12
BOARD_CELLS = 81


class OpponentBelief:
    """Conservative set-valued opponent tracker for 5x5 fog of war.

    A visible opponent collapses the belief to one exact square. When hidden,
    the set is propagated one legal-looking step per elapsed turn. Unknown
    trails are not used to prune the set because remembered trails may have
    been cleared by a bomb outside the current vision window. Obstacles are
    permanent and are always respected.
    """

    def __init__(self, start_position, obstacles=()):
        self.possible_positions = {tuple(start_position)}
        self.obstacles = {tuple(p) for p in obstacles}
        self.last_turn: int | None = None
        self.last_seen: tuple[int, int] | None = tuple(start_position)

    def update(self, state: TurnState) -> set[tuple[int, int]]:
        board = state.board

        if state.opp is not None:
            exact = tuple(state.opp)
            self.possible_positions = {exact}
            self.last_seen = exact
            self.last_turn = state.t
            return set(self.possible_positions)

        if self.last_turn is None:
            # At the first observation the supplied opponent start square is
            # still the best known current position; no turn has elapsed yet.
            steps = 0
        else:
            steps = max(0, min(9, state.t - self.last_turn))

        for _ in range(steps):
            expanded: set[tuple[int, int]] = set()
            for r, c in self.possible_positions:
                for dr, dc in DIR_DELTAS.values():
                    nxt = (r + dr, c + dc)
                    if not board.in_bounds(*nxt):
                        continue
                    if nxt in self.obstacles:
                        continue
                    expanded.add(nxt)
            self.possible_positions = expanded

        self.last_turn = state.t

        # If the opponent is hidden, it cannot currently occupy a square
        # that should be visible through the 5x5 vision window.
        self.possible_positions = {
            p for p in self.possible_positions
            if not board.in_vision(*p)
        }

        return set(self.possible_positions)


# ============================================================
# BASIC BOARD HELPERS
# ============================================================

def destination(state: TurnState, action: Action):
    """Return a movement destination if it is legal under known constraints."""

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
    """Yield in-bounds neighboring cells not present in blocked."""

    r, c = pos
    for direction in DIRECTIONS:
        dr, dc = DIR_DELTAS[direction]
        nxt = (r + dr, c + dc)
        if board.in_bounds(*nxt) and nxt not in blocked:
            yield nxt


def flood_fill(board, start, blocked):
    """Return shortest static distances from start over known free cells."""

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
    """Eight-direction grid distance."""

    return max(abs(a[0] - b[0]), abs(a[1] - b[1]))


# ============================================================
# FUTURE SURVIVAL SEARCH
# ============================================================

def post_trail_territory_features(board, start, blocked):
    """Measure the largest region available after leaving ``start``.

    Removing the current square may split its reachable area into several
    components. We enumerate those components once and score the best one,
    rather than treating their union as territory the agent can traverse.
    """
    permanent = set(board.obstacles) | set(board.trails) | set(blocked)
    permanent.discard(start)
    first_steps = tuple(neighbors(board, start, permanent))
    if not first_steps:
        return {
            "post_trail_area": 0.0,
            "bottleneck_risk": 1.0,
            "post_trail_exits": 0.0,
        }

    after_leaving = permanent | {start}
    remaining = set(first_steps)
    component_sizes = []
    best_exits = 0

    while remaining:
        seed = remaining.pop()
        component = flood_fill(board, seed, after_leaving)
        remaining.difference_update(component)
        component_sizes.append(len(component))
        exits = sum(
            1 for _ in neighbors(board, seed, after_leaving | {seed})
        )
        best_exits = max(best_exits, exits)

    best_area = max(component_sizes, default=0)
    apparent_area = 1 + sum(component_sizes)
    bottleneck_risk = 1.0 - (best_area / max(1, apparent_area))

    return {
        "post_trail_area": float(best_area / BOARD_CELLS),
        "bottleneck_risk": float(max(0.0, min(1.0, bottleneck_risk))),
        "post_trail_exits": float(best_exits),
    }


def future_survival_features(
    board,
    start,
    blocked,
    depth=3,
    beam_width=20,
):
    """Bounded beam search over self-avoiding paths with permanent trails.

    Every simulated move permanently blocks the square just vacated. The
    beam is ranked with local one- and two-step escape options rather than
    running a full-board flood fill for every search node. This keeps work
    predictable on the 9x9 board.
    """
    if depth < 0:
        raise ValueError("Search depth cannot be negative.")
    if beam_width < 1:
        raise ValueError("Beam width must be positive.")

    permanent = frozenset(
        set(board.obstacles) | set(board.trails) | set(blocked)
    )
    if not board.in_bounds(*start) or start in permanent:
        return {"survival_depth": 0.0, "future_exits": 0.0}

    # Node: position, permanent blockers, minimum exits and minimum
    # second-step exits encountered along this path.
    beam = [(start, permanent, 9, 9)]
    best_depth = 0
    best_exits = 0
    best_resilience = 0

    for level in range(depth + 1):
        next_nodes = {}
        for position, blocked_now, min_exits, min_second_exits in beam:
            available = tuple(neighbors(board, position, blocked_now))

            if level == depth or not available:
                if level > best_depth:
                    best_depth = level
                    best_exits = len(available)
                    best_resilience = min_second_exits
                elif level == best_depth:
                    best_exits = max(best_exits, len(available))
                    best_resilience = max(best_resilience, min_second_exits)
                continue

            # Moving away makes the current square a permanent trail.
            next_blocked = blocked_now | frozenset((position,))
            for nxt in available:
                nxt_moves = tuple(neighbors(board, nxt, next_blocked))
                nxt_exits = len(nxt_moves)
                second_exits = 0
                if nxt_moves:
                    blocked_after_nxt = next_blocked | frozenset((nxt,))
                    second_exits = max(
                        sum(1 for _ in neighbors(board, following, blocked_after_nxt))
                        for following in nxt_moves
                    )

                route_min_exits = min(min_exits, nxt_exits)
                route_min_second = min(min_second_exits, second_exits)
                key = (nxt, next_blocked)
                node = (nxt, next_blocked, route_min_exits, route_min_second)
                previous = next_nodes.get(key)
                if previous is None or (
                    route_min_second, route_min_exits
                ) > (previous[3], previous[2]):
                    next_nodes[key] = node

        if not next_nodes:
            break

        ranked = sorted(
            next_nodes.values(),
            key=lambda node: (
                node[3], node[2],
                sum(1 for _ in neighbors(board, node[0], node[1])),
            ),
            reverse=True,
        )
        beam = ranked[:beam_width]

    return {
        "survival_depth": float(best_depth),
        "future_exits": float(best_exits),
        "survival_resilience": float(best_resilience),
    }


# ============================================================
# ESCAPE SEARCHES
# ============================================================

def _find_path_outside_blast(
    board,
    start,
    bomb_pos,
    countdown,
    blocked,
):
    """Find an exact-length path ending outside the bomb's 3x3 blast."""

    if countdown < 0:
        return None

    permanent_blocked = set(blocked)
    permanent_blocked.discard(start)
    permanent_blocked.add(bomb_pos)

    queue = deque([(start, frozenset(), ())])
    visited = set()

    while queue:
        position, created_trails, path = queue.popleft()
        steps = len(path)

        if steps == countdown:
            if chebyshev(position, bomb_pos) > 1:
                return path
            continue

        unavailable = permanent_blocked | set(created_trails)

        for direction in DIRECTIONS:
            dr, dc = DIR_DELTAS[direction]
            target = (position[0] + dr, position[1] + dc)

            if not board.in_bounds(*target):
                continue
            if target in unavailable or target == bomb_pos:
                continue

            next_trails = created_trails | frozenset((position,))
            next_path = path + (direction,)
            next_depth = steps + 1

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


def find_bomb_escape_path(state: TurnState, countdown: int):
    """Find our escape route after placing a bomb on our current square.

    Assumes the agent receives exactly `countdown` subsequent movement
    opportunities. Obstacles survive blasts, as confirmed by the organizer.
    """

    if countdown not in (2, 3, 4, 5):
        raise ValueError("Countdown must be between 2 and 5.")
    if state.placed is not None:
        return None

    blocked = set(state.board.obstacles) | set(state.board.trails)
    if state.opp is not None:
        blocked.add(state.opp)

    return _find_path_outside_blast(
        board=state.board,
        start=state.pos,
        bomb_pos=state.pos,
        countdown=countdown,
        blocked=blocked,
    )


def opponent_can_escape_blast(state: TurnState, countdown: int) -> bool:
    """Return True if the currently visible opponent has an escape route."""

    if state.opp is None:
        return True

    bomb_pos = state.pos
    if chebyshev(state.opp, bomb_pos) > 1:
        return True

    blocked = set(state.board.obstacles) | set(state.board.trails)
    blocked.add(bomb_pos)

    path = _find_path_outside_blast(
        board=state.board,
        start=state.opp,
        bomb_pos=bomb_pos,
        countdown=countdown,
        blocked=blocked,
    )
    return path is not None


def _active_bomb_risk(state: TurnState, target, own_blocked) -> float:
    """Estimate whether a move leaves us trapped in an active bomb blast."""

    bomb = state.placed
    if bomb is None:
        return 0.0

    if chebyshev(target, bomb.pos) > 1:
        return 0.0

    if bomb.cd is None:
        return 1.0

    remaining_moves = max(0, int(bomb.cd) - 1)
    path = _find_path_outside_blast(
        board=state.board,
        start=target,
        bomb_pos=bomb.pos,
        countdown=remaining_moves,
        blocked=own_blocked,
    )
    return float(path is None)


# ============================================================
# OPPONENT-AWARE FEATURES
# ============================================================

def _opponent_risk_features(state, target, opponent_context):
    """Estimate collision risk and proximity using exact or belief positions."""

    if opponent_context is not None:
        positions = set(
            getattr(opponent_context, "possible_positions", set())
        )
    elif state.opp is not None:
        positions = {state.opp}
    else:
        positions = set()

    if not positions:
        return {
            "collision_risk": 0.0,
            "opponent_proximity": 0.0,
        }

    # A hidden opponent's remembered trail may have been cleared outside
    # vision, so only permanent obstacles are used for this conservative
    # reachability envelope.
    possible_sources = 0
    min_distance = 9

    for opponent_pos in positions:
        min_distance = min(
            min_distance,
            chebyshev(target, opponent_pos),
        )

        can_reach_target = False
        for dr, dc in DIR_DELTAS.values():
            if (
                opponent_pos[0] + dr,
                opponent_pos[1] + dc,
            ) == target:
                can_reach_target = True
                break

        if can_reach_target:
            possible_sources += 1

    collision_risk = possible_sources / max(1, len(positions))
    proximity = float(max(0, 3 - min_distance))

    return {
        "collision_risk": float(collision_risk),
        "opponent_proximity": proximity,
    }


# ============================================================
# FEATURE EXTRACTION
# ============================================================

def extract_features(
    state: TurnState,
    action: Action,
    opponent_context: Any = None,
) -> dict[str, float]:
    """Extract numerical features for WARCORE's weighted evaluator."""

    board = state.board

    # --------------------------------------------------------
    # BOMB ACTION
    # --------------------------------------------------------

    if action.kind == "BOMB":
        countdown = action.cd

        if (
            countdown not in (2, 3, 4, 5)
            or not state.has_bomb
            or state.placed is not None
        ):
            return {
                "bomb_threat": 0.0,
                "bomb_escape": 0.0,
                "bomb_waste": 1.0,
            }

        own_path = find_bomb_escape_path(state, countdown)
        opponent_trapped = (
            state.opp is not None
            and chebyshev(state.pos, state.opp) <= 1
            and not opponent_can_escape_blast(state, countdown)
        )
        useful = own_path is not None and opponent_trapped

        return {
            "bomb_threat": float(useful),
            "bomb_escape": float(len(own_path)) if own_path else 0.0,
            "bomb_waste": float(not useful),
        }

    # --------------------------------------------------------
    # MOVEMENT ACTION
    # --------------------------------------------------------

    target = destination(state, action)
    if target is None:
        return {"dead_end": 1.0}

    blocked = (
        set(board.obstacles)
        | set(board.trails)
        | {state.pos}
    )

    if state.opp is not None:
        blocked.add(state.opp)

    if state.placed is not None:
        blocked.add(state.placed.pos)

    own_blocked = blocked - {target}

    # Static connected area.
    own_distances = flood_fill(board, target, own_blocked)

    exits = sum(
        1 for _ in neighbors(
            board,
            target,
            own_blocked | {target},
        )
    )

    # Average local mobility over the connected region.
    if own_distances:
        mobility = sum(
            sum(
                1 for _ in neighbors(
                    board,
                    cell,
                    own_blocked | {cell},
                )
            )
            for cell in own_distances
        ) / len(own_distances)
    else:
        mobility = 0.0

    post_trail = post_trail_territory_features(
        board=board,
        start=target,
        blocked=own_blocked,
    )
    future = future_survival_features(
        board=board,
        start=target,
        blocked=own_blocked,
        depth=SURVIVAL_SEARCH_DEPTH,
        beam_width=SURVIVAL_BEAM_WIDTH,
    )

    # Territory race against the visible opponent.
    territory_advantage = 0.0
    if state.opp is not None:
        opponent_blocked = (
            set(board.obstacles)
            | set(board.trails)
            | {state.pos, target}
        )
        if state.placed is not None:
            opponent_blocked.add(state.placed.pos)

        opponent_distances = flood_fill(
            board,
            state.opp,
            opponent_blocked,
        )

        own_wins = 0
        opponent_wins = 0

        for cell, own_distance in own_distances.items():
            opp_distance = opponent_distances.get(cell)
            if opp_distance is None or own_distance < opp_distance:
                own_wins += 1
            elif opp_distance < own_distance:
                opponent_wins += 1

        territory_advantage = (
            (own_wins - opponent_wins) / BOARD_CELLS
        )

    # Pickup is the centre square, when the server reports it available.
    pickup_progress = 0.0
    if board.pickup:
        pickup_progress = float(
            chebyshev(state.pos, (4, 4))
            - chebyshev(target, (4, 4))
        )

    opponent_pressure = 0.0
    if state.opp is not None:
        distance = chebyshev(target, state.opp)
        if distance <= 1:
            opponent_pressure = 2.0
        elif distance == 2:
            opponent_pressure = 1.0

    opponent_risk = _opponent_risk_features(
        state,
        target,
        opponent_context,
    )

    active_bomb_risk = _active_bomb_risk(
        state,
        target,
        own_blocked,
    )

    return {
        "reachable_area": float(len(own_distances) / BOARD_CELLS),
        "post_trail_area": post_trail["post_trail_area"],
        "bottleneck_risk": post_trail["bottleneck_risk"],
        "post_trail_exits": post_trail["post_trail_exits"],
        "survival_resilience": future.get("survival_resilience", 0.0),
        "escape_routes": float(exits),
        "mobility": float(mobility),
        "territory_advantage": float(territory_advantage),
        "pickup_progress": float(pickup_progress),
        "opponent_pressure": float(opponent_pressure),
        "opponent_proximity": opponent_risk["opponent_proximity"],
        "collision_risk": opponent_risk["collision_risk"],
        "dead_end": float(exits <= 1),
        "survival_depth": future["survival_depth"],
        "future_exits": future["future_exits"],
        "active_bomb_risk": active_bomb_risk,
    }


# ============================================================
# WARCORE STRATEGY AND ACTION PARSING
# ============================================================

def balanced_strategy(
    observation,
    legal_actions,
    scores,
    opponent_context,
):
    """Choose the highest-scoring legal candidate deterministically."""

    del observation, opponent_context

    if not legal_actions:
        raise NoLegalActionsError("No legal actions available.")
    if len(legal_actions) != len(scores):
        raise ValueError("Action and score counts differ.")

    best_index = max(
        range(len(scores)),
        key=lambda index: scores[index],
    )
    return legal_actions[best_index]


def parse_observation(state: TurnState):
    """Build legal movement and tactically justified bomb candidates."""

    actions = []

    for direction in state.board.legal_moves():
        candidate = move(direction)
        if destination(state, candidate) is not None:
            actions.append(candidate)

    # Do not waste a bomb on a merely nearby opponent. Only offer a bomb
    # when we have an escape and the visible opponent cannot escape the blast.
    if state.has_bomb and state.placed is None and state.opp is not None:
        if chebyshev(state.pos, state.opp) <= 1:
            for countdown in (2, 3, 4, 5):
                own_path = find_bomb_escape_path(state, countdown)
                opponent_escapes = opponent_can_escape_blast(
                    state,
                    countdown,
                )
                if own_path is not None and not opponent_escapes:
                    actions.append(place_bomb(countdown))

    return state, actions


def format_action(action: Action) -> Action:
    """Validate the selected SDK action type."""

    if not isinstance(action, Action):
        raise TypeError("Expected a client.types.Action.")
    return action


def build_decision_pipeline(
    rng=None,
    opponent_context=None,
) -> DecisionPipeline:
    """Construct WARCORE; `rng` remains for backward-compatible callers."""

    del rng

    return DecisionPipeline(
        strategies={"balanced": balanced_strategy},
        selection_policy=lambda observation, context: "balanced",
        feature_extractor=extract_features,
        state_evaluator=StateEvaluator(WEIGHTS),
        opponent_context=opponent_context,
    )


def choose_action(
    state: TurnState,
    pipeline: DecisionPipeline,
) -> Action:
    """Choose an action from the SDK-derived candidate list."""

    observation, legal_actions = parse_observation(state)

    if not legal_actions:
        raise NoLegalActionsError(
            "No legal movement or tactically safe bomb action exists."
        )

    selected = pipeline.choose_action(
        observation,
        legal_actions,
    )
    return format_action(selected)
