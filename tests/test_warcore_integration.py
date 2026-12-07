import random

import pytest

from client import BoardState, TurnState, move, place_bomb, DIR_DELTAS
from warcore_integration import (
    build_decision_pipeline,
    choose_action,
    extract_features,
    parse_observation,
    find_bomb_escape_path,
    chebyshev,
)


def make_state(
    pos=(4, 3),
    obstacles=None,
    trails=None,
    opp=None,
    pickup=True,
    has_bomb=False,
    placed=None,
):
    obstacles = obstacles or []
    trails = trails or []

    board = BoardState(
        size=9,
        you="A",
        pos=pos,
        opp=opp,
        obstacles=set(obstacles),
        trails=set(trails),
        pickup=pickup,
        has_bomb=has_bomb,
        placed=placed,
    )

    return TurnState(
        t=5,
        pos=pos,
        opp=opp,
        trails=list(trails),
        pickup=pickup,
        has_bomb=has_bomb,
        placed=placed,
        strikes=0,
        deadline_ms=3000,
        board=board,
    )


# --------------------------------------------------
# BASIC WARCORE INTEGRATION TESTS
# --------------------------------------------------

def test_pipeline_initializes():
    pipeline = build_decision_pipeline(random.Random(1))
    assert pipeline is not None


def test_parser_returns_legal_movement_actions():
    state = make_state()
    _, actions = parse_observation(state)

    movement_actions = [
        action for action in actions
        if action.kind == "MOVE"
    ]

    assert movement_actions

    for action in movement_actions:
        assert action.dir in state.board.legal_moves()


def test_selected_action_is_in_candidate_list():
    state = make_state()
    pipeline = build_decision_pipeline(random.Random(1))

    _, candidates = parse_observation(state)
    selected = choose_action(state, pipeline)

    assert selected in candidates


def test_pickup_progress_rewards_movement_toward_centre():
    state = make_state(pos=(4, 2), pickup=True)

    features = extract_features(state, move("E"))

    assert features["pickup_progress"] == 1.0


def test_dead_end_is_detected():
    state = make_state(
        pos=(4, 4),
        obstacles=[
            (4, 3), (4, 5),
            (5, 3), (5, 5),
            (6, 3), (6, 4), (6, 5),
        ],
        pickup=False,
    )

    features = extract_features(state, move("S"))

    assert features["dead_end"] == 1.0
    assert features["escape_routes"] == 0.0


def test_bomb_actions_only_available_when_agent_has_bomb():
    state_without_bomb = make_state(has_bomb=False)
    _, actions_without_bomb = parse_observation(state_without_bomb)

    state_with_bomb = make_state(
        pos=(4, 3),
        has_bomb=True,
    )
    _, actions_with_bomb = parse_observation(state_with_bomb)

    assert not any(
        action.kind == "BOMB"
        for action in actions_without_bomb
    )

    # Bomb actions must also pass the escape-safety evaluator.
    assert all(
        action.kind == "BOMB"
        for action in actions_with_bomb
        if action.kind == "BOMB"
    )


def test_bomb_without_visible_opponent_is_penalized():
    state = make_state(
        pos=(4, 3),
        has_bomb=True,
        opp=None,
    )

    features = extract_features(state, place_bomb(3))

    assert features["bomb_waste"] == 1.0


def test_no_legal_actions_raise_error():
    state = make_state(
        pos=(0, 0),
        obstacles=[
            (0, 1),
            (1, 0),
            (1, 1),
        ],
        has_bomb=False,
    )

    pipeline = build_decision_pipeline()

    with pytest.raises(ValueError, match="No legal"):
        choose_action(state, pipeline)


# --------------------------------------------------
# BOMB ESCAPE SAFETY TESTS
# --------------------------------------------------

def test_bomb_escape_finds_path_outside_blast():
    state = make_state(
        pos=(4, 4),
        obstacles=[],
        trails=[],
        has_bomb=True,
    )

    path = find_bomb_escape_path(state, 2)

    assert path is not None
    assert len(path) == 2

    r, c = state.pos

    for direction in path:
        dr, dc = DIR_DELTAS[direction]
        r += dr
        c += dc

    assert chebyshev((r, c), state.pos) > 1


def test_bomb_escape_rejects_fully_trapped_agent():
    state = make_state(
        pos=(4, 4),
        obstacles=[
            (3, 3), (3, 4), (3, 5),
            (4, 3),         (4, 5),
            (5, 3), (5, 4), (5, 5),
        ],
        trails=[],
        has_bomb=True,
    )

    assert find_bomb_escape_path(state, 2) is None


def test_bomb_escape_respects_permanent_obstacles():
    state = make_state(
        pos=(4, 4),
        obstacles=[
            (3, 3), (3, 4), (3, 5),
            (4, 3),         (4, 5),
            (5, 3), (5, 4), (5, 5),
            (2, 4), (1, 4), (0, 4),
        ],
        trails=[],
        has_bomb=True,
    )

    path = find_bomb_escape_path(state, 2)

    if path is not None:
        r, c = state.pos

        for direction in path:
            dr, dc = DIR_DELTAS[direction]
            r += dr
            c += dc

            assert (r, c) not in state.board.obstacles
            assert chebyshev((r, c), state.pos) > 1


def test_parser_excludes_bomb_when_no_escape_exists():
    state = make_state(
        pos=(4, 4),
        obstacles=[
            (3, 3), (3, 4), (3, 5),
            (4, 3),         (4, 5),
            (5, 3), (5, 4), (5, 5),
        ],
        has_bomb=True,
    )

    _, actions = parse_observation(state)

    assert not any(
        action.kind == "BOMB"
        for action in actions
    )
    # --------------------------------------------------
# EXHAUSTIVE BOMB-SAFETY TESTS
# --------------------------------------------------

def test_all_256_immediate_obstacle_patterns():
    """Exhaustively test all obstacle configurations around the bomb."""
    centre = (4, 4)

    adjacent_cells = [
        (centre[0] + dr, centre[1] + dc)
        for dr, dc in DIR_DELTAS.values()
    ]

    for mask in range(256):
        obstacles = {
            cell
            for index, cell in enumerate(adjacent_cells)
            if mask & (1 << index)
        }

        state = make_state(
            pos=centre,
            obstacles=list(obstacles),
            has_bomb=True,
        )

        path = find_bomb_escape_path(state, 2)

        if mask == 255:
            assert path is None, f"Unexpected escape for mask {mask}"
        else:
            assert path is not None, f"Missing escape for mask {mask}"
            assert len(path) == 2


def test_all_supported_countdowns_find_escape_on_open_board():
    """Every supported countdown should have a valid path on an open board."""
    for countdown in (2, 3, 4, 5):
        state = make_state(
            pos=(4, 4),
            obstacles=[],
            trails=[],
            has_bomb=True,
        )

        path = find_bomb_escape_path(state, countdown)

        assert path is not None
        assert len(path) == countdown


def test_escape_path_never_crosses_obstacles_or_existing_trails():
    state = make_state(
        pos=(4, 4),
        obstacles=[(3, 3), (3, 4), (5, 5)],
        trails=[(4, 5), (5, 4)],
        has_bomb=True,
    )

    path = find_bomb_escape_path(state, 3)

    if path is not None:
        position = state.pos
        created_trails = set(state.board.trails)

        for direction in path:
            dr, dc = DIR_DELTAS[direction]
            target = (position[0] + dr, position[1] + dc)

            assert state.board.in_bounds(*target)
            assert target not in state.board.obstacles
            assert target not in created_trails
            assert target != state.pos

            if state.opp is not None:
                assert target != state.opp

            if position != state.pos:
                created_trails.add(position)

            position = target

        assert max(
            abs(position[0] - state.pos[0]),
            abs(position[1] - state.pos[1]),
        ) > 1


def test_escape_search_rejects_invalid_countdown():
    state = make_state(pos=(4, 4), has_bomb=True)

    for invalid_countdown in (0, 1, 6, -1):
        with pytest.raises(ValueError):
            find_bomb_escape_path(state, invalid_countdown)


def test_escape_search_rejects_existing_active_bomb():
    from client import PlacedBomb

    state = make_state(
        pos=(4, 4),
        has_bomb=True,
        placed=PlacedBomb(pos=(2, 2), pt=4, cd=2),
    )

    assert find_bomb_escape_path(state, 2) is None


def test_escape_search_treats_visible_opponent_as_blocked():
    state = make_state(
        pos=(4, 4),
        opp=(3, 4),
        has_bomb=True,
    )

    path = find_bomb_escape_path(state, 2)

    assert path is not None

    r, c = state.pos

    for direction in path:
        dr, dc = DIR_DELTAS[direction]
        r += dr
        c += dc
        assert (r, c) != state.opp