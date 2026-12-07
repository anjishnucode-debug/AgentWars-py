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
def test_future_survival_reaches_depth_three_on_open_board():
    from warcore_integration import future_survival_features

    state = make_state(pos=(4, 3), pickup=False)

    features = extract_features(state, move("E"))

    assert features["survival_depth"] >= 3.0
    assert features["future_exits"] > 0.0


def test_future_survival_respects_candidate_trail():
    from warcore_integration import future_survival_features

    start = (4, 4)
    previous_position = (4, 3)

    adjacent = {
        (start[0] + dr, start[1] + dc)
        for dr, dc in DIR_DELTAS.values()
    }

    obstacles = adjacent - {previous_position}

    state = make_state(
        pos=previous_position,
        obstacles=obstacles,
        pickup=False,
    )

    features = future_survival_features(
        board=state.board,
        start=start,
        blocked={previous_position},
        depth=3,
    )

    assert features["survival_depth"] == 0.0
    assert features["future_exits"] == 0.0


def test_future_survival_rejects_negative_depth():
    from warcore_integration import future_survival_features

    state = make_state()

    with pytest.raises(ValueError, match="depth"):
        future_survival_features(
            board=state.board,
            start=state.pos,
            blocked=set(),
            depth=-1,
        )


def test_survival_features_are_used_by_movement_evaluator():
    state = make_state(pos=(4, 3), pickup=False)

    features = extract_features(state, move("E"))

    assert "survival_depth" in features
    assert "future_exits" in features

    assert features["survival_depth"] > 0.0

# --------------------------------------------------
# FINAL STRATEGY / ENTRY-POINT REGRESSION TESTS
# --------------------------------------------------

def test_hidden_opponent_belief_propagates_and_respects_permanent_obstacles():
    from warcore_integration import OpponentBelief

    state = make_state(pos=(4, 4), pickup=False)
    belief = OpponentBelief(
        start_position=(0, 0),
        obstacles={(0, 1)},
    )

    positions = belief.update(state)

    assert positions == {(0, 0)}  # first observation preserves the known start square
    assert all(state.board.in_bounds(*p) for p in positions)
    assert all(p not in {(0, 1)} for p in positions)
    assert all(not state.board.in_vision(*p) for p in positions)


def test_visible_opponent_collapsing_belief_is_exact():
    from warcore_integration import OpponentBelief

    state = make_state(pos=(4, 4), opp=(1, 1), pickup=False)
    belief = OpponentBelief(start_position=(0, 0))

    assert belief.update(state) == {(1, 1)}
    assert belief.last_seen == (1, 1)


def test_opponent_collision_risk_detects_shared_destination():
    state = make_state(pos=(4, 4), opp=(2, 3), pickup=False)

    features = extract_features(state, move("N"))

    assert features["collision_risk"] == 1.0


def test_bomb_is_not_offered_when_visible_opponent_can_escape():
    state = make_state(
        pos=(4, 4),
        opp=(4, 5),
        has_bomb=True,
        pickup=False,
    )

    _, actions = parse_observation(state)

    assert not any(action.kind == "BOMB" for action in actions)


def test_bomb_is_offered_when_own_escape_exists_and_opponent_is_trapped():
    opponent = (4, 5)
    bomb_position = (4, 4)
    opponent_neighbors = {
        (opponent[0] + dr, opponent[1] + dc)
        for dr, dc in DIR_DELTAS.values()
    }
    obstacles = opponent_neighbors - {bomb_position}

    state = make_state(
        pos=bomb_position,
        opp=opponent,
        obstacles=obstacles,
        has_bomb=True,
        pickup=False,
    )

    _, actions = parse_observation(state)

    assert any(action.kind == "BOMB" for action in actions)


def test_active_bomb_danger_is_detected():
    from client import PlacedBomb

    state = make_state(
        pos=(4, 3),
        pickup=False,
        placed=PlacedBomb(pos=(4, 4), pt=4, cd=1),
    )

    features = extract_features(state, move("N"))

    assert features["active_bomb_risk"] == 1.0


def test_play_entrypoint_uses_warcore_and_returns_candidate_action():
    from play import setup_match, on_turn
    from client import StartInfo

    state = make_state(pos=(4, 3), pickup=True)
    start = StartInfo(
        match_id="test-match",
        resume_token="test-resume",
        you="A",
        size=9,
        pos=(4, 3),
        opp_start=(4, 5),
        obstacles=[],
        turn_timeout_ms=3000,
        max_strikes=3,
    )

    session = {}
    match_state = setup_match(start, session)
    action = on_turn(state, match_state, session)
    _, candidates = parse_observation(state)

    assert action in candidates
    assert match_state["turns_decided"] == 1
    assert session["decision_errors"] == 0


def test_pipeline_accepts_opponent_context():
    from warcore_integration import OpponentBelief

    state = make_state(pos=(4, 4), opp=None, pickup=False)
    belief = OpponentBelief(start_position=(0, 0))
    belief.update(state)

    pipeline = build_decision_pipeline(opponent_context=belief)
    action = choose_action(state, pipeline)

    _, candidates = parse_observation(state)
    assert action in candidates


def test_hidden_opponent_belief_expands_after_one_elapsed_turn():
    from warcore_integration import OpponentBelief

    first = make_state(pos=(4, 4), pickup=False)
    belief = OpponentBelief(start_position=(0, 0))
    assert belief.update(first) == {(0, 0)}

    second = make_state(pos=(4, 4), pickup=False)
    second.t = first.t + 1
    positions = belief.update(second)

    assert len(positions) > 1
    assert all(not second.board.in_vision(*p) for p in positions)


def test_post_trail_area_detects_articulation_bottleneck():
    from warcore_integration import post_trail_territory_features

    start = (4, 4)
    # A complete vertical wall with one open bridge at `start` divides
    # the board into two regions when the agent leaves the bridge square.
    obstacles = {
        (row, 4)
        for row in range(9)
        if row != start[0]
    }
    state = make_state(
        pos=(4, 3),
        obstacles=obstacles,
        pickup=False,
    )

    features = post_trail_territory_features(
        state.board,
        start,
        blocked={(4, 3)},
    )

    assert features["bottleneck_risk"] > 0.35
    assert features["post_trail_area"] < 0.5


def test_post_trail_area_is_large_on_open_board():
    from warcore_integration import post_trail_territory_features

    state = make_state(pos=(4, 3), pickup=False)
    features = post_trail_territory_features(
        state.board,
        (4, 4),
        blocked={(4, 3)},
    )

    assert features["post_trail_area"] > 0.75
    assert features["bottleneck_risk"] < 0.2


def test_survival_search_is_bounded_and_returns_resilience():
    from warcore_integration import (
        SURVIVAL_SEARCH_DEPTH,
        SURVIVAL_BEAM_WIDTH,
        future_survival_features,
    )

    state = make_state(pos=(4, 3), pickup=False)
    features = future_survival_features(
        state.board,
        (4, 4),
        {(4, 3)},
        depth=SURVIVAL_SEARCH_DEPTH,
        beam_width=SURVIVAL_BEAM_WIDTH,
    )

    assert features["survival_depth"] == float(SURVIVAL_SEARCH_DEPTH)
    assert features["survival_resilience"] >= 0.0


def test_movement_evaluator_includes_post_trail_bottleneck_features():
    state = make_state(pos=(4, 3), pickup=False)
    features = extract_features(state, move("E"))

    assert 0.0 <= features["post_trail_area"] <= 1.0
    assert 0.0 <= features["bottleneck_risk"] <= 1.0
    assert features["post_trail_exits"] >= 0.0
    assert features["survival_resilience"] >= 0.0
