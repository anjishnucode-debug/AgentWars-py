"""Synthetic local benchmark for the WARCORE decision pipeline.

Run:
    python bench_strategy.py --iterations 5000

This measures Python decision time only; it does not include WebSocket or server
latency and is not a substitute for the official match profiler.
"""

from __future__ import annotations

import argparse
import statistics
import time

from client import BoardState, TurnState
from warcore_integration import OpponentBelief, build_decision_pipeline, choose_action


def make_state(*, pos=(4, 4), opp=(0, 0), obstacles=(), trails=(), pickup=True):
    board = BoardState(
        size=9,
        you="A",
        pos=pos,
        opp=opp,
        obstacles=set(obstacles),
        trails=set(trails),
        pickup=pickup,
    )
    return TurnState(
        t=10,
        pos=pos,
        opp=opp,
        trails=list(trails),
        pickup=pickup,
        has_bomb=False,
        placed=None,
        strikes=0,
        deadline_ms=3000,
        board=board,
    )


def run_case(label, state, iterations):
    belief = OpponentBelief(
        start_position=state.opp or (0, 0),
        obstacles=state.board.obstacles,
    )
    belief.update(state)
    pipeline = build_decision_pipeline(opponent_context=belief)

    # Warm up imports, caches and interpreter paths before measurement.
    for _ in range(100):
        choose_action(state, pipeline)

    samples = []
    for _ in range(iterations):
        start = time.perf_counter_ns()
        choose_action(state, pipeline)
        samples.append((time.perf_counter_ns() - start) / 1_000_000)

    ordered = sorted(samples)
    p95 = ordered[min(len(ordered) - 1, int(len(ordered) * 0.95))]
    print(
        f"{label}: n={iterations}, "
        f"avg={statistics.mean(samples):.3f} ms, "
        f"median={statistics.median(samples):.3f} ms, "
        f"p95={p95:.3f} ms, max={max(samples):.3f} ms"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--iterations", type=int, default=500)
    args = parser.parse_args()
    count = max(100, args.iterations)

    print("WARCORE synthetic decision benchmark (not server latency)")
    run_case(
        "Open board / 8-way mobility",
        make_state(pos=(4, 4), opp=(0, 0)),
        count,
    )
    run_case(
        "Constrained board",
        make_state(
            pos=(1, 1),
            opp=(7, 7),
            obstacles={(0, 2), (1, 2), (2, 2), (3, 2), (5, 5), (5, 6)},
            trails={(2, 1)},
        ),
        count,
    )


if __name__ == "__main__":
    main()
