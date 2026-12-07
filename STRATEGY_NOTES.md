# WARCORE final strategy notes

## Current implementation

- `play.py` now calls the WARCORE decision pipeline; it no longer selects random moves.
- `OpponentBelief` stores an exact position while the opponent is visible and propagates a conservative set of possible positions while hidden.
- Candidate moves are scored for reachable area, immediate exits, local mobility, territory race, pickup progress, collision risk, opponent proximity, short-horizon trail-aware survival, and active-bomb danger.
- Bomb placement is offered only when our escape path exists and a currently visible opponent has no modeled escape path for that countdown.
- The movement search uses bounded beam search to depth 5 with beam width 12. Each simulated move permanently blocks the square just vacated; local one- and two-step escape counts rank candidate paths.
- Post-trail territory analysis removes the candidate square (as it becomes a trail on the next move), finds the resulting connected components, and scores the largest component rather than assuming all cells connected through the candidate remain usable.
- Bottleneck risk measures how much apparent connected territory is lost when the candidate square becomes a trail. This directly targets self-confinement through articulation-like cells.

## Mechanics assumptions used

- Board is 9x9 with 8-direction movement.
- Vision is a 5x5 window.
- Moving leaves a permanent trail.
- Actions resolve simultaneously.
- A shared empty destination causes both moves to fail and creates a trail.
- Bomb placement consumes a turn; the agent receives the selected countdown number of subsequent movement opportunities.
- Bomb blast radius is 3x3.
- Obstacles survive blasts (organizer clarification); trails in the blast are cleared.
- If both players are eliminated by the same blast, the result is a draw followed by the tournament tiebreak procedure.
- A turn decision has a 3-second deadline and three strikes are available for deadline violations.

## Important limitations

1. The opponent belief is a conservative geometric envelope, not a probabilistic model trained on opponent behavior.
2. Hidden trails outside current vision can be stale because blasts may clear them. The belief model therefore does not use stale trails to prune opponent positions.
3. Territory evaluation uses the currently visible opponent position; hidden-opponent territory is not treated as exact.
4. Bomb tactical evaluation is conservative. It does not model every possible opponent response or simultaneous collision during the escape route.
5. The strategy weights are hand-designed starting values, not tournament-trained parameters.
6. Passing local tests and synthetic benchmarks does not prove a tournament win. Replay review and live-match profiling remain necessary.

## Validation commands

```powershell
python -m pytest -q
python -m compileall -q .
python bench_strategy.py --iterations 5000
```

Do not edit the official `client/` directory. Keep the tested backup branch unchanged and commit these changes on the experimental branch.
