"""What branches of a unit's plans have in common, in the graph once (plan D77 (1), its simple form).

Each outcome a plan did not assume is planned on to the goal by itself (D58), so its steps end as another branch's do: the
unit rejected, the shuttle released. Two such steps are one process with an edge from either branch where they

- are the same step: the same capability of the same resource with the same subjects and inputs, for the same step of the
  product if any (not the same action: the planner has one per way a condition may hold, a vial rejected as out of
  tolerance or as failed),
- lead to the same steps, on the same outcomes, so whatever follows is the same too, and
- never both run, whatever the outcomes are.

Whether a process runs is then as before: one true edge is enough (its Join is Any; section 17.2 (3) of the execution
model), and what follows it is the same. Not here: joining a branch where only what the rest of another needs holds.
Whether the shared step can run in the state each branch leaves is not judged here but by the replay.
"""
from __future__ import annotations

from graphlib import TopologicalSorter
from typing import Optional

LIMIT = 4096                                            # runs of a graph (outcomes in combination); above it nothing is shared


def share(steps: list, pairs: list) -> dict[int, int]:
    """Each step that is left out -> the one kept in its place (the earlier). ``steps``: what each step is, equal where two
    are the same; ``pairs``: the order as (i, j, the meaning of i's outcome that guards it or None[, its relation where it
    has one]), by their indices."""
    ran = _runs(len(steps), pairs)
    if ran is None:
        return {}
    after: dict[int, set] = {i: set() for i in range(len(steps))}
    for i, j, *how in pairs:                            # guard and relation
        after[i].add((j, *how))
    instead: dict[int, int] = {}
    found = True
    while found:                                        # a pair shared may make the steps before it lead to the same
        found = False
        for a in after:
            for b in [b for b in after if b > a]:
                if steps[a] != steps[b] or after[a] != after[b] or ran[a] & ran[b]:
                    continue
                instead[b], found = a, True
                ran[a] |= ran[b]
                del after[b]
                for i, following in after.items():
                    after[i] = {(a if j == b else j, *how) for j, *how in following}
            if found:
                break
    return {b: _kept(instead, b) for b in instead}


def _kept(instead: dict[int, int], i: int) -> int:
    while i in instead:
        i = instead[i]
    return i


def _runs(count: int, pairs: list) -> Optional[list[set]]:
    """Each step -> the runs it is part of, over every combination of the outcomes that guard an order and one more that
    guards none; None with more than ``LIMIT`` runs."""
    from modplan.execution.graph import END_TO_END
    into: dict[int, list] = {i: [] for i in range(count)}
    outcomes: dict[int, set] = {}
    before: dict[int, set] = {i: set() for i in range(count)}
    for i, j, guard, *relation in pairs:
        before[j].add(i)
        if relation == [END_TO_END]:                      # it decides nothing at j's start (17.2)
            continue
        into[j].append((i, guard))
        if guard is not None:
            outcomes.setdefault(i, set()).add(guard)
    runs: list[dict] = [{}]                             # a run: each step that ran -> the outcome it ended with
    for step in TopologicalSorter(before).static_order():
        grown = []
        for run in runs:
            if into[step] and not any(i in run and guard in (None, run[i]) for i, guard in into[step]):
                grown.append(run)
                continue
            grown += [{**run, step: outcome} for outcome in (*sorted(outcomes.get(step, ())), None)]
        runs = grown
        if len(runs) > LIMIT:
            return None
    return [{k for k, run in enumerate(runs) if i in run} for i in range(count)]


__all__ = ["LIMIT", "share"]
