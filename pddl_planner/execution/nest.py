"""The plan's leaves nested under the Bill of Process steps they serve (plan D52 (2), (3)): what the exporter does between the
plan's flat order and the graph it writes, on the steps' indices.

The Process AAS made from the product (aas-model's ``process_from_product``) has a node per step of the product, named after
the step's NodeId. Each leaf gets a **home**: the step it carries out (``ActionInfo.step``, D49 (2)); an Occupying or
Releasing the step whose leaf its claim holds (it takes the resource before that leaf with no Releasing of it between, or gives
it up after with no Occupying between); any other leaf (a move, the shuttle's claim across steps, what disposes of a unit) the
EntryNode. Then:

- **Merged tails.** Where a leaf of a step branches and every outcome goes on with the same leaves of that step (the same
  action on the same objects, ordered alike; a Releasing of its resource, typically), they are one leaf after the branching
  one, unguarded, and the guard moves to the step's exit: the edges out of the step carry it.
- **Lifted edges.** An edge between leaves of two different nodes becomes an edge between those nodes (or a node and a leaf
  of the EntryNode), with the guard of the branch the leaf it leaves is on. What a lifted edge orders that the plan did not is
  a **loss** (the graph is coarser than the plan, never looser); an order of two nodes both ways cannot be nested and is
  refused, as is a step order of the product the plan does not keep.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Optional, Union

from aas_model.constants import LAB

from .problem import Refused

OCCUPYING, RELEASING = f"{LAB}Occupying", f"{LAB}Releasing"

Token = Union[int, str]          # a leaf (its step's index) or a step's node (its name)
Edge = tuple                     # (first, second, outcome or None, the leaf whose outcome it is or None)


@dataclass
class Nesting:
    kept: list[int]                                     # the steps still leaves (merged copies left out)
    home: dict[int, Optional[str]]                      # step index -> the step node it is in (None: the EntryNode)
    edges: dict[Optional[str], set] = field(default_factory=dict)   # scope (a step node, None the EntryNode) -> {Edge}
    losses: list[tuple[Token, Token, int]] = field(default_factory=list)   # (first, second, pairs it orders anew)


def nest(compiled, steps: list, pairs: Iterable[tuple], step_nodes: Iterable[str],
         step_order: Iterable[tuple[str, str]] = ()) -> Nesting:
    """``steps`` the plan's Steps, ``pairs`` its direct order (i, j, the outcome of i that guards it, or None),
    ``step_nodes`` the names of the Process AAS's step nodes and ``step_order`` their Precedes (which the plan must keep)."""
    step_nodes = set(step_nodes)
    edges = {(i, j, o, i if o is not None else None) for i, j, o in pairs}
    order = _closed({(i, j) for i, j, *_ in edges})
    home = _homes(compiled, steps, order, step_nodes)
    _settle_homes(compiled, steps, order, home)
    edges, removed = _merge(steps, edges, home)
    kept = [i for i in range(len(steps)) if i not in removed]
    _one_branch_each(steps, edges, home, kept)
    labels = _labels(edges, home)
    scoped: dict[Optional[str], set] = {None: set()}
    for i, j, o, g in edges:
        a, b = home[i] or i, home[j] or j
        if a == b:
            scoped.setdefault(a, set()).add((i, j, o, g) if g == i else (i, j, None, None))
            continue
        if g is None and home[i] is not None:
            o, g = labels.get(i, (None, None))
        if g is not None and (home[g] or g) != a:
            raise Refused(f"the guard of {_said(steps, g)} would lead out of a node it is not in")
        scoped[None].add((a, b, o, g))
    top = scoped[None]
    top -= {(a, b, o, g) for a, b, o, g in top if g is not None and (a, b, None, None) in top}
    flat = _closed({(i, j) for i, j, *_ in edges})
    lifted = _closed({(a, b) for a, b, *_ in top})
    if any((a, a) in lifted for a, _ in lifted):
        raise Refused("the plan orders the leaves of two steps both ways: they cannot be nested under their steps")
    for a, b in step_order:
        if a in step_nodes and b in step_nodes and (a, b) not in lifted:
            raise Refused(f"the plan does not keep the product's order: {a} before {b}")
    missing = step_nodes - {h for h in home.values() if h is not None}
    if missing:
        raise Refused(f"no leaf of the plan carries out the step(s) {', '.join(sorted(missing))}")
    members = {}
    for i in kept:
        members.setdefault(home[i] or i, set()).add(i)
    losses = []
    for a, b, *_ in sorted(top, key=lambda e: (str(e[0]), str(e[1]))):
        new = sum(1 for x in members[a] for y in members[b] if (x, y) not in flat)
        if new and (a, b) not in {(x[0], x[1]) for x in losses}:
            losses.append((a, b, new))
    return Nesting(kept, home, {s: _reduced(e) for s, e in scoped.items()}, losses)


def _homes(compiled, steps: list, order: set, step_nodes: set) -> dict[int, Optional[str]]:
    home: dict[int, Optional[str]] = {}
    for i, step in enumerate(steps):
        node = compiled.actions[step.action].step
        home[i] = node if node in step_nodes else None
    value_adding = [(i, home[i]) for i in range(len(steps)) if home[i] is not None]
    for i, step in enumerate(steps):
        meaning, resource = step.capability.meaning, step.capability.aas
        if home[i] is not None or meaning not in (OCCUPYING, RELEASING):
            continue
        same = lambda m: [k for k, s in enumerate(steps) if s.capability.meaning == m and s.capability.aas == resource]
        served = [(leaf, node) for leaf, node in value_adding if steps[leaf].capability.aas == resource]
        if meaning == OCCUPYING:
            held = [(leaf, node) for leaf, node in served if (i, leaf) in order
                    and not any((i, r) in order and (r, leaf) in order for r in same(RELEASING))]
            home[i] = held[0][1] if held else None
        else:
            held = [(leaf, node) for leaf, node in served if (leaf, i) in order
                    and not any((leaf, o) in order and (o, i) in order for o in same(OCCUPYING))]
            home[i] = held[-1][1] if held else None
    return home


def _settle_homes(compiled, steps: list, order: set, home: dict) -> None:
    """A claim's leaf in a step with a leaf of another step between it and the step's own leaf goes to the EntryNode (it would
    order the two nodes both ways); a leaf of the EntryNode between two leaves of one step goes into that step (the
    lowest node holding its neighbours). Until nothing moves; what still crosses is refused by the cycle check."""
    fixed = {i for i, step in enumerate(steps) if compiled.actions[step.action].step is not None and home[i] is not None}
    for _ in range(len(steps) + 1):
        moved = False
        for x in range(len(steps)):
            node = home[x]
            if x in fixed:
                continue
            if node is not None:
                members = [z for z in fixed if home[z] == node]          # the step's own leaf
                crossing = any(home[y] not in (None, node) and (((z, y) in order and (y, x) in order)
                                                    or ((x, y) in order and (y, z) in order))
                               for y in range(len(steps)) for z in members)
                if crossing:
                    home[x], moved = None, True
            else:
                around = {home[a] for a in range(len(steps)) if home[a] is not None and (a, x) in order} & {
                    home[c] for c in range(len(steps)) if home[c] is not None and (x, c) in order}
                if len(around) == 1:
                    home[x], moved = around.pop(), True
        if not moved:
            return


def _one_branch_each(steps: list, edges: set, home: dict, kept: list) -> None:
    """Refused: a step node whose leaves are not all behind the same outcomes of a branching leaf outside it (as one node
    it would run them all whenever one of them runs)."""
    after: dict[int, list] = {}
    for i, j, o, g in edges:
        after.setdefault(i, []).append(j)
    behind: dict[int, set] = {}
    for i, j, o, g in edges:
        if g is None:
            continue
        stack = [j]
        while stack:
            x = stack.pop()
            if (g, o) not in behind.setdefault(x, set()):
                behind[x].add((g, o))
                stack.extend(after.get(x, ()))
    for node in {h for h in home.values() if h is not None}:
        members = [x for x in kept if home[x] == node]
        for g in {g for x in members for g, _ in behind.get(x, ()) if home[g] != node}:
            sets = {frozenset(o for g2, o in behind.get(x, ()) if g2 == g) for x in members}
            if len(sets) > 1:
                raise Refused(f"the step {node} has leaves on different outcomes of {_said(steps, g)}: not yet nested")


def _signature(step) -> tuple:
    return step.action, tuple(sorted((k, str(v)) for k, v in step.bound.items()))


def _merge(steps: list, edges: set, home: dict) -> tuple[set, dict]:
    """The same leaves of a step after each outcome of its branching leaf as one (the guard moved to the step's exit)."""
    removed: dict[int, int] = {}
    for b in sorted({g for *_, g in edges if g is not None}):
        node = home[b]
        outcomes: dict[str, set] = {}
        for i, j, o, g in edges:
            if i == b and g == b:
                outcomes.setdefault(o, set()).add(j)
        if node is None or len(outcomes) < 2:
            continue
        groups = {o: _prefix(b, o, node, edges, home) for o in outcomes}
        if not all(groups.values()):
            continue
        signature = {x: _signature(steps[x]) for group in groups.values() for x in group}
        shapes = set()
        for o, group in groups.items():
            names = [signature[x] for x in group]
            inner = frozenset((signature[i], signature[j]) for i, j, *_ in edges if i in group and j in group)
            leaving_inside = any(i in group and j not in group and home[j] == node for i, j, *_ in edges)
            branching = any(g in group for *_, g in edges)
            if len(set(names)) != len(names) or leaving_inside or branching:
                break
            shapes.add((frozenset(names), inner))
        else:
            if len(shapes) != 1:
                continue
            first = sorted(groups)[0]
            keep = {signature[x]: x for x in groups[first]}
            of = {x: o for o, group in groups.items() for x in group}
            merged = set()
            for i, j, o, g in edges:
                if i == b and g == b and j in of:
                    merged.add((b, keep[signature[j]], None, None))
                elif i in of and j in of:
                    merged.add((keep[signature[i]], keep[signature[j]], None, None))
                elif i in of:
                    merged.add((keep[signature[i]], j, of[i], b))
                else:
                    merged.add((i, j, o, g))
            for x, o in of.items():
                if keep[signature[x]] != x:
                    removed[x] = keep[signature[x]]
            edges = merged
    return edges, removed


def _prefix(b: int, outcome: str, node: str, edges: set, home: dict) -> set:
    """The leaves of ``node`` after ``b``'s ``outcome`` that only it and each other lead to."""
    into: dict[int, list] = {}
    for i, j, o, g in edges:
        into.setdefault(j, []).append((i, o, g))
    group: set = set()
    grown = True
    while grown:
        grown = False
        for x, sources in into.items():
            if x in group or home[x] != node:
                continue
            if all(i in group or (i == b and g == b and o == outcome) for i, o, g in sources):
                group.add(x)
                grown = True
    return group


def _labels(edges: set, home: dict) -> dict[int, tuple[str, int]]:
    """Per leaf of a step node after a guarded edge inside it: the outcome and the leaf it is behind (a leaf behind
    every outcome of the same leaf is behind none)."""
    after: dict[int, list] = {}
    for i, j, o, g in edges:
        after.setdefault(i, []).append(j)
    behind: dict[int, set] = {}
    for i, j, o, g in edges:
        if g is None or g != i or home[i] is None or home[j] != home[i]:
            continue
        stack = [j]
        while stack:
            x = stack.pop()
            if (o, g) in behind.setdefault(x, set()):
                continue
            behind[x].add((o, g))
            stack.extend(y for y in after.get(x, ()) if home[y] == home[i])
    every = {}
    for i, j, o, g in edges:
        if g is not None and g == i:
            every.setdefault(g, set()).add(o)
    labels = {}
    for x, found in behind.items():
        by: dict[int, set] = {}
        for o, g in found:
            by.setdefault(g, set()).add(o)
        left = {g: os for g, os in by.items() if os != every[g] or len(every[g]) < 2}    # one outcome: the plan's
        if len(left) > 1 or any(len(os) > 1 for os in left.values()):
            raise Refused("a step has branches inside branches: not yet nested")
        if left:
            ((g, os),) = left.items()
            labels[x] = (next(iter(os)), g)
    return labels


def _reduced(edges: set) -> set:
    """Without the unguarded edges another path of unguarded edges implies."""
    plain = {(a, b) for a, b, o, g in edges if g is None}
    closed = _closed(plain)
    return {(a, b, o, g) for a, b, o, g in edges
            if g is not None or not any((a, c) in plain and (c, b) in closed for c in {x for _, x in plain} - {b})}


def _closed(order: set) -> set:
    closed = set(order)
    while True:
        more = {(a, d) for a, b in closed for c, d in closed if b == c} - closed
        if not more:
            return closed
        closed |= more


def _said(steps: list, i: int) -> str:
    return steps[i].capability.path.rsplit("/", 1)[-1]
