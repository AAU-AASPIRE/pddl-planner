"""The exported graph replayed on the planning problem it came from (plan D52 (4)): nothing is published that this refuses.

From the unit's initial state, the graph (flat, D54) runs as section 17.2 has it: a process is ready when every edge into
it is decided; it runs if one of them is true (or it has none), or, where its Join is All, if every one is (modplan's
``Process.runs``, the one place that says it), else it is skipped; an edge is true when its first
process succeeded and its guard holds (an Outcome guard: first ended with that outcome). Every process runs its action
instance atomically, in **every order** the graph leaves open (an action determinised on a OneOf's outcome ends with the
one it was determinised to). The replay refuses a process whose precondition does not hold when it may run, a unit
stuck with processes waiting, and a graph that ends without the goal. Processes overlapping in time are taken one after the other: what the graph runs in parallel must not interfere
in either order, which every order checks.

The problem is replayed with unified planning's sequential simulator. Not yet: condition guards (the exporter writes none).
"""

from __future__ import annotations

from typing import Optional

from .problem import Compiled, Refused

LIMIT = 200_000                                         # configurations: the orders of a unit's graph, not of a batch


def replay(compiled: Compiled, graph, instances: dict) -> int:
    """Replay ``graph`` (modplan's Graph) whose processes run ``instances`` (process path -> the plan's ActionInstance) on
    ``compiled.problem``; the configurations it went through. Refused where the graph does not reach the goal."""
    for edge in graph.edges:
        if edge.condition is not None:
            raise Refused(f"{edge.path}: condition guards are not yet replayed")
    world = _Simulated(compiled)
    assumed = {path: getattr(compiled.actions[a.action.name].outcome, "meaning", None) for path, a in instances.items()}
    into: dict[str, list] = {}
    for edge in graph.edges:
        into.setdefault(edge.second, []).append(edge)
    seen, stack = set(), [(world.initial(), (), ())]
    while stack:
        state, status, ended = stack.pop()
        status, ended = _settled(graph, into, dict(status), dict(ended))
        key = (world.key(state), frozenset(status.items()), frozenset(ended.items()))
        if key in seen:
            continue
        seen.add(key)
        if len(seen) > LIMIT:
            raise Refused(f"more than {LIMIT} orders to replay: the graph is not checked")
        if all(status.get(p) in ("done", "skipped") for p in graph.processes):
            if not world.goal(state):
                raise Refused(f"a run of the graph ends without the goal: {_run(ended)}")
            continue
        ready = [p for p, s in status.items() if s == "ready"]
        if not ready:
            raise Refused(f"the graph is stuck with processes waiting after {_run(ended)}")
        for path in ready:
            for _, after in world.apply(instances[path], state, path):
                stack.append((after, tuple({**status, path: "done"}.items()),
                              tuple({**ended, path: assumed[path]}.items())))
    return len(seen)


def _settled(graph, into: dict, status: dict, ended: dict) -> tuple[dict, dict]:
    """Every process decided that can be (17.2): ready (to run) or skipped."""
    changed = True
    while changed:
        changed = False
        for path, process in graph.processes.items():
            if path in status:
                continue
            edges = into.get(path, [])
            if any(status.get(e.first) not in ("done", "skipped") for e in edges):
                continue
            status[path] = "ready" if process.runs([_true(e, status, ended) for e in edges]) else "skipped"
            changed = True
    return status, ended


def _true(edge, status: dict, ended: dict) -> bool:
    if status.get(edge.first) != "done":
        return False
    return edge.outcome is None or ended.get(edge.first) == edge.outcome


def _run(ended: dict) -> str:
    return ", ".join(f"{p.rsplit('/', 1)[-1]}{'=' + o.rsplit('/', 1)[-1] if o else ''}" for p, o in ended.items()) or "nothing"


class _Simulated:
    """The problem's states, as unified planning's sequential simulator has them."""

    def __init__(self, compiled: Compiled):
        from unified_planning.engines.sequential_simulator import UPSequentialSimulator
        self.problem = compiled.problem
        self.simulator = UPSequentialSimulator(self.problem)
        self.fluents = list(self.problem.initial_values)

    def initial(self):
        return self.simulator.get_initial_state()

    def key(self, state):
        return tuple(state.get_value(f) for f in self.fluents)

    def apply(self, instance, state, path: str) -> list:
        if not self.simulator.is_applicable(state, instance):
            raise Refused(f"{path}: {instance} does not apply where the graph may run it")
        return [(None, self.simulator.apply(state, instance))]

    def goal(self, state) -> bool:
        return self.simulator.is_goal(state)


__all__ = ["LIMIT", "replay"]
