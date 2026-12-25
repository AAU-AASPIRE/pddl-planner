"""The exported graph replayed on the planning problem it came from (plan D52 (4)): nothing is published that this refuses.

From the unit's initial state, the graph (flat, D54) runs as section 17.2 has it: a process is ready when every edge into
it is decided; it runs if one of them is true (or it has none), or, where its Join is All, if every one is (modplan's
``Process.runs``, the one place that says it), else it is skipped; an edge is true when its first
process succeeded and its guard holds (an Outcome guard: first ended with that outcome). Every process runs its action
instance atomically, in **every order** the graph leaves open. An action determinised on a OneOf's outcome ends with the
one it was determinised to; a step a continuation was planned after (D58) ends with **every outcome** that was planned on
from, each run followed to the goal (D77 (2)). Not followed: an outcome no plan continues after (the goal held already, or it
lies beyond the depth planned to). The replay refuses a process whose precondition does not hold when it may run, a unit
stuck with processes waiting, and a graph that ends without the goal. Processes overlapping in time are taken one after the other: what the graph runs in parallel must not interfere
in either order, which every order checks. An edge with a Relation (17.1): a process may start once the first of a StartToStart
edge may, and is run, being one instant here, once the first of each EndToEnd edge into it has ended; what it needs from
its start on (its preconditions but those of its Posts, ``ActionInfo.end_conditions``) has to hold as soon as it may start.

The problem is replayed with unified planning's sequential simulator. Not yet: condition guards (the exporter writes none).
"""

from __future__ import annotations

from dataclasses import dataclass

from .problem import Compiled, Refused

LIMIT = 200_000                                         # configurations: the orders of a unit's graph, not of a batch


@dataclass(frozen=True, eq=False)
class Way:
    """A way a process may run: an action instance of the problem of ``compiled``, ending with the outcome that problem
    assumes. A process has one per outcome it is followed with, and more where branches share it: each branch's."""
    compiled: Compiled
    instance: object

    @property
    def outcome(self):
        """The meaning of the outcome it ends with; None where its capability has none."""
        return getattr(self.compiled.actions[self.instance.action.name].outcome, "meaning", None)


def replay(compiled: Compiled, graph, instances: dict) -> int:
    """Replay ``graph`` (modplan's Graph) whose processes run ``instances`` (process path -> the plan's ActionInstance, or
    its Ways) from the initial state of ``compiled.problem``; the configurations it went through. Refused where the graph
    does not reach the goal."""
    for edge in graph.edges:
        if edge.condition is not None:
            raise Refused(f"{edge.path}: condition guards are not yet replayed")
    world, worlds = _Simulated(compiled), {}
    ways: dict[str, dict] = {}                          # process -> outcome -> its ways to end with it
    for path, given in instances.items():
        for way in given if isinstance(given, (list, tuple)) else (Way(compiled, given),):
            if id(way.compiled) not in worlds:
                worlds[id(way.compiled)] = world if way.compiled is compiled else _Simulated(way.compiled)
            ways.setdefault(path, {}).setdefault(way.outcome, []).append(way)
    from modplan.execution.graph import END_TO_END
    into, ends = {}, {}                                 # process -> the edges that decide its start; the firsts it ends after
    for edge in graph.edges:
        if edge.relation == END_TO_END:
            ends.setdefault(edge.second, []).append(edge.first)
        else:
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
        started = [p for p, s in status.items() if s == "ready"]
        ready = [p for p in started if all(status.get(first) in ("done", "skipped") for first in ends.get(p, ()))]
        if not ready:
            raise Refused(f"the graph is stuck with processes waiting after {_run(ended)}")
        for path in started:                            # it may run already, and waits at its end for another
            if path in ready:
                continue
            runs = [way for possible in ways[path].values() for way in possible]
            if not any(worlds[id(way.compiled)].starts(way.instance, state) for way in runs):
                raise Refused(f"{path}: what it needs from its start on does not hold where the graph may start it,"
                              f" after {_run(ended)}")
            for first in ends[path]:                    # and changes nothing that one needs, which runs meanwhile
                if status.get(first) == "ready" and any(worlds[id(way.compiled)].disturbs(way.instance, other.instance)
                                                        for way in runs for possible in ways[first].values() for other in possible
                                                        if other.compiled is way.compiled):
                    raise Refused(f"{path}: it changes what {first} needs, which may run at the same time, after {_run(ended)}")
        for path in ready:
            for outcome, possible in ways[path].items():
                reached = [after for way in possible
                           if (after := worlds[id(way.compiled)].apply(way.instance, state)) is not None]
                if not reached:
                    raise Refused(f"{path}: {possible[0].instance} does not apply where the graph may run it,"
                                  f" after {_run(ended)}")
                for after in reached:
                    stack.append((after, tuple({**status, path: "done"}.items()),
                                  tuple({**ended, path: outcome}.items())))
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
            if any(status.get(e.first) not in (("ready", "done", "skipped") if e.relation else ("done", "skipped")) for e in edges):
                continue
            status[path] = "ready" if process.runs([_true(e, status, ended) for e in edges]) else "skipped"
            changed = True
    return status, ended


def _true(edge, status: dict, ended: dict) -> bool:
    if edge.relation:                                   # StartToStart: first may have started
        return status.get(edge.first) in ("ready", "done")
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
        self.compiled, self.simulator = compiled, UPSequentialSimulator(self.problem)
        self.fluents = list(self.problem.initial_values)

    def initial(self):
        return self.simulator.get_initial_state()

    def key(self, state):
        return tuple(state.get_value(f) for f in self.fluents)

    def apply(self, instance, state):
        """The state after ``instance``; None where it does not apply."""
        return self.simulator.apply(state, instance)

    def starts(self, instance, state) -> bool:
        """Whether what ``instance`` needs from its start on holds: its preconditions, but for what its Posts need."""
        from unified_planning.model.walkers import StateEvaluator
        given = dict(zip(instance.action.parameters, instance.actual_parameters))
        late = getattr(self.compiled.actions[instance.action.name], "end_conditions", ())
        evaluator = StateEvaluator(self.problem)
        return all(evaluator.evaluate(pre.substitute(given), state).bool_constant_value()
                   for pre in instance.action.preconditions if pre not in late)

    def disturbs(self, instance, other) -> bool:
        """Whether ``instance`` changes a value a precondition of ``other`` reads."""
        grounded = lambda a, e: e.substitute(dict(zip(a.action.parameters, a.actual_parameters))).simplify()   # noqa: E731
        changed = {grounded(instance, e.fluent) for e in instance.action.effects}
        free = self.problem.environment.free_vars_extractor
        return any(changed & free.get(grounded(other, pre)) for pre in other.action.preconditions)

    def goal(self, state) -> bool:
        return self.simulator.is_goal(state)


__all__ = ["LIMIT", "Way", "replay"]
