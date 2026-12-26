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
in either order, which every order checks. Of a process that touches no value anything beside it reads or writes, one order stands
for all (``_alone``): they lead to the same state and refuse the same. An edge with a Relation (17.1): a process may start once the first of a StartToStart
edge may, and is run, being one instant here, once the first of each EndToEnd edge into it has ended; what it needs from
its start on (its preconditions but those of its Posts, ``ActionInfo.end_conditions``) has to hold as soon as it may start.
Where the first of a StartToStart edge changes something as it starts (its Start effects, ``ActionInfo.begins``: a carrier leaves its
place), it is two instants, and the other may run between them.

The problem is replayed with unified planning's sequential simulator. Not yet: condition guards (the exporter writes none).
"""

from __future__ import annotations

from dataclasses import dataclass

from .problem import Compiled, Refused

LIMIT = 200_000                                         # configurations: the orders of a unit's graph, not of a batch


@dataclass(frozen=True, eq=False)
class Way:
    """A way a process may run: an action instance of the problem of ``compiled``, ending with the outcome that problem
    assumes. A process has one per outcome it is followed with, and more where branches join in it: each branch's."""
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
    from modplan.execution.graph import END_TO_END, START_TO_START
    # Those another process may start with whose Start effects change something: run in two instants.
    begins = {e.first for e in graph.edges if e.relation == START_TO_START and any(
        worlds[id(way.compiled)].begins(way.instance) for possible in ways.get(e.first, {}).values() for way in possible)}
    into, ends = {}, {}                                 # process -> the edges that decide its start; the firsts it ends after
    for edge in graph.edges:
        if edge.relation == END_TO_END:
            ends.setdefault(edge.second, []).append(edge.first)
        else:
            into.setdefault(edge.second, []).append(edge)
    every = [way for by_outcome in ways.values() for possible in by_outcome.values() for way in possible]
    world.watch([worlds[id(way.compiled)].touched(way.instance) for way in every])
    alone = _alone(graph, {path: [worlds[id(way.compiled)].touched(way.instance) for possible in by_outcome.values() for way in possible]
                           for path, by_outcome in ways.items()})
    seen, stack = set(), [(world.initial(), (), ())]
    while stack:
        state, status, ended = stack.pop()
        status, ended = _settled(graph, into, begins, dict(status), dict(ended))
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
        started = [p for p, s in status.items() if s in ("ready", "begun")]
        starting = [p for p in started if p in begins and status[p] == "ready"]
        ready = [p for p in started if p not in starting and all(status.get(first) in ("done", "skipped") for first in ends.get(p, ()))]
        if not ready and not starting:
            raise Refused(f"the graph is stuck with processes waiting after {_run(ended)}")
        for path in started:                            # it may run already, and waits at its end for another
            if path in ready or path in starting and not ends.get(path):
                continue
            runs = [way for possible in ways[path].values() for way in possible]
            if status[path] == "ready" and not any(worlds[id(way.compiled)].starts(way.instance, state) for way in runs):
                raise Refused(f"{path}: what it needs from its start on does not hold where the graph may start it,"
                              f" after {_run(ended)}")
            for first in ends[path]:                    # and changes nothing that one needs, which runs meanwhile
                if status.get(first) in ("ready", "begun") and any(worlds[id(way.compiled)].disturbs(way.instance, other.instance)
                                                        for way in runs for possible in ways[first].values() for other in possible
                                                        if other.compiled is way.compiled):
                    raise Refused(f"{path}: it changes what {first} needs, which may run at the same time, after {_run(ended)}")
        for path in starting:
            found = [begun for possible in ways[path].values() for way in possible if worlds[id(way.compiled)].starts(way.instance, state)
                     and (begun := worlds[id(way.compiled)].begin(way.instance, state)) is not None]
            if not found:
                raise Refused(f"{path}: it does not apply where the graph may run it, after {_run(ended)}")
            stack += [(begun, tuple({**status, path: "begun"}.items()), tuple(ended.items())) for begun in found]
        for path in next(([p] for p in ready if alone(p, status)), ready):
            for outcome, possible in ways[path].items():
                reached = [after for way in possible
                           if (after := worlds[id(way.compiled)].apply(way.instance, state, begun=status[path] == "begun")) is not None]
                if not reached:
                    raise Refused(f"{path}: {possible[0].instance} does not apply where the graph may run it,"
                                  f" after {_run(ended)}")
                for after in reached:
                    stack.append((after, tuple({**status, path: "done"}.items()),
                                  tuple({**ended, path: outcome}.items())))
    return len(seen)


@dataclass(frozen=True)
class Touched:
    """What an action instance reads and writes: fluent -> the arguments (None: any, where they are not plain objects)."""
    reads: dict
    writes: dict

    def meets(self, other: "Touched") -> bool:
        """Whether one of them writes what the other reads or writes: their order may matter."""
        return _share(self.writes, other.reads) or _share(self.writes, other.writes) or _share(self.reads, other.writes)


def _share(one: dict, two: dict) -> bool:
    return any(one[f] is None or two[f] is None or not one[f].isdisjoint(two[f]) for f in one.keys() & two.keys())


def _alone(graph, touched: dict):
    """Whether a ready process can be run before all others without leaving out an order that matters: it touches nothing that
    a process still to run touches, but for those that come after it in the graph, and no edge of it has a Relation (it may
    then overlap)."""
    after: dict[str, set] = {path: set() for path in graph.processes}
    for edge in graph.edges:
        after.setdefault(edge.first, set()).add(edge.second)
    related = {path for edge in graph.edges if edge.relation for path in (edge.first, edge.second)}
    later: dict[str, set] = {}

    def following(path) -> set:
        if path not in later:
            found, stack = set(), list(after[path])
            while stack:
                if (one := stack.pop()) not in found:
                    found.add(one)
                    stack += after[one]
            later[path] = found
        return later[path]
    apart: dict[tuple, bool] = {}

    def independent(one, two) -> bool:
        if (one, two) not in apart:
            apart[(one, two)] = apart[(two, one)] = not any(a.meets(b) for a in touched.get(one, ()) for b in touched.get(two, ()))
        return apart[(one, two)]

    def alone(path, status: dict) -> bool:
        return path not in related and all(
            other == path or status.get(other) in ("done", "skipped") or other in following(path) or independent(path, other)
            for other in graph.processes)
    return alone


def _settled(graph, into: dict, begins: set, status: dict, ended: dict) -> tuple[dict, dict]:
    """Every process decided that can be (17.2): ready (to run) or skipped. One that may start with one of ``begins`` waits
    until that has begun."""
    changed = True
    while changed:
        changed = False
        for path, process in graph.processes.items():
            if path in status:
                continue
            edges = into.get(path, [])
            if any(status.get(e.first) not in ("done", "skipped") and not (
                    e.relation and status.get(e.first) == ("begun" if e.first in begins else "ready")) for e in edges):
                continue
            status[path] = "ready" if process.runs([_true(e, status, ended) for e in edges]) else "skipped"
            changed = True
    return status, ended


def _true(edge, status: dict, ended: dict) -> bool:
    if edge.relation:                                   # StartToStart: first may have started
        return status.get(edge.first) in ("ready", "begun", "done")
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
        self.watched: list = []
        self._touched: dict[int, tuple] = {}

    def watch(self, touched: list[Touched]) -> None:
        """What tells two states apart: the values any of these actions writes; the others stay as they are."""
        if any(arguments is None for t in touched for arguments in t.writes.values()):
            self.watched = list(self.problem.initial_values)
        else:
            self.watched = list(dict.fromkeys(f(*arguments) for t in touched for f, several in t.writes.items() for arguments in several))

    def touched(self, instance) -> Touched:
        """What ``instance`` reads (its preconditions, its effects' conditions and values) and writes."""
        if id(instance) in self._touched:
            return self._touched[id(instance)][1]
        given = dict(zip(instance.action.parameters, instance.actual_parameters))
        free = self.problem.environment.free_vars_extractor
        reads, writes = {}, {}

        def note(into: dict, fluent) -> None:
            plain = all(a.is_constant() or a.is_object_exp() for a in fluent.args)
            if not plain or into.get(fluent.fluent(), ()) is None:
                into[fluent.fluent()] = None
            else:
                into.setdefault(fluent.fluent(), set()).add(tuple(fluent.args))
        effects = instance.action.effects
        for expression in (*instance.action.preconditions, *(e.condition for e in effects), *(e.value for e in effects)):
            for fluent in free.get(expression.substitute(given).simplify()):
                note(reads, fluent)
        for effect in effects:
            fluent = effect.fluent.substitute(given).simplify()
            note(writes, fluent)
            for argument in fluent.args:
                for nested in free.get(argument):
                    note(reads, nested)
        found = Touched(reads, writes)
        self._touched[id(instance)] = (instance, found)     # the instance too: an id is its own only while it lives
        return found

    def initial(self):
        return self.simulator.get_initial_state()

    def key(self, state):
        return tuple(state.get_value(f) for f in self.watched)

    def apply(self, instance, state, begun: bool = False):
        """The state after ``instance``; None where it does not apply. ``begun``: it has started already (``begin``)."""
        if begun:
            state = self.begin(instance, state, back=True)
        return self.simulator.apply(state, instance) if state is not None else None

    def begins(self, instance) -> list:
        """What ``instance`` changes as it starts: (the value gone from then on, the one instead), where they differ."""
        given = dict(zip(instance.action.parameters, instance.actual_parameters))
        pairs = [[value.substitute(given).simplify() for value in pair]
                 for pair in getattr(self.compiled.actions[instance.action.name], "begins", ())]
        return [(gone, come) for gone, come in pairs if gone != come]

    def begin(self, instance, state, back: bool = False):
        """The state once ``instance`` has started, from the one before; ``back``: the other way. None where it is neither."""
        true, false = (getattr(self.problem.environment.expression_manager, n)() for n in ("TRUE", "FALSE"))
        values = {}
        for gone, come in self.begins(instance):
            gone, come = (come, gone) if back else (gone, come)
            if not state.get_value(gone).bool_constant_value():
                return None
            values.update({gone: false, come: true})
        return state.make_child(values) if values else state

    def joins(self, second, first, state) -> bool:
        """Whether ``second`` may start once ``first``, which runs from ``state``, has started: what it needs of what first
        changes holds from then on and after first, and it changes nothing that first reads or changes."""
        if not self.begins(first):
            return False
        begun, after = self.begin(first, state), self.apply(first, state)
        one, two = self.touched(first), self.touched(second)
        if begun is None or after is None or _share(two.writes, one.reads) or _share(two.writes, one.writes):
            return False
        from unified_planning.model.walkers import StateEvaluator
        given = dict(zip(second.action.parameters, second.actual_parameters))
        free, evaluator = self.problem.environment.free_vars_extractor, StateEvaluator(self.problem)
        changed = {f(*arguments) for f, several in one.writes.items() for arguments in several or ()} | {f for p in self.begins(first) for f in p}
        needs = [pre for pre in (p.substitute(given).simplify() for p in second.action.preconditions) if changed & free.get(pre)]
        return all(evaluator.evaluate(pre, s).bool_constant_value() for pre in needs for s in (begun, after))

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
