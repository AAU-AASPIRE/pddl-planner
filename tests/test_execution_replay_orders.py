"""The replay leaves out orders that cannot matter (pddl_planner.execution.replay, ``_alone``): on small problems made at random it
says the same as the replay of every order. No planner is run, so no java is needed."""
from __future__ import annotations

import random
from types import SimpleNamespace


def _case(seed: int):
    """A problem of a few values and steps, each step needing and setting some of them, and a graph that orders some of them."""
    from modplan.execution.graph import Edge, Graph, Process
    from unified_planning.shortcuts import BoolType, Fluent, InstantaneousAction, Object, Problem, UserType
    r = random.Random(seed)
    problem, place = Problem("random"), UserType("place")
    at = problem.add_fluent(Fluent("at", BoolType(), p=place), default_initial_value=False)
    places = [Object(f"p{i}", place) for i in range(r.randint(3, 6))]
    problem.add_objects(places)
    for p in places:
        problem.set_initial_value(at(p), r.random() < 0.6)
    names = [f"S{i}" for i in range(r.randint(3, 6))]
    for name in names:
        action = InstantaneousAction(name)
        for p in r.sample(places, r.randint(0, 1)):
            action.add_precondition(at(p) if r.random() < 0.8 else ~at(p))
        for p in r.sample(places, r.randint(1, 2)):
            action.add_effect(at(p), r.random() < 0.7, at(r.choice(places)) if r.random() < 0.2 else True)
        problem.add_action(action)
    for p in r.sample(places, 1):
        problem.add_goal(at(p))
    outcomes = {n: SimpleNamespace(outcome=None, end_conditions=()) for n in names}
    edges = tuple(Edge(f"{a}_{b}", a, b, None) for i, a in enumerate(names) for b in names[i + 1:] if r.random() < 0.3)
    graph = Graph("urn:test", "urn:test:graph", "Test", {n: Process(n, join="All") for n in names}, edges)
    return SimpleNamespace(problem=problem, actions=outcomes), graph, {n: problem.action(n)() for n in names}


def _verdict(case):
    from pddl_planner.execution.problem import Refused
    from pddl_planner.execution.replay import replay
    try:
        return True, replay(*case)
    except Refused:
        return False, 0


def test_the_orders_left_out_change_no_verdict(monkeypatch):
    from pddl_planner.execution import replay as module
    cases = [_case(seed) for seed in range(300)]
    short = [_verdict(case) for case in cases]
    monkeypatch.setattr(module, "_alone", lambda graph, touched: lambda path, status: False)
    full = [_verdict(case) for case in cases]
    assert [ok for ok, _ in short] == [ok for ok, _ in full]
    assert 30 < sum(ok for ok, _ in full) < 270                       # both verdicts occur
    assert sum(n for _, n in short) < sum(n for _, n in full)         # and it does leave some out


def test_chains_that_do_not_touch_each_other_are_replayed_one_after_the_other():
    from modplan.execution.graph import Edge, Graph, Process
    from pddl_planner.execution.replay import replay
    from unified_planning.shortcuts import BoolType, Fluent, InstantaneousAction, Problem
    problem, edges, names, chains = Problem("chains"), [], [], 6
    for c in range(chains):
        before = None
        for s in ("Clear", "Reset", "Start"):
            name = f"{s}{c}"
            done = problem.add_fluent(Fluent(f"done_{name}", BoolType()), default_initial_value=False)
            action = InstantaneousAction(name)
            if before is not None:
                action.add_precondition(before[1])
                edges.append(Edge(f"{before[0]}_{name}", before[0], name, None))
            action.add_effect(done, True)
            problem.add_action(action)
            before = (name, done)
            names.append(name)
        problem.add_goal(before[1])
    compiled = SimpleNamespace(problem=problem, actions={n: SimpleNamespace(outcome=None, end_conditions=()) for n in names})
    graph = Graph("urn:test", "urn:test:graph", "Test", {n: Process(n) for n in names}, tuple(edges))
    assert replay(compiled, graph, {n: problem.action(n)() for n in names}) == 3 * chains + 1          # not 4 to the power of 6
