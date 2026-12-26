"""The replay's rule for when a process runs (pddl_planner.execution.replay; the execution model's section 17.2 (3)) and
the outcomes it follows (plan D77 (2)), on problems of its own: a unit inspected twice, side by side, then unloaded; one
filled, then unloaded or rejected. No planner is run, so no java is needed."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

LAB = "https://smartproductionlab.aau.dk/semantics/"


def _replayed(join, *outcomes) -> int:
    """The replay of InspectA and InspectB, both assumed Passed, before Unload, whose edges from them are guarded by
    ``outcomes`` (None: unguarded)."""
    from modplan.execution.graph import Edge, Graph, Process
    from pddl_planner.execution.replay import replay
    from unified_planning.shortcuts import BoolType, Fluent, InstantaneousAction, Problem
    problem, passed = Problem("inspected"), SimpleNamespace(meaning=LAB + "Passed")
    done = {name: Fluent(f"done_{name}", BoolType()) for name in ("InspectA", "InspectB", "Unload")}
    for name, fluent in done.items():
        problem.add_fluent(fluent, default_initial_value=False)
        action = InstantaneousAction(name)
        action.add_effect(fluent, True)
        problem.add_action(action)
    problem.add_goal(done["Unload"])
    compiled = SimpleNamespace(problem=problem, actions={n: SimpleNamespace(outcome=None if n == "Unload" else passed) for n in done})
    processes = {n: Process(n, join=join if n == "Unload" else None) for n in done}
    edges = tuple(Edge(f"{n}_Unload", n, "Unload", outcome and LAB + outcome)
                  for n, outcome in zip(("InspectA", "InspectB"), outcomes))
    graph = Graph("urn:test", "urn:test:graph", "Test", processes, edges)
    return replay(compiled, graph, {n: problem.action(n)() for n in done})


@pytest.mark.parametrize("join", [None, "Any", "All"])
@pytest.mark.parametrize("outcomes", [("Passed", "Passed"), ("Passed", None)])
def test_a_process_runs_where_every_edge_into_it_is_true_whatever_its_join(join, outcomes):
    assert _replayed(join, *outcomes) > 0


@pytest.mark.parametrize("join", [None, "Any"])
def test_one_true_edge_is_enough_without_a_join_and_with_any(join):
    assert _replayed(join, "Passed", "Failed") > 0


def test_all_skips_a_process_with_a_false_edge_and_the_graph_is_refused():
    from pddl_planner.execution.problem import Refused
    with pytest.raises(Refused, match="without the goal"):
        _replayed("All", "Passed", "Failed")


def _filled(edges, reject=("Reject",), reject_needs="out") -> int:
    """The replay of a fill followed with both its outcomes, in the two problems a plan and its continuation have. The
    process Reject runs one of the actions ``reject``; Release needs the unit taken off, by Unload or Reject."""
    from modplan.execution.graph import Edge, Graph, Process
    from pddl_planner.execution.replay import Way, replay
    from unified_planning.shortcuts import BoolType, Fluent, InstantaneousAction, Problem
    fluents = {n: Fluent(n, BoolType()) for n in ("in", "out", "off", "free", "never")}

    def compiled(outcome):
        problem = Problem(f"filled_{outcome}")
        for fluent in fluents.values():
            problem.add_fluent(fluent, default_initial_value=False)
        for name, needs, makes in (("Fill", None, outcome), ("Unload", "in", "off"), ("Reject", reject_needs, "off"),
                                   ("Reject_other", "never", "off"), ("Release", "off", "free")):
            action = InstantaneousAction(name)
            if needs:
                action.add_precondition(fluents[needs])
            action.add_effect(fluents[makes], True)
            problem.add_action(action)
        problem.add_goal(fluents["free"])
        return SimpleNamespace(problem=problem, actions={a.name: SimpleNamespace(
            outcome=SimpleNamespace(meaning=LAB + outcome) if a.name == "Fill" else None) for a in problem.actions})

    good, bad = compiled("in"), compiled("out")
    ways = {n: [Way(good, good.problem.action(n)())] for n in ("Unload", "Release")}
    ways["Fill"] = [Way(c, c.problem.action("Fill")()) for c in (good, bad)]
    ways["Reject"] = [Way(bad, bad.problem.action(n)()) for n in reject]
    graph = Graph("urn:test", "urn:test:graph", "Test", {n: Process(n) for n in ways},
                  tuple(Edge(f"{a}_{b}", a, b, outcome and LAB + outcome) for a, b, outcome in edges))
    return replay(good, graph, ways)


SHARED = [("Fill", "Unload", "in"), ("Fill", "Reject", "out"), ("Unload", "Release", None), ("Reject", "Release", None)]


def test_a_step_two_branches_share_is_replayed_after_either():
    assert _filled(SHARED) == 7                         # the start, and three steps after each of the two outcomes


def test_a_branch_that_does_not_reach_the_goal_is_refused_though_no_plan_assumed_it():
    from pddl_planner.execution.problem import Refused
    with pytest.raises(Refused, match="without the goal"):
        _filled([e for e in SHARED if e != ("Reject", "Release", None)])
    with pytest.raises(Refused, match="Reject.*does not apply"):
        _filled(SHARED, reject_needs="in")


def test_a_shared_step_runs_in_the_way_that_applies_and_is_refused_where_none_does():
    """The planner has an action per way a condition may hold; the process runs the capability, whichever holds."""
    from pddl_planner.execution.problem import Refused
    assert _filled(SHARED, reject=("Reject_other", "Reject")) == 7
    with pytest.raises(Refused, match="Reject.*does not apply"):
        _filled(SHARED, reject=("Reject_other",))


def _overlapping(makes: str) -> int:
    """The replay of a move that may set off with the claim of its place and ends after it: the claim needs the place free,
    the move changes the fluent ``makes``."""
    from modplan.execution.graph import END_TO_END, START_TO_START, Edge, Graph, Process
    from pddl_planner.execution.replay import Way, replay
    from unified_planning.shortcuts import BoolType, Fluent, InstantaneousAction, Problem
    problem = Problem("ahead")
    free, claimed, there = (problem.add_fluent(Fluent(n, BoolType()), default_initial_value=n == "free") for n in ("free", "claimed", "there"))
    claim, move = InstantaneousAction("Claim"), InstantaneousAction("Move")
    claim.add_precondition(free)
    claim.add_effect(claimed, True)
    move.add_precondition(claimed)                      # by its end only
    move.add_effect(there, True)
    if makes == "free":
        move.add_effect(free, False)
    problem.add_actions([claim, move])
    problem.add_goal(there)
    ends = {"Claim": (), "Move": tuple(move.preconditions)}
    compiled = SimpleNamespace(problem=problem, actions={n: SimpleNamespace(outcome=None, end_conditions=late) for n, late in ends.items()})
    edges = tuple(Edge(f"Claim_Move_{relation}", "Claim", "Move", None, relation=relation) for relation in (START_TO_START, END_TO_END))
    return replay(compiled, Graph("urn:test", "urn:test:graph", "Test", {n: Process(n) for n in ends}, edges),
                  {n: [Way(compiled, problem.action(n)())] for n in ends})


def test_a_process_that_overlaps_another_may_not_change_what_that_one_needs():
    from pddl_planner.execution.problem import Refused
    assert _overlapping("there") == 3
    with pytest.raises(Refused, match="Move: it changes what Claim needs"):
        _overlapping("free")


def _left(relation, needs_place_after=False):
    """The replay of a cart that works at A, then goes to B; A is released once the cart has left it. ``relation``: of the edge
    from the move to the release; ``needs_place_after``: the release needs the cart at A instead."""
    from modplan.execution.graph import Edge, Graph, Process
    from pddl_planner.execution.replay import _Simulated, replay
    from unified_planning.shortcuts import BoolType, Fluent, InstantaneousAction, Not, Object, Problem, UserType
    place = UserType("Place")
    problem, at, free, worked = Problem("cart"), Fluent("at", BoolType(), p=place), Fluent("free", BoolType()), Fluent("worked", BoolType())
    a, b, nowhere = (Object(n, place) for n in ("A", "B", "nowhere"))
    problem.add_objects([a, b, nowhere])
    for fluent in (at, free, worked):
        problem.add_fluent(fluent, default_initial_value=False)
    problem.set_initial_value(at(a), True)
    work, move, release = (InstantaneousAction(n) for n in ("Work", "Move", "Release"))
    work.add_precondition(at(a))
    work.add_effect(worked, True)
    move.add_precondition(at(a))
    move.add_effect(at(a), False)
    move.add_effect(at(b), True)
    release.add_precondition(at(a) if needs_place_after else Not(at(a)))
    release.add_effect(free, True)
    problem.add_actions([work, move, release])
    problem.add_goal(free())
    problem.add_goal(at(b))
    compiled = SimpleNamespace(problem=problem, actions={
        n: SimpleNamespace(outcome=None, begins=((at(a), at(nowhere)),) if n == "Move" else ()) for n in ("Work", "Move", "Release")})
    ways = {n: problem.action(n)() for n in compiled.actions}
    edges = (Edge("Work_Move", "Work", "Move", None), Edge("Move_Release", *(("Move", "Release") if relation != "beside" else ("Work", "Release")),
                                                              None, relation=None if relation == "beside" else relation))
    graph = Graph("urn:test", "urn:test:graph", "Test", {n: Process(n) for n in ways}, edges)
    world = _Simulated(compiled)
    assert world.joins(ways["Release"], ways["Move"], world.initial()) is not needs_place_after
    assert not world.joins(ways["Move"], ways["Work"], world.initial())        # Work changes nothing as it starts
    return replay(compiled, graph, ways)


def test_what_needs_a_place_left_runs_once_the_move_has_started():
    """D86: the move is two instants where another may start with it: under way, the cart is at no place."""
    assert _left("StartToStart") > _left(None) > 0


def test_it_may_not_run_before_the_move_has_started_nor_need_what_it_undoes():
    from pddl_planner.execution.problem import Refused
    with pytest.raises(Refused, match="Release.*does not apply"):
        _left("beside")
    with pytest.raises(Refused, match="Release.*does not apply"):
        _left("StartToStart", needs_place_after=True)
