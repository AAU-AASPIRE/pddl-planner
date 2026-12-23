"""The replay's rule for when a process runs (pddl_planner.execution.replay; the execution model's section 17.2 (3)), on a
problem of its own: a unit inspected twice, side by side, then unloaded. No planner is run, so no java is needed."""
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
