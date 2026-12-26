"""The cheapest plan with its continuations (D58; pddl_planner.execution.export ``plan_branches``, ``export_branches``,
``held_briefly``; problem ``cheapest``): the line's unit planned sequentially at the least nominal duration, its holds
made as brief as the plan allows, and the outcome the plan did not assume (a fill out of tolerance) planned on to the
unit's rejection, both in one graph whose edges the outcomes guard."""
from __future__ import annotations

import shutil

import pytest

from conftest import by_id_short, merged

LAB = "https://smartproductionlab.aau.dk/semantics/"
pytestmark = pytest.mark.skipif(shutil.which("java") is None, reason="ENHSP needs java")


@pytest.fixture(scope="module")
def slice_problem(whole_line):
    from modplan.execution import read
    from pddl_planner.execution.goal import product_steps, supply_nest
    from pddl_planner.execution.problem import UNIT_KEY, compile_problem
    line = whole_line
    reading = read(merged(line))
    product = by_id_short(line, "Vial2mL")
    source = supply_nest(reading, product)
    steps = product_steps(reading, product, delivered=True)
    compile_with = lambda assume: compile_problem(reading, line, product, {(UNIT_KEY, LAB + "HeldBy"): source},  # noqa: E731
                                                  steps=steps, assume=assume)
    return compile_with, reading, line


def test_the_cheapest_problem_costs_each_action_its_nominal_duration(slice_problem):
    from pddl_planner.execution.problem import cheapest, nominal_cost
    compiled = slice_problem[0]({})
    costed = cheapest(compiled)
    (metric,) = costed.problem.quality_metrics
    for action, cost in metric.costs.items():
        assert float(cost.constant_value()) == nominal_cost(compiled.actions[action.name].capability)
    assert compiled.problem.quality_metrics == []                       # the compiled problem is left as it was


def test_a_module_is_occupied_right_before_the_move_in_and_released_right_after_the_move_out(slice_problem):
    """Since 18 Dec: no two shuttles head for one point, so a module is held until the unit has left its place."""
    from pddl_planner.execution.export import held_briefly, solve_plan
    from pddl_planner.execution.problem import cheapest
    compiled = slice_problem[0]({})
    names = [a.action.name for a in held_briefly(compiled, solve_plan(cheapest(compiled), "enhsp-opt")).actions]
    filling = names.index("FillingModule_Filling")
    moves = [i for i, name in enumerate(names) if name == "PlanarShuttle1_MoveToPosition"]
    assert names.index("FillingModule_Occupying") + 1 == max(i for i in moves if i < filling)
    assert names.index("FillingModule_Releasing") - 1 == min(i for i in moves if i > filling)


def test_the_outcome_the_plan_did_not_assume_is_planned_on_and_guards_its_own_edges(slice_problem):
    from pddl_planner.execution.export import export_branches, plan_branches
    compile_with, reading, line = slice_problem
    segments = plan_branches(compile_with)
    assert [s.outcome and s.outcome.id for s in segments] == [None, "OutOfTolerance", "Failed"]
    assert segments[1].parent == 0 and segments[0].plan.actions[segments[1].guard].action.name.startswith("FillingModule_Filling")
    result = export_branches(segments, line, reading, by_id_short(line, "Vial2mLFillingSlice"))
    assert not [f for f in result.findings if f.severity == "error"]
    after = {(e.second.rsplit("/", 1)[-1], e.outcome and e.outcome.rsplit("/", 1)[-1])
             for e in result.graph.edges if e.first.endswith("/Filling")}
    assert {o for _, o in after} == {"InTolerance", "OutOfTolerance"}
    rejecting = {p for p, o in after if o == "OutOfTolerance"}
    assert rejecting and not rejecting & {p for p, o in after if o == "InTolerance"}   # the continuation's own processes


def test_each_branch_has_its_own_steps_to_its_end(slice_problem):
    """The graph branches as it was planned (D77 (1), 26 Dec): a fill out of tolerance and a failed inspection each reject the
    unit by a Rejecting of their own, and each way off the line releases the shuttle. No process is reached on two outcomes of
    one step, so none states a Join."""
    from collections import Counter
    from pddl_planner.execution.export import export_branches, plan_branches
    compile_with, reading, line = slice_problem
    result = export_branches(plan_branches(compile_with), line, reading, by_id_short(line, "Vial2mLFillingSlice"))
    assert result.findings == () and result.replayed > 0                # every outcome replayed to the goal
    name = lambda path: path.rsplit("/", 1)[-1]                          # noqa: E731
    into: dict[str, set] = {}
    for e in result.graph.edges:
        into.setdefault(name(e.second), set()).add(name(e.first))
    held = Counter(name(p).split("_")[0] for p in result.graph.processes)
    assert held["Rejecting"] == 2 and held["Unloading"] == 1
    ends = {n for n in into if n.startswith("Releasing_PlanarShuttle1")}
    assert sorted(first for n in ends for first in into[n]) == ["Rejecting", "Rejecting_2", "Unloading"] and len(ends) == 3
    leaving = {n: {r for r, firsts in into.items() if n in firsts and r.startswith("Releasing")}
               for n in into["Rejecting"] | into["Rejecting_2"] if n.startswith("MoveToPosition")}
    assert sorted(r.split("_")[1] for (r,) in leaving.values()) == ["FillingModule", "InspectionModule"]
    assert {p.join for p in result.graph.processes.values()} == {None}

    def reached(step: str, outcome: str) -> set:
        found, stack = set(), [name(e.second) for e in result.graph.edges
                               if name(e.first) == step and (e.outcome or "").endswith("/" + outcome)]
        while stack:
            if (one := stack.pop()) not in found:
                found.add(one)
                stack += [n for n, firsts in into.items() if one in firsts]
        return found
    for step, outcomes in (("Filling", ("InTolerance", "OutOfTolerance")), ("Inspection", ("Passed", "Failed"))):
        one, other = (reached(step, outcome) for outcome in outcomes)
        assert one and other and not one & other
    assert set(result.steps) == set(result.graph.processes)


def test_a_claim_runs_beside_the_operation_before_it_and_a_release_beside_the_move_out(slice_problem):
    """Amended 21 Dec: an Occupying no earlier than the step before it may start, so it runs while the unit's current
    operation does (Capping's claim while the shuttle levitates from Stoppering, D81), still before the move into its place; a module is
    released once the shuttle has set off from it (D86)."""
    from pddl_planner.execution.export import export_branches, plan_branches
    compile_with, reading, line = slice_problem
    result = export_branches(plan_branches(compile_with), line, reading, by_id_short(line, "Vial2mLFillingSlice"))
    name = lambda path: path.rsplit("/", 1)[-1]                          # noqa: E731
    edges = {(name(e.first), name(e.second)) for e in result.graph.edges}
    after: dict[str, set] = {}
    for a, b in edges:
        after.setdefault(a, set()).add(b)

    def reaches(a, b):
        stack, seen = [a], set()
        while stack:
            x = stack.pop()
            for y in after.get(x, ()):
                if y == b:
                    return True
                if y not in seen:
                    seen.add(y)
                    stack.append(y)
        return False
    up = next(b for a, b in edges if a == "Stoppering" and b.startswith("Levitating"))
    assert not reaches(up, "Occupying_CappingModule") and not reaches("Occupying_CappingModule", up)
    assert not reaches("Capping", "Occupying_InspectionModule") and not reaches("Occupying_InspectionModule", "Capping")
    assert reaches("Occupying_CappingModule", "MoveToPosition_4")
    # a module is released with the move out of it, which waits for the claim of the next one (D68, D86)
    before: dict[str, list] = {}
    for e in result.graph.edges:
        before.setdefault(name(e.second), []).append((name(e.first), e.relation))
    moves = {a: b for a, b in edges if a.startswith("Occupying_") and b.startswith("MoveToPosition")}
    for module, following in (("Loading", "Filling"), ("Filling", "Stoppering"), ("Stoppering", "Capping"), ("Capping", "Inspection")):
        assert before[f"Releasing_{module}Module"] == [(moves[f"Occupying_{following}Module"], "StartToStart")]
    # the module the unit leaves the line at has none: its empty shuttle stays there
    assert before["Releasing_UnloadingModule"] == [("Unloading", None)]
