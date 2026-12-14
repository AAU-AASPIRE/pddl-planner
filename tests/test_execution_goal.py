"""The goal a product's steps give (plan D49): the Posts of its required capabilities in the Production Sequence's order, or
the unit rejected. On Filling alone it is the batch's hand-written goal without Weighed, and plans the same."""
from __future__ import annotations

import shutil

import pytest

from conftest import by_id_short, merged
from test_execution_fond import LAB, needs_pr2

UNIT = 0


@pytest.fixture(scope="module")
def setting(line):
    from modplan.execution import read
    from pddl_planner.execution.problem import UNIT_KEY
    shuttle = by_id_short(line, "planarTableShuttle1AAS")["assetAdministrationShells"][0]["id"]
    batch = by_id_short(line, "Vial2mLBatch0001AAS")["assetAdministrationShells"][0]["id"]
    return read(merged(line)), line, by_id_short(line, "Vial2mLAAS"), {(UNIT_KEY, LAB + "HeldBy"): shuttle}, batch


def _good(goal):
    (either,) = goal.condition
    good, rejected = either.terms
    assert rejected.to_canonical() == {"condition": {"op": "eq", "args": [
        {"fluent": {"subject": {"subject": 0}, "property": "lab:Rejected"}}, {"boolean": True}]}}
    return [(t.fluent.property.rsplit("/", 1)[-1], t.operand.to_canonical()) for t in good.terms]


def test_the_vials_goal_is_every_steps_post_in_order_or_rejected(setting):
    from pddl_planner.execution.goal import product_goal
    reading, _, product, _, _ = setting
    goal = product_goal(reading, product)
    assert [p for p, _ in _good(goal)] == [
        "ContentVolume", "FillResult", "Stoppered", "Capped", "Inspected", "InspectionResult"]
    assert goal.aas == product["assetAdministrationShells"][0]["id"]


def test_on_filling_alone_it_is_the_batchs_goal_without_weighed(setting):
    from pddl_planner.execution.goal import product_goal
    reading, _, product, _, batch = setting
    composed = product_goal(reading, product, steps={"Filling"})
    written = next(g for g in reading.goals if g.aas == batch)
    (either,) = written.condition
    by_hand = [(t.fluent.property.rsplit("/", 1)[-1], t.operand.to_canonical()) for t in either.terms[0].terms]
    # The product's own element is read as its idShort path, the batch's reference to it as its identity: the same element.
    capabilities = next(s["id"] for s in product["submodels"] if s["idShort"] == "CapabilityDescription")
    own = {"element": f"{capabilities}#RequiredCapabilities.Filling.PropertySet.FillVolume.Value"}
    composed_terms = [(p, own if v == {"element": "CapabilityDescription/RequiredCapabilities/Filling/PropertySet/FillVolume/Value"}
                       else v) for p, v in _good(composed)]
    assert [x for x in by_hand if x[0] != "Weighed"] == composed_terms


def test_a_later_post_on_the_same_property_replaces_the_earlier(setting):
    import dataclasses
    from modplan.execution import model as m
    from pddl_planner.execution import goal as g
    reading, _, product, _, _ = setting
    capping = next(c for c in reading.capabilities if c.path.endswith("RequiredCapabilities/Capping"))
    undone = dataclasses.replace(capping, post=(
        *capping.post, m.Condition("x", m.Fluent("x/F", LAB + "Stoppered", m.SubjectRef(0)), "eq", m.Literal("boolean", False))))
    changed = dataclasses.replace(reading, capabilities=tuple(undone if c is capping else c for c in reading.capabilities))
    terms = _good(g.product_goal(changed, product))
    assert ("Stoppered", {"boolean": False}) in terms and ("Stoppered", {"boolean": True}) not in terms


def test_a_step_with_no_post_and_an_unknown_step_are_refused(setting):
    import dataclasses
    from pddl_planner.execution.goal import product_goal
    from pddl_planner.execution.sequence import Unsupported
    reading, _, product, _, _ = setting
    bare = dataclasses.replace(reading, capabilities=tuple(
        dataclasses.replace(c, post=()) if c.path.endswith("RequiredCapabilities/Capping") else c for c in reading.capabilities))
    with pytest.raises(Unsupported, match="Capping: its required capability states no Post"):
        product_goal(bare, product)
    with pytest.raises(Unsupported, match="Sterilizing: no such step"):
        product_goal(reading, product, steps={"Sterilizing"})


def _compiled(setting, goal, formalism):
    from pddl_planner.execution.problem import compile_problem
    reading, line, product, initial, batch = setting
    return compile_problem(reading, line, product, initial, batch=batch, formalism=formalism, goal=goal)


@pytest.mark.skipif(shutil.which("java") is None, reason="ENHSP needs java")
def test_on_filling_alone_enhsp_plans_the_same_as_for_the_batchs_goal(setting):
    from pddl_planner.execution.export import solve_plan
    from pddl_planner.execution.goal import product_goal
    from pddl_planner.execution.problem import PDDL21_NUMERIC
    reading, _, product, _, _ = setting
    plans = [[str(a.action.name) for a in solve_plan(_compiled(setting, goal, PDDL21_NUMERIC)).actions]
             for goal in (None, product_goal(reading, product, steps={"Filling"}))]
    assert plans[0] == plans[1]
    assert any(name.endswith("_Filling") for name in plans[0])


@needs_pr2
def test_on_filling_alone_the_fond_graph_is_the_same_as_for_the_batchs_goal(setting, line):
    from pddl_planner.execution.export import export_policy
    from pddl_planner.execution.goal import product_goal
    from pddl_planner.execution.problem import FOND, solve_policy
    from test_execution_fond import _order
    reading, _, product, _, _ = setting
    graphs = []
    for goal in (None, product_goal(reading, product, steps={"Filling"})):
        compiled = _compiled(setting, goal, FOND)
        exported = export_policy(compiled, solve_policy(compiled), line, reading,
                                 by_id_short(line, "Vial2mLFillingSliceAAS"))
        assert exported.findings == ()
        graphs.append(_order(exported.graph))
    assert graphs[0] == graphs[1]
    assert ("Filling", "Releasing_FillingModule_2", "OutOfTolerance") in graphs[1]


def test_a_post_term_that_is_no_relation_is_refused(setting):
    import dataclasses
    from modplan.execution import model as m
    from pddl_planner.execution.goal import product_goal
    from pddl_planner.execution.sequence import Unsupported
    reading, _, product, _, _ = setting
    capping = next(c for c in reading.capabilities if c.path.endswith("RequiredCapabilities/Capping"))
    compound = dataclasses.replace(capping, post=(m.And(capping.post, "x"),))
    changed = dataclasses.replace(reading, capabilities=tuple(compound if c is capping else c for c in reading.capabilities))
    with pytest.raises(Unsupported, match="Capping: a Post term .* is not a relation"):
        product_goal(changed, product)


# ── Steps as actions (plan D49 (2)) ──────────────────────────────────────────

def _stoppering(setting):
    """A stand-in Stoppering at the unloading station (a test's: the line has no stoppering model yet): the unit held there
    becomes stoppered."""
    import dataclasses
    from modplan.execution import model as m
    reading = setting[0]
    unloading = next(c for c in reading.capabilities if c.path.endswith("OfferedCapabilities/Unloading"))
    path = unloading.path.rsplit("/", 1)[0] + "/Stoppering"
    unit = m.SubjectRef(1)
    return dataclasses.replace(
        unloading, path=path, meaning=LAB + "Stoppering", invariant=(), post=(), start=(), during=(), duration=None, call=None,
        end=(m.Effect(path + "/End0", m.Fluent(path + "/End0/F", LAB + "Stoppered", unit), "assign", m.Literal("boolean", True)),))


def _with_steps(setting, chosen, formalism, extra=()):
    from pddl_planner.execution.goal import product_steps
    from pddl_planner.execution.problem import compile_problem, planned_with
    reading, line, product, initial, batch = setting
    capabilities = [c for c in reading.capabilities if planned_with(c)] + list(extra)
    return compile_problem(reading, line, product, initial, capabilities=capabilities, formalism=formalism,
                           steps=product_steps(reading, product, steps=chosen))


def test_an_action_that_carries_out_a_step_knows_it_and_the_others_do_not(setting):
    from pddl_planner.execution.problem import PDDL21_NUMERIC
    compiled = _with_steps(setting, {"Filling"}, PDDL21_NUMERIC)
    steps = {name.rsplit("_", 1)[-1]: info.step for name, info in compiled.actions.items()}
    assert steps["Filling"] == "Filling" and steps["Unloading"] is None and steps["Scrap"] is None


def test_a_step_needs_the_posts_of_the_step_before_it(setting):
    from pddl_planner.execution.problem import PDDL21_NUMERIC
    compiled = _with_steps(setting, {"Filling", "Stoppering"}, PDDL21_NUMERIC, extra=[_stoppering(setting)])
    action = next(a for a in compiled.problem.actions if a.name.endswith("_Stoppering"))
    needs = " ".join(str(p) for p in action.preconditions)
    assert "fillresult" in needs.lower() and "intolerance" in needs.lower() and "contentvolume" in needs.lower()
    assert compiled.actions[action.name].step == "Stoppering"


@pytest.mark.skipif(shutil.which("java") is None, reason="ENHSP needs java")
def test_on_filling_alone_the_steps_plan_as_the_batchs_goal_does(setting):
    from pddl_planner.execution.export import solve_plan
    from pddl_planner.execution.problem import PDDL21_NUMERIC
    by_batch = [a.action.name for a in solve_plan(_compiled(setting, None, PDDL21_NUMERIC)).actions]
    by_steps = [a.action.name for a in solve_plan(_with_steps(setting, {"Filling"}, PDDL21_NUMERIC)).actions]
    assert by_batch == by_steps


@needs_pr2
def test_a_unit_out_of_tolerance_is_never_stoppered(setting):
    """Filling, then Stoppering only in tolerance: out of it the only way is Scrap."""
    from pddl_planner.execution.problem import FOND, GOAL_ACTION, solve_policy
    compiled = _with_steps(setting, {"Filling", "Stoppering"}, FOND, extra=[_stoppering(setting)])
    policy = solve_policy(compiled)
    assert policy.is_strong_cyclic
    used = {r.action_instance.action.name.split("_", 1)[-1] for r in policy.policy
            if not r.action_instance.action.name.startswith(GOAL_ACTION)}
    assert {"Filling", "Stoppering", "Scrap"} <= used


def test_a_step_that_changes_nothing_after_the_steps_before_it_is_refused(setting):
    """The same Filling twice into one vial: the second leaves what the first left (D49 (3): another part or value)."""
    import copy
    from modplan.execution import read
    from pddl_planner.execution.goal import product_steps
    from pddl_planner.execution.sequence import Unsupported
    from conftest import merged
    reading, line, product, _, _ = setting
    twice = copy.deepcopy(product)
    sequence = next(s for s in twice["submodels"] if s["idShort"] == "ProductionSequence")
    steps = next(e for e in sequence["submodelElements"] if e["idShort"] == "Steps")
    again = copy.deepcopy(steps["value"][0])
    again["idShort"] = "Step_0009"
    for element in again["value"]:
        if element["idShort"] == "NodeId":
            element["value"] = "FillingAgain"
        if element["idShort"] == "Order":
            element["value"] = "0.5"
    steps["value"].append(again)
    with pytest.raises(Unsupported, match="FillingAgain: its Post is no different"):
        product_steps(reading, twice)
