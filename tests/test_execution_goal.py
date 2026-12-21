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
    # The same but for the shuttle's moves: PR2 does not minimize cost, and on the product's goal its policy first sends
    # the empty shuttle to the unloading station's point, then to the fill point (12-15; to collapse in the exporter).
    def _steps(graph):
        return [e for e in graph if not any(n.startswith("MoveToPosition") for n in e[:2])]
    assert _steps(graphs[0]) == _steps(graphs[1])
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


def _with_steps(setting, chosen, formalism, extra=(), delivered=False):
    from pddl_planner.execution.goal import product_steps
    from pddl_planner.execution.problem import compile_problem, planned_with
    reading, line, product, initial, batch = setting
    capabilities = [c for c in reading.capabilities if planned_with(c)] + list(extra)
    return compile_problem(reading, line, product, initial, capabilities=capabilities, formalism=formalism,
                           steps=product_steps(reading, product, steps=chosen, delivered=delivered))


def test_an_action_that_carries_out_a_step_knows_it_and_the_others_do_not(setting):
    from pddl_planner.execution.problem import PDDL21_NUMERIC
    compiled = _with_steps(setting, {"Filling"}, PDDL21_NUMERIC)
    steps = {name.rsplit("_", 1)[-1]: info.step for name, info in compiled.actions.items()}
    assert steps["Filling"] == "Filling" and steps["Unloading"] is None and steps["Rejecting"] is None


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
    """Filling, then Stoppering only in tolerance: out of it the only way is Rejecting."""
    from pddl_planner.execution.problem import FOND, GOAL_ACTION, solve_policy
    compiled = _with_steps(setting, {"Filling", "Stoppering"}, FOND, extra=[_stoppering(setting)])
    policy = solve_policy(compiled)
    assert policy.is_strong_cyclic
    used = {r.action_instance.action.name.split("_", 1)[-1] for r in policy.policy
            if not r.action_instance.action.name.startswith(GOAL_ACTION)}
    assert {"Filling", "Stoppering", "Rejecting"} <= used


def test_scrap_takes_only_a_unit_classified_otherwise_than_the_goal_asks(setting):
    """The station's Rejecting states only physics; the product's goal says which unit it takes (D49 (4)): FillResult at a value
    other than InTolerance, of those the line can leave it with."""
    from pddl_planner.execution.problem import PDDL21_NUMERIC
    for compiled in (_compiled(setting, None, PDDL21_NUMERIC), _with_steps(setting, {"Filling"}, PDDL21_NUMERIC)):
        (scrap,) = [a for a in compiled.problem.actions if a.name.endswith("_Rejecting")]
        needs = " ".join(str(p) for p in scrap.preconditions).lower()
        assert "fillresult" in needs and "outoftolerance" in needs and "intolerance)" not in needs


def test_the_steps_order_with_a_batchs_own_goal_reads_their_posts_in_the_product(setting):
    """A batch's Goal overrides the steps' (D13); the steps' Posts, their preconditions, stay the product's."""
    from pddl_planner.execution.goal import product_steps
    from pddl_planner.execution.problem import PDDL21_NUMERIC, compile_problem, planned_with
    reading, line, product, initial, batch = setting
    written = next(g for g in reading.goals if g.aas == batch)
    compiled = compile_problem(reading, line, product, initial, formalism=PDDL21_NUMERIC, goal=written,
                               capabilities=[c for c in reading.capabilities if planned_with(c)] + [_stoppering(setting)],
                               steps=product_steps(reading, product, steps={"Filling", "Stoppering"}))
    assert any(info.step == "Stoppering" for info in compiled.actions.values())


def test_a_goal_that_classifies_nothing_rejects_no_unit(setting):
    from pddl_planner.execution.goal import product_goal
    from pddl_planner.execution.problem import PDDL21_NUMERIC
    reading, _, product, _, _ = setting
    compiled = _compiled(setting, product_goal(reading, product, steps={"Capping"}), PDDL21_NUMERIC)
    assert not [a for a in compiled.problem.actions if "Rejecting" in a.name]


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


def _two_fillings(setting):
    """The vial with a second Filling step of 0.5 mL (its own RequiredCapability, Filling2), both carried out by the filling
    module: the product, the line with it, and the steps (Filling2 needing Filling's Post)."""
    import copy
    import dataclasses
    import json
    from modplan.execution import model as m
    from pddl_planner.execution.goal import ProductSteps, StepPlan, product_steps
    reading, line, product, _, _ = setting
    twice = copy.deepcopy(product)
    described = next(s for s in twice["submodels"] if s["idShort"] == "CapabilityDescription")
    required = next(e for e in described["submodelElements"] if e["idShort"] == "RequiredCapabilities")
    second = copy.deepcopy(next(c for c in required["value"] if c["idShort"] == "Filling"))
    second["idShort"] = "Filling2"
    for prop in next(c for c in second["value"] if c["idShort"] == "PropertySet")["value"]:
        if prop["idShort"] == "FillVolume":
            next(v for v in prop["value"] if v["idShort"] == "Value")["value"] = "0.5"
    required["value"].append(second)
    first = product_steps(reading, product, steps={"Filling"})
    one = first.steps[0]
    req = dataclasses.replace(one.requirement, path=one.requirement.path + "2", post=tuple(
        dataclasses.replace(t, operand=m.Element(t.operand.path.replace("/Filling/", "/Filling2/")))
        if isinstance(t.operand, m.Element) else t for t in one.requirement.post))
    steps = ProductSteps((one, StepPlan("Filling2", one.required, req, req.post, one.post)), first.goal)
    return twice, [e for e in line if e is not product] + [twice], steps


@pytest.mark.parametrize("formalism", ["PDDL21_NUMERIC", "FOND"])
def test_one_capability_for_two_steps_uses_each_steps_requirement(setting, formalism):
    """Both fills' volumes in the problem (FOND: in ContentVolume's domain), each action with its own; the plan's step for
    the second fill is bound to Filling2's requirement (the tree's Skill and checks read it)."""
    from pddl_planner.execution import problem as p
    reading, _, _, initial, _ = setting
    product, line, steps = _two_fillings(setting)
    compiled = p.compile_problem(reading, line, product, initial, formalism=getattr(p, formalism), steps=steps)
    names = {info.step: name for name, info in compiled.actions.items() if info.step}
    assert set(names) == {"Filling", "Filling2"}
    assert compiled.actions[names["Filling2"]].within.endswith("RequiredCapabilities/Filling2")
    assert p.requirement(product, LAB + "FillVolume", LAB + "Filling", compiled.actions[names["Filling2"]].within)[0] == 0.5
    if formalism == "FOND":
        assert {"n_0_5", "n_2"} <= {o.name for o in compiled.problem.all_objects}     # each fill's volume a step of the domain


# ── the whole line (plan 4.14 step 6f (5)) ───────────────────────────────────

@pytest.fixture(scope="module")
def whole(whole_line):
    """The whole line on the finished goal (D57): the unit starts in the supply nest holding the product's material, ends
    delivered with every step's Post, or rejected."""
    from modplan.execution import read
    from pddl_planner.execution.goal import product_steps, supply_nest
    from pddl_planner.execution.problem import UNIT_KEY
    reading = read(merged(whole_line))
    product = by_id_short(whole_line, "Vial2mLAAS")
    return (reading, whole_line, product, {(UNIT_KEY, LAB + "HeldBy"): supply_nest(reading, product)},
            product_steps(reading, product, delivered=True))


def _whole(whole, formalism):
    from pddl_planner.execution.problem import compile_problem
    reading, line, product, initial, steps = whole
    return compile_problem(reading, line, product, initial, formalism=formalism, steps=steps)


def test_the_whole_line_rejects_a_unit_out_of_tolerance_or_failed_and_nothing_else(whole):
    from pddl_planner.execution.problem import PDDL21_NUMERIC
    compiled = _whole(whole, PDDL21_NUMERIC)
    scraps = {n.rsplit("_", 1)[-1]: a for n, a in ((a.name, a) for a in compiled.problem.actions) if "_Rejecting" in n}
    assert set(scraps) == {"OutOfTolerance", "Failed"}
    assert "inspectionresult" in " ".join(str(p) for p in scraps["Failed"].preconditions).lower()
    steps = {info.step for info in compiled.actions.values()}
    assert {"Filling", "Stoppering", "Capping", "Inspection"} <= steps


@pytest.mark.skipif(shutil.which("java") is None, reason="ENHSP needs java")
def test_the_whole_line_plans_its_steps_in_order_on_their_nominal_outcomes(whole):
    """Each OneOf assumed at its outcome the goal accepts (Passed, though Failed sorts first); a step's Post numeric
    equality as a precondition (ContentVolume = 2 before Stoppering) is one ENHSP finds."""
    from pddl_planner.execution.export import solve_plan
    from pddl_planner.execution.problem import PDDL21_NUMERIC
    compiled = _whole(whole, PDDL21_NUMERIC)
    done = [compiled.actions[a.action.name].step for a in solve_plan(compiled).actions]
    assert [s for s in done if s] == ["Filling", "Stoppering", "Capping", "Inspection"]
    assert not any("Rejecting" in str(a.action.name) for a in solve_plan(compiled).actions)


@needs_pr2
def test_the_whole_lines_policy_scraps_each_nonconforming_unit_and_finishes_the_others(whole):
    from pddl_planner.execution.problem import FOND, GOAL_ACTION, solve_policy
    policy = solve_policy(_whole(whole, FOND))
    assert policy.is_strong_cyclic
    used = {r.action_instance.action.name.split("AAS_", 1)[-1] for r in policy.policy
            if not r.action_instance.action.name.startswith(GOAL_ACTION)}
    assert {"Filling", "Stoppering", "Capping", "Inspection", "Rejecting_if_OutOfTolerance", "Rejecting_if_Failed"} <= used


def _short(path: str) -> str:
    return path.rsplit("/", 1)[-1]


@needs_pr2
def test_the_whole_lines_policy_is_flat_its_steps_carried_over(whole):
    """Plan D54 (with D52 (2), (3)): the Process AAS made from the product has a process per step; the process that carries
    a step out takes it over (its Refines), every other one is the line's, beside it. On the order's finished goal (D51
    (3)) the unit is loaded from the input nest and unloaded into the good or the reject nest, and the shuttle is released
    only once Unloading or Rejecting has taken the unit off it (plan D61: Occupying moves nothing). Filling's and Inspection's outcomes guard the edges after them, each
    station claimed as soon as Filling has ended in tolerance."""
    from aas_model.id_injector import inject_ids
    from aas_model.process_instances import vial_2ml_process
    from modreg import model
    from pddl_planner.execution.export import export_policy
    from pddl_planner.execution.problem import FOND, solve_policy
    reading, line, *_ = whole
    process = vial_2ml_process()
    inject_ids(process)
    compiled = _whole(whole, FOND)
    exported = export_policy(compiled, solve_policy(compiled), line, reading, model.environment(process))
    assert exported.findings == () and exported.replayed > 0
    graph = exported.graph
    assert {_short(p): n.refines.rsplit(".", 1)[-1] for p, n in graph.processes.items() if n.refines} == {
        "Filling": "Step_0000", "Stoppering": "Step_0001", "Capping": "Step_0002", "Inspection": "Step_0003"}
    guarded = {(_short(e.first), _short(e.second), _short(e.outcome)) for e in graph.edges if e.guarded}
    assert guarded == {("Filling", second, "InTolerance") for second in (
        "MoveToPosition_4", "Occupying_StopperingStation", "Occupying_CappingStation", "Occupying_InspectionStation",
        "Releasing_FillingModule")} | {
        ("Filling", "MoveToPosition_10", "OutOfTolerance"), ("Filling", "Releasing_FillingModule_2", "OutOfTolerance"),
        ("Filling", "Occupying_UnloadingStation", "OutOfTolerance"),
        ("Inspection", "MoveToPosition_11", "Failed"), ("Inspection", "Releasing_InspectionStation", "Failed"),
        ("Inspection", "Occupying_UnloadingStation_2", "Failed"),
        ("Inspection", "MoveToPosition_12", "Passed"), ("Inspection", "Releasing_InspectionStation_2", "Passed"),
        ("Inspection", "Occupying_UnloadingStation_3", "Passed")}
    assert not [p for p in graph.processes if "Stoppering_" in _short(p)]                          # no detour
    shuttle_released = {_short(e.second): _short(e.first) for e in graph.edges if "Releasing_planarTableShuttle1" in e.second}
    assert len(shuttle_released) == 3 and all(f.startswith(("Unloading", "Rejecting")) for f in shuttle_released.values())
    assert {_short(e.first): _short(e.second) for e in graph.edges if e.first.endswith("Occupying_LoadingStation")} == {
        "Occupying_LoadingStation": "Loading"}


@pytest.mark.skipif(shutil.which("java") is None, reason="ENHSP needs java")
def test_the_whole_lines_plan_is_flat_and_orders_the_steps(whole):
    """The sequential plan's graph carries the four steps over and orders them, each through the move that takes the
    shuttle on to the next station's processing point."""
    from aas_model.id_injector import inject_ids
    from aas_model.process_instances import vial_2ml_process
    from modreg import model
    from pddl_planner.execution.export import export, solve_plan
    from pddl_planner.execution.problem import PDDL21_NUMERIC
    reading, line, *_ = whole
    process = vial_2ml_process()
    inject_ids(process)
    compiled = _whole(whole, PDDL21_NUMERIC)
    exported = export(compiled, solve_plan(compiled), line, reading, model.environment(process))
    assert exported.findings == () and exported.replayed > 0
    graph = exported.graph
    refined = {_short(p) for p, n in graph.processes.items() if n.refines}
    assert refined == {"Filling", "Stoppering", "Capping", "Inspection"}
    s = lambda name: f"{graph.name}/Processes/{name}"
    assert graph.before(s("Filling"), s("Stoppering")) and graph.before(s("Stoppering"), s("Capping"))
    assert graph.before(s("Capping"), s("Inspection"))


def test_a_finished_unit_is_delivered_and_starts_in_the_supply_nest_holding_its_material(whole_line):
    """D57: no order names a nest. "Finished" is (every Post and delivered) or rejected; the unit starts in the supply nest
    whose material the product's bill of material names, and none fits where no supply nest holds it."""
    import copy
    from modplan.execution import read
    from pddl_planner.execution.goal import materials, product_goal, supply_nest, supply_nests
    from pddl_planner.execution.sequence import Unsupported
    reading = read(merged(whole_line))
    product = by_id_short(whole_line, "Vial2mLAAS")
    assert {m.rsplit("/", 1)[-1] for m in materials(product)} == {"Vial2R", "DemoLiquid", "RubberStopper13", "CrimpCap13"}
    assert {n.rsplit("/", 1)[-1] for n in supply_nests(reading)} == {"InputNestAAS"}
    assert supply_nest(reading, product).endswith("/InputNestAAS")
    other = copy.deepcopy(product)
    for submodel in other["submodels"]:
        for element in submodel.get("submodelElements") or ():
            for child in element.get("statements") or ():
                child.pop("globalAssetId", None)
    with pytest.raises(Unsupported, match="no supply nest holds a material"):
        supply_nest(reading, other)
    goal = product_goal(reading, product, delivered=True)
    (either,) = goal.condition
    good, rejected = either.terms
    assert [t.fluent.property for t in good.terms][-1] == LAB + "Delivered"
    assert rejected.fluent.property == LAB + "Rejected"
