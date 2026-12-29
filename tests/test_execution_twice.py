"""A product that takes two steps of one capability (plan D91): a vial filled twice and stoppered twice, of the same parts. What is in
the unit follows from its bill of material, so each step is told apart by the entry it puts in, not by the capability's name."""
from __future__ import annotations

import json
import shutil

import pytest

from conftest import by_id_short, merged

LAB = "https://smartproductionlab.aau.dk/semantics/"
AAS = "https://smartproductionlab.aau.dk/aas/"
STEPS = ("FrontFilling", "MiddleStoppering", "RearFilling", "EndStoppering")
ENTRIES = ("FrontCompound", "MiddleStopper", "RearCompound", "EndStopper")


def _two_fills() -> dict:
    pytest.importorskip("aas_model")
    from basyx.aas.adapter.json import json_serialization
    from aas_model import build_from_model
    from aas_model.part_instances import DEMO_LIQUID, RUBBER_STOPPER_13, VIAL_19X65
    from aas_model.product_instances import dual_chamber
    return json.loads(json_serialization.object_store_to_json(build_from_model(dual_chamber(
        "TwoFills", "Two fills", VIAL_19X65, (DEMO_LIQUID,) * 2, (RUBBER_STOPPER_13,) * 2, container_type="vial", grasp="18.75",
        stopper="13.0", inner="14.0", bottom="0.7", rim="35.0"))))


@pytest.fixture(scope="module")
def twice(whole_line):
    from modplan.execution import read
    from pddl_planner.execution.goal import product_steps
    product = _two_fills()
    line = [*whole_line, product]
    reading = read(merged(line))
    shuttle = by_id_short(line, "PlanarShuttle1")["assetAdministrationShells"][0]["id"]
    return reading, line, product, product_steps(reading, product), shuttle


def _compiled(twice, **given):
    from pddl_planner.execution.problem import UNIT_KEY, compile_problem
    reading, line, product, steps, shuttle = twice
    return compile_problem(reading, line, product, {(UNIT_KEY, LAB + "HeldBy"): shuttle}, steps=steps, **given)


def _actions(compiled, module, capability):
    return [a for a in compiled.problem.actions if a.name.startswith(f"{module}_{capability}")]


def test_the_goal_keeps_what_every_step_put_in_and_the_last_of_what_it_left(twice):
    *_, steps, _ = twice
    (either,) = steps.goal.condition
    asked = [(t.fluent.property.rsplit("/", 1)[-1], str(t.operand.to_canonical())) for t in either.terms[0].terms]
    assert [p for p, _ in asked].count("Incorporated") == 4
    for once in ("ContentVolume", "Stoppered", "Closed", "FillResult"):
        assert [p for p, _ in asked].count(once) == 1
    assert "RearFilling" in dict(asked)["ContentVolume"] and "EndStoppering" in dict(asked)["Closed"]


def test_a_capability_two_steps_need_is_an_action_for_each(twice):
    compiled = _compiled(twice)
    fills, stops = _actions(compiled, "FillingModule", "Filling"), _actions(compiled, "StopperingModule", "Stoppering")
    assert len(fills) == len(stops) == 2
    for action, entry in zip([*fills, *stops], ("FrontCompound", "RearCompound", "MiddleStopper", "EndStopper")):
        before, after = (str(x) for x in (action.preconditions, action.effects))
        assert f"_{entry})" in before and "not Incorporated" in before and "not Closed" in before
        assert f"_{entry}) := true" in after
    assert "ContentVolume(unit_being_filled) := 1/2" in str(fills[0]) and "ContentVolume(unit_being_filled) := 1" in str(fills[1])
    assert ["Closed(unit_stoppered) := true" in str(a) for a in stops] == [False, True]


@pytest.mark.skipif(shutil.which("java") is None, reason="ENHSP needs java")
def test_the_plan_takes_the_steps_in_the_products_order(twice):
    from pddl_planner.execution.problem import solve
    names = [s.capability.path.rsplit("/", 1)[-1] for s in solve(_compiled(twice))]
    assert [n for n in names if n in ("Filling", "Stoppering", "Inspection")] == [
        "Filling", "Stoppering", "Filling", "Stoppering", "Inspection"]


def test_an_outcome_is_assumed_of_one_step(twice):
    """The first fill missing its tolerance says nothing of the second."""
    from pddl_planner.execution.problem import assumed_at
    from modplan.execution.model import OneOf
    reading, *_ = twice
    filling = next(c for c in reading.capabilities if c.aas == AAS + "FillingModule" and c.path.endswith("/OfferedCapabilities/Filling"))
    one_of = next(t for t in filling.end if isinstance(t, OneOf))
    first, second = _actions(_compiled(twice, assume={assumed_at(one_of, "FrontFilling"): "OutOfTolerance"}), "FillingModule", "Filling")
    assert "OutOfTolerance) := true" in str(first) and "InTolerance) := true" in str(second)


def test_a_module_may_fit_one_step_and_not_the_other(twice):
    compiled = _compiled(twice, fits=lambda capability, node: node != "RearFilling")
    (only,) = _actions(compiled, "FillingModule", "Filling")
    assert "FrontCompound" in str(only)


# ── Without claims (plan D93) ────────────────────────────────────────────────

def test_a_unit_is_planned_without_saying_when_a_resource_is_occupied(twice):
    """Who has a resource when is the scheduler's to say, over all the units; what a resource asks of whoever uses it stays."""
    compiled = _compiled(twice)
    assert not [n for n in compiled.actions if n.endswith(("_Occupying", "_Releasing", "_Dismissing"))]
    assert compiled.releases == frozenset() and "OccupiedBy" not in str(compiled.problem)
    claimed = _compiled(twice, claims=True)
    assert [n for n in claimed.actions if n.endswith("_Occupying")] and claimed.releases
    assert [n for n in claimed.actions if n.endswith("_Dismissing")]                  # a task that states its uses may plan it (D94)


def test_that_a_resource_is_needed_no_longer_cannot_be_left_out_where_a_step_waits_for_it(twice):
    import dataclasses
    from modplan.execution import model as m
    from pddl_planner.execution.claims import DISMISSING, without_claims
    from pddl_planner.execution.problem import Refused, planned_with
    reading, *_ = twice
    capabilities = [c for c in reading.capabilities if planned_with(c)]
    assert not [c for c in without_claims(capabilities) if c.meaning == DISMISSING]
    at = next(i for i, c in enumerate(capabilities) if c.path.endswith("/MoveToPosition"))
    free = m.Condition("x", m.Fluent("x/F", LAB + "KeepsPlace", m.SubjectRef(0)), "eq", m.Literal("boolean", False))
    capabilities[at] = dataclasses.replace(capabilities[at], pre=(*capabilities[at].pre, free))
    with pytest.raises(Refused, match="changes what another step asks for"):
        without_claims(capabilities)


def test_what_occupying_asks_of_the_resource_every_step_there_asks(twice):
    from modplan.execution import model as m
    from pddl_planner.execution.claims import OCCUPYING, without_claims
    from pddl_planner.execution.problem import _every, planned_with
    reading, *_ = twice
    capabilities = [c for c in reading.capabilities if planned_with(c)]
    properties = lambda c: {t.property.rsplit("/", 1)[-1] for t in _every(c.pre, m.Condition)}           # noqa: E731
    planned = {(c.aas.rsplit("/", 1)[-1], c.path.rsplit("/", 1)[-1]): c for c in without_claims(capabilities)}
    ready = {"PackMLState", "UnitMode"}
    occupying = next(c for c in capabilities if c.aas == AAS + "PlanarShuttle1" and c.meaning == OCCUPYING)
    assert ready | {"Occupancy"} <= properties(occupying)
    for step in (("StopperingModule", "Stoppering"), ("PlanarShuttle1", "MoveToPosition")):
        assert ready <= properties(planned[step]) and "OccupiedBy" not in properties(planned[step])
    # a loaded shuttle is still used, and one that has stopped is cleared before it is
    assert "Occupancy" not in properties(planned["PlanarShuttle1", "MoveToPosition"])
    assert "UnitMode" not in properties(planned["PlanarShuttle1", "Clearing"])


def test_a_claim_that_changes_anything_else_cannot_be_left_out(twice):
    import dataclasses
    from modplan.execution import model as m
    from pddl_planner.execution.claims import OCCUPYING, without_claims
    from pddl_planner.execution.problem import Refused, planned_with
    reading, *_ = twice
    capabilities = [c for c in reading.capabilities if planned_with(c)]
    at = next(i for i, c in enumerate(capabilities) if c.aas == AAS + "FillingModule" and c.meaning == OCCUPYING)
    lit = m.Effect("x", m.Fluent("x/F", LAB + "Landed", m.SubjectRef(0)), "assign", m.Literal("boolean", True))
    capabilities[at] = dataclasses.replace(capabilities[at], end=(*capabilities[at].end, lit))
    with pytest.raises(Refused, match="changes more than who has the resource"):
        without_claims(capabilities)


@pytest.mark.skipif(shutil.which("java") is None, reason="ENHSP needs java")
def test_the_graph_of_a_product_filled_twice_holds_no_module_between_its_visits(twice):
    from pddl_planner.execution.export import export_branches, plan_branches
    from pddl_planner.execution.goal import product_steps
    reading, line, product, steps, shuttle = twice
    delivered = reading, line, product, product_steps(reading, product, delivered=True), shuttle
    result = export_branches(plan_branches(lambda assume: _compiled(delivered, assume=assume)), line, reading, product)
    assert not [f for f in result.findings if f.severity == "error"] and result.replayed > 0
    names = [p.rsplit("/", 1)[-1].split("_")[0] for p in result.graph.processes]
    assert not {"Occupying", "Releasing"} & set(names)
    assert names.count("Unloading") == 1 and names.count("Inspection") == 1 and names.count("Rejecting") == 3
