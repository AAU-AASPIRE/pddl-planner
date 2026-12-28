"""The line's planning problem on the execution model, for the vertical slice of phase 6: the filling module and one planar
shuttle (pddl_planner.execution.problem; plan 4.7)."""
from __future__ import annotations

import shutil

import pytest

from conftest import by_id_short, merged

LAB = "https://smartproductionlab.aau.dk/semantics/"
pytestmark = pytest.mark.skipif(shutil.which("java") is None, reason="ENHSP needs java")


@pytest.fixture(scope="module")
def slice_(line):
    from modplan.execution import read
    reading = read(merged(line))
    product = by_id_short(line, "Vial2mL")
    shuttle = by_id_short(line, "PlanarShuttle1")["assetAdministrationShells"][0]["id"]
    module = by_id_short(line, "FillingModule")
    place = next(s["id"] for s in module["submodels"] if s["idShort"] == "Variables") + "#Measurements.Coordinates.Fill"
    batch = by_id_short(line, "Vial2mLBatch0001")["assetAdministrationShells"][0]["id"]
    return reading, line, product, shuttle, module["assetAdministrationShells"][0]["id"], place, batch


def test_the_shuttle_brings_the_unit_and_the_module_fills_it(slice_):
    from pddl_planner.execution.problem import TASK_KEY, UNIT_KEY, compile_problem, solve
    reading, line, product, shuttle, module, place, batch = slice_
    compiled = compile_problem(reading, line, product, {(UNIT_KEY, LAB + "HeldBy"): shuttle}, batch=batch)
    plan = solve(compiled)
    moves = [i for i, s in enumerate(plan) if s.capability.path.endswith("/MoveToPosition")]
    step = {(s.bound[0], s.capability.path.split("/")[-1]): i for i, s in enumerate(plan) if i not in moves[1:]}
    unloader = next(s.bound[0] for s in plan if s.capability.path.endswith("/Unloading"))
    assert set(step) == {(shuttle, "Occupying"), (shuttle, "MoveToPosition"), (module, "Occupying"), (module, "Filling"),
                         (module, "Releasing"), (unloader, "Occupying"), (unloader, "Unloading"), (unloader, "Releasing"),
                         (shuttle, "Releasing"), (shuttle, "Landing"), (shuttle, "Levitating")}
    assert step[(shuttle, "MoveToPosition")] < step[(shuttle, "Landing")] < step[(module, "Filling")] < step[(shuttle, "Levitating")]
    served, move, occupy, fill = (plan[step[k]] for k in ((shuttle, "Occupying"), (shuttle, "MoveToPosition"),
                                                         (module, "Occupying"), (module, "Filling")))
    assert served.bound == {0: shuttle, 1: TASK_KEY}                      # the shuttle moves for the task it serves (D50)
    assert move.bound == {0: shuttle, 1: place, 2: TASK_KEY}
    assert occupy.bound == {0: module, 1: shuttle, 2: UNIT_KEY, 3: TASK_KEY}
    assert fill.bound == {0: module, 1: UNIT_KEY, 4: shuttle, 5: TASK_KEY}
    assert fill.outcome.id == "InTolerance"
    assert step[(shuttle, "Occupying")] < step[(shuttle, "MoveToPosition")] < step[(module, "Filling")]
    # A unit's plan ends with what it occupied released, though the product's goal does not ask for it (D35): the
    # unloading module takes the unit out of the line, so the shuttle, which no longer holds it, can be let go (D45).
    assert step[(module, "Filling")] < step[(unloader, "Unloading")] < step[(unloader, "Releasing")]
    assert step[(unloader, "Occupying")] < step[(unloader, "Unloading")]
    assert step[(unloader, "Occupying")] < step[(shuttle, "Releasing")]
    # The vial stays on the shuttle until the unloading module's robot takes it, at the module's processing point,
    # where the shuttle drives it after Filling (12-15).
    (away,) = moves[1:]
    assert plan[away].bound[1] == f"{unloader}/submodels/Variables#Measurements.Coordinates.Process"
    # its place serves the task by then (the move's Post, D82): a plan of one step at a time claims it before the move
    assert step[(unloader, "Occupying")] < away and step[(module, "Filling")] < away
    assert step[(module, "Occupying")] < step[(shuttle, "MoveToPosition")]


def test_what_it_relaxed_is_reported(slice_):
    from pddl_planner.execution.problem import UNIT_KEY, compile_problem
    reading, line, product, shuttle, *_, batch = slice_
    losses = compile_problem(reading, line, product, {(UNIT_KEY, LAB + "HeldBy"): shuttle}, batch=batch).losses
    filling = [l for l in losses if "/Filling" in l.path]
    assert {l.construct for l in filling} == {"invariant", "duration", "output", "oneOf", "reservoir"}
    assert sum(l.construct == "invariant" for l in filling) == 4
    # What the module has left is not planned with: enough before the call, the volume taken off, its correction by the weight.
    assert sum(l.construct == "reservoir" for l in filling) == 3
    assert next(l for l in filling if l.construct == "oneOf").path.endswith("#OutOfTolerance")


def test_a_plan_assumes_the_outcome_the_capability_says_is_the_expected_one(slice_):
    """The expected Outcome (D77 (3)) is assumed, whatever the product's goal makes of it; where none is said, the first
    that leaves no value the goal rejects."""
    from dataclasses import replace
    from modplan.execution.model import OneOf
    from pddl_planner.execution.problem import UNIT_KEY, compile_problem
    reading, line, product, shuttle, *_, batch = slice_

    def assumed(expected):
        def said(term):
            return replace(term, outcomes=tuple(replace(o, expected=o.id == expected) for o in term.outcomes)) \
                if isinstance(term, OneOf) else term
        changed = replace(reading, capabilities=tuple(replace(c, end=tuple(map(said, c.end))) for c in reading.capabilities))
        losses = compile_problem(changed, line, product, {(UNIT_KEY, LAB + "HeldBy"): shuttle}, batch=batch).losses
        left_out = {l.path.rsplit("#")[-1] for l in losses if l.construct == "oneOf" and "/Filling" in l.path}
        return {"InTolerance", "OutOfTolerance"} - left_out

    assert next(t for c in reading.capabilities if c.path.endswith("/OfferedCapabilities/Filling")
                for t in c.end if isinstance(t, OneOf)).expected.id == "InTolerance"
    assert assumed("InTolerance") == assumed(None) == {"InTolerance"}
    assert assumed("OutOfTolerance") == {"OutOfTolerance"}


def test_what_a_module_has_left_is_not_planned_with(slice_):
    """Its stock is one module's and every order's (D84): a plan of one unit is the same whether it is full or empty. The
    vial's own volume, which filling raises, is planned with."""
    from pddl_planner.execution.problem import UNIT_KEY, compile_problem, solve
    reading, line, product, shuttle, module, _, batch = slice_
    left = (module, LAB + "MaterialAmount")
    full, empty = (compile_problem(reading, line, product, {(UNIT_KEY, LAB + "HeldBy"): shuttle, left: amount}, batch=batch)
                   for amount in (250.0, 0.0))
    assert full.problem == empty.problem
    names = {f.name for f in empty.problem.fluents}
    assert "MaterialAmount" not in names and "ContentVolume" in names
    assert any(s.capability.path.endswith("/Filling") for s in solve(empty))


def test_whether_a_nest_has_room_is_not_planned_with_unless_a_step_empties_it(slice_):
    """The other way round (D92): what is only counted up and only asked a maximum of."""
    from dataclasses import replace
    from modplan.execution import model as m
    from pddl_planner.execution.problem import UNIT_KEY, compile_problem, solve
    reading, line, product, shuttle, module, _, batch = slice_
    taken, at = LAB + "PlacesTaken", lambda c, n: m.Fluent(f"{c.path}/{n}", taken, m.SubjectRef(next(
        i for i, s in enumerate(c.subjects) if isinstance(s, m.FixedSubject) and s.target == module)))
    filling = next(c for c in reading.capabilities if c.path.endswith("/OfferedCapabilities/Filling"))
    counted = replace(filling, pre=(*filling.pre, m.Condition(f"{filling.path}/Pre/Room", at(filling, "Pre/Room/Term_00"), "lt", m.Literal("number", 25.0))),
                      start=(*filling.start, m.Effect(f"{filling.path}/Start/Room", at(filling, "Start/Room/Term_00"), "increase", m.Literal("number", 1.0))))
    path = "CapabilityDescription/OfferedCapabilities/Emptying"
    emptying = m.Capability(module, path, LAB + "Emptying", (m.FixedSubject("Module", module),), end=(
        m.Effect(f"{path}/End", m.Fluent(f"{path}/End/Term_00", taken, m.SubjectRef(0)), "assign", m.Literal("number", 0.0)),))
    others = tuple(c for c in reading.capabilities if c is not filling)
    full = {(UNIT_KEY, LAB + "HeldBy"): shuttle, (module, taken): 25.0}
    compiled = compile_problem(replace(reading, capabilities=(*others, counted)), line, product, full, batch=batch)
    assert "PlacesTaken" not in {f.name for f in compiled.problem.fluents}
    assert any(s.capability.path.endswith("/Filling") for s in solve(compiled))
    steps = [s.capability.path.split("/")[-1] for s in solve(compile_problem(
        replace(reading, capabilities=(*others, counted, emptying)), line, product, full, batch=batch))]
    assert steps.index("Emptying") < steps.index("Filling")


def test_what_a_step_can_refill_is_planned_with(slice_):
    """Told from the model, not by the property's name: with a capability that raises it among those planned with, whether
    there is enough is the plan's again. What only the call answers (the weight in the correction) stays relaxed."""
    from dataclasses import replace
    from modplan.execution import model as m
    from pddl_planner.execution.problem import UNIT_KEY, compile_problem, solve
    reading, line, product, shuttle, module, _, batch = slice_
    left = LAB + "MaterialAmount"
    path = "CapabilityDescription/OfferedCapabilities/Refilling"
    refilling = m.Capability(module, path, LAB + "Refilling", (m.FixedSubject("Module", module),), end=(
        m.Effect(f"{path}/End", m.Fluent(f"{path}/End/Term_00", left, m.SubjectRef(0)), "increase", m.Literal("number", 100.0)),))
    refillable = replace(reading, capabilities=(*reading.capabilities, refilling))
    at_first = {(UNIT_KEY, LAB + "HeldBy"): shuttle, (module, left): 0.0}
    compiled = compile_problem(refillable, line, product, at_first, batch=batch)
    assert left in {f"{LAB}{f.name}" for f in compiled.problem.fluents}
    assert sum(l.construct == "output" and "/Filling" in l.path for l in compiled.losses) == 2
    steps = [s.capability.path.split("/")[-1] for s in solve(compiled)]
    assert steps.index("Refilling") < steps.index("Filling")


def test_no_plan_when_no_shuttle_holds_the_unit(slice_):
    from pddl_planner.execution.problem import compile_problem, solve
    reading, line, product, *_, batch = slice_
    with pytest.raises(ValueError, match="no plan"):
        solve(compile_problem(reading, line, product, batch=batch))


def test_the_requirement_is_the_products(slice_):
    """Filling leaves the volume the vial requires (2 mL) and puts in the entry of its bill of material the step names."""
    from pddl_planner.execution.problem import UNIT_KEY, compile_problem, solve
    reading, line, product, shuttle, *_, batch = slice_
    compiled = compile_problem(reading, line, product, {(UNIT_KEY, LAB + "HeldBy"): shuttle}, batch=batch)
    fill = next(a for a in compiled.problem.actions if a.name.endswith("_Filling"))
    assert "ContentVolume(unit_being_filled) := 2" in str(fill)
    assert "Incorporated(unit_being_filled" in str(fill)
