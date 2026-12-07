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
    product = by_id_short(line, "Vial2mLAAS")
    shuttle = by_id_short(line, "planarTableShuttle1AAS")["assetAdministrationShells"][0]["id"]
    module = by_id_short(line, "FillingModuleAAS")
    place = next(s["id"] for s in module["submodels"] if s["idShort"] == "Variables") + "#Measurements.Coordinates.Fill"
    batch = by_id_short(line, "Vial2mLBatch0001AAS")["assetAdministrationShells"][0]["id"]
    return reading, line, product, shuttle, module["assetAdministrationShells"][0]["id"], place, batch


def test_the_shuttle_brings_the_unit_and_the_module_fills_it(slice_):
    from pddl_planner.execution.problem import UNIT_KEY, compile_problem, solve
    reading, line, product, shuttle, module, place, batch = slice_
    compiled = compile_problem(reading, line, product, {(UNIT_KEY, LAB + "HeldBy"): shuttle}, batch=batch)
    plan = solve(compiled)
    assert [s.capability.path.split("/")[-1] for s in plan] == ["Occupying", "MoveToPosition", "Occupying", "Filling",
                                                                "Releasing", "Releasing"]
    served, move, occupy, fill, *released = plan
    # A unit's plan ends with what it occupied released, though the product's goal does not ask for it (D35).
    assert sorted(r.bound[0] for r in released) == sorted([module, shuttle])
    assert all(r.bound[2] == UNIT_KEY for r in released)
    assert served.bound == {0: shuttle, 1: shuttle, 2: UNIT_KEY}          # the shuttle moves for the unit it serves
    assert move.bound == {0: shuttle, 1: place, 2: UNIT_KEY}
    assert occupy.bound == {0: module, 1: shuttle, 2: UNIT_KEY}
    assert fill.bound == {0: module, 1: UNIT_KEY, 4: shuttle}
    assert fill.outcome.id == "InTolerance"


def test_what_it_relaxed_is_reported(slice_):
    from pddl_planner.execution.problem import UNIT_KEY, compile_problem
    reading, line, product, shuttle, *_, batch = slice_
    losses = compile_problem(reading, line, product, {(UNIT_KEY, LAB + "HeldBy"): shuttle}, batch=batch).losses
    filling = [l for l in losses if "/Filling" in l.path]
    assert {l.construct for l in filling} == {"invariant", "duration", "output", "oneOf"}
    assert sum(l.construct == "invariant" for l in filling) == 3
    assert next(l for l in filling if l.construct == "oneOf").path.endswith("#OutOfTolerance")


def test_no_plan_when_no_shuttle_holds_the_unit(slice_):
    from pddl_planner.execution.problem import compile_problem, solve
    reading, line, product, *_, batch = slice_
    with pytest.raises(ValueError, match="no plan"):
        solve(compile_problem(reading, line, product, batch=batch))


def test_the_requirement_is_the_products(slice_):
    """Filling adds the volume the vial requires (2 mL), so a unit holding 2 mL already is refused by Pre."""
    from pddl_planner.execution.problem import UNIT_KEY, compile_problem, solve
    reading, line, product, shuttle, *_, batch = slice_
    compiled = compile_problem(reading, line, product, {(UNIT_KEY, LAB + "HeldBy"): shuttle}, batch=batch)
    fill = next(a for a in compiled.problem.actions if a.name.endswith("_Filling"))
    assert "ContentVolume(unit_being_filled) += 2" in str(fill)
