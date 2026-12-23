"""The recovery of a deviation (D66 (5)): a failed unit off its shuttle at the service point, the shuttle back in
production, planned from the store's state with the capabilities the resources offer; nothing of it is the planner's own."""
import shutil

import pytest

from conftest import by_id_short, merged

LAB = "https://smartproductionlab.aau.dk/semantics/"
TASK_ID = "https://smartproductionlab.aau.dk/aas/Recovery0001"

pytestmark = pytest.mark.skipif(shutil.which("java") is None, reason="ENHSP needs java")


@pytest.fixture(scope="module")
def recovering(line):
    """The line with what a recovery needs besides: the line's AAS (its service point) and the operator."""
    from aas_model.id_injector import inject_ids
    from aas_model.resource_instances import aau_filling_line, operator_1
    from modreg import model

    def built(asset):
        inject_ids(asset)
        return model.environment(asset)
    return [*line, built(aau_filling_line()), built(operator_1())]


def _planned(line, shuttle_state: str, table_state: str = "PackMLExecute", unit: bool = True, without: str = ""):
    from aas_model.id_injector import inject_ids
    from aas_model.task_template import recovery_task
    from modplan.execution import read
    from modreg import model
    from pddl_planner.execution.export import solve_plan
    from pddl_planner.execution.problem import UNIT_KEY, cheapest, compile_problem, planned_with
    ids = {n: by_id_short(line, n)["assetAdministrationShells"][0]["id"] for n in ("PlanarTable", "PlanarShuttle1")}
    table, shuttle = ids.values()
    task = recovery_task(TASK_ID, "Recovery0001", [shuttle], shuttle if unit else None)
    inject_ids(task)
    envs = [*line, model.environment(task)]
    reading = read(merged(envs))
    initial = {(table, LAB + "PackMLState"): LAB + table_state, (shuttle, LAB + "PackMLState"): LAB + shuttle_state,
               (shuttle, LAB + "UnitMode"): LAB + "MaintenanceMode", (shuttle, LAB + "Occupancy"): 1.0 if unit else 0.0,
               (by_id_short(line, "Operator1")["assetAdministrationShells"][0]["id"], LAB + "Available"): True}
    if unit:
        initial[(UNIT_KEY, LAB + "HeldBy")] = shuttle
    capabilities = [c for c in reading.capabilities if planned_with(c) and not (without and c.path.endswith(without))]
    compiled = compile_problem(reading, envs, by_id_short(line, "Vial2mL"), initial, batch=TASK_ID, capabilities=capabilities)
    return compiled, solve_plan(cheapest(compiled), "enhsp-opt"), envs, reading


def _steps(compiled, plan):
    return [compiled.actions[a.action.name].capability.path.rsplit("/", 1)[-1] for a in plan.actions]


@pytest.mark.parametrize("state, first", [("PackMLStopped", []), ("PackMLAborted", ["Clearing"])])
def test_the_vial_is_taken_off_at_the_service_point_and_the_shuttle_returns(recovering, state, first):
    compiled, plan, envs, reading = _planned(recovering, state, without="RemoveUnitInPlace")
    steps = _steps(compiled, plan)
    order = [*first, "Resetting", "Starting", "MoveToServicePoint", "StoppingInMaintenance", "RemoveUnit", "ToProduction"]
    assert [steps.index(s) for s in order] == sorted(steps.index(s) for s in order)
    assert steps.count("Resetting") == steps.count("Starting") == 2             # in Maintenance, then for production
    assert steps[::-1].index("Starting") < steps[::-1].index("ToProduction")
    assert steps.index("OccupyingInMaintenance") < steps.index("MoveToServicePoint")


def test_a_shuttle_that_kept_no_unit_only_returns_to_production(recovering):
    compiled, plan, *_ = _planned(recovering, "PackMLStopped", unit=False)
    assert _steps(compiled, plan) in (["ToProduction", "Resetting", "Starting"], ["Resetting", "ToProduction", "Starting"])


def test_in_place_only_with_the_table_at_rest(recovering):
    compiled, plan, *_ = _planned(recovering, "PackMLStopped", "PackMLStopped", without="/RemoveUnit")
    steps = _steps(compiled, plan)
    assert "RemoveUnitInPlace" in steps and "MoveToServicePoint" not in steps
    with pytest.raises(ValueError):
        _planned(recovering, "PackMLStopped", without="/RemoveUnit")
