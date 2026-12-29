"""Bringing the line back (D66 (5), D88): a failed unit off its shuttle at the service point or out of a module, the resources as
they start, planned from the store's state with the capabilities the resources offer; nothing of it is the planner's own."""
import shutil

import pytest

from conftest import by_id_short, merged

LAB = "https://smartproductionlab.aau.dk/semantics/"
TASK_ID = "https://smartproductionlab.aau.dk/aas/Recovery0001"
PRODUCTION, RUNNING = (LAB + "UnitMode", LAB + "ProductionMode", "xs:anyURI"), (LAB + "PackMLState", LAB + "PackMLExecute", "xs:anyURI")
EMPTY = (LAB + "Occupancy", "0", "xs:double")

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


def _id(line, name: str) -> str:
    return by_id_short(line, name)["assetAdministrationShells"][0]["id"]


def _planned(line, restored: dict, unit_on: str | None, on_request: bool = False, **states):
    """The plan of the recovery from ``states`` (a resource's idShort -> its values there; the rest as the types start)."""
    from aas_model.id_injector import inject_ids
    from aas_model.task_template import recovery_task
    from modplan.execution import read
    from modreg import model
    from pddl_planner.execution.export import solve_plan
    from pddl_planner.execution.problem import UNIT_KEY, cheapest, compile_problem, recovers
    task = recovery_task(TASK_ID, "Recovery0001", {_id(line, r): v for r, v in restored.items()}, _id(line, unit_on) if unit_on else None)
    inject_ids(task)
    envs = [*line, model.environment(task)]
    reading = read(merged(envs))
    initial = {(_id(line, "Operator1"), LAB + "Available"): True}
    initial |= {(_id(line, r), LAB + p): LAB + v if isinstance(v, str) else v for r, values in states.items() for p, v in values.items()}
    if unit_on:
        initial[(UNIT_KEY, LAB + "HeldBy")] = _id(line, unit_on)
    compiled = compile_problem(reading, envs, by_id_short(line, "Vial2mL"), initial, batch=TASK_ID,
                               capabilities=recovers(reading.capabilities, on_request))
    return compiled, solve_plan(cheapest(compiled), "enhsp-opt")


def _steps(compiled, plan):
    return [compiled.actions[a.action.name].capability.path.rsplit("/", 1)[-1] for a in plan.actions]


def _shuttle(line, state: str, table: str = "PackMLExecute", unit: bool = True, on_request: bool = False):
    return _planned(line, {"PlanarShuttle1": [EMPTY, PRODUCTION, RUNNING]}, "PlanarShuttle1" if unit else None, on_request,
                    PlanarTable={"PackMLState": table},
                    PlanarShuttle1={"PackMLState": state, "UnitMode": "MaintenanceMode", "Occupancy": 1.0 if unit else 0.0})


@pytest.mark.parametrize("state, first", [("PackMLStopped", []), ("PackMLAborted", ["Clearing"])])
def test_the_vial_is_taken_off_at_the_service_point_and_the_shuttle_returns(recovering, state, first):
    steps = _steps(*_shuttle(recovering, state))
    order = [*first, "Resetting", "Starting", "MoveToServicePoint", "StoppingInMaintenance", "RemoveUnit", "ToProduction"]
    assert [steps.index(s) for s in order] == sorted(steps.index(s) for s in order)
    assert steps.count("Resetting") == steps.count("Starting") == 2             # in Maintenance, then for production
    assert steps[::-1].index("Starting") < steps[::-1].index("ToProduction")
    assert steps.index("OccupyingInMaintenance") < steps.index("MoveToServicePoint")


def test_a_shuttle_that_keeps_its_place_is_dismissed_once_it_is_empty(recovering):
    """D94: nobody names the step; the shuttle starts with keeping no place, so bringing it back to that is part of the recovery."""
    kept = (LAB + "KeepsPlace", "false", "xs:boolean")
    steps = _steps(*_planned(recovering, {"PlanarShuttle1": [EMPTY, PRODUCTION, RUNNING, kept]}, "PlanarShuttle1",
                             PlanarTable={"PackMLState": "PackMLExecute"},
                             PlanarShuttle1={"PackMLState": "PackMLStopped", "UnitMode": "MaintenanceMode", "Occupancy": 1.0,
                                             "KeepsPlace": True}))
    assert steps.count("Dismissing") == 1 and steps.index("RemoveUnit") < steps.index("Dismissing")
    empty = _steps(*_planned(recovering, {"PlanarShuttle1": [kept]}, None, PlanarShuttle1={"KeepsPlace": True}))
    assert "Dismissing" in empty and "MoveToServicePoint" not in empty


def test_a_shuttle_that_kept_no_unit_only_returns_to_production(recovering):
    assert _steps(*_shuttle(recovering, "PackMLStopped", unit=False)) in (
        ["ToProduction", "Resetting", "Starting"], ["Resetting", "ToProduction", "Starting"])


def test_in_place_only_on_request_and_with_the_table_at_rest(recovering):
    steps = _steps(*_shuttle(recovering, "PackMLStopped", "PackMLStopped", on_request=True))
    assert "RemoveUnitInPlace" in steps and "MoveToServicePoint" not in steps
    with pytest.raises(ValueError):                                              # the table does not run, and nobody asked
        _planned(recovering, {"PlanarShuttle1": [EMPTY]}, "PlanarShuttle1", PlanarTable={"PackMLState": "PackMLHeld"},
                 PlanarShuttle1={"PackMLState": "PackMLStopped", "UnitMode": "MaintenanceMode", "Occupancy": 1.0})


@pytest.mark.parametrize("state, expected", [
    ("PackMLExecute", ["StopModule", "RemoveUnitFromModule", "StartModule"]), ("PackMLAborted", ["RemoveUnitFromModule", "StartModule"])])
def test_a_person_takes_a_unit_out_of_a_module_and_starts_it_again(recovering, state, expected):
    steps = _steps(*_planned(recovering, {"FillingModule": [PRODUCTION, RUNNING]}, "FillingModule", FillingModule={"PackMLState": state}))
    assert [s for s in steps if s in ("StopModule", "RemoveUnitFromModule", "StartModule")] == expected


def test_a_module_that_holds_nothing_is_only_started(recovering):
    steps = _steps(*_planned(recovering, {"FillingModule": [PRODUCTION, RUNNING]}, None, FillingModule={"PackMLState": "PackMLAborted"}))
    assert steps in (["Occupying", "StartModule", "Releasing"], ["StartModule"])


def test_a_plan_of_units_uses_nothing_that_brings_the_line_back(recovering):
    from modplan.execution import read
    from pddl_planner.execution.problem import planned_with, recovers
    capabilities = read(merged(recovering)).capabilities
    names = lambda cs: {c.path.rsplit("/", 1)[-1] for c in cs}                                       # noqa: E731
    back = {"RemoveUnit", "RemoveUnitFromModule", "StopModule", "StartModule", "ClearFault"}
    assert not (back | {"RemoveUnitInPlace"}) & names(c for c in capabilities if planned_with(c))
    assert back <= names(recovers(capabilities)) and "RemoveUnitInPlace" not in names(recovers(capabilities))
    assert "RemoveUnitInPlace" in names(recovers(capabilities, on_request=True))
