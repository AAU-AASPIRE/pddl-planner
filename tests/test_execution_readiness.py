"""The readiness task (D64 (4)): resources brought to Execute after a restart, planned from the store's states with the
PackML commands the resources offer, and exported as a process graph like a unit's plan."""
import shutil

import pytest

from conftest import by_id_short, merged

LAB = "https://smartproductionlab.aau.dk/semantics/"
TASK_ID = "https://smartproductionlab.aau.dk/aas/Readiness0001"

pytestmark = pytest.mark.skipif(shutil.which("java") is None, reason="ENHSP needs java")


def _planned(line, state: str):
    from aas_model.id_injector import inject_ids
    from aas_model.task_template import readiness_task
    from modplan.execution import read
    from modreg import model
    from pddl_planner.execution.export import solve_plan
    from pddl_planner.execution.problem import compile_problem
    table, shuttle = (by_id_short(line, n)["assetAdministrationShells"][0]["id"] for n in ("PlanarTable", "PlanarShuttle1"))
    task = readiness_task(TASK_ID, "Readiness0001", [table, shuttle])
    inject_ids(task)
    envs = [*line, model.environment(task)]
    reading = read(merged(envs))
    initial = {(table, LAB + "PackMLState"): LAB + state, (shuttle, LAB + "PackMLState"): LAB + state}
    compiled = compile_problem(reading, envs, by_id_short(line, "Vial2mL"), initial, batch=TASK_ID)
    return compiled, solve_plan(compiled), envs, reading, table, shuttle


def _steps(plan):
    return [(a.action.name.split("_")[0], a.action.name.split("_")[-1]) for a in plan.actions]


def test_a_stopped_table_and_shuttle_are_reset_and_started_the_table_first(line):
    _, plan, *_ = _planned(line, "PackMLStopped")
    assert _steps(plan) == [("PlanarTable", "Resetting"), ("PlanarTable", "Starting"),
                            ("PlanarShuttle1", "Resetting"), ("PlanarShuttle1", "Starting")]


def test_aborted_ones_are_cleared_first_and_the_plan_exports_as_a_graph(line):
    from aas_model.process_template import Process
    from aas_model.submodel_templates.process import process_information as pi, validation as v
    from aas_pydantic import Key, ModelReference
    from modreg import model
    from pddl_planner.execution.export import export
    compiled, plan, envs, reading, table, shuttle = _planned(line, "PackMLAborted")
    steps = _steps(plan)
    assert sorted(steps) == sorted([(r, c) for r in ("PlanarTable", "PlanarShuttle1")
                                    for c in ("Clearing", "Resetting", "Starting")])
    assert steps.index(("PlanarTable", "Starting")) < steps.index(("PlanarShuttle1", "Resetting"))
    pid = f"{TASK_ID}Process"
    shell = lambda i: ModelReference(key=(Key(type_="AssetAdministrationShell", value=i),))   # noqa: E731
    process = Process(id_short="Readiness0001Process", id=pid, process_information=pi.ProcessInformation(
        id_short="ProcessInformation", Product=pi.Product(value=shell(TASK_ID)), Line=pi.Line(value=shell(table)),
        Recipe=pi.Recipe(), RecipeRevision=pi.RecipeRevision(value="0"), Status=pi.Status(value="Draft")),
        validation=v.Validation(id_short="Validation", Result=v.Result(value=""), CheckedBy=v.CheckedBy(value="")))
    process.process_information.id = f"{pid}/submodels/ProcessInformation"
    process.validation.id = f"{pid}/submodels/Validation"
    exported = export(compiled, plan, envs, reading, model.environment(process))
    assert exported.findings == () and exported.replayed > 0
    assert len(exported.graph.processes) == 6
    # The resources the goal names are its own, not interchangeable: each role restricted to its instance.
    assert sorted(r.only for r in exported.graph.roles.values()) == sorted([(table,), (shuttle,)])
