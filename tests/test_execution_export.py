"""The plan as the Process AAS's process graph (pddl_planner.execution.export; execution plan 4.14 step 6): the slice's
plan deordered, its occupying and releasing kept as leaves (17.4), the outcome it assumed as a guard, each leaf bound with
its subjects and the inputs the planner resolved, written into the Process AAS and read back."""
from __future__ import annotations

import shutil

import pytest

from conftest import by_id_short, merged

LAB = "https://smartproductionlab.aau.dk/semantics/"
pytestmark = pytest.mark.skipif(shutil.which("java") is None, reason="ENHSP needs java")


@pytest.fixture(scope="module")
def exported(line):
    from modplan.execution import read
    from pddl_planner.execution.export import export, solve_plan
    from pddl_planner.execution.problem import UNIT_KEY, compile_problem
    reading = read(merged(line))
    product = by_id_short(line, "Vial2mL")
    shuttle = by_id_short(line, "PlanarShuttle1")["assetAdministrationShells"][0]["id"]
    batch = by_id_short(line, "Vial2mLBatch0001")["assetAdministrationShells"][0]["id"]
    compiled = compile_problem(reading, line, product, {(UNIT_KEY, LAB + "HeldBy"): shuttle}, batch=batch)
    process = by_id_short(line, "Vial2mLFillingSlice")
    return export(compiled, solve_plan(compiled), line, reading, process), shuttle, line


def test_filling_planned_from_its_linked_properties_is_the_same_plan(exported):
    """Filling's Call without its Inputs (aas-model's execution-model.md 9.1, D74): its properties' PropertyRealizedBy say the
    same, so the same graph with the same inputs comes out."""
    import copy
    from modplan.execution import read
    from pddl_planner.execution.export import export, solve_plan
    from pddl_planner.execution.problem import UNIT_KEY, compile_problem
    result, shuttle, line = exported
    bare = copy.deepcopy(line)
    element = {"value": next(s for s in by_id_short(bare, "FillingModule")["submodels"]
                             if s["idShort"] == "CapabilityDescription")["submodelElements"]}
    for name in ("OfferedCapabilities", "Filling", "CapabilityRelations", "Call"):
        element = next(e for e in element["value"] if e["idShort"] == name)
    assert any(e["idShort"] == "Inputs" for e in element["value"])
    element["value"] = [e for e in element["value"] if e["idShort"] != "Inputs"]
    reading = read(merged(bare))
    compiled = compile_problem(reading, bare, by_id_short(bare, "Vial2mL"), {(UNIT_KEY, LAB + "HeldBy"): shuttle},
                               batch=by_id_short(bare, "Vial2mLBatch0001")["assetAdministrationShells"][0]["id"])
    linked = export(compiled, solve_plan(compiled), bare, reading, by_id_short(bare, "Vial2mLFillingSlice"))
    assert linked.findings == ()
    assert _order(linked.graph) == _order(result.graph)
    bindings = lambda graph: {path: p.binding for path, p in graph.processes.items()}                     # noqa: E731
    assert bindings(linked.graph) == bindings(result.graph)
    assert any(i.name == "InsertPosition" for i in next(
        b for path, b in bindings(linked.graph).items() if path.endswith("/Filling")).inputs)


def _order(graph):
    return sorted((e.first.rsplit("/", 1)[-1], e.second.rsplit("/", 1)[-1], e.outcome and e.outcome.rsplit("/", 1)[-1])
                  for e in graph.edges)


def test_every_step_is_a_process_occupying_and_releasing_included(exported):
    result, _, _ = exported
    assert result.findings == ()
    leaves = {p.rsplit("/", 1)[-1] for p in result.graph.processes}
    assert leaves == {"Occupying_PlanarShuttle1", "MoveToPosition", "Occupying_FillingModule", "Filling", "MoveToPosition_2",
                      "Releasing_FillingModule", "Occupying_UnloadingModule", "Unloading", "Releasing_UnloadingModule",
                      "Releasing_PlanarShuttle1"}


def test_the_order_is_the_plans_and_the_shuttle_is_released_after_unloading(exported):
    """The shuttle is released once Unloading has taken the vial off it (plan D61: occupying the unloading station moves
    nothing). Filling's assumed outcome guards the edges after it. The shuttle keeps the vial until then and brings it to
    the unloading station's processing point, where Unloading's robot takes it."""
    result, _, _ = exported
    assert _order(result.graph) == [
        ("Filling", "MoveToPosition_2", "InTolerance"),
        ("Filling", "Occupying_UnloadingModule", "InTolerance"),
        ("Filling", "Releasing_FillingModule", "InTolerance"),
        ("MoveToPosition", "Filling", None),
        ("MoveToPosition_2", "Unloading", None),
        ("Occupying_FillingModule", "Filling", None),
        ("Occupying_PlanarShuttle1", "MoveToPosition", None),
        ("Occupying_UnloadingModule", "Unloading", None),
        ("Releasing_FillingModule", "Unloading", None),
        ("Unloading", "Releasing_PlanarShuttle1", None),
        ("Unloading", "Releasing_UnloadingModule", None)]


def test_each_leaf_is_bound_with_its_subjects_and_resolved_inputs(exported):
    """D53: a leaf names the role of the instance the plan chose, a subject as a role (and a path in its AAS), an input
    by the variable's path in the resource's AAS."""
    from modplan.execution import candidates
    result, shuttle, line = exported
    graph = result.graph
    leaves = {p.rsplit("/", 1)[-1]: n for p, n in graph.processes.items()}
    move, fill = leaves["MoveToPosition"].binding, leaves["Filling"].binding
    assert move.role == leaves["Releasing_PlanarShuttle1"].binding.role
    shuttles = graph.roles[move.role]
    assert shuttles.type.endswith("/types/PlanarShuttle") and not shuttles.only
    (index, place), = move.subjects
    assert index == 1 and place.role == fill.role and place.path == "Variables#Measurements.Coordinates.Fill"     # the module's transfer point
    assert dict(fill.subjects)[4].role == move.role and dict(fill.subjects)[4].path is None    # the shuttle holding the vial
    assert [(i.name, i.value, i.variable.rsplit(".", 1)[-1]) for i in fill.inputs] == [("InsertPosition", "40.0", "InsertPosition")]
    from modplan.execution import read
    assert shuttle in candidates(graph, move.role, line, read(merged(line)))


def test_the_process_aas_holds_the_graph_and_reads_back_the_same(exported):
    from modplan.execution import read_graph
    result, _, line = exported
    again = read_graph(result.environment)
    assert again.findings == ()
    assert again.graph.to_canonical() == result.graph.to_canonical()
    process = by_id_short(line, "Vial2mLFillingSlice")
    old = next(s for s in process["submodels"] if s["idShort"] == "ProcessStructure")
    new = next(s for s in result.environment["submodels"] if s["idShort"] == "ProcessStructure")
    assert new["id"] == old["id"] and new["semanticId"] == old["semanticId"]      # the submodel kept, its body new
    assert {e["idShort"] for e in new["submodelElements"]} == {"Roles", "Processes", "Precedes"}


# ── The graph's shape on plans of its own ────────────────────────────────────

def _steps(*names, outcome_of=()):
    from modplan.execution.model import Capability, FixedSubject, Outcome
    from pddl_planner.execution.problem import Step
    found = []
    for name in names:
        aas = f"https://smartproductionlab.aau.dk/aas/{name}AAS"
        capability = Capability(aas, f"CapabilityDescription/OfferedCapabilities/{name}", LAB + name, (FixedSubject("This", aas),))
        outcome = Outcome("InTolerance", LAB + "InTolerance", ()) if name in outcome_of else None
        found.append(Step(name, capability, {0: aas}, outcome))
    return found


PROCESS = {"assetAdministrationShells": [{"id": "urn:process", "idShort": "P"}], "submodels": []}


def _edges(graph):
    return {(e.first.rsplit("/", 1)[-1], e.second.rsplit("/", 1)[-1], e.outcome is not None) for e in graph.edges}


def test_a_step_beside_a_guarded_one_is_ordered_so_nothing_passes_the_guard():
    """Filling and Prepare both come before Unloading: with Prepare beside Filling, Unloading would run on Prepare's edge
    whatever Filling's outcome. Ordered as the plan ran them, every way to Unloading goes through Filling's guard."""
    from pddl_planner.execution.export import _graph
    steps = _steps("Filling", "Prepare", "Unloading", outcome_of=("Filling",))
    graph, _ = _graph(steps, {(0, 2), (1, 2)}, [], PROCESS)
    assert _edges(graph) == {("Filling", "Prepare", True), ("Prepare", "Unloading", False)}


def test_edges_are_named_apart_from_each_other():
    from pddl_planner.execution.export import _graph
    graph, _ = _graph(_steps("A", "B", "A_B", "C", "B_2"), {(0, 1), (0, 4), (2, 3)}, [], PROCESS)
    names = [e.path.rsplit("/", 1)[-1] for e in graph.edges]
    assert len(set(names)) == len(names) == 3


def test_a_resolved_input_that_names_no_input_is_refused(monkeypatch):
    from modplan.execution.model import Call, CallInput, Literal
    from pddl_planner.execution import export as ex
    from pddl_planner.execution.problem import Refused
    (step,) = _steps("Filling")
    capability = step.capability.__class__(**{**step.capability.__dict__, "call": Call((CallInput("Volume", None, Literal("number", 1.0)),))})
    step = step.__class__(step.action, capability, step.bound, None)
    monkeypatch.setattr(ex, "parameters", lambda *a: {"Volume": 1.0})
    monkeypatch.setattr(ex, "_env", lambda envs, aas: {"submodels": []})
    with pytest.raises(Refused, match="names no input"):
        ex._graph([step], set(), [], PROCESS)


def test_the_graph_is_replayed_and_one_that_misses_an_order_or_a_guard_is_refused(line):
    """Plan D52 (4): every order the graph leaves open and every guard, on the problem the plan solved. Without the
    claim before Filling, Filling may run unclaimed; with the guard on the other outcome, the module is never released."""
    from dataclasses import replace
    from modplan.execution import read
    from pddl_planner.execution.export import _graph, deorder, solve_plan
    from pddl_planner.execution.problem import UNIT_KEY, Refused, compile_problem
    from pddl_planner.execution.replay import replay
    reading = read(merged(line))
    shuttle = by_id_short(line, "PlanarShuttle1")["assetAdministrationShells"][0]["id"]
    batch = by_id_short(line, "Vial2mLBatch0001")["assetAdministrationShells"][0]["id"]
    compiled = compile_problem(reading, line, by_id_short(line, "Vial2mL"), {(UNIT_KEY, LAB + "HeldBy"): shuttle},
                               batch=batch)
    plan = solve_plan(compiled)
    steps, before = deorder(compiled, plan)
    graph, leaves = _graph(steps, before, list(line), by_id_short(line, "Vial2mLFillingSlice"), compiled.product)
    by_step = {id(step): a for step, a in zip(steps, plan.actions)}
    instances = {path: by_step[id(step)] for path, step in leaves.items()}
    assert replay(compiled, graph, instances) > 0
    def changed(edges):
        return replace(graph, edges=tuple(edges))
    unclaimed = changed(e for e in graph.edges if not e.first.endswith("/Occupying_FillingModule"))
    with pytest.raises(Refused, match="Filling"):
        replay(compiled, unclaimed, instances)
    other = changed(replace(e, outcome=LAB + "OutOfTolerance") if e.outcome else e for e in graph.edges)
    with pytest.raises(Refused, match="without the goal"):
        replay(compiled, other, instances)
