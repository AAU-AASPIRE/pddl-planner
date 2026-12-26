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
    from pddl_planner.execution.export import export, held_briefly, solve_plan
    from pddl_planner.execution.problem import UNIT_KEY, compile_problem
    reading = read(merged(line))
    product = by_id_short(line, "Vial2mL")
    shuttle = by_id_short(line, "PlanarShuttle1")["assetAdministrationShells"][0]["id"]
    batch = by_id_short(line, "Vial2mLBatch0001")["assetAdministrationShells"][0]["id"]
    compiled = compile_problem(reading, line, product, {(UNIT_KEY, LAB + "HeldBy"): shuttle}, batch=batch)
    process = by_id_short(line, "Vial2mLFillingSlice")
    return export(compiled, held_briefly(compiled, solve_plan(compiled)), line, reading, process), shuttle, line


def _order(graph):
    """Each edge: what it orders, and the outcome that guards it or, where the two may overlap, which ends it orders."""
    return sorted((e.first.rsplit("/", 1)[-1], e.second.rsplit("/", 1)[-1],
                   e.relation or (e.outcome and e.outcome.rsplit("/", 1)[-1]) or "") for e in graph.edges)


def test_every_step_is_a_process_occupying_and_releasing_included(exported):
    result, _, _ = exported
    assert result.findings == ()
    leaves = {p.rsplit("/", 1)[-1] for p in result.graph.processes}
    assert leaves == {"Occupying_PlanarShuttle1", "MoveToPosition", "Occupying_FillingModule", "Filling", "MoveToPosition_2",
                      "Releasing_FillingModule", "Occupying_UnloadingModule", "Unloading", "Releasing_UnloadingModule",
                      "Releasing_PlanarShuttle1", "Landing", "Levitating"}


def test_the_order_is_the_plans_and_the_shuttle_is_released_after_unloading(exported):
    """The shuttle is released once Unloading has taken the vial off it (plan D61: occupying the unloading module moves
    nothing). Filling's assumed outcome guards the edges after it. The shuttle keeps the vial until then and brings it to
    the unloading module's processing point, where Unloading's robot takes it. It lands for Filling, which needs it landed,
    and levitates to move on (D81). A move's place must serve the task by its end (its Post, D82): it starts with the claim
    of the module and ends no earlier. The filling module is released once the shuttle has left it, so with the move out,
    not after it (D86)."""
    result, _, _ = exported
    assert _order(result.graph) == [
        ("Filling", "Levitating", "InTolerance"),
        ("Filling", "Occupying_UnloadingModule", "InTolerance"),
        ("Landing", "Filling", ""),
        ("Levitating", "MoveToPosition_2", ""),
        ("MoveToPosition", "Landing", ""),
        ("MoveToPosition_2", "Releasing_FillingModule", "StartToStart"),
        ("MoveToPosition_2", "Unloading", ""),
        ("Occupying_FillingModule", "MoveToPosition", "EndToEnd"),
        ("Occupying_FillingModule", "MoveToPosition", "StartToStart"),
        ("Occupying_PlanarShuttle1", "MoveToPosition", ""),
        ("Occupying_UnloadingModule", "MoveToPosition_2", "EndToEnd"),
        ("Occupying_UnloadingModule", "MoveToPosition_2", "StartToStart"),
        ("Releasing_FillingModule", "Unloading", ""),
        ("Unloading", "Releasing_PlanarShuttle1", ""),
        ("Unloading", "Releasing_UnloadingModule", "")]


def _stating(line, name):
    """The line whose shuttles' MoveToPosition states its place's claim in the condition set ``name`` (Pre or Post) or, with
    None, not at all."""
    import copy
    line = copy.deepcopy(line)

    def sets(element):
        """Each collection under ``element`` that has a Post: a capability's relations."""
        inside = element.get("value")
        for child in inside if isinstance(inside, list) else []:
            yield from sets(child)
        if isinstance(inside, list) and any(e.get("idShort") == "Post" for e in inside):
            yield inside

    def moves(element):
        inside = element.get("submodelElements") or element.get("value")
        for child in inside if isinstance(inside, list) else []:
            if child.get("idShort") == "MoveToPosition":
                yield child
            else:
                yield from moves(child)
    changed = 0
    for found in (r for env in line for sm in env["submodels"] for move in moves(sm) for r in sets(move)):
        post = next(e for e in found if e["idShort"] == "Post")
        found.remove(post)
        changed += 1
        if name:
            pre = next(e for e in found if e["idShort"] == "Pre")
            pre["value"] += [{**term, "idShort": f"Term_{len(pre['value']) + i:02d}"} for i, term in enumerate(post["value"])]
    assert changed
    return line


def test_what_a_move_needs_by_its_end_only_is_claimed_last(line):
    """The move waits for the shuttle's claim before it starts and overlaps the module's (D82): with the module claimed
    first, by chance of the plan, the shuttle's claim would keep the two apart."""
    from modplan.execution import read
    from pddl_planner.execution.export import held_briefly, solve_plan
    from pddl_planner.execution.problem import UNIT_KEY, compile_problem
    from unified_planning.plans import SequentialPlan
    shuttle = by_id_short(line, "PlanarShuttle1")["assetAdministrationShells"][0]["id"]
    batch = by_id_short(line, "Vial2mLBatch0001")["assetAdministrationShells"][0]["id"]
    compiled = compile_problem(read(merged(line)), line, by_id_short(line, "Vial2mL"), {(UNIT_KEY, LAB + "HeldBy"): shuttle}, batch=batch)
    names = lambda plan: [compiled.actions[a.action.name].capability.path.split("/")[-1] for a in plan.actions]
    actions = list(held_briefly(compiled, solve_plan(compiled)).actions)
    move = names(SequentialPlan(actions)).index("MoveToPosition")
    assert names(SequentialPlan(actions[:move])) == ["Occupying", "Occupying"]
    for first in (actions[:move], actions[:move][::-1]):
        held = held_briefly(compiled, SequentialPlan([*first, *actions[move:]]))
        claims = [str(a) for a in list(held.actions)[:move]]
        assert "PlanarShuttle" in claims[0] and "FillingModule" in claims[1], claims


@pytest.mark.parametrize("stated, claim", [("Pre", "MoveToPosition"), (None, "Filling")])
def test_a_place_claimed_before_the_way_there_or_only_before_the_step_there(line, stated, claim):
    """What carries the unit says when its place must be its task's (D82): before it sets off (a robot's arm over the
    module), or not at all, and then only the step there needs the claim. Neither lets the two overlap."""
    from modplan.execution import read
    from pddl_planner.execution.export import export, solve_plan
    from pddl_planner.execution.problem import UNIT_KEY, compile_problem
    line = _stating(line, stated)
    shuttle = by_id_short(line, "PlanarShuttle1")["assetAdministrationShells"][0]["id"]
    batch = by_id_short(line, "Vial2mLBatch0001")["assetAdministrationShells"][0]["id"]
    reading = read(merged(line))
    compiled = compile_problem(reading, line, by_id_short(line, "Vial2mL"), {(UNIT_KEY, LAB + "HeldBy"): shuttle}, batch=batch)
    graph = export(compiled, solve_plan(compiled), line, reading, by_id_short(line, "Vial2mLFillingSlice")).graph
    assert {e.relation for e in graph.edges if "Releasing" not in e.second} == {None}
    assert ("Occupying_FillingModule", claim, "") in _order(graph)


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
    old = next(s for s in process["submodels"] if s["idShort"] == "ProcessStructures")
    new = next(s for s in result.environment["submodels"] if s["idShort"] == "ProcessStructures")
    assert new["id"] == old["id"] and new["semanticId"] == old["semanticId"]      # the submodel kept, its body new
    (main,) = new["submodelElements"]
    assert main["idShort"] == "Main" and {e["idShort"] for e in main["value"]} == {"Roles", "Processes", "Precedes"}


def test_a_process_aas_of_the_form_before_is_refused():
    from pddl_planner.execution.export import _product_steps
    from pddl_planner.execution.problem import Refused
    old = {"assetAdministrationShells": [{"id": "urn:process", "idShort": "P"}], "submodels": [
        {"id": "urn:process/submodels/ProcessStructure", "idShort": "ProcessStructure", "modelType": "Submodel",
         "semanticId": {"type": "ExternalReference", "keys": [{"type": "GlobalReference",
             "value": "https://smartproductionlab.aau.dk/ProcessStructure/2/0/Submodel"}]}, "submodelElements": []}]}
    with pytest.raises(Refused, match="older form"):
        _product_steps(None, old)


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
    from modplan.execution.model import SkillInvocation, CallInput, Literal
    from pddl_planner.execution import export as ex
    from pddl_planner.execution.problem import Refused
    (step,) = _steps("Filling")
    capability = step.capability.__class__(**{**step.capability.__dict__, "call": SkillInvocation((CallInput("Volume", None, Literal("number", 1.0)),))})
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
