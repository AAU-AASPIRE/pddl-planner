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
    product = by_id_short(line, "Vial2mLAAS")
    shuttle = by_id_short(line, "planarTableShuttle1AAS")["assetAdministrationShells"][0]["id"]
    batch = by_id_short(line, "Vial2mLBatch0001AAS")["assetAdministrationShells"][0]["id"]
    compiled = compile_problem(reading, line, product, {(UNIT_KEY, LAB + "HeldBy"): shuttle}, batch=batch)
    process = by_id_short(line, "Vial2mLFillingSliceAAS")
    return export(compiled, solve_plan(compiled), line, reading, process), shuttle, line


def _order(graph):
    return sorted((e.first.rsplit("/", 1)[-1], e.second.rsplit("/", 1)[-1], e.outcome and e.outcome.rsplit("/", 1)[-1])
                  for e in graph.nodes[graph.root].edges)


def test_every_step_is_a_leaf_occupying_and_releasing_included(exported):
    result, _, _ = exported
    assert result.findings == ()
    leaves = {p.rsplit("/", 1)[-1] for p, n in result.graph.nodes.items() if n.leaf}
    assert leaves == {"Occupying_planarTableShuttle1", "MoveToPosition", "Occupying_FillingModule", "Filling", "MoveToPosition_2",
                      "Releasing_FillingModule", "Occupying_UnloadingStation", "Unloading", "Releasing_UnloadingStation",
                      "Releasing_planarTableShuttle1"}


def test_the_order_is_the_plans_and_the_hand_over_overlaps(exported):
    """The shuttle is released once the station has taken the vial, not after Unloading: the two resources are held
    overlapping, as the plan has it. Filling's assumed outcome guards the edges after it. The shuttle keeps the vial
    until then and brings it to the unloading station's processing point, where its robot takes it (12-15)."""
    result, _, _ = exported
    assert _order(result.graph) == [
        ("Filling", "MoveToPosition_2", "InTolerance"),
        ("Filling", "Releasing_FillingModule", "InTolerance"),
        ("MoveToPosition", "Filling", None),
        ("MoveToPosition_2", "Occupying_UnloadingStation", None),
        ("Occupying_FillingModule", "Filling", None),
        ("Occupying_UnloadingStation", "Releasing_planarTableShuttle1", None),
        ("Occupying_UnloadingStation", "Unloading", None),
        ("Occupying_planarTableShuttle1", "MoveToPosition", None),
        ("Releasing_FillingModule", "Occupying_UnloadingStation", None),
        ("Unloading", "Releasing_UnloadingStation", None)]


def test_each_leaf_is_bound_with_its_subjects_and_resolved_inputs(exported):
    """D53: a leaf names the role of the instance the plan chose, a subject as a role (and a path in its AAS), an input
    by the variable's path in the resource's AAS."""
    from modplan.execution import candidates
    result, shuttle, line = exported
    graph = result.graph
    leaves = {p.rsplit("/", 1)[-1]: n for p, n in graph.nodes.items() if n.leaf}
    move, fill = leaves["MoveToPosition"].binding, leaves["Filling"].binding
    assert move.role == leaves["Releasing_planarTableShuttle1"].binding.role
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
    process = by_id_short(line, "Vial2mLFillingSliceAAS")
    old = next(s for s in process["submodels"] if s["idShort"] == "ProcessStructure")
    new = next(s for s in result.environment["submodels"] if s["idShort"] == "ProcessStructure")
    entry = lambda sm: next(e for e in sm["submodelElements"] if e.get("idShort") == "EntryNode")
    assert entry(new).get("globalAssetId") == entry(old).get("globalAssetId")     # the EntryNode kept, its body new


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
    return {(e.first.rsplit("/", 1)[-1], e.second.rsplit("/", 1)[-1], e.outcome is not None) for e in graph.nodes[graph.root].edges}


def test_a_step_beside_a_guarded_one_is_ordered_so_nothing_passes_the_guard():
    """Filling and Prepare both come before Unloading: with Prepare beside Filling, Unloading would run on Prepare's edge
    whatever Filling's outcome. Ordered as the plan ran them, every way to Unloading goes through Filling's guard."""
    from pddl_planner.execution.export import _graph
    steps = _steps("Filling", "Prepare", "Unloading", outcome_of=("Filling",))
    graph, _ = _graph(steps, {(0, 2), (1, 2)}, [], PROCESS)
    assert _edges(graph) == {("Filling", "Prepare", True), ("Prepare", "Unloading", False)}


def test_edges_are_named_apart_from_each_other_and_the_leaves():
    from pddl_planner.execution.export import _graph
    graph, _ = _graph(_steps("A", "B_C", "A_B", "C"), {(0, 1), (2, 3)}, [], PROCESS)
    names = [e.path.rsplit("/", 1)[-1] for e in graph.nodes[graph.root].edges]
    leaves = {p.rsplit("/", 1)[-1] for p in graph.nodes if p != graph.root}
    assert len(set(names)) == len(names) == 2 and not set(names) & leaves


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
    shuttle = by_id_short(line, "planarTableShuttle1AAS")["assetAdministrationShells"][0]["id"]
    batch = by_id_short(line, "Vial2mLBatch0001AAS")["assetAdministrationShells"][0]["id"]
    compiled = compile_problem(reading, line, by_id_short(line, "Vial2mLAAS"), {(UNIT_KEY, LAB + "HeldBy"): shuttle},
                               batch=batch)
    plan = solve_plan(compiled)
    steps, before = deorder(compiled, plan)
    graph, leaves = _graph(steps, before, list(line), by_id_short(line, "Vial2mLFillingSliceAAS"), compiled.product)
    by_step = {id(step): a for step, a in zip(steps, plan.actions)}
    instances = {path: by_step[id(step)] for path, step in leaves.items()}
    assert replay(compiled, graph, instances, propositional=False) > 0
    root = graph.nodes[graph.root]

    def changed(edges):
        return replace(graph, nodes={**graph.nodes, graph.root: replace(root, edges=tuple(edges))})
    unclaimed = changed(e for e in root.edges if not e.first.endswith("/Occupying_FillingModule"))
    with pytest.raises(Refused, match="Filling"):
        replay(compiled, unclaimed, instances, propositional=False)
    other = changed(replace(e, outcome=LAB + "OutOfTolerance") if e.outcome else e for e in root.edges)
    with pytest.raises(Refused, match="without the goal"):
        replay(compiled, other, instances, propositional=False)


def test_the_replay_reaches_a_goal_of_several_disjunctive_terms():
    """Each term's goal action once: the first one usable must not be the only one tried."""
    from types import SimpleNamespace
    import unified_planning.shortcuts as up
    from pddl_planner.execution.problem import GOAL_ACTION
    from pddl_planner.execution.replay import _Atoms
    problem = up.Problem("goal")
    a, b, g0, g1 = (up.Fluent(n, up.BoolType()) for n in ("a", "b", "g0", "g1"))
    for f, v in ((a, True), (b, True), (g0, False), (g1, False)):
        problem.add_fluent(f, default_initial_value=v)
    for k, (pre, eff) in enumerate(((a, g0), (b, g1))):
        action = up.InstantaneousAction(f"{GOAL_ACTION}{k}_0")
        action.add_precondition(pre())
        action.add_effect(eff(), True)
        problem.add_action(action)
    problem.add_goal(up.And(g0(), g1()))
    atoms = _Atoms(SimpleNamespace(problem=problem))
    assert atoms.goal(atoms.initial())
