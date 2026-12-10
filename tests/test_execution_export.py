"""The plan as the Process AAS's process graph (pddl_planner.execution.export; execution plan 4.14 step 6): the slice's
plan deordered, its occupying and releasing left to the claim pass, the outcome it assumed as a guard, each leaf bound with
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
    return export(compiled, solve_plan(compiled), line, reading, process, holder=shuttle), shuttle, line


def scopes(graph) -> dict:
    """Each leaf's name and the resources of the claims around it, outermost first."""
    found = {}
    for path, node in graph.nodes.items():
        if node.leaf:
            claims = [graph.nodes[a].claim for a in reversed(graph.ancestors(path)) if graph.nodes[a].claim is not None]
            found[path.rsplit("/", 1)[-1]] = [(c.resource or "").rsplit("/", 1)[-1] for c in claims]
    return found


def test_the_slices_plan_is_three_leaves_in_the_scopes_the_claim_pass_places(exported):
    result, _, _ = exported
    assert result.findings == ()
    assert scopes(result.graph) == {
        "MoveToPosition": ["planarTableShuttle1AAS"],
        "Filling": ["planarTableShuttle1AAS", "FillingModuleAAS"],
        "Unloading": ["planarTableShuttle1AAS", "UnloadingStationAAS"]}


def test_the_order_is_the_plans_and_fillings_outcome_guards_what_follows(exported):
    result, _, _ = exported
    edges = [(e.first.rsplit("/", 1)[-1], e.second.rsplit("/", 1)[-1], e.outcome, e.leaf and e.leaf.rsplit("/", 1)[-1])
             for n in result.graph.nodes.values() for e in n.edges]
    assert sorted(edges) == [("ClaimFillingModule", "ClaimUnloadingStation", LAB + "InTolerance", "Filling"),
                             ("MoveToPosition", "ClaimFillingModule", None, None)]


def test_each_leaf_is_bound_with_its_subjects_and_resolved_inputs(exported):
    result, shuttle, _ = exported
    leaves = {p.rsplit("/", 1)[-1]: n for p, n in result.graph.nodes.items() if n.leaf}
    move, fill = leaves["MoveToPosition"].binding, leaves["Filling"].binding
    assert move.resource == shuttle               # the plan fixed the shuttle (the unit was admitted on it)
    (index, place), = move.subjects
    assert index == 1 and place[0][0] == "Submodel" and place[-1][1] == "Fill"         # the module's transfer point
    assert dict(fill.subjects) == {4: (("AssetAdministrationShell", shuttle),)}         # the shuttle holding the vial
    assert [(i.name, i.value, i.target[-1]) for i in fill.inputs] == [("NestPosition", "70.0", ("Property", "NestPosition"))]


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
