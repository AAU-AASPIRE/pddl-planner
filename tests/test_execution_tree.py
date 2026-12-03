"""The plan as bt-controller's tree (pddl_planner.execution.tree; plan 4.7 "Call compilation"): its shape, and its queries
and updates run against a store (rdflib, standing in for the state store) the way the controller runs them."""
from __future__ import annotations

import json
import re
import shutil

import pytest

from conftest import by_id_short, merged

LAB = "https://smartproductionlab.aau.dk/semantics/"
STATE = "https://smartproductionlab.aau.dk/state"
UNIT = "urn:uuid:00000000-0000-0000-0000-000000000001"
PINNED = "041502ba4149202d93eb69c944cec6633749d08ff002efd8ecd6785c9fc4d75a"
pytestmark = pytest.mark.skipif(shutil.which("java") is None, reason="ENHSP needs java")


@pytest.fixture(scope="module")
def planned(line):
    from modplan.execution import read
    from pddl_planner.execution.problem import UNIT_KEY, compile_problem, solve
    from pddl_planner.execution.tree import tree
    reading = read(merged(line))
    product = by_id_short(line, "Vial2mLAAS")
    shuttle = by_id_short(line, "planarTableShuttle1AAS")["assetAdministrationShells"][0]["id"]
    batch = by_id_short(line, "Vial2mLBatch0001AAS")["assetAdministrationShells"][0]["id"]
    compiled = compile_problem(reading, line, product, {(UNIT_KEY, LAB + "HeldBy"): shuttle}, batch=batch)
    return tree(compiled, solve(compiled), line, product, reading), shuttle, line


def test_one_sequence_per_action_with_the_skill_the_controller_checks(planned):
    t, shuttle, _ = planned
    unit = t.xml.find("BehaviorTree/Sequence")
    assert [c.get("name") for c in unit][0] == "Admit the unit"
    actions = unit.findall("Sequence")
    assert [a.get("name") for a in actions] == ["00 planarTableShuttle1AAS_MoveToPosition", "01 FillingModuleAAS_Occupying",
                                                "02 FillingModuleAAS_Filling"]
    fill = actions[2]
    assert [c.tag for c in fill] == ["Predicate", "ReactiveSequence", "Switch2"]
    node = fill.find("ReactiveSequence/Skill")
    assert node.get("call") == PINNED and json.loads(node.get("parameters")) == {"NestPosition": 70.0}
    subjects = json.loads(node.get("subjects"))
    assert subjects[1] == {"key": "unit"} and subjects[4] == {"id": shuttle}
    assert subjects[2]["id"] == LAB + "FillVolume" and subjects[2]["element"][-2]["value"] == "FillVolume"
    switch = fill.find("Switch2")
    assert (switch.get("case_1"), switch.get("case_2")) == ("InTolerance", "OutOfTolerance")
    # The shuttle's Location is derived: the tree waits for the store to show it, it does not write it.
    move = actions[0]
    assert [c.tag for c in move] == ["Skill", "AwaitQuery"] and "placeTolerance" in move.find("AwaitQuery").get("query")
    # The weight the call answers is not written yet (bt-controller gives the tree no Skill output).
    assert t.unwritten == ["CapabilityDescription/OfferedCapabilities/Filling/CapabilityRelations/EffectSet/End/Term_01"]


def _bind(text: str, bindings: str | None) -> str:
    """What bt-controller's bindQuery does: each $name its IRI ({unit}: the unit's)."""
    values = dict(pair.split("=", 1) for pair in (bindings or "").split(";") if pair)
    return re.sub(r"\$(\w+)", lambda m: "<" + values[m.group(1)].replace("{unit}", UNIT) + ">", text)


class _Run:
    """Ticks the tree once, as the controller would on a store where every call succeeds with `outcome`."""

    def __init__(self, store, outcome="InTolerance"):
        self.store, self.outcome, self.log = store, outcome, []

    def tick(self, node) -> bool:
        tag = node.tag
        if tag in ("Sequence", "ReactiveSequence"):
            return all(self.tick(c) for c in node)
        if tag.startswith("Switch"):
            cases = [node.get(f"case_{i + 1}") for i in range(int(tag[6:]))]
            child = list(node)[cases.index(self.outcome)] if self.outcome in cases else list(node)[-1]
            return self.tick(child)
        if tag in ("Predicate", "AwaitQuery"):
            holds = bool(self.store.query(_bind(node.get("query"), node.get("bindings"))).askAnswer)
            self.log.append((node.get("name"), holds))
            return holds
        if tag == "Update":
            self.store.update(_bind(node.get("update"), node.get("bindings")))
            self.log.append((node.get("name"), True))
            return True
        if tag == "Skill":
            self.log.append((node.get("name"), True))
            return True
        if tag == "AlwaysFailure":
            return False
        raise AssertionError(tag)


@pytest.fixture
def store(planned):
    rdflib = pytest.importorskip("rdflib")
    _, shuttle, line = planned
    module = by_id_short(line, "FillingModuleAAS")
    place = next(s["id"] for s in module["submodels"] if s["idShort"] == "Variables") + "#Measurements/Coordinates/TransferPoint"
    ds = rdflib.Dataset()
    state, vocabulary = ds.graph(rdflib.URIRef(STATE)), ds.graph(rdflib.URIRef(STATE + "/vocabulary"))
    lab = rdflib.Namespace(LAB)
    # What the DMP projects: the shuttle 1 mm from the module's transfer point; the vocabulary's tolerance, 5 mm.
    for subject, x, y in ((place, 120.0, 240.0), (shuttle, 121.0, 240.0)):
        state.add((rdflib.URIRef(subject), lab.AbsoluteX, rdflib.Literal(x)))
        state.add((rdflib.URIRef(subject), lab.AbsoluteY, rdflib.Literal(y)))
    vocabulary.add((lab.TransferPoint, lab.placeTolerance, rdflib.Literal(5.0)))
    return ds


def test_the_tree_runs_on_the_store_and_reaches_the_goal(planned, store):
    import rdflib
    t, shuttle, _ = planned
    run = _Run(store)
    assert run.tick(t.xml.find("BehaviorTree/Sequence")), run.log
    unit, lab = rdflib.URIRef(UNIT), rdflib.Namespace(LAB)
    state = store.graph(rdflib.URIRef(STATE))
    assert float(state.value(unit, lab.ContentVolume)) == 2.0
    assert state.value(unit, lab.Weighed).toPython() is True
    assert state.value(unit, lab.FillResult) == lab.InTolerance
    assert state.value(rdflib.URIRef("https://smartproductionlab.aau.dk/aas/FillingModuleAAS"), lab.OccupiedBy) == unit


def test_a_shuttle_away_from_the_place_stops_the_unit(planned, store):
    import rdflib
    t, shuttle, _ = planned
    state = store.graph(rdflib.URIRef(STATE))
    state.set((rdflib.URIRef(shuttle), rdflib.URIRef(LAB + "AbsoluteX"), rdflib.Literal(200.0)))
    run = _Run(store)
    assert not run.tick(t.xml.find("BehaviorTree/Sequence"))
    assert run.log[-1] == ("End shown", False)


def test_an_outcome_the_plan_did_not_choose_writes_its_effects_and_fails(planned, store):
    import rdflib
    t, *_ = planned
    run = _Run(store, outcome="OutOfTolerance")
    assert not run.tick(t.xml.find("BehaviorTree/Sequence"))
    state = store.graph(rdflib.URIRef(STATE))
    assert state.value(rdflib.URIRef(UNIT), rdflib.URIRef(LAB + "FillResult")) == rdflib.URIRef(LAB + "OutOfTolerance")


def test_the_process_aas_carries_the_tree_where_the_controller_looks(planned):
    import base64
    from pddl_planner.execution.policy import BEHAVIOUR_TREE, POLICY, attach, policy
    from pddl_planner.execution.problem import UNIT_KEY, compile_problem
    t, shuttle, line = planned
    from modplan.execution import read
    batch = by_id_short(line, "Vial2mLBatch0001AAS")["assetAdministrationShells"][0]["id"]
    compiled = compile_problem(read(merged(line)), line, by_id_short(line, "Vial2mLAAS"),
                               {(UNIT_KEY, LAB + "HeldBy"): shuttle}, batch=batch)
    process_id = "https://smartproductionlab.aau.dk/aas/Vial2mLProcessAAS"
    stale = {"modelType": "Submodel", "id": process_id + "/submodels/OldPolicy", "idShort": "Policy"}
    process = {"assetAdministrationShells": [{"modelType": "AssetAdministrationShell", "id": process_id, "idShort": "Vial2mLProcessAAS",
                                              "assetInformation": {"assetKind": "Instance", "globalAssetId": process_id + "/asset"},
                                              "submodels": [{"type": "ModelReference", "keys": [{"type": "Submodel", "value": stale["id"]}]}]}],
               "submodels": [stale], "conceptDescriptions": []}
    process = attach(process, policy(process_id, t, compiled, "enhsp"))
    assert [s["id"] for s in process["submodels"]] == [process_id + "/submodels/Policy"]
    assert [r["keys"][0]["value"] for r in process["assetAdministrationShells"][0]["submodels"]] == [process_id + "/submodels/Policy"]
    submodel = process["submodels"][0]
    assert submodel["semanticId"]["keys"][0]["value"] == POLICY
    blob = next(e for e in submodel["submodelElements"] if e["modelType"] == "Blob")
    assert blob["semanticId"]["keys"][0]["value"] == BEHAVIOUR_TREE
    assert base64.b64decode(blob["value"]).decode("utf-8") == t.text()
    report = next(e for e in submodel["submodelElements"] if e["idShort"] == "LossReport")["value"]
    assert {i["value"][0]["value"] for i in report} >= {"invariant", "duration", "oneOf", "output"}
    # It is an AAS environment basyx reads.
    import json
    from basyx.aas.adapter.json import read_aas_json_file
    import io
    store = read_aas_json_file(io.StringIO(json.dumps(process)), failsafe=False)
    assert len(store) == 2
