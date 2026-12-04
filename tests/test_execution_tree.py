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
    assert [a.get("name") for a in actions] == ["00 planarTableShuttle1AAS_Occupying", "01 FillingModuleAAS_Occupying",
                                                "02 planarTableShuttle1AAS_MoveToPosition", "03 FillingModuleAAS_Filling"]
    fill = actions[3]
    names = [n.get("name") for n in unit.iter() if n.get("name")]
    assert len(names) == len(set(names)) and fill.find("Predicate").get("name") == "03 Pre"   # BT.CPP keys nodes by name
    assert [c.tag for c in fill] == ["Predicate", "ReactiveSequence", "Switch2"]
    node = fill.find("ReactiveSequence/Skill")
    assert node.get("call") == PINNED and json.loads(node.get("parameters")) == {"NestPosition": 70.0}
    subjects = json.loads(node.get("subjects"))
    assert subjects[1] == {"key": "unit"} and subjects[4] == {"id": shuttle}
    assert subjects[2]["id"] == LAB + "FillVolume" and subjects[2]["element"][-2]["value"] == "FillVolume"
    switch = fill.find("Switch2")
    assert (switch.get("case_1"), switch.get("case_2")) == ("InTolerance", "OutOfTolerance")
    # The shuttle's Location is derived: the tree waits for the store to show it, it does not write it.
    move = actions[2]
    assert [c.tag for c in move] == ["Predicate", "Skill", "AwaitQuery"] and "placeTolerance" in move.find("AwaitQuery").get("query")
    # The weight the call answers is written after it, from what the Skill put on the blackboard.
    assert node.get("results") == "a03_" and t.unwritten == []
    update = fill.find("Switch2/Sequence/Update")
    assert "$out_weight" in update.get("update") and "out_weight={a03_Weight}" in update.get("bindings")
    assert "invocation={a03_invocation}" in update.get("bindings")


WRITER = "bt:test"
TIME = '"2026-12-03T10:00:00Z"^^<http://www.w3.org/2001/XMLSchema#dateTime>'


def _bind(text: str, bindings: str | None, blackboard: dict) -> str:
    """What bt-controller does: each $name its term, {key} what the blackboard holds (text an IRI, a number a literal);
    an Update also binds $writer and $time."""
    terms = {"writer": json.dumps(WRITER), "time": TIME}
    for pair in (bindings or "").split(";"):
        if pair:
            name, value = pair.split("=", 1)
            if value.startswith("{"):
                value = blackboard[value[1:-1]]
            terms[name] = f'"{float(value)!r}"^^<http://www.w3.org/2001/XMLSchema#double>' if isinstance(value, float) else f"<{value}>"
    return re.sub(r"\$(\w+)", lambda m: terms[m.group(1)], text)


class _Run:
    """Ticks the tree once, as the controller would on a store where every call succeeds with `outcome` and answers
    `outputs`."""

    def __init__(self, store, outcome="InTolerance", outputs=None):
        self.store, self.outcome, self.log = store, outcome, []
        self.outputs = {"Weight": 2.02} if outputs is None else outputs
        self.blackboard = {"unit": UNIT}
        self.calls = 0

    def tick(self, node) -> bool:
        tag = node.tag
        if tag in ("Sequence", "ReactiveSequence"):
            return all(self.tick(c) for c in node)
        if tag.startswith("Switch"):
            cases = [node.get(f"case_{i + 1}") for i in range(int(tag[6:]))]
            child = list(node)[cases.index(self.outcome)] if self.outcome in cases else list(node)[-1]
            return self.tick(child)
        if tag in ("Predicate", "AwaitQuery"):
            holds = bool(self.store.query(_bind(node.get("query"), node.get("bindings"), self.blackboard)).askAnswer)
            self.log.append((node.get("name"), holds))
            return holds
        if tag == "Update":
            self.store.update(_bind(node.get("update"), node.get("bindings"), self.blackboard))
            self.log.append((node.get("name"), True))
            return True
        if tag == "Skill":
            self.calls += 1
            prefix = node.get("results")
            if prefix:
                self.blackboard.update({prefix + k: v for k, v in self.outputs.items()})
                self.blackboard[prefix + "invocation"] = f"urn:uuid:call-{self.calls}"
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
    place = next(s["id"] for s in module["submodels"] if s["idShort"] == "Variables") + "#Measurements.Coordinates.Fill"
    ds = rdflib.Dataset()
    state, vocabulary = ds.graph(rdflib.URIRef(STATE)), ds.graph(rdflib.URIRef(STATE + "/vocabulary"))
    lab = rdflib.Namespace(LAB)
    # What the DMP projects: the shuttle 1 mm from the module's fill point; the vocabulary's tolerance, 5 mm.
    for subject, x, y in ((place, 120.0, 240.0), (shuttle, 121.0, 240.0)):
        state.add((rdflib.URIRef(subject), lab.AbsoluteX, rdflib.Literal(x)))
        state.add((rdflib.URIRef(subject), lab.AbsoluteY, rdflib.Literal(y)))
    vocabulary.add((lab.ProcessingPoint, lab.placeTolerance, rdflib.Literal(5.0)))
    # And the shuttle's queue head, observed: the unit, as the device shows it once the shuttle is occupied.
    state.add((rdflib.URIRef(shuttle), lab.OccupiedBy, rdflib.URIRef(UNIT)))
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
    assert float(state.value(unit, lab.FillWeight)) == 2.02
    assert float(state.value(unit, lab.RimHeight)) == 35.0                 # admitted: a constant of the vial a Call reads
    # Each value has one provenance record, keyed as the DMP keys it: the last write's writer, time and call.
    import hashlib
    prov, rec = store.graph(rdflib.URIRef(STATE + "/provenance")), rdflib.Namespace("https://smartproductionlab.aau.dk/dmp/state#")
    record = rdflib.URIRef("urn:dmp:state:" + hashlib.sha256(f"{UNIT}\n{LAB}ContentVolume".encode()).hexdigest())
    assert prov.value(record, rec.subject) == unit and prov.value(record, rec.property) == lab.ContentVolume
    assert str(prov.value(record, rec.writer)) == WRITER and prov.value(record, rec.source) == rdflib.URIRef("urn:uuid:call-4")
    assert len(list(prov.triples((record, rec.time, None)))) == 1
    # Admission wrote HeldBy with no call; the shuttle's Occupying wrote it again (the same shuttle), so its record is that call's.
    admitted = rdflib.URIRef("urn:dmp:state:" + hashlib.sha256(f"{UNIT}\n{LAB}HeldBy".encode()).hexdigest())
    assert str(prov.value(admitted, rec.writer)) == WRITER and prov.value(admitted, rec.source) == rdflib.URIRef("urn:uuid:call-1")

def test_a_shuttle_away_from_the_place_stops_the_unit(planned, store):
    import rdflib
    t, shuttle, _ = planned
    state = store.graph(rdflib.URIRef(STATE))
    state.set((rdflib.URIRef(shuttle), rdflib.URIRef(LAB + "AbsoluteX"), rdflib.Literal(200.0)))
    run = _Run(store)
    assert not run.tick(t.xml.find("BehaviorTree/Sequence"))
    assert run.log[-1] == ("02 End shown", False)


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
