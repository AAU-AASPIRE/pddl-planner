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
TASK = "https://smartproductionlab.aau.dk/aas/Vial2mLProcess/tasks/00000000-0000-0000-0000-000000000001"  # its task (D50)
pytestmark = pytest.mark.skipif(shutil.which("java") is None, reason="ENHSP needs java")


@pytest.fixture(scope="module")
def planned(line):
    from modplan.execution import read
    from pddl_planner.execution.problem import UNIT_KEY, compile_problem, solve
    from pddl_planner.execution.tree import tree
    reading = read(merged(line))
    product = by_id_short(line, "Vial2mL")
    shuttle = by_id_short(line, "PlanarShuttle1")["assetAdministrationShells"][0]["id"]
    batch = by_id_short(line, "Vial2mLBatch0001")["assetAdministrationShells"][0]["id"]
    compiled = compile_problem(reading, line, product, {(UNIT_KEY, LAB + "HeldBy"): shuttle}, batch=batch)
    return tree(compiled, solve(compiled), line, product, reading), shuttle, line


def _step(t, action: str) -> str:
    """The number of the tree's step for an action (`FillingModule_Filling`): the planner's order decides it."""
    return next(a.get("name")[:2] for a in t.xml.find("BehaviorTree/Sequence").findall("SubTree")
                if a.get("name")[3:] == action)


def test_one_leaf_template_per_action_with_the_skill_the_controller_checks(planned):
    from pddl_planner.execution.skill import _element, call_hash
    t, shuttle, line = planned
    pinned = call_hash(_element(by_id_short(line, "FillingModule"),
                                "CapabilityDescription/OfferedCapabilities/Filling/CapabilityRelations/Call"))
    unit = t.xml.find("BehaviorTree/Sequence")
    assert [c.get("name") for c in unit][0] == "Admit the unit"
    # each step is one of bt-controller's leaf templates (step 7 (c)), its Step a span of the unit's trace (D48)
    actions = unit.findall("SubTree")
    assert all(a.get("_autoremap") == "true" and a.get("node") == a.get("name") for a in actions)
    assert sorted(a.get("name")[3:] for a in actions) == sorted([
        "PlanarShuttle1_Occupying", "PlanarShuttle1_MoveToPosition", "FillingModule_Occupying",
        "FillingModule_Filling", "PlanarShuttle1_MoveToPosition", "FillingModule_Releasing", "UnloadingModule_Occupying",
        "UnloadingModule_Unloading", "UnloadingModule_Releasing", "PlanarShuttle1_Releasing"])
    # every port given, "" where the step has nothing (BT.CPP 4.11.2 applies no empty default under _autoremap)
    ports = {"node", "resource", "role", "bindings", "pre", "start", "start_awaits", "invariant", "post", "capability",
             "subjects", "call", "parameters", "results", "outcomes", "planned"}
    assert all(ports <= set(a.keys()) for a in actions)
    n = _step(t, "FillingModule_Filling")
    fill = next(a for a in actions if a.get("name").startswith(n))
    names = [nm.get("name") for nm in unit.iter() if nm.get("name")]
    assert len(names) == len(set(names))                                    # BT.CPP keys nodes by name
    assert fill.get("ID") == "Leaf" and fill.get("resource").endswith("FillingModule")
    assert fill.get("pre").startswith("ASK") and fill.get("invariant").startswith("ASK")
    # The hash of the Call the planner checked, and where the needle goes: 100 - 30 - 35 + 5 (the rim as the product states it).
    assert fill.get("call") == pinned and json.loads(fill.get("parameters")) == [{"name": "InsertPosition", "value": 40.0}]
    subjects = json.loads(fill.get("subjects"))
    assert subjects[1] == {"key": "unit"} and subjects[4] == {"id": shuttle}
    assert subjects[2]["id"] == LAB + "FillVolume" and subjects[2]["element"][-2]["value"] == "FillVolume"
    assert fill.get("planned") == "InTolerance"
    # The shuttle's Location is derived: the call waits for the store to show it, it does not write it.
    move = next(a for a in actions if a.get("name").endswith("_MoveToPosition"))
    assert "placeTolerance" in json.loads(move.get("outcomes"))[0]["awaits"][0] and move.get("planned") == ""
    # The weight the call answers is written by the call itself, with each outcome's End effects (step 7 (c)): a halt
    # after the call is sent cannot lose it.
    assert fill.get("results") == f"a{n}_" and t.unwritten == []
    endings = {e["outcome"]: e for e in json.loads(fill.get("outcomes"))}
    assert set(endings) == {"InTolerance", "OutOfTolerance"}
    ending = endings["InTolerance"]
    assert "$out_weight" in ending["update"] and f"out_weight={{a{n}_Weight}}" in ending["bindings"]
    assert f"invocation={{a{n}_invocation}}" in ending["bindings"]


def test_the_tree_is_one_bt_controller_accepts(planned):
    """bt-controller's schema (its schema/, kept current by its tests): every node as its XSD has it, and every leaf
    template given each of its ports and no other."""
    from pathlib import Path
    import xml.etree.ElementTree as ET
    schema = Path(__file__).resolve().parents[2] / "bt-controller" / "schema"
    if not schema.exists():
        pytest.skip("bt-controller is not beside pddl-planner")
    etree = pytest.importorskip("lxml.etree")
    t, *_ = planned
    xsd = etree.XMLSchema(etree.parse(str(schema / "tree.xsd")))
    assert xsd.validate(etree.fromstring(t.text().encode()).getroottree()), str(xsd.error_log)
    models = {m.get("ID"): {p.get("name") for p in m.findall("input_port")}
              for m in ET.parse(schema / "templates.xml").getroot().findall("TreeNodesModel/SubTree")}
    leaves = t.xml.findall(".//SubTree")
    assert leaves and {leaf.get("ID") for leaf in leaves} <= set(models)
    for leaf in leaves:
        given = set(leaf.keys()) - {"ID", "name", "_autoremap"}
        assert given == models[leaf.get("ID")], (leaf.get("name"), given ^ models[leaf.get("ID")])


def _script(text: str):
    """A value of BT.CPP's scripting language, as the tree writes them: a quoted string, true or false."""
    text = text.strip()
    return {"true": True, "false": False}.get(text, text.strip("'"))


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
    `outputs`, and where a moved shuttle arrives at its target (unless `arrives` is false: it stays where it is)."""

    def __init__(self, store, outcome="InTolerance", outputs=None, refused=None, arrives=True):
        self.store, self.outcome, self.log, self.arrives = store, outcome, [], arrives
        self.refused = dict(refused or {})          # a Skill's name -> [errors it answers before it succeeds]
        self.outputs = {"Weight": 2.02} if outputs is None else outputs
        self.blackboard = {"unit": UNIT, "task": TASK}
        self.calls = 0

    def leaf(self, node) -> bool:
        return _leaf(self, node)

    def tick(self, node) -> bool:
        tag = node.tag
        if tag == "SubTree":
            return self.leaf(node)
        if tag in ("Sequence", "ReactiveSequence", "Step"):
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
        if tag == "Script":
            key, value = node.get("code").split(":=")
            self.blackboard[key.strip()] = _script(value)
            return True
        if tag == "ScriptCondition":
            key, op, value = re.match(r"(\w+)\s*(==|!=)\s*(.+)", node.get("code")).groups()
            same = self.blackboard.get(key) == _script(value)
            self.log.append((node.get("name"), same == (op == "==")))
            return same == (op == "==")
        if tag == "Sleep":
            return True
        if tag == "Fallback":
            return any(self.tick(c) for c in node)
        if tag == "RetryUntilSuccessful":
            return any(self.tick(node[0]) for _ in range(5))
        if tag == "Skill":
            self.calls += 1
            errors = self.refused.get(node.get("name"))
            if errors:
                self.blackboard["error"] = errors.pop(0)
                self.log.append((node.get("name"), False))
                return False
            if node.get("name").endswith(("Occupying call", "Releasing call")):   # the device shows whom it serves
                import rdflib
                device = rdflib.URIRef(json.loads(node.get("subjects"))[0]["id"])
                served = (device, rdflib.URIRef(LAB + "OccupiedBy"), rdflib.URIRef(TASK))
                state = self.store.graph(rdflib.URIRef(STATE))
                state.add(served) if node.get("name").endswith("Occupying call") else state.remove(served)
            if self.arrives and node.get("name").endswith("MoveToPosition call"):         # the DMP projects where the shuttle now is
                import rdflib
                shuttle, place = (rdflib.URIRef(s["id"]) for s in json.loads(node.get("subjects"))[:2])
                state, lab = self.store.graph(rdflib.URIRef(STATE)), rdflib.Namespace(LAB)
                for axis in (lab.AbsoluteX, lab.AbsoluteY):
                    state.set((shuttle, axis, state.value(place, axis)))
            prefix = node.get("results")
            if prefix:
                self.blackboard.update({prefix + k: v for k, v in self.outputs.items()})
                self.blackboard[prefix + "invocation"] = f"urn:uuid:call-{self.calls}"
            self.log.append((node.get("name"), True))
            # the call writes its outcome's End effects and awaits the observed ones (bt-controller's runCall)
            endings = {e.get("outcome", ""): e for e in json.loads(node.get("outcomes") or "[]")}
            outcome = self.outcome if self.outcome in endings else ""
            ending = endings.get(outcome, {})
            if ending.get("update"):
                self.store.update(_bind(ending["update"], ending.get("bindings"), self.blackboard))
            for query in ending.get("awaits", []):
                if not self.store.query(_bind(query, ending.get("bindings"), self.blackboard)).askAnswer:
                    self.log.append((node.get("name") + ": End shown", False))
                    return False
            self.blackboard["outcome"] = outcome
            return True
        if tag == "AlwaysSuccess":
            return True
        if tag == "AlwaysFailure":
            return False
        raise AssertionError(tag)


def _leaf(run: "_Run", node) -> bool:
    """bt-controller's Leaf and OccupyLeaf templates (src/bt/templates.cpp), as the controller runs them."""
    label, bindings = node.get("name"), node.get("bindings")

    def ask(kind: str, query: str, given: str = bindings) -> bool:
        if not query:
            return True
        holds = bool(run.store.query(_bind(query, given, run.blackboard)).askAnswer)
        run.log.append((f"{label} {kind}", holds))
        return holds

    if not ask("Pre", node.get("pre")):
        return False
    if node.get("start"):
        run.store.update(_bind(node.get("start"), bindings, run.blackboard))
        run.log.append((f"{label} Start", True))
    if not all(ask("Start shown", q) for q in json.loads(node.get("start_awaits") or "[]")):
        return False
    if not ask("Invariant", node.get("invariant")):
        return False
    import xml.etree.ElementTree as ET
    call = ET.Element("Skill", {"name": f"{label} call", **{k: node.get(k) for k in ("subjects", "results", "outcomes")}})
    if node.get("ID") == "OccupyLeaf":
        free = (f"ASK {{ FILTER NOT EXISTS {{ GRAPH <{STATE}> {{ $occupied <{LAB}OccupiedBy> ?other }} "
                f"FILTER(?other != $task) }} }}")
        for _ in range(5):
            run.blackboard["error"] = ""
            if ask("Free of other tasks", free, f"occupied={node.get('occupies')};task={{task}}") and run.tick(call):
                break
            if run.blackboard["error"] != "NotPermitted":
                run.log.append((f"{label} Claimed", False))
                return False
        else:
            return False
    elif not run.tick(call):
        return False
    if run.blackboard.get("outcome", "") != node.get("planned"):
        run.log.append((f"{label} Planned outcome", False))
        return False
    return ask("Post", node.get("post"))


@pytest.fixture
def store(planned):
    rdflib = pytest.importorskip("rdflib")
    _, shuttle, line = planned
    def point(name, coordinate):
        variables = next(s["id"] for s in by_id_short(line, name)["submodels"] if s["idShort"] == "Variables")
        return f"{variables}#Measurements.Coordinates.{coordinate}"
    ds = rdflib.Dataset()
    state, vocabulary = ds.graph(rdflib.URIRef(STATE)), ds.graph(rdflib.URIRef(STATE + "/vocabulary"))
    lab = rdflib.Namespace(LAB)
    # What the DMP projects: the shuttle 1 mm from the module's fill point, the unloading station's processing point
    # (its robot takes the unit there; a move puts the shuttle at it, ``_Run``); the vocabulary's tolerance, 5 mm.
    for subject, x, y in ((point("FillingModule", "Fill"), 120.0, 240.0), (shuttle, 121.0, 240.0),
                          (point("UnloadingModule", "Process"), 480.0, 300.0)):
        state.add((rdflib.URIRef(subject), lab.AbsoluteX, rdflib.Literal(x)))
        state.add((rdflib.URIRef(subject), lab.AbsoluteY, rdflib.Literal(y)))
    vocabulary.add((lab.ProcessingPoint, lab.placeTolerance, rdflib.Literal(5.0)))
    # And the shuttle's queue head, observed: the task, as the device shows it once the shuttle is occupied.
    state.add((rdflib.URIRef(shuttle), lab.OccupiedBy, rdflib.URIRef(TASK)))
    # And every device ready and in Production, as each reports it (D64).
    for env in line:
        if any((v.get("supplementalSemanticIds") or [{}])[0].get("keys", [{}])[0].get("value") == LAB + "PackMLState"
               for v in _knowledge_of(env)):
            device = rdflib.URIRef(env["assetAdministrationShells"][0]["id"])
            state.add((device, lab.PackMLState, lab.PackMLExecute))
            state.add((device, lab.UnitMode, lab.ProductionMode))
    # And where each nest is mounted, what it is for and what it holds: asserted, the nest's Initials (D51 (2), D57).
    asserted = {LAB + name: lab[name] for name in ("MountedAt", "NestPurpose", "Material")}
    for env in line:
        for variable in _knowledge_of(env):
            meaning = (variable.get("supplementalSemanticIds") or [{}])[0].get("keys", [{}])[0].get("value")
            initial = next((e for e in variable.get("value", []) if e.get("idShort") == "Initial"), None)
            if meaning in asserted and initial is not None:
                state.add((rdflib.URIRef(env["assetAdministrationShells"][0]["id"]), asserted[meaning],
                           rdflib.URIRef(initial["value"])))
            elif meaning == LAB + "Occupancy" and initial is not None:     # a carrier's, kept by effects (D64)
                state.add((rdflib.URIRef(env["assetAdministrationShells"][0]["id"]), lab.Occupancy,
                           rdflib.Literal(float(initial["value"]))))
    return ds


def _knowledge_of(env: dict) -> list:
    variables = next((s for s in env.get("submodels", []) if s.get("idShort") == "Variables"), {})
    knowledge = next((e for e in variables.get("submodelElements") or [] if e.get("idShort") == "Knowledge"), {})
    return knowledge.get("value") or []


def test_the_tree_runs_on_the_store_and_reaches_the_goal(planned, store):
    import rdflib
    t, shuttle, _ = planned
    run = _Run(store)
    assert run.tick(t.xml.find("BehaviorTree/Sequence")), "\n".join(map(str, run.log))
    unit, lab = rdflib.URIRef(UNIT), rdflib.Namespace(LAB)
    state = store.graph(rdflib.URIRef(STATE))
    assert float(state.value(unit, lab.ContentVolume)) == 2.0
    assert state.value(unit, lab.Weighed).toPython() is True
    assert state.value(unit, lab.FillResult) == lab.InTolerance
    assert state.value(rdflib.URIRef(TASK), lab.Serves) == unit           # admitted: the task that makes it (D50)
    # And it released what it occupied: neither the module, the unloading station nor the shuttle serves it any more,
    # and the unit has left the line: in a nest at the unloading station (D51 (2); the batch's hand-written goal does not
    # say which, the goal generated with the order's places would).
    assert state.value(rdflib.URIRef("https://smartproductionlab.aau.dk/aas/FillingModule"), lab.OccupiedBy) is None
    assert state.value(rdflib.URIRef("https://smartproductionlab.aau.dk/aas/UnloadingModule"), lab.OccupiedBy) is None
    assert state.value(rdflib.URIRef(shuttle), lab.OccupiedBy) is None
    assert state.value(state.value(unit, lab.HeldBy), lab.MountedAt) == rdflib.URIRef(
        "https://smartproductionlab.aau.dk/aas/UnloadingModule")
    assert float(state.value(unit, lab.FillWeight)) == 2.02
    assert float(state.value(unit, lab.RimHeight)) == 35.0                 # admitted: a constant of the vial a Call reads
    # Each value has one provenance record, keyed as the DMP keys it: the last write's writer, time and call.
    import hashlib
    prov, rec = store.graph(rdflib.URIRef(STATE + "/provenance")), rdflib.Namespace("https://smartproductionlab.aau.dk/dmp/state#")
    record = rdflib.URIRef("urn:dmp:state:" + hashlib.sha256(f"{UNIT}\n{LAB}ContentVolume".encode()).hexdigest())
    assert prov.value(record, rec.subject) == unit and prov.value(record, rec.property) == lab.ContentVolume
    calls = [name for name, _ in run.log if name.endswith(" call")]
    filled = calls.index(f"{_step(t, 'FillingModule_Filling')} FillingModule_Filling call") + 1
    assert str(prov.value(record, rec.writer)) == WRITER and prov.value(record, rec.source) == rdflib.URIRef(f"urn:uuid:call-{filled}")
    assert len(list(prov.triples((record, rec.time, None)))) == 1

def test_a_shuttle_away_from_the_place_stops_the_unit(planned, store):
    import rdflib
    t, shuttle, _ = planned
    state = store.graph(rdflib.URIRef(STATE))
    state.set((rdflib.URIRef(shuttle), rdflib.URIRef(LAB + "AbsoluteX"), rdflib.Literal(200.0)))
    run = _Run(store, arrives=False)                                        # it does not get to the fill point
    assert not run.tick(t.xml.find("BehaviorTree/Sequence"))
    move = _step(t, 'PlanarShuttle1_MoveToPosition')
    assert run.log[-1] == (f"{move} PlanarShuttle1_MoveToPosition call: End shown", False)


def test_a_claim_the_resource_refuses_for_another_unit_is_made_again(planned, store):
    """Several units run at once, each planned as if alone: the shuttle refuses the claim while another unit has it
    (NotPermitted, open question 24), and the tree waits until it is free and claims it again (OccupyLeaf)."""
    t, shuttle, _ = planned
    s = _step(t, "PlanarShuttle1_Occupying")
    claim = t.xml.find(f"BehaviorTree/Sequence/SubTree[@name='{s} PlanarShuttle1_Occupying']")
    assert (claim.get("ID"), claim.get("occupies"), claim.get("wait_ms")) == ("OccupyLeaf", shuttle, "900000")
    call = f"{s} PlanarShuttle1_Occupying call"
    run = _Run(store, refused={call: ["NotPermitted", "NotPermitted"]})
    assert run.tick(t.xml.find("BehaviorTree/Sequence")), "\n".join(map(str, run.log))
    assert [entry for entry in run.log if entry[0] == call] == [(call, False), (call, False), (call, True)]
    # Only claims wait: the module's OccupiedBy is asserted in this example, so its Occupying is called as it is.
    m = _step(t, "FillingModule_Occupying")
    assert t.xml.find(f"BehaviorTree/Sequence/SubTree[@name='{m} FillingModule_Occupying']").get("ID") == "Leaf"


def test_a_claim_that_fails_otherwise_fails_the_unit(planned, store):
    t, *_ = planned
    s = _step(t, "PlanarShuttle1_Occupying")
    run = _Run(store, refused={f"{s} PlanarShuttle1_Occupying call": ["NotReady"]})
    assert not run.tick(t.xml.find("BehaviorTree/Sequence"))
    assert run.log[-1] == (f"{s} PlanarShuttle1_Occupying Claimed", False)
    assert sum(name == f"{s} PlanarShuttle1_Occupying call" for name, _ in run.log) == 1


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
    batch = by_id_short(line, "Vial2mLBatch0001")["assetAdministrationShells"][0]["id"]
    compiled = compile_problem(read(merged(line)), line, by_id_short(line, "Vial2mL"),
                               {(UNIT_KEY, LAB + "HeldBy"): shuttle}, batch=batch)
    process_id = "https://smartproductionlab.aau.dk/aas/Vial2mLProcess"
    stale = {"modelType": "Submodel", "id": process_id + "/submodels/OldPolicy", "idShort": "Policy"}
    process = {"assetAdministrationShells": [{"modelType": "AssetAdministrationShell", "id": process_id, "idShort": "Vial2mLProcess",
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
