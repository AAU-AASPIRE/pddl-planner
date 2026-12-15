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
TASK = "https://smartproductionlab.aau.dk/aas/Vial2mLProcessAAS/tasks/00000000-0000-0000-0000-000000000001"  # its task (D50)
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


def _step(t, action: str) -> str:
    """The number of the tree's step for an action (`FillingModuleAAS_Filling`): the planner's order decides it."""
    return next(a.get("name")[:2] for a in t.xml.find("BehaviorTree/Sequence").findall("Step/Sequence")
                if a.get("name")[3:] == action)


def test_one_sequence_per_action_with_the_skill_the_controller_checks(planned):
    from pddl_planner.execution.skill import _element, call_hash
    t, shuttle, line = planned
    pinned = call_hash(_element(by_id_short(line, "FillingModuleAAS"),
                                "CapabilityDescription/OfferedCapabilities/Filling/CapabilityRelations/Call"))
    unit = t.xml.find("BehaviorTree/Sequence")
    assert [c.get("name") for c in unit][0] == "Admit the unit"
    actions = unit.findall("Step/Sequence")
    # each step is one span of the unit's trace (bt-controller's Step, D48): its node, capability and resource
    steps = unit.findall("Step")
    assert len(steps) == len(actions) and all(s.get("node") == a.get("name") for s, a in zip(steps, actions))
    assert sorted(a.get("name")[3:] for a in actions) == sorted([
        "planarTableShuttle1AAS_Occupying", "planarTableShuttle1AAS_MoveToPosition", "FillingModuleAAS_Occupying",
        "FillingModuleAAS_Filling", "planarTableShuttle1AAS_MoveToPosition", "FillingModuleAAS_Releasing", "UnloadingStationAAS_Occupying",
        "UnloadingStationAAS_Unloading", "UnloadingStationAAS_Releasing", "planarTableShuttle1AAS_Releasing"])
    n = _step(t, "FillingModuleAAS_Filling")
    fill = next(a for a in actions if a.get("name").startswith(n))
    names = [nm.get("name") for nm in unit.iter() if nm.get("name")]
    assert len(names) == len(set(names)) and fill.find("Predicate").get("name") == f"{n} Pre"   # BT.CPP keys nodes by name
    assert [c.tag for c in fill] == ["Predicate", "ReactiveSequence", "Switch2"]
    fill_step = next(s for s in steps if s.get("node").startswith(n))
    assert (fill_step.get("capability"), fill_step.get("resource").endswith("FillingModuleAAS")) == ("Filling", True)
    assert fill.find("Predicate").get("check") == "Pre" and fill.find("ReactiveSequence/Predicate").get("check") == "Invariant"
    node = fill.find("ReactiveSequence/Skill")
    # The hash of the Call the planner checked, and where the needle goes: 100 - 30 - 35 + 5 (the rim as the product states it).
    assert node.get("call") == pinned and json.loads(node.get("parameters")) == {"InsertPosition": 40.0}
    subjects = json.loads(node.get("subjects"))
    assert subjects[1] == {"key": "unit"} and subjects[4] == {"id": shuttle}
    assert subjects[2]["id"] == LAB + "FillVolume" and subjects[2]["element"][-2]["value"] == "FillVolume"
    switch = fill.find("Switch2")
    assert (switch.get("case_1"), switch.get("case_2")) == ("InTolerance", "OutOfTolerance")
    # The shuttle's Location is derived: the tree waits for the store to show it, it does not write it.
    move = next(a for a in actions if a.get("name").endswith("_MoveToPosition"))
    assert [c.tag for c in move] == ["Predicate", "ReactiveSequence"]
    assert "placeTolerance" in json.loads(move.find("ReactiveSequence/Skill").get("outcomes"))[""]["awaits"][0]
    assert move.find("ReactiveSequence/Skill") is not None                   # the shuttle is occupied while it moves (D45)
    # The weight the call answers is written by the call itself, with each outcome's End effects (step 7 (c)): a halt
    # after the call is sent cannot lose it. The Switch only follows the plan's outcome.
    assert node.get("results") == f"a{n}_" and t.unwritten == []
    endings = json.loads(node.get("outcomes"))
    assert set(endings) == {"InTolerance", "OutOfTolerance"}
    ending = endings["InTolerance"]
    assert "$out_weight" in ending["update"] and f"out_weight={{a{n}_Weight}}" in ending["bindings"]
    assert f"invocation={{a{n}_invocation}}" in ending["bindings"]
    assert [c.tag for c in switch] == ["AlwaysSuccess", "AlwaysFailure", "AlwaysFailure"]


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

    def tick(self, node) -> bool:
        tag = node.tag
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
            endings = json.loads(node.get("outcomes") or "{}")
            ending = endings.get(self.outcome, endings.get("", {}))
            if ending.get("update"):
                self.store.update(_bind(ending["update"], ending.get("bindings"), self.blackboard))
            for query in ending.get("awaits", []):
                if not self.store.query(_bind(query, ending.get("bindings"), self.blackboard)).askAnswer:
                    self.log.append((node.get("name") + ": End shown", False))
                    return False
            self.blackboard["outcome"] = self.outcome
            return True
        if tag == "AlwaysSuccess":
            return True
        if tag == "AlwaysFailure":
            return False
        raise AssertionError(tag)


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
    for subject, x, y in ((point("FillingModuleAAS", "Fill"), 120.0, 240.0), (shuttle, 121.0, 240.0),
                          (point("UnloadingStationAAS", "Process"), 480.0, 300.0)):
        state.add((rdflib.URIRef(subject), lab.AbsoluteX, rdflib.Literal(x)))
        state.add((rdflib.URIRef(subject), lab.AbsoluteY, rdflib.Literal(y)))
    vocabulary.add((lab.ProcessingPoint, lab.placeTolerance, rdflib.Literal(5.0)))
    # And the shuttle's queue head, observed: the task, as the device shows it once the shuttle is occupied.
    state.add((rdflib.URIRef(shuttle), lab.OccupiedBy, rdflib.URIRef(TASK)))
    # And where each nest is mounted: asserted, the nest's Initial (D51 (2)).
    for env in line:
        for variable in _knowledge_of(env):
            meaning = (variable.get("supplementalSemanticIds") or [{}])[0].get("keys", [{}])[0].get("value")
            initial = next((e for e in variable.get("value", []) if e.get("idShort") == "Initial"), None)
            if meaning == LAB + "MountedAt" and initial is not None:
                state.add((rdflib.URIRef(env["assetAdministrationShells"][0]["id"]), lab.MountedAt,
                           rdflib.URIRef(initial["value"])))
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
    assert state.value(rdflib.URIRef("https://smartproductionlab.aau.dk/aas/FillingModuleAAS"), lab.OccupiedBy) is None
    assert state.value(rdflib.URIRef("https://smartproductionlab.aau.dk/aas/UnloadingStationAAS"), lab.OccupiedBy) is None
    assert state.value(rdflib.URIRef(shuttle), lab.OccupiedBy) is None
    assert state.value(state.value(unit, lab.HeldBy), lab.MountedAt) == rdflib.URIRef(
        "https://smartproductionlab.aau.dk/aas/UnloadingStationAAS")
    assert float(state.value(unit, lab.FillWeight)) == 2.02
    assert float(state.value(unit, lab.RimHeight)) == 35.0                 # admitted: a constant of the vial a Call reads
    # Each value has one provenance record, keyed as the DMP keys it: the last write's writer, time and call.
    import hashlib
    prov, rec = store.graph(rdflib.URIRef(STATE + "/provenance")), rdflib.Namespace("https://smartproductionlab.aau.dk/dmp/state#")
    record = rdflib.URIRef("urn:dmp:state:" + hashlib.sha256(f"{UNIT}\n{LAB}ContentVolume".encode()).hexdigest())
    assert prov.value(record, rec.subject) == unit and prov.value(record, rec.property) == lab.ContentVolume
    calls = [name for name, _ in run.log if name.endswith(" call")]
    filled = calls.index(f"{_step(t, 'FillingModuleAAS_Filling')} FillingModuleAAS_Filling call") + 1
    assert str(prov.value(record, rec.writer)) == WRITER and prov.value(record, rec.source) == rdflib.URIRef(f"urn:uuid:call-{filled}")
    assert len(list(prov.triples((record, rec.time, None)))) == 1

def test_a_shuttle_away_from_the_place_stops_the_unit(planned, store):
    import rdflib
    t, shuttle, _ = planned
    state = store.graph(rdflib.URIRef(STATE))
    state.set((rdflib.URIRef(shuttle), rdflib.URIRef(LAB + "AbsoluteX"), rdflib.Literal(200.0)))
    run = _Run(store, arrives=False)                                        # it does not get to the fill point
    assert not run.tick(t.xml.find("BehaviorTree/Sequence"))
    move = _step(t, 'planarTableShuttle1AAS_MoveToPosition')
    assert run.log[-1] == (f"{move} planarTableShuttle1AAS_MoveToPosition call: End shown", False)


def test_a_claim_the_resource_refuses_for_another_unit_is_made_again(planned, store):
    """Several units run at once, each planned as if alone: the shuttle refuses the claim while another unit has it
    (NotPermitted, open question 24), and the tree waits until it is free and claims it again."""
    t, *_ = planned
    s = _step(t, "planarTableShuttle1AAS_Occupying")
    claim = t.xml.find(f"BehaviorTree/Sequence/Step/Sequence/Sequence[@name='{s} Claim']")
    assert claim is not None and claim.find("RetryUntilSuccessful/Fallback/Sequence/AwaitQuery").get("timeout_ms") == "900000"
    assert "FILTER(?other != $task_served)" in claim.find(".//AwaitQuery").get("query")
    assert (claim.find(".//AwaitQuery").get("phase"), claim.find(".//AwaitQuery").get("check")) == ("cond-wait", "Pre")
    call = f"{s} planarTableShuttle1AAS_Occupying call"
    run = _Run(store, refused={call: ["NotPermitted", "NotPermitted"]})
    assert run.tick(t.xml.find("BehaviorTree/Sequence")), "\n".join(map(str, run.log))
    assert [entry for entry in run.log if entry[0] == call] == [(call, False), (call, False), (call, True)]
    # Only claims wait: the module's OccupiedBy is asserted in this example, so its Occupying is called as it is.
    m = _step(t, "FillingModuleAAS_Occupying")
    assert t.xml.find(f"BehaviorTree/Sequence/Step/Sequence/Sequence[@name='{m} Claim']") is None


def test_a_claim_that_fails_otherwise_fails_the_unit(planned, store):
    t, *_ = planned
    s = _step(t, "planarTableShuttle1AAS_Occupying")
    run = _Run(store, refused={f"{s} planarTableShuttle1AAS_Occupying call": ["NotReady"]})
    assert not run.tick(t.xml.find("BehaviorTree/Sequence"))
    assert run.log[-1] == (f"{s} Claimed", False)
    assert sum(name == f"{s} planarTableShuttle1AAS_Occupying call" for name, _ in run.log) == 1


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
