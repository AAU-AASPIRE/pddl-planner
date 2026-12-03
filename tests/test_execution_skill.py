"""A capability's Skill node as bt-controller runs it, with what the planner resolves of the Call
(pddl_planner.execution.skill; D40, 4.13 step 4c)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from pddl_planner.execution.skill import parameters, skill, subject

ROOT = Path(__file__).resolve().parents[2]
EXAMPLES = ROOT / "aas-model" / "examples" / "aas"
BT_FIXTURE = ROOT / "bt-controller" / "tests" / "fixtures" / "filling_module.json"
FILLING = "CapabilityDescription/OfferedCapabilities/Filling"
# What bt-controller's test_capability expects of the fixture's Filling Call (the hash it pins).
PINNED = "041502ba4149202d93eb69c944cec6633749d08ff002efd8ecd6785c9fc4d75a"


@pytest.fixture(scope="module")
def line() -> list[dict]:
    pytest.importorskip("modplan.execution")
    if not EXAMPLES.exists():
        pytest.skip("aas-model is not beside pddl-planner")
    from aas_model.resource_instances.systems.planar_table import planar_table
    from aas_model.resource_instances.transport.planar_shuttle import planar_shuttle_1
    from aas_model.id_injector import inject_ids
    from modreg import model

    def built(asset):
        inject_ids(asset)
        return model.environment(asset)
    return [*(json.loads(p.read_text(encoding="utf-8")) for p in sorted(EXAMPLES.glob("*.json"))),
            built(planar_table()), built(planar_shuttle_1())]


def by_id_short(envs, id_short):
    return next(e for e in envs if e["assetAdministrationShells"][0]["idShort"] == id_short)


def test_the_call_hash_is_the_one_the_controller_computes():
    if not BT_FIXTURE.exists():
        pytest.skip("bt-controller is not beside pddl-planner")
    fixture = json.loads(BT_FIXTURE.read_text(encoding="utf-8"))
    node = skill(fixture, FILLING, [])
    assert node.get("call") == PINNED


def test_filling_is_sent_the_nest_position_of_the_shuttle_holding_the_unit(line):
    from modplan.execution import read
    module = by_id_short(line, "FillingModuleAAS")
    merged = {k: [x for e in line for x in e.get(k, [])] for k in ("assetAdministrationShells", "submodels", "conceptDescriptions")}
    capability = next(c for c in read(merged).capabilities if c.path == FILLING)
    shuttle = by_id_short(line, "planarTableShuttle1AAS")["assetAdministrationShells"][0]["id"]
    holder = next(i for i, s in enumerate(capability.subjects) if getattr(s, "stands_for", "").endswith("/types/Shuttle"))
    resolved = parameters(capability, line, {holder: shuttle})
    assert resolved == {"NestPosition": 70.0}
    subjects = [subject(id=module["assetAdministrationShells"][0]["id"]), subject(key="unit"),
                subject(id="https://smartproductionlab.aau.dk/semantics/FillVolume", value=2.0),
                subject(id="https://smartproductionlab.aau.dk/semantics/FillWeight", value=2.0), subject(id=shuttle)]
    node = skill(module, FILLING, subjects, resolved, name="Fill")
    assert node.tag == "Skill" and node.get("name") == "Fill"
    assert json.loads(node.get("parameters")) == {"NestPosition": 70.0}
    keys = json.loads(node.get("capability"))
    assert keys[0] == {"type": "Submodel", "value": "https://smartproductionlab.aau.dk/aas/FillingModuleAAS/submodels/CapabilityDescription"}
    assert [k["value"] for k in keys[1:]] == ["OfferedCapabilities", "Filling"]
    assert json.loads(node.get("subjects"))[1] == {"key": "unit"} and json.loads(node.get("subjects"))[4] == {"id": shuttle}
    # The example's Call is the one bt-controller's fixture holds: the tree pins the same hash.
    assert node.get("call") == PINNED
    # A capability whose Call the tree evaluates whole has no parameters.
    assert skill(module, FILLING, subjects).get("parameters") is None
