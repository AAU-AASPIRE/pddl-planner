"""A capability's Skill node as bt-controller runs it, with what the planner resolves of the SkillInvocation
(pddl_planner.execution.skill; D40, 4.13 step 4c)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from conftest import by_id_short, merged
from pddl_planner.execution.skill import parameters, skill, subject

ROOT = Path(__file__).resolve().parents[2]
BT_FIXTURE = ROOT / "bt-controller" / "tests" / "fixtures" / "filling_module.json"
FILLING = "CapabilityDescription/OfferedCapabilities/Filling"
# What bt-controller's test_capability expects of the fixture's Filling SkillInvocation (the hash it pins).
PINNED = "38f6b4ebcff55d62cb6ed6aa7441ae08831ed542742d857be597bd2964f8073a"



def test_the_call_hash_is_the_one_the_controller_computes():
    if not BT_FIXTURE.exists():
        pytest.skip("bt-controller is not beside pddl-planner")
    fixture = json.loads(BT_FIXTURE.read_text(encoding="utf-8"))
    node = skill(fixture, FILLING, [])
    assert node.get("call") == PINNED


def test_filling_is_sent_the_insert_position_for_the_shuttle_holding_the_unit(line):
    from modplan.execution import read
    module = by_id_short(line, "FillingModule")
    capability = next(c for c in read(merged(line)).capabilities if c.path == FILLING)
    shuttle = by_id_short(line, "PlanarShuttle1")["assetAdministrationShells"][0]["id"]
    holder = next(i for i, s in enumerate(capability.subjects) if getattr(s, "stands_for", "").endswith("/types/Shuttle"))
    product = by_id_short(line, "Vial2mL")["assetAdministrationShells"][0]["id"]
    resolved = parameters(capability, line, {holder: shuttle, 1: product})       # the unit's rim as its product states it
    assert resolved == {"InsertPosition": 40.0}
    subjects = [subject(id=module["assetAdministrationShells"][0]["id"]), subject(key="unit"),
                subject(id="https://smartproductionlab.aau.dk/semantics/FillVolume", value=2.0),
                subject(id="https://smartproductionlab.aau.dk/semantics/FillWeight", value=2.0), subject(id=shuttle)]
    node = skill(module, FILLING, subjects, resolved, name="Fill")
    assert node.tag == "Skill" and node.get("name") == "Fill"
    assert json.loads(node.get("parameters")) == {"InsertPosition": 40.0}
    keys = json.loads(node.get("capability"))
    assert keys[0] == {"type": "Submodel", "value": "https://smartproductionlab.aau.dk/aas/FillingModule/submodels/CapabilityDescription"}
    assert [k["value"] for k in keys[1:]] == ["OfferedCapabilities", "Filling"]
    assert json.loads(node.get("subjects"))[1] == {"key": "unit"} and json.loads(node.get("subjects"))[4] == {"id": shuttle}
    # The hash of the example's own SkillInvocation: the one bt-controller pins, its fixture regenerated from the example (f9784f7).
    from pddl_planner.execution.skill import _element, call_hash
    assert node.get("call") == call_hash(_element(module, f"{FILLING}/CapabilityRelations/SkillInvocation")) == PINNED
    # A capability whose SkillInvocation the tree evaluates whole has no parameters.
    assert skill(module, FILLING, subjects).get("parameters") is None
