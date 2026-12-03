"""The Process AAS's Policy submodel (plan 4.7 "Plan Operation", 4.8 "Start-up"): the unit's behaviour tree as a Blob,
which bt-controller reads (its `AASClient::fetchBehaviourTree`: the Policy submodel by its semanticId, the Blob by the
tree's), with how it was planned: the formalism, the engine, the LossReport, and the effects the tree does not write yet.

    process = attach(process_env, policy(process_id, tree, compiled, "enhsp"))
"""
from __future__ import annotations

import base64

from .problem import Compiled
from .tree import Tree

POLICY = "https://smartproductionlab.aau.dk/submodels/Policy/1/0"
BEHAVIOUR_TREE = "https://www.behaviortree.dev/BehaviourTree"
_ELEMENTS = "https://smartproductionlab.aau.dk/submodels/Policy/"


def _ref(iri: str) -> dict:
    return {"type": "ExternalReference", "keys": [{"type": "GlobalReference", "value": iri}]}


def _property(id_short: str, value: str, semantic: str | None = None) -> dict:
    found = {"modelType": "Property", "idShort": id_short, "valueType": "xs:string", "value": value}
    if semantic:
        found["semanticId"] = _ref(semantic)
    return found


def _english(text: str) -> list[dict]:
    return [{"language": "en", "text": text}]


def policy(process_id: str, tree: Tree, compiled: Compiled, engine: str) -> dict:
    """The Policy submodel of the Process AAS `process_id` (AAS JSON)."""
    losses = [{"modelType": "SubmodelElementCollection",
               "semanticId": _ref(_ELEMENTS + "Loss/1/0"),
               "value": [_property("Construct", l.construct), _property("Treatment", l.treatment),
                         _property("Covered", l.covered), _property("Owner", l.aas), _property("Term", l.path)]}
              for l in compiled.losses]
    unwritten = [_property(None, path) for path in tree.unwritten]
    for item in unwritten:
        item.pop("idShort")
    return {
        "modelType": "Submodel", "id": f"{process_id}/submodels/Policy", "idShort": "Policy", "kind": "Instance",
        "semanticId": _ref(POLICY),
        "description": _english("How a unit of the process is made: the behaviour tree the controller runs, and how it was planned."),
        "submodelElements": [
            _property("Formalism", compiled.formalism, _ELEMENTS + "Formalism/1/0"),
            _property("Engine", engine, _ELEMENTS + "Engine/1/0"),
            {"modelType": "Blob", "idShort": "BehaviourTree", "semanticId": _ref(BEHAVIOUR_TREE),
             "contentType": "application/xml", "value": base64.b64encode(tree.text().encode("utf-8")).decode("ascii"),
             "description": _english("The tree of one unit, BehaviorTree.CPP v4 XML; the unit's IRI is the blackboard's unit.")},
            {"modelType": "SubmodelElementList", "idShort": "LossReport", "semanticId": _ref(_ELEMENTS + "LossReport/1/0"),
             "typeValueListElement": "SubmodelElementCollection", "orderRelevant": True, "value": losses,
             "description": _english("What the formalism relaxed, and how the tree covers it at run time.")},
            {"modelType": "SubmodelElementList", "idShort": "Unwritten", "semanticId": _ref(_ELEMENTS + "Unwritten/1/0"),
             "typeValueListElement": "Property", "valueTypeListElement": "xs:string", "orderRelevant": True, "value": unwritten,
             "description": _english("Effects the tree cannot write yet (a value only the call answers), by their term's path.")},
        ],
    }


def attach(process: dict, submodel: dict) -> dict:
    """`process` (the Process AAS's environment) with `submodel` as its Policy, in place of one it had."""
    shell = process["assetAdministrationShells"][0]
    old = {s["id"] for s in process.get("submodels", []) if s.get("idShort") == "Policy"}
    process = {**process, "submodels": [s for s in process.get("submodels", []) if s["id"] not in old] + [submodel]}
    refs = [r for r in shell.get("submodels", []) if r["keys"][0]["value"] not in old]
    refs.append({"type": "ModelReference", "keys": [{"type": "Submodel", "value": submodel["id"]}]})
    process["assetAdministrationShells"] = [{**shell, "submodels": refs}, *process["assetAdministrationShells"][1:]]
    return process


__all__ = ["BEHAVIOUR_TREE", "POLICY", "attach", "policy"]
