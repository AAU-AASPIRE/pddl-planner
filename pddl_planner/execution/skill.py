"""A capability's ``Skill`` node of the behaviour tree, as bt-controller runs it (its docs/ARCHITECTURE.md, "Nodes"): the
capability by its ModelReference, its subjects in the order of its SubjectSet, the hash of the SkillInvocation the planner checked, and
the inputs the plan gives (D40, 4.13 step 4c): what the planner resolved of the SkillInvocation and the tree cannot evaluate (Filling's
InsertPosition, the axis's origin less the mount of the shuttle holding the unit, less the unit's rim, plus the station's
insert depth), sent in place of their operands.

    node = skill(module_env, "CapabilityDescription/OfferedCapabilities/Filling", subjects, envs, bound)
    ET.tostring(node)
"""
from __future__ import annotations

import hashlib
import json
from typing import Mapping, Optional, Sequence
import xml.etree.ElementTree as ET


def capability_reference(env: dict, path: str) -> list[dict]:
    """The ModelReference keys of the capability container at ``path`` (``<submodel idShort>/<idShort>/...``) of the AAS ``env``."""
    first, *rest = path.split("/")
    sm = next((s for s in env.get("submodels", []) if s.get("idShort") == first), None)
    if sm is None:
        raise KeyError(f"no submodel {first}")
    keys, node = [{"type": "Submodel", "value": sm["id"]}], sm
    for name in rest:
        held = node.get("submodelElements") or node.get("value") or []
        node = next((c for c in held if isinstance(c, dict) and c.get("idShort") == name), None)
        if node is None:
            raise KeyError(f"no element {name} on {path}")
        keys.append({"type": node["modelType"], "value": name})
    return keys


def _element(env: dict, path: str) -> dict:
    first, *rest = path.split("/")
    node = next(s for s in env.get("submodels", []) if s.get("idShort") == first)
    for name in rest:
        node = next(c for c in (node.get("submodelElements") or node.get("value") or []) if isinstance(c, dict) and c.get("idShort") == name)
    return node


def call_hash(call: dict) -> str:
    """The SHA-256 of the SkillInvocation element's JSON as bt-controller computes it (nlohmann's dump: keys sorted, compact, UTF-8)."""
    text = json.dumps(call, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def subject(*, id: Optional[str] = None, key: Optional[str] = None, value=None, element: Optional[list] = None) -> dict:
    """One of a Skill's subjects: an IRI (``id``) or a blackboard key (``key``, the unit), with what it is bound to: a constant
    from planning (``value``, a requirement's) or an element read once from the AAS (``element``, ModelReference keys)."""
    if (id is None) == (key is None):
        raise ValueError("a subject is an id or a blackboard key")
    found = {"id": id} if id is not None else {"key": key}
    if value is not None:
        found["value"] = value
    if element is not None:
        found["element"] = element
    return found


def parameters(capability, envs: Sequence[dict], bound: Mapping[int, str]) -> dict[str, float]:
    """What the planner resolves of the capability's SkillInvocation for this action (``modplan.execution.resolve.planned``): ``bound``, the
    index of each subject the action binds -> the id of its AAS (the shuttle holding the unit)."""
    from modplan.execution import planned
    return planned(capability, list(envs), dict(bound))


def skill(env: dict, path: str, subjects: Sequence[dict], resolved: Optional[Mapping[str, float]] = None,
          outcome: str = "{outcome}", error: str = "{error}", name: Optional[str] = None) -> ET.Element:
    """The ``Skill`` node of the capability at ``path`` of the AAS ``env``: ``subjects`` in the order of its SubjectSet
    (``subject``), ``resolved`` the inputs the plan gives (``parameters``), none if the tree evaluates every input itself."""
    call = _element(env, f"{path}/CapabilityRelations/SkillInvocation")
    attrib = {"capability": json.dumps(capability_reference(env, path), separators=(",", ":")),
              "subjects": json.dumps(list(subjects), separators=(",", ":")),
              "call": call_hash(call), "outcome": outcome, "error": error}
    if resolved:
        attrib["parameters"] = json.dumps(dict(resolved), separators=(",", ":"))
    if name:
        attrib["name"] = name
    return ET.Element("Skill", attrib)
