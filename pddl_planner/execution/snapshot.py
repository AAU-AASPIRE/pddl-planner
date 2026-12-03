"""The initial state of the line's problem from the state store (plan 4.7 "Input": the store as one snapshot).

One SELECT reads the current state graph; values come back as the problem takes them (an IRI as its text, a number, a
boolean). Location is derived, never stored (4.1): the snapshot computes it as the store's queries do, the place whose
projected position (`lab:AbsoluteX`, `lab:AbsoluteY`) is nearest the carrier's within its kind's `lab:placeTolerance`
(the vocabulary graph). A place is a coordinate of the line's AASs whose supplemental semanticId is a kind with a
tolerance; anything else with a position is a carrier.

The unit is not in the store before it is admitted: what the plan assumes of it (the shuttle it is loaded on) is given
beside the snapshot, as the unit's entry to the line.

    initial = snapshot(http_select("http://localhost:7878/query"), envs)
"""
from __future__ import annotations

import json
import math
import urllib.parse
import urllib.request
from typing import Callable, Iterable, Optional

from aas_model.constants import LAB
from modplan.execution import element_identity

from .tree import STATE, VOCABULARY

XSD = "http://www.w3.org/2001/XMLSchema#"
Select = Callable[[str], list[dict]]                    # a query -> rows of SPARQL JSON terms by variable


def http_select(endpoint: str, timeout: float = 10.0) -> Select:
    """A SELECT over SPARQL 1.1 Protocol (Oxigraph's `/query`)."""
    def select(query: str) -> list[dict]:
        request = urllib.request.Request(endpoint, data=urllib.parse.urlencode({"query": query}).encode(),
                                         headers={"Accept": "application/sparql-results+json",
                                                  "Content-Type": "application/x-www-form-urlencoded"})
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read())["results"]["bindings"]
    return select


def value(term: dict):
    """A SPARQL JSON term as the problem takes it."""
    if term["type"] == "uri":
        return term["value"]
    datatype = term.get("datatype", "")
    if datatype == XSD + "boolean":
        return term["value"] == "true"
    if datatype in (XSD + "double", XSD + "decimal", XSD + "float", XSD + "integer", XSD + "int", XSD + "long"):
        return float(term["value"])
    return term["value"]


def places(envs: Iterable[dict], kinds: Iterable[str]) -> dict[str, str]:
    """The places of the line: `<submodel id>#<idShortPath>` (as the DMP names them) of every element whose
    supplemental semanticId is one of `kinds` -> that kind."""
    kinds, found = set(kinds), {}

    def walk(elements, parts, sm, listed=False):
        for i, e in enumerate(elements or []):
            if not isinstance(e, dict) or not (listed or "idShort" in e):
                continue
            here = [*parts, str(i) if listed else e["idShort"]]
            for r in e.get("supplementalSemanticIds") or []:
                for k in r.get("keys", []):
                    if k["value"] in kinds:
                        found[element_identity(sm, here)] = k["value"]
            if isinstance(e.get("value"), list):
                walk(e["value"], here, sm, e.get("modelType") == "SubmodelElementList")
    for env in envs:
        for sm in env.get("submodels", []):
            walk(sm.get("submodelElements"), [], sm["id"])
    return found


def snapshot(select: Select, envs: Iterable[dict], unit: Optional[dict] = None) -> dict[tuple[str, str], object]:
    """The state store's current state as the problem's initial values, (subject, property) -> value, with each
    carrier's derived Location; `unit` adds what the plan assumes of the unit ((`{unit}`, property) -> value)."""
    found: dict[tuple[str, str], object] = {}
    for row in select(f"SELECT ?s ?p ?o WHERE {{ GRAPH <{STATE}> {{ ?s ?p ?o }} }}"):
        found[(row["s"]["value"], row["p"]["value"])] = value(row["o"])
    tolerances = {row["kind"]["value"]: float(row["t"]["value"]) for row in select(
        f"SELECT ?kind ?t WHERE {{ GRAPH <{VOCABULARY}> {{ ?kind <{LAB}placeTolerance> ?t }} }}")}
    where = places(envs, tolerances)
    position = {s: (found[(s, LAB + "AbsoluteX")], found[(s, LAB + "AbsoluteY")])
                for (s, p) in list(found) if p == LAB + "AbsoluteX" and (s, LAB + "AbsoluteY") in found}
    for carrier, (x, y) in position.items():
        if carrier in where:
            continue
        near = [(math.hypot(x - px, y - py), place) for place, (px, py) in position.items()
                if place in where and math.hypot(x - px, y - py) <= tolerances[where[place]]]
        if near:
            found[(carrier, LAB + "Location")] = min(near)[1]
    found.update(unit or {})
    return found


__all__ = ["http_select", "places", "snapshot", "value"]
