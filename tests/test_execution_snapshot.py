"""The problem's initial state from the state store (pddl_planner.execution.snapshot): the store's values, and each
carrier's derived Location; the plan follows where the shuttle is."""
from __future__ import annotations

import shutil

import pytest

from conftest import by_id_short, merged

LAB = "https://smartproductionlab.aau.dk/semantics/"
STATE = "https://smartproductionlab.aau.dk/state"


@pytest.fixture
def store(line):
    rdflib = pytest.importorskip("rdflib")
    ds = rdflib.Dataset()
    ds.graph(rdflib.URIRef(STATE + "/vocabulary")).add(
        (rdflib.URIRef(LAB + "ProcessingPoint"), rdflib.URIRef(LAB + "placeTolerance"), rdflib.Literal(5.0)))
    return ds


def _select(ds):
    def select(query):
        return [{str(k): ({"type": "uri", "value": str(v)} if hasattr(v, "n3") and v.__class__.__name__ == "URIRef"
                          else {"type": "literal", "value": str(v), **({"datatype": str(v.datatype)} if v.datatype else {})})
                 for k, v in row.asdict().items()} for row in ds.query(query)]
    return select


def _at(ds, subject, x, y):
    import rdflib
    g = ds.graph(rdflib.URIRef(STATE))
    g.set((rdflib.URIRef(subject), rdflib.URIRef(LAB + "AbsoluteX"), rdflib.Literal(x)))
    g.set((rdflib.URIRef(subject), rdflib.URIRef(LAB + "AbsoluteY"), rdflib.Literal(y)))


def _ids(line):
    shuttle = by_id_short(line, "planarTableShuttle1AAS")["assetAdministrationShells"][0]["id"]
    module = by_id_short(line, "FillingModuleAAS")
    place = next(s["id"] for s in module["submodels"] if s["idShort"] == "Variables") + "#Measurements.Coordinates.Fill"
    return shuttle, place


def test_the_shuttle_within_the_tolerance_is_at_the_place(line, store):
    import rdflib
    from pddl_planner.execution.snapshot import snapshot
    shuttle, place = _ids(line)
    _at(store, place, 120.0, 240.0)
    _at(store, shuttle, 123.0, 240.0)
    store.graph(rdflib.URIRef(STATE)).add((rdflib.URIRef(shuttle), rdflib.URIRef(LAB + "OccupiedBy"), rdflib.URIRef("urn:uuid:x")))
    found = snapshot(_select(store), line)
    assert found[(shuttle, LAB + "Location")] == place
    assert found[(shuttle, LAB + "AbsoluteX")] == 123.0 and found[(shuttle, LAB + "OccupiedBy")] == "urn:uuid:x"
    assert (place, LAB + "Location") not in found
    _at(store, shuttle, 130.0, 240.0)                   # 10 mm away: Location unknown
    assert (shuttle, LAB + "Location") not in snapshot(_select(store), line)


@pytest.mark.skipif(shutil.which("java") is None, reason="ENHSP needs java")
def test_the_plan_starts_from_where_the_store_says_the_shuttle_is(line, store):
    from modplan.execution import read
    from pddl_planner.execution.problem import UNIT_KEY, compile_problem, solve
    from pddl_planner.execution.snapshot import snapshot
    shuttle, place = _ids(line)
    reading, product = read(merged(line)), by_id_short(line, "Vial2mLAAS")
    batch = by_id_short(line, "Vial2mLBatch0001AAS")["assetAdministrationShells"][0]["id"]
    entry = {(UNIT_KEY, LAB + "HeldBy"): shuttle}

    def plan():
        initial = snapshot(_select(store), line, entry)
        return [s.capability.path.split("/")[-1] for s in solve(compile_problem(reading, line, product, initial, batch=batch))]
    _at(store, place, 120.0, 240.0)
    _at(store, shuttle, 400.0, 240.0)
    assert plan() == ["Occupying", "MoveToPosition", "Occupying", "Filling", "Releasing", "Releasing"]
    _at(store, shuttle, 121.0, 240.0)
    assert plan() == ["Occupying", "Filling", "Releasing"]                # no move, so the shuttle serves no one
