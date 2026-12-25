"""Pytest configuration: ensure the local unified-planning checkout is on sys.path.

solver.py already does this at import time, but the ROS 2 launch_testing
pytest plugin collects test modules before normal fixtures run, so
test_pr2_sas_placeholder_expansion.py can fail at collection time if
solver.py hasn't been imported yet. This conftest makes the setup order-
independent.
"""

import sys
from pathlib import Path

_PLANNER_ROOT = Path(__file__).resolve().parent.parent
_UP_ROOT = str(_PLANNER_ROOT / "third_party" / "unified-planning")

if _UP_ROOT not in sys.path:
    sys.path.insert(0, _UP_ROOT)

# The package (pddl_planner) from the repository's root, and packml_runtime from station-simulator beside this
# repository (AAU-AASPIRE/<repo>, as the workspace clones them).
for _path in (_PLANNER_ROOT, _PLANNER_ROOT.parent / "station-simulator"):
    if _path.is_dir() and str(_path) not in sys.path:
        sys.path.insert(0, str(_path))


# ── The execution model (pddl_planner.execution) ──────────────────────────────

import json as _json

import pytest as _pytest

EXECUTION_EXAMPLES = _PLANNER_ROOT.parent / "aas-model" / "examples" / "aas"


@_pytest.fixture(scope="session")
def line() -> list[dict]:
    """The AASs of the vertical slice (phase 6): aas-model's filling module and its components, the vial and its batch,
    the planar table, one shuttle, the unloading and the rejecting station (where the unit leaves the line, so the shuttle
    it occupied can be released: plan D45, 4.14 step 4), the nests (the unloading station puts a unit into one, D51 (2))
    and the bin (the rejecting station's, D79 (2)); one environment each."""
    _pytest.importorskip("modplan.execution")
    if not EXECUTION_EXAMPLES.exists():
        _pytest.skip("aas-model is not beside pddl-planner")
    from aas_model.resource_instances.systems.planar_table import planar_table
    from aas_model.resource_instances.transport.planar_shuttle import planar_shuttle_1
    from aas_model.resource_instances.stations.rejecting_station import rejecting_station
    from aas_model.resource_instances.stations.unloading_station import unloading_station
    from aas_model.resource_instances.nests import NESTS, reject_bin
    from aas_model.id_injector import inject_ids
    from modreg import model

    def built(asset):
        inject_ids(asset)
        return model.environment(asset)
    return [*(_json.loads(p.read_text(encoding="utf-8")) for p in sorted(EXECUTION_EXAMPLES.glob("*.json"))),
            built(planar_table()), built(planar_shuttle_1()), built(unloading_station()), built(rejecting_station()),
            *(built(f()) for f in (*NESTS, reject_bin))]


@_pytest.fixture(scope="session")
def whole_line(line) -> list[dict]:
    """The slice, the stations after Filling (plan 4.14 step 6f): stoppering, capping and inspection, and the loading
    station that takes a unit from its nest onto a shuttle (D51 (2))."""
    from aas_model.resource_instances.stations.capping_station import capping_station
    from aas_model.resource_instances.stations.loading_station import loading_station
    from aas_model.resource_instances.stations.inspection_station import inspection_station
    from aas_model.resource_instances.stations.stoppering_station import stoppering_station
    from aas_model.id_injector import inject_ids
    from modreg import model

    def built(asset):
        inject_ids(asset)
        return model.environment(asset)
    return [*line, *(built(f()) for f in (stoppering_station, capping_station, inspection_station, loading_station))]


def by_id_short(envs: list[dict], id_short: str) -> dict:
    return next(e for e in envs if e["assetAdministrationShells"][0]["idShort"] == id_short)


def merged(envs: list[dict]) -> dict:
    """The environments as one, as the reader takes them."""
    return {k: [x for e in envs for x in e.get(k, [])] for k in ("assetAdministrationShells", "submodels", "conceptDescriptions")}
