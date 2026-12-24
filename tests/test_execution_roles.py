"""The roles experiment of D47 (execution plan 4.14 step 6c): the slice planned on roles instead of instances, with no
snapshot of the store. The line's instances are copied and renamed to roles (the shuttle the unit is admitted on, a spare
shuttle, the filling module, the unloading station), since the type AASs cannot be planned on yet (no filling-module
type offers Filling). What it shows: the same plan as on instances, the spare role unused, occupancy spans that overlap
at the hand-overs, and a role named as a subject outside its own span, so a role is one object with spans, not a span."""
from __future__ import annotations

import json
import shutil

import pytest

from conftest import by_id_short, merged

LAB = "https://smartproductionlab.aau.dk/semantics/"
AAS = "https://smartproductionlab.aau.dk/aas/"
ROLES = {"PlanarShuttle1": "role/ShuttleA", "FillingModule": "role/FillingModule",
         "UnloadingModule": "role/UnloadingModule"}
pytestmark = pytest.mark.skipif(shutil.which("java") is None, reason="ENHSP needs java")


@pytest.fixture(scope="module")
def planned(line):
    from modplan.execution import read
    from pddl_planner.execution.export import deorder, solve_plan
    from pddl_planner.execution.problem import UNIT_KEY, compile_problem
    text = json.dumps(line)
    for instance, role in ROLES.items():
        text = text.replace(AAS + instance, AAS + role)
    envs = json.loads(text)
    spare = json.loads(json.dumps(by_id_short(envs, "PlanarShuttle1")).replace(AAS + "role/ShuttleA", AAS + "role/ShuttleB"))
    spare["assetAdministrationShells"][0]["idShort"] = "ShuttleB"
    envs.append(spare)
    batch = by_id_short(envs, "Vial2mLBatch0001")["assetAdministrationShells"][0]["id"]
    compiled = compile_problem(read(merged(envs)), envs, by_id_short(envs, "Vial2mL"),
                               {(UNIT_KEY, LAB + "HeldBy"): AAS + "role/ShuttleA"}, batch=batch)
    return deorder(compiled, solve_plan(compiled))


def role(aas: str) -> str:
    return aas.rsplit("/", 1)[-1]


def spans(steps) -> dict:
    """Each role's occupancy span: the index of its Occupying and of its Releasing."""
    found, open_ = {}, {}
    for i, s in enumerate(steps):
        if s.capability.meaning == LAB + "Occupying":
            open_[role(s.capability.aas)] = i
        elif s.capability.meaning == LAB + "Releasing":
            found[role(s.capability.aas)] = (open_.pop(role(s.capability.aas)), i)
    assert not open_
    return found


def test_the_roles_plan_is_the_instances_plan_and_leaves_the_spare_unused(planned):
    steps, _ = planned
    assert [(role(s.capability.aas), s.capability.path.rsplit("/", 1)[-1]) for s in steps if s.capability.meaning not in
            (LAB + "Occupying", LAB + "Releasing")] == [
        ("ShuttleA", "MoveToPosition"), ("ShuttleA", "Landing"), ("FillingModule", "Filling"), ("ShuttleA", "Levitating"),
        ("ShuttleA", "MoveToPosition"),
        ("UnloadingModule", "Unloading")]
    used = {role(s.capability.aas) for s in steps} | {role(str(v)) for s in steps for v in s.bound.values()}
    assert "ShuttleB" not in used


def test_occupancy_spans_overlap_at_the_hand_overs(planned):
    steps, before = planned
    found = spans(steps)
    assert set(found) == {"ShuttleA", "FillingModule", "UnloadingModule"}
    occupy = {r: steps[a] for r, (a, _) in found.items()}
    release = {r: b for r, (_, b) in found.items()}
    # the station is occupied (and takes the vial) before the shuttle is released: the two spans overlap
    station = found["UnloadingModule"][0]
    assert (station, release["ShuttleA"]) in before and occupy["ShuttleA"] is not None


def test_a_role_is_named_as_a_subject_outside_its_own_span(planned):
    """The module's Occupying names the delivering shuttle; the scheduler must give both the same instance, so the role
    is one assignment variable, not one per span."""
    steps, before = planned
    a, b = spans(steps)["ShuttleA"]
    inside = lambda i: (a, i) in before and (i, b) in before                 # by the plan's order, not its sequence
    outside = [i for i, s in enumerate(steps) if i not in (a, b) and not inside(i)
               and AAS + "role/ShuttleA" in map(str, s.bound.values()) and role(s.capability.aas) != "ShuttleA"]
    assert outside, "every step naming ShuttleA lies inside its span"
