"""The scheduler (execution plan 4.14 step 8) on the slice: a shuttle carries the vial to the filling module and on to the
unloading station, occupying and releasing as leaves (D46), the shuttle released once the station has taken the vial."""
from __future__ import annotations

import pytest

pytest.importorskip("ortools")

from pddl_planner.schedule import (Instance, Leaf, Precedes, Problem, Process, Progress, Role, Span, Unit, solve)

SHUTTLE, FILLER, UNLOADER = "PlanarShuttle", "FillingModule", "UnloadingStation"
CHAIN = [("OccupyShuttle", "shuttle", 100), ("MoveToFiller", "shuttle", 4000), ("OccupyFiller", "filler", 100),
         ("Fill", "filler", 20000), ("ReleaseFiller", "filler", 100), ("MoveToUnloader", "shuttle", 4000),
         ("OccupyUnloader", "unloader", 100), ("ReleaseShuttle", "shuttle", 100), ("Unload", "unloader", 5000),
         ("ReleaseUnloader", "unloader", 100)]
ORDER = [("OccupyShuttle", "MoveToFiller"), ("MoveToFiller", "OccupyFiller"), ("OccupyFiller", "Fill"),
         ("Fill", "ReleaseFiller"), ("ReleaseFiller", "MoveToUnloader"), ("MoveToUnloader", "OccupyUnloader"),
         ("OccupyUnloader", "ReleaseShuttle"), ("OccupyUnloader", "Unload"), ("Unload", "ReleaseUnloader")]
ONE_UNIT = 100 + 4000 + 100 + 20000 + 100 + 4000 + 100 + 5000 + 100


def vial(precedes=(), durations=None, eligible=()) -> Process:
    durations = durations or {}
    return Process(
        "vial",
        roles=(Role("shuttle", SHUTTLE), Role("filler", FILLER, eligible), Role("unloader", UNLOADER)),
        leaves=tuple(Leaf(p, r, d, tuple(durations.get(p, {}).items())) for p, r, d in CHAIN),
        precedes=tuple(Precedes(a, b) for a, b in ORDER) + tuple(precedes),
        spans=(Span("shuttle", "OccupyShuttle", "ReleaseShuttle"), Span("filler", "OccupyFiller", "ReleaseFiller"),
               Span("unloader", "OccupyUnloader", "ReleaseUnloader")),
        assumed=(("Fill", "Filled"),))


def line(shuttles=3, fillers=1, unloaders=1, **available) -> tuple[Instance, ...]:
    found = [Instance(f"shuttle{i}", SHUTTLE) for i in range(1, shuttles + 1)]
    found += [Instance(f"filler{i}", FILLER, available.get(f"filler{i}", 0)) for i in range(1, fillers + 1)]
    found += [Instance(f"unloader{i}", UNLOADER) for i in range(1, unloaders + 1)]
    return tuple(found)


def units(n: int, **kwargs) -> tuple[Unit, ...]:
    return tuple(Unit(f"urn:process/tasks/{i}", "vial", **kwargs) for i in range(1, n + 1))


def at(schedule, task, leaf):
    return next(p for p in schedule.planned if p.task == task and p.leaf == leaf)


def test_one_unit_runs_its_chain_at_once():
    schedule = solve(Problem(line(), (vial(),), units(1)))
    assert schedule.status == "optimal"
    assert schedule.makespan == ONE_UNIT
    assert schedule.n == 1
    task = "urn:process/tasks/1"
    assert schedule.assignments[task]["filler"] == "filler1"
    assert schedule.assignments[task]["shuttle"] in {"shuttle1", "shuttle2", "shuttle3"}
    assert at(schedule, task, "OccupyShuttle").reason == "now"
    assert at(schedule, task, "Fill").reason == "after OccupyFiller"
    assert at(schedule, task, "Fill").instance == "filler1"
    assert schedule.assumed == {"vial": (("Fill", "Filled"),)}


def test_units_take_turns_on_the_one_filler_and_keep_their_own_shuttles():
    schedule = solve(Problem(line(shuttles=3), (vial(),), units(3)))
    assert schedule.solved
    filler = schedule.order["filler1"]
    assert len(filler) == 3
    assert all(a.end <= b.start for a, b in zip(filler, filler[1:]))
    shuttles = {schedule.assignments[t]["shuttle"] for t in schedule.assignments}
    assert len(shuttles) == 3                                   # each waits for the filler on its own shuttle
    assert schedule.n == 3
    second = filler[1]
    assert at(schedule, second.task, "OccupyFiller").reason == f"after {filler[0].task} on filler1"


def test_a_second_filler_shortens_the_batch_the_shuttles_carry():
    one = solve(Problem(line(shuttles=3, fillers=1), (vial(),), units(3)))
    two = solve(Problem(line(shuttles=3, fillers=2), (vial(),), units(3)))
    assert two.makespan < one.makespan
    assert {two.assignments[t]["filler"] for t in two.assignments} == {"filler1", "filler2"}


def test_too_few_shuttles_serialise_the_units():
    schedule = solve(Problem(line(shuttles=1), (vial(),), units(2)))
    assert schedule.solved
    assert schedule.makespan == 2 * ONE_UNIT - 5000            # the second shuttle span starts when the first is released
    assert schedule.n == 2


def test_the_wip_limit_bounds_the_units_in_progress():
    schedule = solve(Problem(line(shuttles=3), (vial(),), units(3), wip=1))
    assert schedule.n == 1
    assert schedule.makespan == 3 * ONE_UNIT


def test_a_faster_instance_is_chosen_and_its_duration_assumed():
    process = vial(durations={"Fill": {"filler2": 10000}})
    schedule = solve(Problem(line(fillers=2), (process,), units(1)))
    task = "urn:process/tasks/1"
    assert schedule.assignments[task]["filler"] == "filler2"
    assert at(schedule, task, "Fill").duration == 10000
    assert schedule.makespan == ONE_UNIT - 10000


def test_eligibility_narrows_the_role():
    schedule = solve(Problem(line(fillers=2), (vial(eligible=("filler2",)),), units(2)))
    assert {a["filler"] for a in schedule.assignments.values()} == {"filler2"}


def test_an_instance_busy_until_later_delays_its_spans():
    schedule = solve(Problem(line(fillers=1, filler1=60000), (vial(),), units(1)))
    task = "urn:process/tasks/1"
    assert at(schedule, task, "OccupyFiller").start == 60000
    assert at(schedule, task, "OccupyFiller").reason == "filler1 available"


def test_a_role_with_no_instance_is_reported_before_solving():
    schedule = solve(Problem(line(unloaders=0), (vial(),), units(1)))
    assert schedule.status == "infeasible"
    assert schedule.conflicts == ("vial: no instance for role unloader (UnloadingStation)",)


def test_a_deadline_that_cannot_hold_is_named():
    schedule = solve(Problem(line(), (vial(),), units(1, deadline=ONE_UNIT - 1)))
    assert schedule.status == "infeasible"
    assert schedule.conflicts == (f"deadline {ONE_UNIT - 1} of urn:process/tasks/1",)


def test_a_timing_limit_holds_or_is_named():
    limit = Precedes("Fill", "Unload", max_delay=4000)           # less than the move and the occupying between them
    schedule = solve(Problem(line(), (vial(precedes=[limit]),), units(1)))
    assert schedule.status == "infeasible"
    assert schedule.conflicts == ("timing limit Fill -> Unload of urn:process/tasks/1",)
    limit = Precedes("Fill", "Unload", max_delay=5000)
    schedule = solve(Problem(line(shuttles=3, unloaders=1), (vial(precedes=[limit]),), units(3)))
    assert schedule.solved
    for task in schedule.assignments:
        assert at(schedule, task, "Unload").start - at(schedule, task, "Fill").end <= 5000


def test_a_due_date_orders_the_units():
    late = Unit("urn:process/tasks/late", "vial")
    urgent = Unit("urn:process/tasks/urgent", "vial", due=ONE_UNIT)
    schedule = solve(Problem(line(), (vial(),), (late, urgent)))
    assert schedule.order["filler1"][0].task == "urn:process/tasks/urgent"


def test_a_rescheduling_keeps_what_ran_and_starts_the_rest_now():
    now = 30000
    ran = (Progress("OccupyShuttle", 0, 100), Progress("MoveToFiller", 100, 4100), Progress("OccupyFiller", 4100, 4200),
           Progress("Fill", 4200))                               # filling still, behind its nominal end
    first = Unit("urn:process/tasks/1", "vial", assigned=(("shuttle", "shuttle2"), ("filler", "filler1")), progress=ran)
    waiting = Unit("urn:process/tasks/2", "vial")
    schedule = solve(Problem(line(), (vial(),), (first, waiting), now=now))
    assert schedule.solved
    assert schedule.assignments["urn:process/tasks/1"]["shuttle"] == "shuttle2"
    assert at(schedule, "urn:process/tasks/1", "Fill").reason == "running"
    assert at(schedule, "urn:process/tasks/1", "Fill").end == now
    assert at(schedule, "urn:process/tasks/1", "MoveToFiller").reason == "ran"
    assert at(schedule, "urn:process/tasks/2", "OccupyShuttle").start >= now
    assert at(schedule, "urn:process/tasks/2", "OccupyFiller").start >= now + 100   # after the first releases it


def test_a_reference_to_nothing_is_refused():
    process = vial(precedes=[Precedes("Fill", "Stopper")])
    schedule = solve(Problem(line(), (process,), units(1)))
    assert schedule.conflicts == ("vial: Precedes names no leaf Stopper",)


def test_the_service_answers_a_problem_in_json():
    import dataclasses
    import json
    import threading
    import urllib.request
    from pddl_planner.schedule.service import problem_from_json, serve

    problem = Problem(line(), (vial(precedes=[Precedes("Fill", "Unload", max_delay=8000)]),), units(2), time_limit=5)
    data = json.loads(json.dumps(dataclasses.asdict(problem)))
    assert problem_from_json(data) == problem
    server = serve("127.0.0.1", 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        request = urllib.request.Request(f"http://127.0.0.1:{server.server_port}/schedule", json.dumps(data).encode(),
                                         {"Content-Type": "application/json"})
        answer = json.loads(urllib.request.urlopen(request, timeout=30).read())
    finally:
        server.shutdown()
    assert answer["status"] == "optimal"
    assert answer["makespan"] == solve(problem).makespan
    assert sorted(h["task"] for h in answer["order"]["filler1"]) == sorted(t.task for t in units(2))
    assert {p["reason"] for p in answer["planned"]} >= {"now", "after OccupyFiller"}
