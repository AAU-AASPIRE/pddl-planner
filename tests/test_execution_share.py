"""Which steps of a unit's branches are in the graph once (pddl_planner.execution.share; plan D77 (1)), on orders of their
own: a step is a word, two steps are the same where the words are."""
from __future__ import annotations

from types import SimpleNamespace

from pddl_planner.execution import share as module
from pddl_planner.execution.share import share

FILL = ["Fill", "ToUnload", "Unload", "Release", "ToReject", "Reject", "Release"]
FILLED = [(0, 1, "In"), (1, 2, None), (2, 3, None), (0, 4, "Out"), (4, 5, None), (5, 6, None)]


def test_what_two_branches_end_with_is_kept_once():
    assert share(FILL, FILLED) == {6: 3}


def test_steps_are_shared_backwards_as_far_as_they_are_the_same():
    """A second reason to reject, found after the fill: its Reject and its Release are the first's, its move is not."""
    steps = [*FILL, "FromInspect", "Reject", "Release"]
    order = [(0, 1, "In"), (1, 2, "Passed"), (2, 3, None), (0, 4, "Out"), (4, 5, None), (5, 6, None),
             (1, 7, "Failed"), (7, 8, None), (8, 9, None)]
    assert share(steps, order) == {6: 3, 9: 3, 8: 5}


def test_two_that_may_both_run_are_kept_apart():
    """Two inspections side by side, each rejecting what it fails: a vial may fail both."""
    steps = ["Start", "InspectA", "InspectB", "Reject", "Reject"]
    assert share(steps, [(0, 1, None), (0, 2, None), (1, 3, "Failed"), (2, 4, "Failed")]) == {}
    assert share(["Inspect", "Reject", "Reject"], [(0, 1, "Failed"), (0, 2, "Failed")]) == {}      # on one outcome


def test_two_followed_by_other_steps_or_on_other_outcomes_are_kept_apart():
    assert share(["Fill", "Weigh", "Unload", "Weigh", "Reject"], [(0, 1, "In"), (1, 2, None), (0, 3, "Out"), (3, 4, None)]) == {}
    assert share(["Fill", "Weigh", "Weigh", "Unload"], [(0, 1, "In"), (0, 2, "Out"), (1, 3, "Good"), (2, 3, "Bad")]) == {}


def test_an_outcome_no_order_is_guarded_by_counts_as_a_run():
    """Neither In nor Out: what is beside the guarded step still runs, so it is no branch of it."""
    assert share(["Fill", "Release", "Release"], [(0, 1, "In")]) == {}


def test_releases_in_a_row_follow_the_step_before_them_whatever_order_the_plan_ran_them_in():
    """Else a branch that released the station first and one that released the shuttle first would share neither."""
    from modplan.execution.model import Effect, FixedSubject, Fluent, SubjectRef
    from pddl_planner.execution.export import END, RELEASING, START, _claims
    moved = (Effect("End/Term_00", Fluent("End/Term_00/Term_00", "urn:standsAt", SubjectRef(0)), "assign", SubjectRef(1)),)
    subjects, bound = (FixedSubject("This truck", "urn:truck"), None), {0: "urn:truck", 1: "urn:dock/Variables#Door"}

    def ordered(*meanings):
        steps = [SimpleNamespace(capability=SimpleNamespace(meaning=m, subjects=subjects, start=(), end=moved if m == "Move" else ()),
                                 bound=bound) for m in meanings]
        return {(a[0], b[0]) for a, b in _claims(steps, set()) if (a[1], b[1]) == (END, START)}
    assert ordered("Unloading", RELEASING, RELEASING) == {(0, 1), (0, 2)}
    assert ordered("Filling", "Claim", "Move", RELEASING, RELEASING) == set()     # as soon as the move may start (D68)
    assert ordered(RELEASING, RELEASING) == set()


def test_a_move_is_told_by_its_effect_not_by_a_name():
    from modplan.execution.model import Effect, FixedSubject, Fluent, RuntimeSubject, SubjectRef
    from pddl_planner.execution.export import _moves

    def step(of, to, op="assign"):
        effect = Effect("End/Term_00", Fluent("End/Term_00/Term_00", "urn:any", SubjectRef(of)), op, SubjectRef(to))
        return SimpleNamespace(capability=SimpleNamespace(subjects=subjects, start=(), end=(effect,)), bound=bound)
    subjects = (FixedSubject("This truck", "urn:truck"), RuntimeSubject("A door", "urn:Door"), RuntimeSubject("The load", "urn:Load"))
    bound = {0: "urn:truck", 1: "urn:dock/Variables#Door", 2: "urn:load"}
    assert _moves(step(0, 1))                       # the truck itself is at an element of the dock
    assert not _moves(step(0, 2))                   # it refers to the load, which is no place
    assert not _moves(step(2, 1))                   # the load is at the door: the truck has not moved
    assert not _moves(step(0, 1), {bound[1]: "urn:truck"})       # the door is the truck's own


def test_with_more_runs_than_are_followed_nothing_is_shared(monkeypatch):
    monkeypatch.setattr(module, "LIMIT", 2)
    assert share(FILL, FILLED) == {}
