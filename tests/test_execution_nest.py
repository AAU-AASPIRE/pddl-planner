"""The plan's leaves nested under the product's steps (pddl_planner.execution.nest; plan D52 (2), (3)), on stand-in
steps: each leaf's home, a step's tail after a branch merged, edges lifted to the nodes with their branch's guard, what
lifting orders anew, and what cannot be nested."""
from __future__ import annotations

from dataclasses import dataclass, field
from types import SimpleNamespace

import pytest

LAB = "https://smartproductionlab.aau.dk/semantics/"


@dataclass(frozen=True)
class _Step:
    action: str
    capability: object
    bound: dict = field(default_factory=dict)


def _plan(*leaves):
    """Leaves as (action, meaning, resource, step or None); the compiled problem's actions alike."""
    steps = [_Step(a, SimpleNamespace(meaning=LAB + m, aas=r, path=f"{r}#{a}")) for a, m, r, _ in leaves]
    compiled = SimpleNamespace(actions={a: SimpleNamespace(step=s) for a, _, _, s in leaves})
    return compiled, steps


def _nest(leaves, pairs, nodes=("S",), order=()):
    from pddl_planner.execution.nest import nest
    compiled, steps = _plan(*leaves)
    return nest(compiled, steps, pairs, nodes, order)


CLAIMED = [("occ", "Occupying", "R", None), ("do", "Filling", "R", "S"), ("rel", "Releasing", "R", None)]


def test_a_claim_around_a_steps_leaf_is_the_steps_and_one_before_it_is_not():
    nesting = _nest([("occ0", "Occupying", "R", None), ("rel0", "Releasing", "R", None), *CLAIMED],
                    [(0, 1, None), (1, 2, None), (2, 3, None), (3, 4, None)])
    assert nesting.home == {0: None, 1: None, 2: "S", 3: "S", 4: "S"}
    assert nesting.edges[None] == {(0, 1, None, None), (1, "S", None, None)} and nesting.losses == []


def test_the_same_release_after_each_outcome_is_one_and_the_guard_moves_to_the_steps_exit():
    leaves = [*CLAIMED, ("rel", "Releasing", "R", None), ("next", "Transporting", "T", None),
              ("away", "Transporting", "T", None)]
    pairs = [(0, 1, None), (1, 2, "Good"), (1, 3, "Bad"), (2, 4, None), (3, 5, None)]
    nesting = _nest(leaves, pairs)
    assert nesting.kept == [0, 1, 3, 4, 5]                      # the copy of the first outcome by name (Bad) is kept
    assert nesting.edges["S"] == {(0, 1, None, None), (1, 3, None, None)}
    assert nesting.edges[None] == {("S", 4, "Good", 1), ("S", 5, "Bad", 1)}


def test_different_tails_stay_guarded_inside_the_step_and_carry_their_guard_out():
    leaves = [*CLAIMED, ("other", "Releasing", "R", None), ("next", "Transporting", "T", None),
              ("away", "Transporting", "T", None)]
    leaves[3] = ("rel2", "Releasing", "R", None)
    pairs = [(0, 1, None), (1, 2, "Good"), (1, 3, "Bad"), (2, 4, None), (3, 5, None)]
    nesting = _nest(leaves, pairs)
    assert nesting.kept == [0, 1, 2, 3, 4, 5]
    assert nesting.edges["S"] == {(0, 1, None, None), (1, 2, "Good", 1), (1, 3, "Bad", 1)}
    assert nesting.edges[None] == {("S", 4, "Good", 1), ("S", 5, "Bad", 1)}


def test_a_plans_single_outcome_guards_what_leaves_the_step_after_it():
    leaves = [*CLAIMED, ("next", "Transporting", "T", None)]
    nesting = _nest(leaves, [(0, 1, None), (1, 2, "Good"), (2, 3, None)])
    assert nesting.edges[None] == {("S", 3, "Good", 1)}


def test_what_lifting_orders_anew_is_a_loss():
    """x needs only the step's leaf, not its Releasing: as an edge from the step it waits for both."""
    leaves = [*CLAIMED, ("x", "Transporting", "T", None)]
    nesting = _nest(leaves, [(0, 1, None), (1, 2, None), (1, 3, None)])
    assert nesting.edges[None] == {("S", 3, None, None)}
    assert nesting.losses == [("S", 3, 1)]


def test_two_steps_ordered_both_ways_or_against_the_product_are_refused():
    from pddl_planner.execution.problem import Refused
    leaves = [("a1", "Filling", "R", "A"), ("b1", "Capping", "Q", "B"), ("a2", "Filling", "R", "A")]
    with pytest.raises(Refused, match="both ways"):
        _nest(leaves, [(0, 1, None), (1, 2, None)], nodes=("A", "B"))
    with pytest.raises(Refused, match="B before A"):
        _nest(leaves[:2], [(0, 1, None)], nodes=("A", "B"), order=[("B", "A")])


def test_a_leaf_between_two_of_a_steps_leaves_goes_into_the_step():
    """The shuttle released between Capture and the station's Releasing: in the EntryNode it would order the step both ways."""
    leaves = [*CLAIMED, ("free", "Releasing", "Shuttle", None)]
    nesting = _nest(leaves, [(0, 1, None), (1, 3, None), (3, 2, None)])
    assert nesting.home[3] == "S" and nesting.edges[None] == set()


def test_a_release_after_the_next_steps_leaves_the_step_for_the_entry_node():
    """The filling module released only after the stoppering station was: as Filling's, Filling and Stoppering would be
    ordered both ways."""
    leaves = [("occF", "Occupying", "F", None), ("fill", "Filling", "F", "A"), ("occS", "Occupying", "S", None),
              ("stop", "Stoppering", "S", "B"), ("relS", "Releasing", "S", None), ("relF", "Releasing", "F", None)]
    nesting = _nest(leaves, [(0, 1, None), (1, 2, None), (2, 3, None), (3, 4, None), (4, 5, None)], nodes=("A", "B"))
    assert nesting.home == {0: "A", 1: "A", 2: "B", 3: "B", 4: "B", 5: None}
    assert nesting.edges[None] == {("A", "B", None, None), ("B", 5, None, None)}


def test_a_step_with_leaves_on_different_outcomes_of_an_earlier_branch_is_refused():
    from pddl_planner.execution.problem import Refused
    leaves = [("fill", "Filling", "F", "A"), ("stopA", "Stoppering", "S", "B"), ("stopB", "Stoppering", "S", "B")]
    with pytest.raises(Refused, match="different outcomes"):
        _nest(leaves, [(0, 1, "X"), (0, 2, "Y")], nodes=("A", "B"), order=[("A", "B")])


def test_a_step_no_leaf_carries_out_is_refused():
    from pddl_planner.execution.problem import Refused
    with pytest.raises(Refused, match="Capping"):
        _nest(CLAIMED, [(0, 1, None), (1, 2, None)], nodes=("S", "Capping"))
