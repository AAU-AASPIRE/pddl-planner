"""A product's Production Sequence as the planner's ordering (pddl_planner.execution.sequence; D40, 4.13 step 4c)."""
from __future__ import annotations

import copy
from pathlib import Path
import sys

import pytest

from pddl_planner.execution.sequence import Unsupported, apply, by_capability, precedence

ROOT = Path(__file__).resolve().parents[2]
EXAMPLES = ROOT / "aseptic-line" / "cell" / "examples"
LAB = "https://smartproductionlab.aau.dk/semantics/"


@pytest.fixture(scope="module")
def vial() -> dict:
    if not EXAMPLES.exists():
        pytest.skip("aseptic-line is not beside pddl-planner")
    sys.path.insert(0, str(EXAMPLES))
    try:
        import example_line
        return example_line.products()["Vial2mLAAS"]
    finally:
        sys.path.remove(str(EXAMPLES))


def prop(name, value):
    return {"idShort": name, "modelType": "Property", "valueType": "xs:string", "value": value}


def node(node_id, order, kind="step", **inner):
    return {"idShort": node_id, "modelType": "SubmodelElementCollection",
            "value": [prop("NodeId", node_id), prop("Kind", kind), prop("Name", node_id), prop("Order", str(order)),
                      *inner.values()]}


def collection(name, items):
    return {"idShort": name, "modelType": "SubmodelElementCollection", "value": items}


def product(steps) -> dict:
    return {"assetAdministrationShells": [{"idShort": "P", "id": "urn:p"}],
            "submodels": [{"idShort": "ProductionSequence", "id": "urn:p/seq", "submodelElements": [collection("Steps", steps)]}]}


def test_the_vials_steps_run_one_after_another(vial):
    order = precedence(vial)
    assert list(order.steps) == ["Filling", "Stoppering", "Capping", "Inspection"]
    assert order.predecessors("Capping") == ["Stoppering"] and order.predecessors("Filling") == []
    assert ("Filling", "Inspection") in order.before and order.last() == ["Inspection"]
    # Each step requires the capability of its process, by meaning.
    assert order.steps["Filling"].required == (f"{LAB}Filling",)


def test_the_branches_of_a_parallel_node_are_not_ordered_but_join():
    branch = lambda bid, order, *steps: collection(bid, [prop("BranchId", bid), prop("Name", bid), prop("Order", str(order)),  # noqa: E731
                                                         collection("Steps", list(steps))])
    seq = product([node("Wash", 0),
                   node("Both", 1, "parallel", b=collection("Branches", [branch("A", 0, node("Label", 0), node("Print", 1)),
                                                                         branch("B", 1, node("Weigh", 0))])),
                   node("Pack", 2)])
    order = precedence(seq)
    assert set(order.steps) == {"Wash", "Both.A.Label", "Both.A.Print", "Both.B.Weigh", "Pack"}
    assert order.predecessors("Pack") == ["Both.A.Print", "Both.B.Weigh"]
    assert order.predecessors("Both.B.Weigh") == ["Wash"] and order.predecessors("Both.A.Print") == ["Both.A.Label"]
    assert ("Both.A.Label", "Both.B.Weigh") not in order.before and ("Both.B.Weigh", "Both.A.Label") not in order.before
    with pytest.raises(Unsupported, match="conditional"):
        precedence(product([node("Wash", 0), node("Sometimes", 1, "conditional")]))


def test_the_planner_can_only_carry_out_the_steps_in_their_order(vial):
    """Compiled into a Unified Planning problem: each step once per unit, after the one before it; done when the last is."""
    from unified_planning.engines import ValidationResultStatus
    from unified_planning.plans import ActionInstance, SequentialPlan
    from unified_planning.shortcuts import InstantaneousAction, Object, PlanValidator, Problem, UserType

    order = precedence(vial)
    unit = UserType("Unit")
    problem = Problem("vial")
    units = [Object("u1", unit), Object("u2", unit)]
    problem.add_objects(units)
    meanings = {}
    for capability in ("Filling", "Stoppering", "Capping", "Inspection"):
        action = InstantaneousAction(capability.lower(), u=unit)
        meanings[action] = f"{LAB}{capability}"
        problem.add_action(action)
    steps = by_capability(order, meanings.get, [(a, "u") for a in meanings])
    assert {s: [a.name for a, _ in found] for s, found in steps.items()} ==         {"Filling": ["filling"], "Stoppering": ["stoppering"], "Capping": ["capping"], "Inspection": ["inspection"]}
    apply(problem, order, steps, unit, units)
    act = {a.name: a for a in problem.actions}

    def valid(*names_units) -> bool:
        plan = SequentialPlan([ActionInstance(act[n], (u,)) for n, u in names_units])
        with PlanValidator(problem_kind=problem.kind) as validator:
            return validator.validate(problem, plan).status == ValidationResultStatus.VALID
    in_order = [(n, u) for u in units for n in ("filling", "stoppering", "capping", "inspection")]
    assert valid(*in_order)
    # Interleaved over the units is fine; out of order, twice, or a unit left unfinished is not.
    assert valid(*[(n, u) for n in ("filling", "stoppering", "capping", "inspection") for u in units])
    assert not valid(("stoppering", units[0]), *in_order)
    assert not valid(*in_order, ("filling", units[0]))
    assert not valid(*in_order[:-1])
