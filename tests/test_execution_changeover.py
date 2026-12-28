"""The line changed over between two orders (D85): modules moved from where they stand to where the next order needs them, and
loaded with what it takes, planned with what a person does for it (ChangeoverCapabilities) from the store's state."""
import shutil

import pytest

from conftest import by_id_short, merged

LAB = "https://smartproductionlab.aau.dk/semantics/"
AAS = "https://smartproductionlab.aau.dk/aas/"
TASK_ID = AAS + "Changeover0001"
OPERATOR, LINE = AAS + "Operator1", AAS + "AAUFillingLine"
STOPPERING, CAPPING, FILLING = (AAS + f"{n}Module" for n in ("Stoppering", "Capping", "Filling"))
STOPPER, OTHER, LOT = AAS + "RubberStopper13", AAS + "CrimpCap13", AAS + "RubberStopper13LotA"

pytestmark = pytest.mark.skipif(shutil.which("java") is None, reason="ENHSP needs java")


@pytest.fixture(scope="module")
def changing(line):
    """The line with what a changeover needs besides: the line's AAS (its places), the operator, the other modules."""
    from aas_model.id_injector import inject_ids
    from aas_model.resource_instances import aau_filling_line, capping_module, loading_module, operator_1, stoppering_module
    from modreg import model

    def built(asset):
        inject_ids(asset)
        return model.environment(asset)
    return [*line, *(built(make()) for make in (aau_filling_line, operator_1, stoppering_module, capping_module, loading_module))]


def _at(place: str) -> str:
    from aas_model.resource_template.resources import place_iri
    return place_iri(place)


def _state(**given) -> dict:
    """The store's state: the modules where they stand, loaded with little; ``given``: what is otherwise, by module and property."""
    state = {(OPERATOR, "Available"): True}
    for module, place in ((STOPPERING, "N1"), (CAPPING, "N2"), (FILLING, "W3")):
        state |= {(module, "InstalledAt"): _at(place), (module, "Material"): None, (module, "MaterialAmount"): 0.0,
                  (module, "AmountWanted"): 0.0}
    state |= {(STOPPERING, "Material"): STOPPER, (STOPPERING, "MaterialLot"): LOT, (STOPPERING, "MaterialAmount"): 40.0}
    state |= {(AAS + module, prop): value for (module, prop), value in given.pop("changed", {}).items()}
    return {(s, LAB + p): v for (s, p), v in state.items()}


def _planned(changing, places: dict, holds: dict, changed: dict | None = None):
    from aas_model.id_injector import inject_ids
    from aas_model.task_template import changeover_task
    from modplan.execution import read
    from modreg import model
    from pddl_planner.execution.export import solve_goal_by_goal
    from pddl_planner.execution.problem import cheapest, compile_problem, sets_up, step_of
    task = changeover_task(TASK_ID, "Changeover0001", LINE, places, holds)
    inject_ids(task)
    envs = [*changing, model.environment(task)]
    reading = read(merged(envs))
    state = _state(changed=changed or {})
    state |= {(module, LAB + "AmountWanted"): hold.amount for module, hold in holds.items()}
    compiled = compile_problem(reading, envs, by_id_short(changing, "Vial2mL"), state, batch=TASK_ID,
                               capabilities=sets_up(reading.capabilities))
    plan = solve_goal_by_goal(cheapest(compiled), "enhsp-opt")
    return compiled, [step_of(compiled, a) for a in plan.actions]


def _said(steps) -> list[str]:
    """Each step and what it is done to: ``MountModule StopperingModule Place_W2``."""
    found = []
    for s in steps:
        name = s.capability.path.rsplit("/", 1)[-1]
        named = {subject.name: s.bound[i] for i, subject in enumerate(s.capability.subjects) if i in s.bound}
        about = [v.rsplit("/", 1)[-1].rsplit(".", 1)[-1] for k, v in named.items() if k in ("The module", "What it is loaded with")
                 or (name == "MountModule" and "Place_" in v)]
        found.append(" ".join([name, *about]))
    return found


def test_a_module_moves_by_way_of_the_storage_and_only_to_a_free_place(changing):
    _, steps = _planned(changing, {STOPPERING: "Place_N2", CAPPING: "Place_N1", FILLING: "Place_W3"}, {})
    said = _said(steps)
    assert said[0] == "Occupying" and said[-1] == "Releasing"
    assert sorted(said[1:-1]) == ["DismountModule CappingModule", "DismountModule StopperingModule",
                                  "MountModule CappingModule Place_N1", "MountModule StopperingModule Place_N2"]
    # the place is free before the other comes: two modules change places
    assert said.index("DismountModule CappingModule") < said.index("MountModule StopperingModule Place_N2")
    assert said.index("DismountModule StopperingModule") < said.index("MountModule CappingModule Place_N1")


def test_what_the_order_does_not_need_goes_to_the_storage(changing):
    _, steps = _planned(changing, {STOPPERING: "Storage", CAPPING: "Place_N2", FILLING: "Place_W3"}, {})
    assert _said(steps) == ["Occupying", "DismountModule StopperingModule", "Releasing"]


def test_a_module_is_topped_up_with_the_same_and_emptied_before_another(changing):
    from aas_model.task_template import Hold
    stay = {STOPPERING: "Place_N1", CAPPING: "Place_N2", FILLING: "Place_W3"}
    _, steps = _planned(changing, stay, {STOPPERING: Hold(STOPPER, 132)})
    assert _said(steps) == ["Occupying", "Replenish StopperingModule RubberStopper13", "Releasing"]
    _, steps = _planned(changing, stay, {STOPPERING: Hold(OTHER, 132)})
    assert _said(steps) == ["Occupying", "RemoveMaterial StopperingModule", "Replenish StopperingModule CrimpCap13", "Releasing"]
    # nor may a lot stay that is not to be used, though the material is right
    _, steps = _planned(changing, stay, {STOPPERING: Hold(STOPPER, 132, LOT)})
    assert _said(steps) == ["Occupying", "RemoveMaterial StopperingModule", "Replenish StopperingModule RubberStopper13", "Releasing"]


def test_nothing_is_to_do_where_the_line_is_as_the_order_needs_it(changing):
    from aas_model.task_template import Hold
    _, steps = _planned(changing, {STOPPERING: "Place_N1", CAPPING: "Place_N2"}, {STOPPERING: Hold(STOPPER, 40)})
    assert steps == []


def test_a_module_that_serves_a_task_is_left_alone(changing):
    with pytest.raises(ValueError, match="no plan"):
        _planned(changing, {STOPPERING: "Storage"}, {}, changed={("StopperingModule", "OccupiedBy"): "urn:uuid:another"})


def test_what_the_person_says_is_planned_with_as_what_is_wanted(changing):
    from aas_model.task_template import Hold
    compiled, _ = _planned(changing, {STOPPERING: "Place_N1"}, {STOPPERING: Hold(STOPPER, 132)})
    treated = {(x.path.rsplit("/", 1)[-1], x.treatment) for x in compiled.losses if x.construct == "output"}
    assert treated == {("Term_01", "relaxed"), ("Term_02", "bounded")}             # the lot, the amount


def test_an_orders_unit_is_never_planned_with_what_sets_the_line_up(changing):
    from modplan.execution import read
    from pddl_planner.execution.problem import planned_with, sets_up
    capabilities = read(merged(changing)).capabilities
    names = lambda found: {c.path.rsplit("/", 1)[-1] for c in found}                                 # noqa: E731
    setting = {"MountModule", "DismountModule", "Replenish", "RemoveMaterial", "EmptyNest"}
    assert names(sets_up(capabilities)) == setting | {"Occupying", "Releasing"}
    assert not setting & names(c for c in capabilities if planned_with(c))
