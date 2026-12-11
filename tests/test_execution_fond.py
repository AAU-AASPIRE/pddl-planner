"""The FOND formalism of the problem (D47, plan 4.14 step 6d): Filling's OneOf as a nondeterministic effect, numbers as
finite domains, the goal (the unit good, or rejected) as goal actions, solved by PR2. An underfilled unit is topped up
once, one out of tolerance rejected at the unloading station: a strong policy; without them, none. Also the determinised
formalism with two OneOfs: each its own first outcome."""
from __future__ import annotations

import dataclasses
import os

import pytest

from conftest import by_id_short, merged

LAB = "https://smartproductionlab.aau.dk/semantics/"


def _pr2_built() -> bool:
    try:
        import unified_planning.engines.up_pr2.engine as engine
    except ImportError:
        return False
    root = os.environ.get("PR2_ROOT") or os.path.join(os.path.dirname(engine.__file__), "pr2")
    return os.path.isfile(os.path.join(root, "builds", "release64", "bin", "downward"))


needs_pr2 = pytest.mark.skipif(not _pr2_built(), reason="PR2 is not built")


@pytest.fixture(scope="module")
def setting(line):
    from modplan.execution import read
    from pddl_planner.execution.problem import UNIT_KEY
    shuttle = by_id_short(line, "planarTableShuttle1AAS")["assetAdministrationShells"][0]["id"]
    batch = by_id_short(line, "Vial2mLBatch0001AAS")["assetAdministrationShells"][0]["id"]
    return read(merged(line)), line, by_id_short(line, "Vial2mLAAS"), {(UNIT_KEY, LAB + "HeldBy"): shuttle}, batch


def compile_(setting, formalism, extra=(), replace=None):
    from pddl_planner.execution.problem import compile_problem, planned_with
    reading, line, product, initial, batch = setting
    capabilities = [replace(c) if replace else c for c in reading.capabilities if planned_with(c)] + list(extra)
    return compile_problem(reading, line, product, initial, capabilities=capabilities, batch=batch, formalism=formalism)


def filling(setting):
    return next(c for c in setting[0].capabilities if c.path.endswith("OfferedCapabilities/Filling"))


def rejecting(setting):
    """The filling module discards an out-of-tolerance fill: the vial is empty and undecided again."""
    from modplan.execution import model as m
    fill = filling(setting)
    unit = m.SubjectRef(1)
    path = fill.path.rsplit("/", 1)[0] + "/Rejecting"
    return dataclasses.replace(
        fill, path=path, meaning=LAB + "Rejecting", subjects=fill.subjects[:2], invariant=(), post=(), start=(),
        during=(), duration=None, call=None,
        pre=(m.Condition(path + "/Pre", m.Fluent(path + "/Pre/F", LAB + "FillResult", unit), "eq",
                         m.Literal("iri", LAB + "OutOfTolerance")),),
        end=(m.Effect(path + "/End0", m.Fluent(path + "/End0/F", LAB + "FillResult", unit), "clear"),
             m.Effect(path + "/End1", m.Fluent(path + "/End1/F", LAB + "ContentVolume", unit), "assign",
                      m.Literal("number", 0.0))))


def test_filling_is_nondeterministic_and_its_volume_a_finite_domain(setting):
    from pddl_planner.execution.problem import FOND
    compiled = compile_(setting, FOND)
    assert compiled.formalism == FOND
    kind = compiled.problem.kind
    assert kind.has_non_deterministic_effects() and not kind.has_real_fluents() and not kind.has_increase_effects()
    action = next(a for a in compiled.problem.actions if a.name.endswith("_Filling"))
    assert [g.labels for g in action.oneof_effects] == [("InTolerance", "OutOfTolerance", "Underfilled")]
    info = compiled.actions[action.name]
    assert info.outcome is None and [o.id for o in info.oneofs[0].outcomes] == ["InTolerance", "OutOfTolerance", "Underfilled"]
    names = {o.name for o in compiled.problem.all_objects}
    assert {"n_0", "n_2"} <= names                    # ContentVolume: 0 before, the required 2 after
    assert not any(l.construct == "oneOf" for l in compiled.losses)


def test_a_number_compared_with_another_fluent_is_refused(setting):
    from modplan.execution import model as m
    from pddl_planner.execution.problem import FOND, Refused
    fill = filling(setting)
    unit = m.SubjectRef(1)

    def compare_with_fluent(c):
        if c is not fill:
            return c
        bad = m.Condition(c.path + "/X", m.Fluent(c.path + "/X/F", LAB + "ContentVolume", unit), "lt",
                          m.Fluent(c.path + "/X/G", LAB + "FillWeight", unit))
        return dataclasses.replace(c, pre=(*c.pre, bad))
    with pytest.raises(Refused, match="not constant"):
        compile_(setting, FOND, replace=compare_with_fluent)


def with_volume_effects(setting, *effects):
    """Filling's ContentVolume increase replaced by `effects`, (op, amount) each."""
    from modplan.execution import model as m
    fill = filling(setting)
    unit = m.SubjectRef(1)
    made = tuple(m.Effect(f"{fill.path}/V{i}", m.Fluent(f"{fill.path}/V{i}/F", LAB + "ContentVolume", unit), op,
                          m.Literal("number", amount)) for i, (op, amount) in enumerate(effects))
    end = tuple(t for t in fill.end if not (isinstance(t, m.Effect) and t.property == LAB + "ContentVolume")) + made
    return lambda c: dataclasses.replace(c, end=end) if c is fill else c


def test_a_measured_number_in_the_snapshot_is_not_planned_with(setting):
    """After an out-of-tolerance fill the store holds the measured FillWeight; nothing compares or sets it."""
    from pddl_planner.execution.problem import FOND, UNIT_KEY, compile_problem, planned_with
    reading, line, product, initial, batch = setting
    compiled = compile_problem(reading, line, product, {**initial, (UNIT_KEY, LAB + "FillWeight"): 1.9},
                               batch=batch, formalism=FOND)
    assert not any("FillWeight" in str(v) for v in compiled.problem.initial_values if compiled.problem.initial_values[v].bool_constant_value())


def test_two_changes_to_one_number_in_one_outcome_are_refused(setting):
    from pddl_planner.execution.problem import FOND, Refused
    with pytest.raises(Refused, match="second change"):
        compile_(setting, FOND, replace=with_volume_effects(setting, ("increase", 0.5), ("increase", 1.5)))


def test_small_steps_reach_the_constant_they_add_up_to(setting):
    """Twenty steps of 0.1 reach the required 2.0, not 2.0000000000000004 (in `above`)."""
    from pddl_planner.execution.problem import FOND
    compiled = compile_(setting, FOND, replace=with_volume_effects(setting, ("increase", 0.1)))
    names = {o.name for o in compiled.problem.all_objects}
    assert {"n_1_9", "n_2", "above"} <= names and len([n for n in names if n.startswith("n_")]) == 21


def test_a_number_that_increases_and_decreases_is_refused(setting):
    from pddl_planner.execution.problem import FOND, Refused
    with pytest.raises(Refused, match="increases and decreases"):
        compile_(setting, FOND, replace=with_volume_effects(setting, ("increase", 2.0)),
                 extra=[dataclasses.replace(rejecting(setting), end=(rejecting(setting).end[0], dataclasses.replace(
                     with_volume_effects(setting, ("decrease", 2.0))(filling(setting)).end[-1])))])


def test_the_good_or_rejected_goal_becomes_goal_actions(setting):
    from pddl_planner.execution.problem import FOND, GOAL_ACTION
    compiled = compile_(setting, FOND)
    reach = [a for a in compiled.problem.actions if a.name.startswith(GOAL_ACTION)]
    assert len(reach) == 2 and not any(a.name in compiled.actions for a in reach)
    assert not any(g.is_or() for g in compiled.problem.goals)


@needs_pr2
def test_without_topping_up_and_rejecting_there_is_no_strong_policy(setting):
    from pddl_planner.execution.problem import FOND, solve_policy
    recovery = ("ToppingUp", "Scrap")
    reading, line, product, initial, batch = setting
    from pddl_planner.execution.problem import compile_problem, planned_with
    capabilities = [c for c in reading.capabilities if planned_with(c) and not c.path.endswith(recovery)]
    with pytest.raises(ValueError, match="UNSOLVABLE"):
        solve_policy(compile_problem(reading, line, product, initial, capabilities=capabilities, batch=batch,
                                     formalism=FOND))


@needs_pr2
def test_underfilled_is_topped_up_once_and_out_of_tolerance_rejected(setting):
    from pddl_planner.execution.problem import FOND, GOAL_ACTION, solve_policy
    policy = solve_policy(compile_(setting, FOND))
    assert policy.is_strong_cyclic
    used = {r.action_instance.action.name.split("_", 1)[-1] for r in policy.policy
            if not r.action_instance.action.name.startswith(GOAL_ACTION)}
    assert {"Filling", "ToppingUp", "Scrap", "Unloading"} <= used


def test_determinised_each_oneof_takes_its_own_first_outcome(setting):
    """Two OneOfs: the effects of both first outcomes, once each (the first's used to be applied twice)."""
    from modplan.execution import model as m
    from pddl_planner.execution.problem import PDDL21_NUMERIC
    fill = filling(setting)
    unit = m.SubjectRef(1)
    first = next(t for t in fill.end if isinstance(t, m.OneOf))
    second = m.OneOf(None, (
        m.Outcome("Sealed", LAB + "Sealed", (m.Effect("S/E", m.Fluent("S/E/F", LAB + "Weighed", unit), "assign",
                                                      m.Literal("boolean", False)),)),
        m.Outcome("Open", LAB + "Open", ())), "S")
    end = tuple(t for t in fill.end if not isinstance(t, m.OneOf)) + (first, second)
    compiled = compile_(setting, PDDL21_NUMERIC, replace=lambda c: dataclasses.replace(c, end=end) if c is fill else c)
    action = next(a for a in compiled.problem.actions if a.name.endswith("_Filling"))
    effects = [str(e) for e in action.effects]
    assert sum("intolerance" in e.lower() and e.endswith(":= true") for e in effects) == 1
    assert any("weighed" in e.lower() and "false" in e.lower() for e in effects)
    assert {l.path.rsplit("#", 1)[-1] for l in compiled.losses if l.construct == "oneOf" and "Filling" in l.path} == \
        {"Underfilled", "OutOfTolerance", "Open"}


@pytest.fixture(scope="module")
def policy_graph(setting, line):
    from pddl_planner.execution.export import export_policy
    from pddl_planner.execution.problem import FOND, solve_policy
    compiled = compile_(setting, FOND)
    return export_policy(compiled, solve_policy(compiled), line, setting[0], by_id_short(line, "Vial2mLFillingSliceAAS"))


def _order(graph):
    return sorted((e.first.rsplit("/", 1)[-1], e.second.rsplit("/", 1)[-1], e.outcome and e.outcome.rsplit("/", 1)[-1])
                  for e in graph.nodes[graph.root].edges)


@needs_pr2
def test_the_policy_is_a_graph_with_fillings_outcomes_as_guarded_edges(policy_graph):
    """Filling branches three ways; topping up joins the in-tolerance and out-of-tolerance branches (a node runs when one
    edge into it holds, 17.2); each branch keeps its hand-over overlapping; no goal action is a leaf."""
    assert policy_graph.findings == ()
    assert _order(policy_graph.graph) == [
        ("Filling", "Releasing_FillingModule", "InTolerance"),
        ("Filling", "Releasing_FillingModule_2", "OutOfTolerance"),
        ("Filling", "ToppingUp", "Underfilled"),
        ("MoveToPosition", "Filling", None),
        ("Occupying_FillingModule", "Filling", None),
        ("Occupying_UnloadingStation", "Releasing_planarTableShuttle1", None),
        ("Occupying_UnloadingStation", "Unloading", None),
        ("Occupying_UnloadingStation_2", "Releasing_planarTableShuttle1_2", None),
        ("Occupying_UnloadingStation_2", "Scrap", None),
        ("Occupying_planarTableShuttle1", "MoveToPosition", None),
        ("Releasing_FillingModule", "Occupying_UnloadingStation", None),
        ("Releasing_FillingModule_2", "Occupying_UnloadingStation_2", None),
        ("Scrap", "Releasing_UnloadingStation_2", None),
        ("ToppingUp", "Releasing_FillingModule", "InTolerance"),
        ("ToppingUp", "Releasing_FillingModule_2", "OutOfTolerance"),
        ("Unloading", "Releasing_UnloadingStation", None)]
    steps = policy_graph.steps
    assert all(not s.action.startswith("reach_goal_") for s in steps.values())
    topping = next(s for p, s in steps.items() if p.endswith("/ToppingUp"))
    assert topping.capability.meaning == LAB + "ToppingUp"


@needs_pr2
def test_a_policy_that_loops_is_refused_until_repeat_until_is_written(setting, line):
    """Rejecting that empties the vial for another fill (a test's capability) makes the policy return to a state."""
    from pddl_planner.execution.export import export_policy
    from pddl_planner.execution.problem import FOND, Refused, compile_problem, planned_with, solve_policy
    reading, _, product, initial, batch = setting
    capabilities = [c for c in reading.capabilities if planned_with(c) and not c.path.endswith(("ToppingUp", "Scrap"))]
    from modplan.execution import model as m
    empties = rejecting(setting)
    unit, path = m.SubjectRef(1), empties.path
    either = m.Or(tuple(m.Condition(f"{path}/Pre/{v}", m.Fluent(f"{path}/Pre/{v}/F", LAB + "FillResult", unit), "eq",
                                    m.Literal("iri", LAB + v)) for v in ("OutOfTolerance", "Underfilled")))
    loop = dataclasses.replace(empties, pre=(either,))
    compiled = compile_problem(reading, line, product, initial, capabilities=[*capabilities, loop], batch=batch,
                               formalism=FOND)
    with pytest.raises(Refused, match="loops"):
        export_policy(compiled, solve_policy(compiled), line, reading, by_id_short(line, "Vial2mLFillingSliceAAS"))



def test_the_goal_reached_is_cleared_by_each_step_that_changes_what_a_disjunct_reads(setting):
    """A later step may undo the disjunct that reached the goal; releases and moves read nothing of it and stay apart."""
    from pddl_planner.execution.problem import FOND
    compiled = compile_(setting, FOND)
    clearing = sorted(a.name for a in compiled.problem.actions
                      if any(e.fluent.fluent().name == "goal_reached_0" and e.value.is_false() for e in a.effects))
    assert clearing and all(n.endswith(("Filling", "ToppingUp", "Scrap", "Unloading")) for n in clearing), clearing
    assert "FillingModuleAAS_Filling" in clearing and "FillingModuleAAS_ToppingUp" in clearing


@needs_pr2
def test_a_branching_last_step_stays_after_what_its_outcomes_could_undo():
    """a needs p; b's outcome L1 deletes p, L2 does not; the goal is both done. The conversion reads no outcome, so b is
    ordered after a by the chain's rule, not left beside it."""
    from unified_planning.shortcuts import BoolType, InstantaneousAction, Problem
    from pddl_planner.execution.export import _chains, _ordered
    from pddl_planner.execution.problem import FOND, Compiled, solve_policy
    problem = Problem("float")
    p, done_a, done_b = (problem.add_fluent(n, BoolType(), default_initial_value=False) for n in ("p", "done_a", "done_b"))
    a = InstantaneousAction("a")
    a.add_precondition(p)
    a.add_effect(done_a, True)
    b = InstantaneousAction("b")
    b.add_oneof_effect([[(p, False), (done_b, True)], [(done_b, True)]], labels=("L1", "L2"))
    problem.add_actions([a, b])
    problem.set_initial_value(p, True)
    problem.add_goal(done_a)
    problem.add_goal(done_b)
    compiled = Compiled(problem, {}, {}, formalism=FOND)
    chains, after = _chains(compiled, solve_policy(compiled))
    instances, order, _, _ = _ordered(compiled, chains, after)
    names = [i.action.name for i in instances]
    assert names == ["a", "b"] and (0, 1) in order


@needs_pr2
def test_a_unit_whose_goal_holds_already_is_refused_by_name(setting, line):
    from pddl_planner.execution.export import export_policy
    from pddl_planner.execution.problem import FOND, UNIT_KEY, Refused, compile_problem, solve_policy
    reading, _, product, _, batch = setting
    compiled = compile_problem(reading, line, product, {(UNIT_KEY, LAB + "Rejected"): True}, batch=batch,
                               formalism=FOND)
    with pytest.raises(Refused, match="holds already"):
        export_policy(compiled, solve_policy(compiled), line, reading, by_id_short(line, "Vial2mLFillingSliceAAS"))
