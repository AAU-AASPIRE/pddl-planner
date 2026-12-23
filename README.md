# pddl-planner

The production planner of AASPIRE: from the AASs of a product, its process and the line's resources it builds a
planning problem, solves it, turns the policy into a behaviour tree and publishes the process AAS. Today the pipeline
is FOND (`step0` validation → `step7` process AAS publishing); it is to plan PDDL 2.1 too, both through Unified
Planning (`third_party/unified-planning`, a fork with non-deterministic planning).

> **Moved from AP2030-UNS** (`Planner/`, with its history) on 26 Nov 2026, and not yet realigned with the execution
> model (`aaspire-internal/docs/execution-plan.md`: the state store, the capabilities' conditions, effects and
> translations, the behaviour tree as a Blob of the process AAS). Until then it still uses `packml_runtime` (now in
> [station-simulator](https://github.com/AAU-AASPIRE/station-simulator)) and its compose file the AP2030-UNS layout.

| Where | What |
| --- | --- |
| `pddl_planner/step0_validation` … `step7_process_aas_publishing` | The pipeline, one package per step (`Planner.` in AP2030-UNS) |
| `pddl_planner/execution` | The planner on the execution model, beside the old pipeline (phase 6, begun 3 Dec 2026); reads the AASs with aaspire-tools' `modplan.execution`. `problem.py`: the line's UP problem (PDDL 2.1 numeric) with its LossReport, solved by ENHSP; `tree.py`: the plan as bt-controller's tree, conditions and effects as SPARQL over the state store; `policy.py`: the Process AAS's Policy with the tree as a Blob; `snapshot.py`: the initial state from the state store, Location derived; `sequence.py`: the Production Sequence as ordering constraints; `skill.py`: the `Skill` node with what the planner resolves of the SkillInvocation |
| `pddl_planner/production_planner_service.py` | The service: planning requests over MQTT |
| `pddl_planner/templates/`, `pddl_planner/bt_simulation/` | BT templates, simulating a tree |
| `examples/`, `experiments/`, `output/` | Examples, the evaluation's experiments, their output |
| `tests/` | The tests (`python -m pytest tests`) |
| `deployment/` | Its image and compose file |

```bash
git clone --recurse-submodules https://github.com/AAU-AASPIRE/pddl-planner.git
CMAKE_POLICY_VERSION_MINIMUM=3.5 python third_party/unified-planning/unified_planning/engines/up_pr2/pr2/build.py release64   # PR2, the FOND solver (the variable for CMake 4)
python -m pytest tests                     # station-simulator beside this repository, for packml_runtime
```

Without PR2 built, the three tests of `test_solve_facade.py` that solve with it fail.

Part of [AASPIRE](https://github.com/AAU-AASPIRE/aaspire).
