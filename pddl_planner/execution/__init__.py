"""The planner on the execution model (aaspire-internal docs/execution-plan.md, phase 6; D40, 4.13 step 4c), beside the old
pipeline (step0 to step7), which still plans the AP2030 model.

- ``sequence``: a product's Production Sequence (2.0) as a precedence over its steps, and as ordering constraints of a
  Unified Planning problem (each step done once per unit, after the steps before it);
- ``export``: the plan as the Process AAS's process graph (D41), occupying and releasing as leaves, in place of the Policy's tree;
- ``skill``: a capability's ``Skill`` node of the behaviour tree, as bt-controller runs it, with what the planner resolves of
  its Call (``modplan.execution.resolve``) as its ``parameters``.

The AASs are read by aaspire-tools' shared reader (``modplan.execution``, D24).
"""
