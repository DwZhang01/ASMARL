"""Training and evaluating AS-MARL pursuers against stronger scripted evaders.

The headline protocol trains and evaluates against the deterministic 2-core
``flee`` evader with a 500-step horizon. This package keeps the core code
untouched and adds what a stronger opponent needs:

* ``envs``: installing a stronger evader (optionally as a per-episode mixture
  with ``flee``) and a multi-graph env whose sub-envs keep their own graph for
  several PPO iterations, so training episodes can run to long horizons while
  every update still mixes several graphs.
* ``train``: the AS-MAT (enc-dec) PPO trainer with that env, warm starts and
  entropy control.
* ``evaluate``: matched-start evaluation of learned and heuristic pursuers
  against any evader, recording capture progress at several horizons.
"""
