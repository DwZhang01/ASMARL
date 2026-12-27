"""Learned baselines and controlled comparisons for the AS-MARL revision.

Every model here consumes the observation dict of the graph pursuit-evasion
env and is trained by the same rollout loop, reward and budget as the AS-MAT
(enc-dec) reference, so a row of the comparison differs from the reference in
exactly the factor it is named after.

* ``models``: fixed-action-vocabulary policies (IPPO, MAPPO, CommNet, TarMAC)
  and the same algorithms behind the action-scoring interface (AS-X).
* ``features``: alternative observation columns for the feature study.
* ``train``: PPO training under the headline protocol.
* ``qplex``: QPLEX with either interface.
* ``seq_assign``: a single-evader policy deployed by sequential assignment.
* ``evaluate``: the matched-start evaluator of ``extensions.strong_evader``
  extended to these policies.

    python -m pytest -q extensions/learned_baselines/tests
"""
