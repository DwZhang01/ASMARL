"""Learned (best-response) evaders for measuring how exploitable a pursuer is.

An evader team is trained with PPO against one frozen pursuer policy (a
heuristic such as Soft-SPD, or a learned AS-MARL checkpoint). The evader
network is the AS-MAT (enc-dec) action-scoring model with the roles swapped:
the evaders are the deciding agents and score their own feasible next
vertices. See ``obs.py`` for the evader-side features, ``policy.py`` for how
the evader plugs into the environment, and ``train.py`` for training.
"""
