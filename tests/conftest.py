"""Pytest bootstrap for the ASMAT regression tests.

The test modules import the core package by bare top-level name
(``graph_pe_env``, ``mat_score``, ``ppo_trainer``), so put the repo root on
``sys.path`` when the suite is collected from this ``tests/`` directory. This
lets the tests run via ``python -m pytest tests/`` or ``pytest`` from the repo
root. Each test file additionally inserts the root itself, so it also runs as a
plain script (e.g. ``python tests/test_obs_radius.py``).
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
