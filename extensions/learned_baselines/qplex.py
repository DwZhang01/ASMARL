"""QPLEX (duplex dueling value decomposition) with either action interface.

The agent network is the actor of a PPO baseline with its per-candidate
outputs read as ``Q_i(o_i, a)``: ``--arch qplex`` uses the fixed action
vocabulary (flattened candidate rows in, one Q-value per slot out) and
``--arch as_qplex`` the action-scoring interface. The mixer follows Wang et
al. (ICLR 2021): per-agent values are rescaled by positive state-dependent
weights and summed, and the advantages are combined with positive multi-head
attention weights that depend on the state and the joint action,

    Q_tot = sum_i V_i' + sum_i lambda_i(s, a) (Q_i' - V_i').

Gradient routing (``--grad_routing``). Both options give the same Q_tot. The
default ``official`` follows the authors' code (pymarl ``dmaq_general`` with
``is_minus_one``): the value term uses the chosen-action Q with its gradient,
``sum_i (w_i Q_i(a_i) + b_i)``, and the advantage enters as
``sum_i (lambda_i - 1) * sg(w_i (Q_i(a_i) - max Q_i))``, so the agent Q-values
get gradient ``w_i`` and the advantage trains only ``lambda``. ``paper``
(the 11-12 baseline runs) writes the equation literally with ``sg(max Q_i)``,
which sends ``lambda_i w_i`` to the agent Q-values and lets the advantage
train ``w`` as well.

The mixer state is an order-invariant summary of the agent tokens. Training
uses double Q-learning with a target network and n-step returns.

Protocol shared with the PPO runs: the Small training pool and graph schedule
(one graph for ``rollout_length`` vector steps, then a swap and reset), 64
envs, reward, evader, discount and the 50M environment-step budget. One
gradient step of ``batch_size`` transitions is taken every ``update_every``
vector steps, which with the defaults gives the same number of updates and the
same batch size as PPO. Time-limit truncations and graph swaps bootstrap from
the last observation, as the PPO loop does. Rewards are multiplied by
``reward_scale`` inside the learner only.

    CUDA_VISIBLE_DEVICES=1 python -m extensions.learned_baselines.qplex \\
        --save_dir checkpoints/baselines/qplex_spread_s0 --arch qplex \\
        --evader core_spread --seed 0 --resume
"""

from __future__ import annotations

import argparse
import collections
import copy
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

from experiments.arch_compare_500 import common
from experiments.real_networks.osm_traintest.osm_pool import build_osm_pool
from extensions.learned_baselines.features import FEATURE_SETS
from extensions.learned_baselines.models import BaselinePolicy, TeamSummary, mlp, model_kwargs
from extensions.learned_baselines.train import build_envs
from extensions.strong_evader.envs import parse_evader_spec
from extensions.strong_evader.train import graph_schedule, p_strong_at

# QPLEX arch -> the PPO preset whose actor it reuses
AGENT_PRESET = {"qplex": "mappo", "as_qplex": "as_set"}
EXEC_MODES = ("greedy", "eps", "boltzmann")


# --------------------------------------------------------------------------
# Agent
# --------------------------------------------------------------------------

class QAgent(BaselinePolicy):
    """A baseline actor whose outputs are action values.

    ``act`` follows the execution rule set by :meth:`set_execution`: greedy,
    epsilon-greedy over the legal moves, or Boltzmann sampling of ``Q / tau``.
    """

    def __init__(self, **kwargs):
        kwargs["critic"] = "none"
        super().__init__(**kwargs)
        self.exec_mode, self.exec_value = "greedy", 0.0

    def set_execution(self, mode: str, value: float = 0.0) -> None:
        """Choose how Q-values become actions at deployment."""
        if mode not in EXEC_MODES:
            raise ValueError(f"unknown execution mode {mode!r}; choose from {EXEC_MODES}")
        self.exec_mode, self.exec_value = mode, float(value)

    def q_values(self, agent_features, neighbor_features, neighbor_mask,
                 n_pursuers: int) -> torch.Tensor:
        """``(B * n_p, K)`` action values, ``-inf`` on moves that cannot be taken."""
        return self.masked(
            self.scores(agent_features, neighbor_features, neighbor_mask, n_pursuers),
            neighbor_mask)

    def execution_probs(self, q: torch.Tensor) -> torch.Tensor:
        """Action distribution of the current execution rule."""
        legal = torch.isfinite(q)
        greedy = F.one_hot(q.argmax(dim=-1), q.size(-1)).to(q.dtype)
        if self.exec_mode == "greedy":
            return greedy
        if self.exec_mode == "eps":
            uniform = legal.to(q.dtype) / legal.sum(dim=-1, keepdim=True)
            return (1.0 - self.exec_value) * greedy + self.exec_value * uniform
        return F.softmax(q / max(self.exec_value, 1e-6), dim=-1)

    def forward(self, agent_features, agent_ids, neighbor_features, neighbor_agent_ids,  # noqa: ARG002
                n_pursuers, agent_mask=None, neighbor_mask=None, **kwargs):  # noqa: ARG002
        if agent_mask is not None:
            raise NotImplementedError("the baselines are defined for obs_radius = 0")
        q = self.q_values(agent_features, neighbor_features, neighbor_mask, n_pursuers)
        value = q.new_zeros(agent_features.size(0), 1)
        return value, q, self.execution_probs(q)

    def act(self, agent_features, agent_ids, neighbor_features, neighbor_agent_ids, n_pursuers,
            agent_mask=None, neighbor_mask=None, deterministic: bool = False, **kwargs):
        value, q, probs = self.forward(agent_features, agent_ids, neighbor_features,
                                       neighbor_agent_ids, n_pursuers, agent_mask,
                                       neighbor_mask, **kwargs)
        dist = Categorical(probs=probs)
        actions = q.argmax(dim=-1) if deterministic else dist.sample()
        return actions, dist.log_prob(actions), dist.entropy(), value

    def get_value(self, *args, **kwargs):
        raise RuntimeError("a QPLEX agent has no state-value critic")


def epsilon_greedy(q: torch.Tensor, eps: float, generator: torch.Generator | None = None):
    """Epsilon-greedy over the legal moves of every row of ``q``."""
    legal = torch.isfinite(q)
    noise = torch.rand(q.shape, device=q.device, generator=generator)
    rand_a = noise.masked_fill(~legal, -1.0).argmax(dim=-1)
    explore = torch.rand(q.size(0), device=q.device, generator=generator) < eps
    return torch.where(explore, rand_a, q.argmax(dim=-1))


# --------------------------------------------------------------------------
# Mixer
# --------------------------------------------------------------------------

class QPLEXMixer(nn.Module):
    """Duplex dueling mixer.

    Args:
        n_agents: Pursuers per env (fixed during training; the mixer is not
            used at deployment).
        feat_dim: Width of an agent-token row (for the state summary).
        action_dim: Width of the one-hot action of one agent.
        d_model: State-summary width.
        embed: Hidden width of the weight networks.
        n_heads: Attention heads of the advantage weights.
    """

    def __init__(self, n_agents: int, feat_dim: int, action_dim: int, d_model: int = 128,
                 embed: int = 64, n_heads: int = 4, grad_routing: str = "official"):
        super().__init__()
        if grad_routing not in ("official", "paper"):
            raise ValueError(f"grad_routing must be 'official' or 'paper', got {grad_routing!r}")
        self.grad_routing = grad_routing
        self.n_agents, self.action_dim = int(n_agents), int(action_dim)
        self.state = TeamSummary(feat_dim, d_model)
        self.w = mlp([d_model, embed, self.n_agents])
        self.b = mlp([d_model, embed, self.n_agents])
        joint = d_model + self.n_agents * self.action_dim
        self.key = nn.ModuleList([nn.Linear(d_model, 1) for _ in range(n_heads)])
        self.agent = nn.ModuleList([nn.Linear(d_model, self.n_agents) for _ in range(n_heads)])
        self.action = nn.ModuleList([nn.Linear(joint, self.n_agents) for _ in range(n_heads)])

    def forward(self, q_taken: torch.Tensor, q_max: torch.Tensor, agent_features: torch.Tensor,
                actions: torch.Tensor) -> torch.Tensor:
        """Mix per-agent values.

        Args:
            q_taken: ``(N, n_agents)`` values of the taken actions.
            q_max: ``(N, n_agents)`` per-agent maxima.
            agent_features: ``(N, n_tokens, F)`` agent tokens of the state.
            actions: ``(N, n_agents)`` long, taken action indices.

        Returns:
            ``(N,)`` joint value.
        """
        s = self.state(agent_features, self.n_agents)
        w = self.w(s).abs() + 1e-10
        b = self.b(s)
        onehot = F.one_hot(actions.clamp(max=self.action_dim - 1), self.action_dim)
        sa = torch.cat([s, onehot.flatten(1).to(s.dtype)], dim=-1)
        lam = sum((k(s).abs() + 1e-10) * torch.sigmoid(a(s)) * torch.sigmoid(c(sa))
                  for k, a, c in zip(self.key, self.agent, self.action))
        if self.grad_routing == "official":
            v = w * q_taken + b
            adv = (w * (q_taken - q_max)).detach()
            return v.sum(dim=-1) + ((lam - 1.0) * adv).sum(dim=-1)
        v = w * q_max + b
        adv = w * (q_taken - q_max)
        return v.sum(dim=-1) + (lam * adv).sum(dim=-1)


# --------------------------------------------------------------------------
# n-step transitions and replay
# --------------------------------------------------------------------------

OBS_KEYS = ("agent_features", "neighbor_features", "neighbor_mask")


class NStepCollector:
    """Turn a stream of vectorized steps into n-step transitions.

    A transition starts at ``(obs_t, a_t)``, accumulates up to ``n`` discounted
    rewards and stops early at an episode end. It carries the observation to
    bootstrap from (the observation ``n`` steps later, or the terminal
    observation), the accumulated discount and whether the bootstrap state is
    terminal.
    """

    def __init__(self, n: int, gamma: float):
        self.n, self.gamma = int(n), float(gamma)
        self.slots: list[dict | None] = [None] * self.n
        self.ptr = 0

    @staticmethod
    def _open(obs: dict, actions: torch.Tensor, n_envs: int) -> dict:
        dev = actions.device
        s = {k: obs[k].clone() for k in OBS_KEYS}
        s.update({"b_" + k: torch.zeros_like(obs[k]) for k in OBS_KEYS})
        s["actions"] = actions.view(n_envs, -1).clone()
        s["ret"] = torch.zeros(n_envs, device=dev)
        s["disc"] = torch.ones(n_envs, device=dev)
        s["closed"] = torch.zeros(n_envs, dtype=torch.bool, device=dev)
        s["b_term"] = torch.zeros(n_envs, dtype=torch.bool, device=dev)
        return s

    @staticmethod
    def _close(slot: dict, rows: torch.Tensor, boot: dict, terminal: torch.Tensor | None) -> None:
        """Fix the bootstrap observation of the env rows ``rows`` of ``slot``."""
        n_envs = rows.numel()
        for k in OBS_KEYS:
            per_env = boot[k].size(0) // n_envs
            sel = rows.repeat_interleave(per_env)
            slot["b_" + k][sel] = boot[k][sel]
        if terminal is not None:
            slot["b_term"][rows] = terminal[rows]
        slot["closed"] |= rows

    def push(self, obs: dict, actions: torch.Tensor, rewards: torch.Tensor,
             dones: torch.Tensor, terminated: torch.Tensor, next_obs: dict,
             terminal_obs: dict | None) -> dict | None:
        """Add one vectorized step.

        Args:
            obs: Observation the actions were taken in.
            actions: ``(B * n_p,)`` actions.
            rewards: ``(B,)`` rewards.
            dones: ``(B,)`` episode ended at this step.
            terminated: ``(B,)`` ended by capture (no bootstrap).
            next_obs: Live observation after the step (post-reset for done envs).
            terminal_obs: Pre-reset observation with the keys of ``obs`` (only
                read on done rows); may be ``None`` when no env is done.

        Returns:
            The transitions that completed at this step, or ``None``.
        """
        n_envs = rewards.numel()
        self.slots[self.ptr] = self._open(obs, actions, n_envs)
        self.ptr = (self.ptr + 1) % self.n
        for s in self.slots:
            if s is None:
                continue
            live = ~s["closed"]
            s["ret"] += live * s["disc"] * rewards
            s["disc"] = torch.where(live, s["disc"] * self.gamma, s["disc"])
            ended = live & dones
            if bool(ended.any()):
                assert terminal_obs is not None, "a done step needs its terminal observation"
                self._close(s, ended, terminal_obs, terminated)
        oldest = self.slots[self.ptr]
        if oldest is None:
            return None
        self.slots[self.ptr] = None
        self._close(oldest, ~oldest["closed"], next_obs, None)
        return oldest

    def flush(self, last_obs: dict) -> list[dict]:
        """Close every pending transition on ``last_obs`` (graph swap or stop)."""
        out = []
        for i in range(self.n):
            s = self.slots[(self.ptr + i) % self.n]
            if s is None:
                continue
            self._close(s, ~s["closed"], last_obs, None)
            out.append(s)
        self.slots = [None] * self.n
        self.ptr = 0
        return out


class Replay:
    """Uniform replay of n-step transitions, stored on ``device``."""

    FIELDS = OBS_KEYS + tuple("b_" + k for k in OBS_KEYS) + ("actions", "ret", "disc", "b_term")

    def __init__(self, capacity: int, device):
        self.capacity, self.device = int(capacity), device
        self.data: dict[str, torch.Tensor] = {}
        self.size = 0
        self.ptr = 0
        self.rows: dict[str, int] = {}

    def add(self, batch: dict) -> None:
        n = batch["ret"].numel()
        if not self.data:
            for k in self.FIELDS:
                v = batch[k]
                self.rows[k] = v.size(0) // n
                self.data[k] = torch.zeros((self.capacity, self.rows[k]) + tuple(v.shape[1:]),
                                           dtype=v.dtype, device=self.device)
        idx = (self.ptr + torch.arange(n, device=self.device)) % self.capacity
        for k in self.FIELDS:
            v = batch[k]
            self.data[k][idx] = v.reshape((n, self.rows[k]) + tuple(v.shape[1:])).to(self.device)
        self.ptr = int((self.ptr + n) % self.capacity)
        self.size = min(self.size + n, self.capacity)

    def sample(self, n: int, generator: torch.Generator | None = None) -> dict:
        idx = torch.randint(0, self.size, (n,), device=self.device, generator=generator)
        out = {}
        for k in self.FIELDS:
            v = self.data[k][idx]
            if k in ("ret", "disc", "b_term"):
                out[k] = v.reshape(n)
            elif k.endswith("agent_features") or k == "actions":
                out[k] = v.reshape((n,) + tuple(v.shape[2:])) if self.rows[k] == 1 else v
            else:                                            # per-pursuer rows -> (n * n_p, ...)
                out[k] = v.flatten(0, 1)
        return out


# --------------------------------------------------------------------------
# Learner
# --------------------------------------------------------------------------

class QPLEXLearner:
    """Agent, mixer, their targets and the TD update."""

    def __init__(self, agent: QAgent, mixer: QPLEXMixer, n_pursuers: int, lr: float,
                 grad_clip: float, target_interval: int, device):
        self.agent, self.mixer = agent, mixer
        self.target_agent = copy.deepcopy(agent).requires_grad_(False)
        self.target_mixer = copy.deepcopy(mixer).requires_grad_(False)
        self.n_p, self.grad_clip = int(n_pursuers), float(grad_clip)
        self.target_interval = int(target_interval)
        self.params = list(agent.parameters()) + list(mixer.parameters())
        self.optimizer = torch.optim.Adam(self.params, lr=lr, eps=1e-5)
        self.n_updates = 0
        self.device = device

    def td_target(self, batch: dict) -> torch.Tensor:
        """Double-Q n-step target ``R + disc * Q_tot^-(s', argmax_a Q(s', a))``."""
        n_p = self.n_p
        with torch.no_grad():
            args = (batch["b_agent_features"], batch["b_neighbor_features"],
                    batch["b_neighbor_mask"], n_p)
            a_star = self.agent.q_values(*args).argmax(dim=-1, keepdim=True)
            tq = self.target_agent.q_values(*args)
            q_next = self.target_mixer(tq.gather(1, a_star).view(-1, n_p),
                                       tq.max(dim=-1).values.view(-1, n_p),
                                       batch["b_agent_features"], a_star.view(-1, n_p))
            return batch["ret"] + batch["disc"] * (~batch["b_term"]).float() * q_next

    def update(self, batch: dict) -> dict:
        """One gradient step on a replay batch."""
        n_p = self.n_p
        q = self.agent.q_values(batch["agent_features"], batch["neighbor_features"],
                                batch["neighbor_mask"], n_p)
        acts = batch["actions"].reshape(-1, 1)
        q_taken = q.gather(1, acts).view(-1, n_p)
        q_max = q.detach().max(dim=-1).values.view(-1, n_p)
        q_tot = self.mixer(q_taken, q_max, batch["agent_features"], acts.view(-1, n_p))
        target = self.td_target(batch)
        loss = F.mse_loss(q_tot, target)
        self.optimizer.zero_grad()
        loss.backward()
        grad = nn.utils.clip_grad_norm_(self.params, self.grad_clip)
        self.optimizer.step()
        self.n_updates += 1
        if self.n_updates % self.target_interval == 0:
            self.target_agent.load_state_dict(self.agent.state_dict())
            self.target_mixer.load_state_dict(self.mixer.state_dict())
        return {"loss": loss.item(), "q_tot": q_tot.mean().item(),
                "target": target.mean().item(), "grad": float(grad)}

    def state_dict(self) -> dict:
        return {"model_state_dict": self.agent.state_dict(),
                "mixer_state_dict": self.mixer.state_dict(),
                "target_agent_state_dict": self.target_agent.state_dict(),
                "target_mixer_state_dict": self.target_mixer.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "n_updates": self.n_updates}

    def load_state_dict(self, d: dict) -> None:
        self.agent.load_state_dict(d["model_state_dict"])
        self.mixer.load_state_dict(d["mixer_state_dict"])
        self.target_agent.load_state_dict(d["target_agent_state_dict"])
        self.target_mixer.load_state_dict(d["target_mixer_state_dict"])
        self.optimizer.load_state_dict(d["optimizer_state_dict"])
        self.n_updates = int(d["n_updates"])


def epsilon_at(step: int, start: float, final: float, anneal_steps: int) -> float:
    """Linear exploration schedule over environment steps."""
    f = min(1.0, step / max(1, anneal_steps))
    return start + (final - start) * f


def terminal_obs_of(infos: dict) -> dict | None:
    """The pre-reset observation of a step, with observation key names."""
    if infos.get("terminal_agent_features") is None:
        return None
    return {k: infos["terminal_" + k] for k in OBS_KEYS}


def train_loop(learner: QPLEXLearner, cenv, pool: list[dict], args, replay: Replay,
               state: dict) -> None:
    """Collect with epsilon-greedy and update from replay (see module docstring).

    Args:
        learner: Networks and optimizer.
        cenv: The vectorized env.
        pool: Training graphs.
        args: Parsed CLI arguments.
        replay: Replay buffer.
        state: ``{"iteration", "global_step"}``, updated in place.
    """
    agent, n_p = learner.agent, cenv.n_pursuers
    n_iterations = args.total_timesteps // (args.n_envs * args.rollout_length)
    _kind, p0 = parse_evader_spec(args.evader)
    G, K = cenv.G, args.swap_every
    offsets, entry_index = graph_schedule(len(pool), G, K, args.seed)
    start = int(state["iteration"])
    for g in range(G):
        cenv.subs[g].rebind_graph(pool[entry_index(g, (start + offsets[g]) // K)])
    obs = cenv.reset()
    collector = NStepCollector(args.n_step, args.gamma)
    log_path = os.path.join(args.save_dir, "train_log.jsonl")
    recent_len = collections.deque(maxlen=200)
    recent_clear = collections.deque(maxlen=200)
    vec_step = 0
    for it in range(start, n_iterations):
        state["iteration"] = it
        t0 = time.time()
        if it > start:
            swapped = False
            for g in range(G):
                if (it + offsets[g]) % K == 0:
                    if not swapped:                      # pending transitions end at the swap
                        for b in collector.flush(obs):
                            replay.add(b)
                        swapped = True
                    new_obs = cenv.rebind_sub(g, pool[entry_index(g, (it + offsets[g]) // K)])
                    assert new_obs is not None
                    obs = new_obs
        p_now = p_strong_at(it, n_iterations, p0, args.p_schedule)
        for s in cenv.subs:
            if hasattr(s, "_strong_mask"):
                s._strong_p = p_now
        eps = epsilon_at(state["global_step"], args.eps_start, args.eps_final, args.eps_anneal)
        stats = collections.defaultdict(list)
        n_done = n_clear = 0
        for _ in range(args.rollout_length):
            with torch.no_grad():
                q = agent.q_values(obs["agent_features"], obs["neighbor_features"],
                                   obs["neighbor_mask"], n_p)
                actions = epsilon_greedy(q, eps)
            next_obs, rewards, dones, infos = cenv.step(actions)
            done_batch = collector.push(obs, actions, rewards * args.reward_scale, dones,
                                        infos["terminated"], next_obs, terminal_obs_of(infos))
            if done_batch is not None:
                replay.add(done_batch)
            obs = next_obs
            state["global_step"] += args.n_envs
            vec_step += 1
            if infos["episode_length"] is not None:
                lens, clr = infos["episode_length"].tolist(), infos["all_captured"].tolist()
                n_done += len(lens)
                n_clear += int(sum(clr))
                recent_len.extend(lens)
                recent_clear.extend(clr)
            if replay.size >= args.min_replay and vec_step % args.update_every == 0:
                for k, v in learner.update(replay.sample(args.batch_size)).items():
                    stats[k].append(v)
        el = time.time() - t0
        rec = {"it": it, "step": state["global_step"], "eps": eps,
               "fps": args.n_envs * args.rollout_length / el, "updates": learner.n_updates,
               "replay": replay.size, "eps_done": n_done, "eps_clear": n_clear,
               "recent_clear_rate": (float(np.mean(recent_clear)) if recent_clear else None),
               "recent_len": (float(np.mean(recent_len)) if recent_len else None),
               "p_strong": p_now, **{k: float(np.mean(v)) for k, v in stats.items()}}
        with open(log_path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        if it % args.log_interval == 0:
            rc, rl = rec["recent_clear_rate"], rec["recent_len"]
            print(f"it={it:5d} step={rec['step']:>10d} fps={rec['fps']:6.0f} eps={eps:.3f} "
                  f"loss={rec.get('loss', float('nan')):.4f} q={rec.get('q_tot', float('nan')):.3f} "
                  f"upd={learner.n_updates} done={n_done:3d} clear={n_clear:3d} "
                  f"clr200={'-' if rc is None else f'{rc:.2f}'} "
                  f"len200={'-' if rl is None else f'{rl:.0f}'}", flush=True)
        if args.save_interval > 0 and (it + 1) % args.save_interval == 0:
            save_latest(learner, state, args.save_dir, it + 1)
        if args.snap_interval > 0 and (it + 1) % args.snap_interval == 0:
            torch.save({"model_state_dict": agent.state_dict()},
                       os.path.join(args.save_dir, f"snap_it{it + 1:05d}.pt"))


def save_latest(learner: QPLEXLearner, state: dict, save_dir: str, next_iteration: int) -> None:
    """Write the resumable state (networks, optimizer, counters; not the replay)."""
    blob = dict(learner.state_dict(), iteration=next_iteration,
                global_step=state["global_step"], torch_rng_state=torch.get_rng_state())
    tmp = os.path.join(save_dir, "latest.pt.tmp")
    torch.save(blob, tmp)
    os.replace(tmp, os.path.join(save_dir, "latest.pt"))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--save_dir", required=True)
    p.add_argument("--arch", required=True, choices=sorted(AGENT_PRESET))
    p.add_argument("--features", default="rel", choices=FEATURE_SETS)
    p.add_argument("--d_model", type=int, default=128)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda")
    p.add_argument("--evader", default="core_spread")
    p.add_argument("--p_schedule", default=None)
    p.add_argument("--rules", default="sequential", choices=["sequential", "simultaneous"])
    p.add_argument("--dist_norm", default="raw", choices=["diameter", "raw"])
    p.add_argument("--max_steps", type=int, default=500)
    p.add_argument("--n_sub", type=int, default=1)
    p.add_argument("--swap_every", type=int, default=1)
    p.add_argument("--n_pursuers", type=int, default=3)
    p.add_argument("--n_evaders", type=int, default=5)
    p.add_argument("--total_timesteps", type=int, default=50_000_000)
    p.add_argument("--n_envs", type=int, default=64)
    p.add_argument("--rollout_length", type=int, default=256,
                   help="vector steps per graph visit (the PPO rollout length)")
    p.add_argument("--gamma", type=float, default=0.995)
    p.add_argument("--n_step", type=int, default=5)
    p.add_argument("--batch_size", type=int, default=2048)
    p.add_argument("--update_every", type=int, default=8, help="vector steps per gradient step")
    p.add_argument("--replay_size", type=int, default=400_000)
    p.add_argument("--min_replay", type=int, default=20_000)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--grad_clip", type=float, default=10.0)
    p.add_argument("--target_interval", type=int, default=200, help="updates per target sync")
    p.add_argument("--reward_scale", type=float, default=0.1)
    p.add_argument("--eps_start", type=float, default=1.0)
    p.add_argument("--eps_final", type=float, default=0.05)
    p.add_argument("--eps_anneal", type=int, default=2_500_000, help="environment steps")
    p.add_argument("--mixer_embed", type=int, default=64)
    p.add_argument("--mixer_heads", type=int, default=4)
    p.add_argument("--grad_routing", default="official", choices=["official", "paper"],
                   help="mixer gradient routing (see module docstring); the 11-12 runs used 'paper'")
    p.add_argument("--log_interval", type=int, default=20)
    p.add_argument("--save_interval", type=int, default=20)
    p.add_argument("--snap_interval", type=int, default=1000)
    p.add_argument("--resume", action="store_true")
    return p.parse_args(argv)


def build(args, split: list[dict], gmax: int, device):
    """Return ``(cenv, learner, model kwargs)`` for the parsed arguments."""
    cenv = build_envs(args, split, gmax, device)
    kw = model_kwargs(AGENT_PRESET[args.arch], feat_dim=cenv.feat_dim, n_slots=gmax,
                      n_agents=args.n_pursuers + args.n_evaders, d_model=args.d_model)
    kw["critic"] = "none"
    agent = QAgent(**kw).to(device)
    mixer = QPLEXMixer(args.n_pursuers, cenv.feat_dim, gmax, d_model=args.d_model,
                       embed=args.mixer_embed, n_heads=args.mixer_heads,
                       grad_routing=args.grad_routing).to(device)
    learner = QPLEXLearner(agent, mixer, args.n_pursuers, args.lr, args.grad_clip,
                           args.target_interval, device)
    return cenv, learner, kw


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    os.makedirs(args.save_dir, exist_ok=True)
    final = os.path.join(args.save_dir, "ckpt_final.pt")
    if os.path.exists(final):
        print(f"[skip] {final} exists")
        return
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
    torch.set_num_threads(4)
    kind, _p0 = parse_evader_spec(args.evader)

    pool, gmax = build_osm_pool("train", n_landmarks=common.N_LANDMARKS, device="cpu")
    split = common.entries_to(pool, device)
    cenv, learner, kw = build(args, split, gmax, device)
    replay = Replay(args.replay_size, device)
    state = {"iteration": 0, "global_step": 0}
    latest = os.path.join(args.save_dir, "latest.pt")
    if args.resume and os.path.exists(latest):
        blob = torch.load(latest, map_location=device, weights_only=False)
        learner.load_state_dict(blob)
        state.update(iteration=int(blob["iteration"]), global_step=int(blob["global_step"]))
        torch.set_rng_state(blob["torch_rng_state"].cpu())   # map_location moved it
        print(f"[resume] iteration {state['iteration']}, step {state['global_step']} "
              "(the replay buffer refills before updates continue)")
    elif os.path.exists(latest):
        raise SystemExit(f"{latest} exists; pass --resume or use a new save_dir")

    n_params = sum(p.numel() for p in learner.agent.parameters())
    snapshot = {
        "variant": "learned_baseline", "algo": "qplex", "arch": args.arch, "model": kw,
        "exec_mode": "greedy", "exec_value": 0.0, "feature_set": args.features,
        "features": "agent_dist_only", "anchor_free": True, "feat_dim": cenv.feat_dim,
        "dataset": "osm_traintest", "split": "train", "n_train_graphs": len(split),
        "global_max_actions": gmax, "n_pursuers": args.n_pursuers,
        "n_evaders": args.n_evaders, "max_steps": args.max_steps, "obs_radius": 0,
        "evader_avoid_pendant": True, "evader_strategy": "flee",
        "normalize_distances": args.dist_norm == "diameter", "dist_norm": args.dist_norm,
        "allow_stay": True, "step_penalty": 0.02, "capture_reward": 10.0,
        "all_captured_bonus": 5.0, "capture_distance": 0, "d_model": args.d_model,
        "gamma": args.gamma, "seed": args.seed, "total_timesteps": args.total_timesteps,
        "n_params": n_params,
        "n_params_mixer": sum(p.numel() for p in learner.mixer.parameters()),
        "strong_evader": dict(vars(args)), "strong_evader_kind": kind,
    }
    with open(os.path.join(args.save_dir, "config.json"), "w") as f:
        json.dump(snapshot, f, indent=2)
    print(f"[train] arch={args.arch} evader={args.evader} n_step={args.n_step} "
          f"agent params={n_params:,} mixer params={snapshot['n_params_mixer']:,}", flush=True)

    t0 = time.time()
    train_loop(learner, cenv, split, args, replay, state)
    elapsed = time.time() - t0
    torch.save(learner.state_dict(), final)
    snapshot["train_wallclock_s"] = round(elapsed, 1)
    snapshot["gpu_name"] = (torch.cuda.get_device_name(device) if device.type == "cuda"
                            else "cpu")
    with open(os.path.join(args.save_dir, "config.json"), "w") as f:
        json.dump(snapshot, f, indent=2)
    print(f"[done] {elapsed / 3600:.2f} h -> {final}")


if __name__ == "__main__":
    main()
