"""Tiny A2C trainer, problem-agnostic.

Deliberately simple (REINFORCE-with-centralized-baseline / one-update-per-batch
A2C) because the point of this folder is the *architecture's* generality, not
reaching SOTA on any single combinatorial problem. The trainer only assumes the
environment exposes the vectorized interface in ``envs/base.py``.

Credit assignment matches the parent project: a single shared advantage per
environment instance (summed log-prob over all agents), Monte-Carlo discounted
returns, centralized value baseline.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import torch
import torch.nn as nn
from torch.distributions import Categorical


@dataclass
class TrainConfig:
    n_updates: int = 400
    lr: float = 3e-4
    gamma: float = 0.99
    ent_coef: float = 0.02
    value_coef: float = 0.5
    grad_clip: float = 1.0
    log_every: int = 20
    # PPO-only knobs (used by train_ppo)
    ppo_epochs: int = 4
    clip_eps: float = 0.2
    minibatch_size: int = 4096


def _discounted_returns(
    rewards: torch.Tensor, gamma: float, bootstrap: torch.Tensor | None = None
) -> torch.Tensor:
    """Return-to-go for a (T, B) reward tensor (rewards are zero after done).

    ``bootstrap`` (B,) seeds the recursion with ``V(s_T)`` for envs that were
    *truncated* at collection end (it is zero for terminated envs), mirroring
    the parent project's terminated-vs-truncated fix: without it, timeout
    episodes get a hard ``V=0`` future and bias the critic low. ``None`` keeps
    the legacy zero-terminated behavior.
    """
    T, B = rewards.shape
    out = torch.zeros_like(rewards)
    if bootstrap is None:
        running = torch.zeros(B, device=rewards.device)
    else:
        running = bootstrap.detach().to(rewards.device).clone()
    for t in range(T - 1, -1, -1):
        running = rewards[t] + gamma * running
        out[t] = running
    return out


@torch.no_grad()
def _truncation_bootstrap(model: nn.Module, obs, done_all: torch.Tensor) -> torch.Tensor:
    """``V(s_final)`` for truncated (not-done) envs, zeros for terminated ones.

    One extra critic forward, only when at least one env is truncated; envs
    that always terminate within ``max_steps`` (e.g. the event-based FJSP,
    whose episode is exactly the operation count) provably get all-zeros,
    i.e. behavior identical to the legacy code.
    """
    if bool(done_all.all()):
        return torch.zeros_like(done_all, dtype=torch.float32)
    _, v_last = model(obs)
    return v_last.detach() * (~done_all).float()


def collect_episode(model: nn.Module, env, deterministic: bool = False):
    """Roll a full batched episode; return stacked tensors for the update."""
    obs = env.reset()
    B = env.B
    device = env.device
    done_all = torch.zeros(B, dtype=torch.bool, device=device)

    logps, values, rewards, ents, actives = [], [], [], [], []
    for _ in range(env.max_steps):
        logits, value = model(obs)  # (B,A,C), (B,)
        dist = Categorical(logits=logits)
        actions = logits.argmax(dim=-1) if deterministic else dist.sample()  # (B,A)
        logp = dist.log_prob(actions).sum(dim=-1)  # (B,)
        ent = dist.entropy().mean(dim=-1)  # (B,)

        active = ~done_all
        logps.append(logp)
        values.append(value)
        ents.append(ent)
        actives.append(active)

        obs, reward, done, _ = env.step(actions)
        rewards.append(reward * active.float())
        done_all = done_all | done
        if bool(done_all.all()):
            break

    stack = lambda xs: torch.stack(xs, dim=0)  # (T, B)
    return {
        "logp": stack(logps),
        "value": stack(values),
        "reward": stack(rewards),
        "entropy": stack(ents),
        "active": stack(actives),
        # V(s_final) for truncated envs (zeros if everything terminated).
        "bootstrap": _truncation_bootstrap(model, obs, done_all),
    }


def train(model: nn.Module, env, cfg: TrainConfig) -> List[float]:
    """Train ``model`` on ``env`` in place; return the mean-return curve."""
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    history: List[float] = []

    for update in range(cfg.n_updates):
        traj = collect_episode(model, env)
        active = traj["active"].float()  # (T, B)
        returns = _discounted_returns(traj["reward"], cfg.gamma, traj["bootstrap"])  # (T, B)

        adv = (returns - traj["value"]).detach()
        mask = active > 0
        if mask.any():
            a = adv[mask]
            adv = (adv - a.mean()) / (a.std() + 1e-8)

        denom = active.sum().clamp(min=1.0)
        ploss = -((traj["logp"] * adv) * active).sum() / denom
        vloss = (((traj["value"] - returns) ** 2) * active).sum() / denom
        eloss = -(traj["entropy"] * active).sum() / denom
        loss = ploss + cfg.value_coef * vloss + cfg.ent_coef * eloss

        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        opt.step()

        ep_return = (traj["reward"].sum(dim=0)).mean().item()
        history.append(ep_return)
        if update % cfg.log_every == 0 or update == cfg.n_updates - 1:
            ent = (traj["entropy"] * active).sum().item() / denom.item()
            print(
                f"  update {update:4d} | return {ep_return:8.3f} | "
                f"vloss {vloss.item():7.3f} | ent {ent:5.3f}",
                flush=True,
            )
    return history


@torch.no_grad()
def collect_ppo(model: nn.Module, env):
    """Roll a batched episode, storing per-step obs/actions for PPO replay.

    The last element of the returned tuple is the truncation bootstrap
    ``V(s_final)`` per env (zeros for terminated envs).
    """
    obs = env.reset()
    B, device = env.B, env.device
    done_all = torch.zeros(B, dtype=torch.bool, device=device)
    obs_buf = {k: [] for k in obs}
    acts, logps, vals, rews, actives = [], [], [], [], []
    for _ in range(env.max_steps):
        logits, value = model(obs)
        dist = Categorical(logits=logits)
        a = dist.sample()
        for k in obs:
            obs_buf[k].append(obs[k])
        acts.append(a)
        logps.append(dist.log_prob(a).sum(dim=-1))
        vals.append(value)
        active = ~done_all
        actives.append(active)
        obs, reward, done, _ = env.step(a)
        rews.append(reward * active.float())
        done_all = done_all | done
        if bool(done_all.all()):
            break
    return obs_buf, acts, logps, vals, rews, actives, _truncation_bootstrap(model, obs, done_all)


def train_ppo(model: nn.Module, env, cfg: TrainConfig) -> List[float]:
    """PPO (clipped surrogate, K epochs, minibatched) with Monte-Carlo returns.

    A stronger optimizer than ``train`` (A2C): multiple epochs per batch and a
    trust-region clip, which both improves final solution quality and removes
    the single-bad-batch blow-ups A2C is prone to. Used for FJSP.
    """
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    history: List[float] = []

    for update in range(cfg.n_updates):
        obs_buf, acts, logps, vals, rews, actives, bootstrap = collect_ppo(model, env)
        rewards = torch.stack(rews, dim=0)            # (T, B)
        returns = _discounted_returns(rewards, cfg.gamma, bootstrap)
        N = returns.numel()
        flat = lambda x: x.reshape(N, *x.shape[2:])
        ret_f = flat(returns)
        val_f = flat(torch.stack(vals, dim=0))
        logpold_f = flat(torch.stack(logps, dim=0))
        act_f = torch.stack(acts, dim=0).reshape(N, acts[0].shape[-1])
        active_f = flat(torch.stack(actives, dim=0).float())
        obs_flat = {}
        for k, v in obs_buf.items():
            s = torch.stack(v, dim=0)
            obs_flat[k] = s.reshape(N, *s.shape[2:])

        adv_f = ret_f - val_f
        idx = (active_f > 0).nonzero(as_tuple=False).squeeze(-1)
        a = adv_f[idx]
        adv_f = (adv_f - a.mean()) / (a.std() + 1e-8)

        last = {}
        for _ep in range(cfg.ppo_epochs):
            perm = idx[torch.randperm(idx.numel(), device=idx.device)]
            for s0 in range(0, perm.numel(), cfg.minibatch_size):
                mb = perm[s0:s0 + cfg.minibatch_size]
                logits, value = model({k: v[mb] for k, v in obs_flat.items()})
                dist = Categorical(logits=logits)
                logp = dist.log_prob(act_f[mb]).sum(dim=-1)
                ent = dist.entropy().mean()
                ratio = torch.exp(logp - logpold_f[mb])
                adv = adv_f[mb]
                s1 = ratio * adv
                s2 = torch.clamp(ratio, 1 - cfg.clip_eps, 1 + cfg.clip_eps) * adv
                ploss = -torch.min(s1, s2).mean()
                vloss = ((value - ret_f[mb]) ** 2).mean()
                loss = ploss + cfg.value_coef * vloss - cfg.ent_coef * ent
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                opt.step()
                with torch.no_grad():
                    last = {"vloss": vloss.item(), "ent": ent.item(),
                            "kl": (logpold_f[mb] - logp).mean().item(),
                            "clip": (torch.abs(ratio - 1) > cfg.clip_eps).float().mean().item()}

        ep_return = rewards.sum(dim=0).mean().item()
        history.append(ep_return)
        if update % cfg.log_every == 0 or update == cfg.n_updates - 1:
            print(f"  update {update:4d} | return {ep_return:8.3f} | vloss {last['vloss']:7.3f} | "
                  f"ent {last['ent']:5.3f} | kl {last['kl']:+.4f} | clip {last['clip']:.3f}", flush=True)
    return history


@torch.no_grad()
def evaluate(model: nn.Module, env, deterministic: bool = True) -> Dict[str, float]:
    """Run one batched episode and return env-defined summary metrics."""
    traj = collect_episode(model, env, deterministic=deterministic)
    ep_return = traj["reward"].sum(dim=0).mean().item()
    metrics = {"return": ep_return}
    metrics.update(env.final_metrics())
    return metrics
