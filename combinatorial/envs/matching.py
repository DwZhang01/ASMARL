"""Dynamic dispatch / online bipartite matching (ride-hailing flavour).

Mapping onto the ASMAT primitive:
    actor agent     -> a driver / server
    candidate set   -> {wait} + every open order currently in the system
                       (variable: orders appear and get served over time)
    context tokens  -> the open orders (served / empty slots are masked)
    centralized val -> summed over the driver tokens
    coordination    -> two drivers racing to the same order waste travel; the
                       nearer one wins -- this generalizes the Hungarian
                       assignment baseline in the parent project, but learned
                       over a multi-step horizon instead of one-shot.

Reward (shared) = total value of orders served this step - small time cost.
"""

from __future__ import annotations

from typing import Dict

import numpy as np
import torch

from .base import BaseCombEnv


class MatchingEnv(BaseCombEnv):
    def __init__(
        self,
        B: int,
        device: str = "cpu",
        seed: int = 0,
        n_drivers: int = 3,
        n_slots: int = 10,
        record: bool = False,
    ) -> None:
        super().__init__(B, device, seed)
        self.K = n_drivers
        self.O = n_slots
        self.record = record

        self.n_actors = self.K
        self.max_candidates = self.O + 1  # wait + one per order slot
        self.token_dim = 8
        self.cand_dim = 5
        self.max_steps = 40

        self.n_init = 5
        self.cap = 8
        self.spawn_until = 22
        self.step_size = 0.15
        self.serve_radius = 0.08
        self.time_cost = 0.01
        self.animated = True

    # ------------------------------------------------------------------
    def _spawn(self, mask_rows):
        """Activate one free order slot for each instance in ``mask_rows``."""
        for b in np.nonzero(mask_rows)[0]:
            free = np.nonzero(~self.order_active[b])[0]
            if len(free) == 0:
                continue
            o = int(free[0])
            self.order_active[b, o] = True
            self.order_pos[b, o] = torch.rand(2, generator=self.g).numpy()
            self.order_val[b, o] = 1.0 + float(torch.rand(1, generator=self.g).item())
            self.n_spawned[b] += 1

    def reset(self) -> Dict[str, torch.Tensor]:
        B, K, O = self.B, self.K, self.O
        self.driver_pos = torch.rand(B, K, 2, generator=self.g).numpy().astype(np.float32)
        self.order_active = np.zeros((B, O), dtype=bool)
        self.order_pos = np.zeros((B, O, 2), dtype=np.float32)
        self.order_val = np.zeros((B, O), dtype=np.float32)
        self.n_spawned = np.zeros(B, dtype=np.int64)
        self.served_value = np.zeros(B, dtype=np.float32)
        self.served_count = np.zeros((B, K), dtype=np.float32)
        self.driver_target = np.full((B, K), -1, dtype=np.int64)
        self.steps = 0
        for _ in range(self.n_init):
            self._spawn(np.ones(B, dtype=bool))
        self.history = [self._snap0()] if self.record else None
        return self._build_obs()

    # ------------------------------------------------------------------
    def _build_obs(self) -> Dict[str, torch.Tensor]:
        B, K, O = self.B, self.K, self.O
        T = K + O
        tnorm = self.steps / self.max_steps

        # nearest-driver distance per order
        diff = self.order_pos[:, :, None, :] - self.driver_pos[:, None, :, :]  # (B,O,K,2)
        odist = np.linalg.norm(diff, axis=3).min(axis=2)  # (B,O)

        tok = np.zeros((B, T, self.token_dim), dtype=np.float32)
        tok[:, :K, 0] = 1.0
        tok[:, :K, 2:4] = self.driver_pos
        tok[:, :K, 5] = self.served_count / self.O
        tok[:, :K, 6] = tnorm
        tok[:, K:, 1] = 1.0
        tok[:, K:, 2:4] = self.order_pos
        tok[:, K:, 4] = self.order_val / 2.0
        tok[:, K:, 5] = self.order_active.astype(np.float32)
        tok[:, K:, 6] = tnorm
        tok[:, K:, 7] = odist / 1.414

        token_mask = np.zeros((B, T), dtype=bool)
        token_mask[:, K:] = ~self.order_active
        value_mask = np.zeros((B, T), dtype=bool)
        value_mask[:, :K] = True

        C = self.max_candidates
        dxy = self.order_pos[:, None, :, :] - self.driver_pos[:, :, None, :]  # (B,K,O,2)
        dist = np.linalg.norm(dxy, axis=3)  # (B,K,O)
        cand = np.zeros((B, K, C, self.cand_dim), dtype=np.float32)
        cand[:, :, 0, 0] = 1.0  # wait
        cand[:, :, 1:, 1:3] = dxy
        cand[:, :, 1:, 3] = dist
        cand[:, :, 1:, 4] = (self.order_val / 2.0)[:, None, :]

        cand_mask = np.zeros((B, K, C), dtype=bool)
        cand_mask[:, :, 1:] = ~self.order_active[:, None, :]

        to = lambda a, t: torch.as_tensor(a, dtype=t, device=self.device)
        return {
            "tokens": to(tok, torch.float32),
            "token_mask": to(token_mask, torch.bool),
            "value_mask": to(value_mask, torch.bool),
            "candidates": to(cand, torch.float32),
            "cand_mask": to(cand_mask, torch.bool),
        }

    # ------------------------------------------------------------------
    def step(self, actions: torch.Tensor):
        B, K, O = self.B, self.K, self.O
        act = actions.detach().cpu().numpy()  # (B,K)
        bidx = np.arange(B)
        tgt_idx = act - 1  # -1 == wait
        is_go = act >= 1
        tgt_clip = np.clip(tgt_idx, 0, O - 1)
        valid_tgt = is_go & self.order_active[bidx[:, None], tgt_clip]
        self.driver_target = np.where(valid_tgt, tgt_clip, -1)

        # --- move drivers toward target ---
        tpos = self.order_pos[bidx[:, None], tgt_clip]  # (B,K,2)
        dirv = tpos - self.driver_pos
        dist = np.linalg.norm(dirv, axis=2, keepdims=True)
        stepv = np.minimum(self.step_size, dist)
        move = np.where(dist > 1e-6, dirv / np.maximum(dist, 1e-6) * stepv, 0.0)
        self.driver_pos = np.where(valid_tgt[:, :, None], self.driver_pos + move, self.driver_pos).astype(np.float32)

        # --- serve: nearest targeting driver within radius claims each order ---
        d2 = np.linalg.norm(self.order_pos[bidx[:, None], tgt_clip] - self.driver_pos, axis=2)
        reached = valid_tgt & (d2 <= self.serve_radius)
        served_value = np.zeros(B, dtype=np.float32)
        for b in range(B):
            ks = np.nonzero(reached[b])[0]
            if len(ks) == 0:
                continue
            for o in np.unique(self.driver_target[b, ks]):
                cand_k = ks[self.driver_target[b, ks] == o]
                if not self.order_active[b, o]:
                    continue
                kbest = cand_k[np.argmin(d2[b, cand_k])]
                self.order_active[b, o] = False
                served_value[b] += self.order_val[b, o]
                self.served_count[b, kbest] += 1
        self.served_value += served_value

        # --- spawn new orders ---
        self.steps += 1
        if self.steps < self.spawn_until:
            need = (self.order_active.sum(axis=1) < self.cap)
            self._spawn(need)
        if self.record:
            self.history.append(self._snap0())

        reward = served_value - self.time_cost * K
        no_orders = (~self.order_active).all(axis=1) & (self.steps >= self.spawn_until)
        done = no_orders | (self.steps >= self.max_steps)
        reward_t = torch.as_tensor(reward, dtype=torch.float32, device=self.device)
        done_t = torch.as_tensor(done, dtype=torch.bool, device=self.device)
        return self._build_obs(), reward_t, done_t, {}

    # ------------------------------------------------------------------
    def final_metrics(self) -> Dict[str, float]:
        frac = self.served_count.sum(axis=1) / np.maximum(self.n_spawned, 1)
        return {
            "served_value": float(self.served_value.mean()),
            "served_frac": float(frac.mean()),
            "n_spawned": float(self.n_spawned.mean()),
        }

    def _snap0(self) -> dict:
        return {
            "driver_pos": self.driver_pos[0].copy(),
            "order_pos": self.order_pos[0].copy(),
            "order_active": self.order_active[0].copy(),
            "order_val": self.order_val[0].copy(),
            "driver_target": self.driver_target[0].copy(),
            "served_value": float(self.served_value[0]),
        }

    def snapshot(self) -> dict:
        return self._snap0()

    # ------------------------------------------------------------------
    @staticmethod
    def draw_frame(ax, snap, title=""):
        dp = snap["driver_pos"]
        op = snap["order_pos"]
        oa = snap["order_active"]
        ov = snap["order_val"]
        tgt = snap["driver_target"]
        colors = ["#e6194B", "#3cb44b", "#4363d8", "#f58231", "#911eb4", "#42d4f4"]
        if oa.any():
            ax.scatter(op[oa, 0], op[oa, 1], s=60 + 60 * (ov[oa] - 1), c="#f0a000",
                       marker="o", edgecolors="k", linewidths=0.5, zorder=2, label="open order")
        for k in range(len(dp)):
            c = colors[k % len(colors)]
            ax.scatter(dp[k, 0], dp[k, 1], s=130, c=c, marker="s",
                       edgecolors="k", linewidths=1.0, zorder=3)
            if tgt[k] >= 0 and oa[tgt[k]]:
                ax.plot([dp[k, 0], op[tgt[k], 0]], [dp[k, 1], op[tgt[k], 1]],
                        "--", color=c, lw=1.0, alpha=0.7, zorder=1)
        ax.set_xlim(-0.05, 1.05)
        ax.set_ylim(-0.05, 1.05)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f"{title}  value={snap['served_value']:.1f}", fontsize=10)
