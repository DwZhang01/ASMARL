"""Multi-vehicle routing (min-sum mVRP) as a set-valued-action Markov game.

Mapping onto the ASMAT primitive:
    actor agent     -> a vehicle
    candidate set   -> {stay} + every node it may travel to next (unserved
                       customers + the depot); shrinks as customers get served
    context tokens  -> the depot + customer nodes (served customers are masked)
    centralized val -> summed over the vehicle tokens
    coordination    -> two vehicles serving the same customer is wasted travel
                       (exactly the parent project's "don't pile up" issue)

Each step every vehicle simultaneously hops to one chosen node (one "visit").
Reward (shared per instance) = serve_bonus * (#newly served) - travel distance,
plus a completion bonus when all customers are served.
"""

from __future__ import annotations

from typing import Dict

import numpy as np
import torch

from .base import BaseCombEnv


class VRPEnv(BaseCombEnv):
    def __init__(
        self,
        B: int,
        device: str = "cpu",
        seed: int = 0,
        n_customers: int = 12,
        n_vehicles: int = 3,
        record: bool = False,
    ) -> None:
        super().__init__(B, device, seed)
        self.N = n_customers
        self.K = n_vehicles
        self.record = record

        self.n_actors = self.K
        self.max_candidates = self.N + 2  # stay + (depot + N customers)
        self.token_dim = 8
        self.cand_dim = 7
        self.max_steps = self.N + 2

        self.serve_bonus = 1.0
        self.travel_coef = 1.0
        self.completion_bonus = 3.0
        self.trunc_penalty = -1.0
        self.animated = False

    # ------------------------------------------------------------------
    def reset(self) -> Dict[str, torch.Tensor]:
        B, N, K = self.B, self.N, self.K
        coords = torch.rand(B, N + 1, 2, generator=self.g).numpy().astype(np.float32)
        coords[:, 0] = 0.5  # depot at center
        self.coords = coords
        self.ddist = np.linalg.norm(coords - coords[:, 0:1], axis=-1).astype(np.float32)  # (B, N+1)
        self.served = np.zeros((B, N + 1), dtype=bool)  # served[:, 0] (depot) stays False
        self.veh_node = np.zeros((B, K), dtype=np.int64)
        self.veh_load = np.zeros((B, K), dtype=np.float32)
        self.total_distance = np.zeros(B, dtype=np.float32)
        self.done_flag = np.zeros(B, dtype=bool)
        self.steps = 0
        self.routes = [[0] for _ in range(K)] if self.record else None
        return self._build_obs()

    # ------------------------------------------------------------------
    def _build_obs(self) -> Dict[str, torch.Tensor]:
        B, N, K = self.B, self.N, self.K
        T = K + (N + 1)
        bidx = np.arange(B)[:, None]
        veh_pos = self.coords[bidx, self.veh_node]  # (B, K, 2)
        veh_ddist = self.ddist[bidx, self.veh_node]  # (B, K)
        served_cust = self.served[:, 1:]
        global_frac = served_cust.mean(axis=1).astype(np.float32)  # (B,)

        # ---- tokens ----
        tok = np.zeros((B, T, self.token_dim), dtype=np.float32)
        tok[:, :K, 0] = 1.0
        tok[:, :K, 3:5] = veh_pos
        tok[:, :K, 5] = veh_ddist
        tok[:, :K, 6] = self.veh_load / N
        tok[:, :K, 7] = global_frac[:, None]
        nb = K
        tok[:, nb:, 3:5] = self.coords
        tok[:, nb:, 5] = self.ddist
        tok[:, nb:, 7] = global_frac[:, None]
        is_cust_unserved = np.zeros((B, N + 1), dtype=np.float32)
        is_cust_unserved[:, 1:] = ~served_cust
        tok[:, nb:, 1] = is_cust_unserved
        tok[:, nb, 2] = 1.0  # depot token

        token_mask = np.zeros((B, T), dtype=bool)
        token_mask[:, nb + 1:] = served_cust  # mask served customers
        value_mask = np.zeros((B, T), dtype=bool)
        value_mask[:, :K] = True

        # ---- candidates ----
        C = self.max_candidates
        cand = np.zeros((B, K, C, self.cand_dim), dtype=np.float32)
        cand[:, :, 0, 0] = 1.0  # stay flag
        cand[:, :, 0, 6] = veh_ddist
        tgt_pos = self.coords[:, None, :, :]  # (B,1,N+1,2)
        dxy = tgt_pos - veh_pos[:, :, None, :]  # (B,K,N+1,2)
        dist = np.linalg.norm(dxy, axis=-1)  # (B,K,N+1)
        nodes = np.arange(N + 1)
        cand[:, :, 1:, 1] = (nodes == 0)[None, None, :]
        cand[:, :, 1:, 2] = (nodes >= 1)[None, None, :]
        cand[:, :, 1:, 3:5] = dxy
        cand[:, :, 1:, 5] = dist
        cand[:, :, 1:, 6] = self.ddist[:, None, :]

        cand_mask = np.zeros((B, K, C), dtype=bool)
        not_current = nodes[None, None, :] != self.veh_node[:, :, None]
        is_cust = nodes >= 1
        cust_valid = (~self.served[:, None, :]) & is_cust[None, None, :] & not_current
        depot_valid = (nodes[None, None, :] == 0) & (self.veh_node[:, :, None] != 0)
        valid = cust_valid | depot_valid
        cand_mask[:, :, 1:] = ~valid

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
        B, N, K = self.B, self.N, self.K
        act = actions.detach().cpu().numpy()  # (B, K)
        bidx = np.arange(B)[:, None]
        veh_pos = self.coords[bidx, self.veh_node]  # (B,K,2)

        move = act >= 1
        tgt = np.where(move, act - 1, self.veh_node)  # (B,K)
        tgt_pos = self.coords[bidx, tgt]
        step_cost = np.where(move, np.linalg.norm(tgt_pos - veh_pos, axis=-1), 0.0).astype(np.float32)

        if self.record:
            for k in range(K):
                if move[0, k]:
                    self.routes[k].append(int(tgt[0, k]))

        served_before = self.served[:, 1:].sum(axis=1)
        newly = move & (tgt >= 1) & (~self.served[bidx, tgt])
        self.veh_load += newly.astype(np.float32)
        bk_b = np.broadcast_to(bidx, (B, K))
        self.served[bk_b[newly], tgt[newly]] = True
        self.veh_node = tgt
        self.total_distance += step_cost.sum(axis=1)
        n_new = self.served[:, 1:].sum(axis=1) - served_before

        reward = self.serve_bonus * n_new - self.travel_coef * step_cost.sum(axis=1)

        all_served = self.served[:, 1:].all(axis=1)
        newly_done = all_served & (~self.done_flag)
        reward[newly_done] += self.completion_bonus
        self.steps += 1
        truncated = (self.steps >= self.max_steps) & (~all_served)
        n_unserved = N - self.served[:, 1:].sum(axis=1)
        reward[truncated] += self.trunc_penalty * n_unserved[truncated]

        done = all_served | (self.steps >= self.max_steps)
        self.done_flag |= done
        reward_t = torch.as_tensor(reward, dtype=torch.float32, device=self.device)
        done_t = torch.as_tensor(done, dtype=torch.bool, device=self.device)
        return self._build_obs(), reward_t, done_t, {}

    # ------------------------------------------------------------------
    def final_metrics(self) -> Dict[str, float]:
        all_served = self.served[:, 1:].all(axis=1)
        comp = float(all_served.mean())
        done_dist = self.total_distance[all_served]
        return {
            "served_frac": float(self.served[:, 1:].mean()),
            "completion_rate": comp,
            "route_len": float(done_dist.mean()) if done_dist.size else float("nan"),
        }

    def snapshot(self) -> dict:
        return {
            "coords": self.coords[0].copy(),
            "served": self.served[0].copy(),
            "routes": [list(r) for r in self.routes] if self.record else None,
            "total_distance": float(self.total_distance[0]),
        }

    # ------------------------------------------------------------------
    @staticmethod
    def draw_static(ax, snapshots, title=""):
        """Draw final routes onto ``ax`` from the last snapshot."""
        snap = snapshots[-1]
        coords = snap["coords"]
        routes = snap["routes"]
        served = snap["served"]
        colors = ["#e6194B", "#3cb44b", "#4363d8", "#f58231", "#911eb4", "#42d4f4"]
        # nodes
        cust = coords[1:]
        served_c = served[1:]
        ax.scatter(cust[served_c, 0], cust[served_c, 1], c="#2a2a2a", s=40, zorder=3, label="served")
        if (~served_c).any():
            ax.scatter(cust[~served_c, 0], cust[~served_c, 1], c="#cccccc", s=40, zorder=3,
                       edgecolors="#888", label="unserved")
        ax.scatter([coords[0, 0]], [coords[0, 1]], c="k", marker="s", s=120, zorder=4, label="depot")
        total = 0.0
        if routes is not None:
            for k, r in enumerate(routes):
                pts = coords[r]
                ax.plot(pts[:, 0], pts[:, 1], "-o", color=colors[k % len(colors)], ms=4,
                        lw=1.8, alpha=0.85, zorder=2, label=f"vehicle {k}")
                total += float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())
        ax.set_title(f"{title}\nroute length = {total:.2f}", fontsize=10)
        ax.set_xlim(-0.05, 1.05)
        ax.set_ylim(-0.05, 1.05)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
