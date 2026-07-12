"""Multi-agent path finding (MAPF) on a grid -- the cooperative cousin of the
parent project's pursuit-evasion environment (same env minus the adversary).

Mapping onto the ASMAT primitive:
    actor agent     -> a mover
    candidate set   -> {stay} + the free, in-bounds, unoccupied neighbor cells
                       (variable: walls and other agents prune it)
    centralized val -> summed over the agent tokens
    coordination    -> agents must not collide and must not block each other

Reward (shared) = goal_bonus * (#newly arrived) - 0.1 * (#not yet at goal),
plus a bonus when every agent is on its goal.
"""

from __future__ import annotations

from typing import Dict

import numpy as np
import torch

from .base import BaseCombEnv

# stay, up, down, left, right
DIRS = np.array([[0, 0], [-1, 0], [1, 0], [0, -1], [0, 1]], dtype=np.int64)


class MAPFEnv(BaseCombEnv):
    def __init__(
        self,
        B: int,
        device: str = "cpu",
        seed: int = 0,
        grid: int = 8,
        n_agents: int = 4,
        obstacle_p: float = 0.10,
        record: bool = False,
    ) -> None:
        super().__init__(B, device, seed)
        self.G = grid
        self.K = n_agents
        self.obstacle_p = obstacle_p
        self.record = record

        self.n_actors = self.K
        self.max_candidates = 5
        self.token_dim = 8
        self.cand_dim = 5
        self.max_steps = 30
        self.goal_bonus = 2.0
        self.all_done_bonus = 3.0
        self.animated = True

    # ------------------------------------------------------------------
    def reset(self) -> Dict[str, torch.Tensor]:
        B, G, K = self.B, self.G, self.K
        obst = (torch.rand(B, G, G, generator=self.g).numpy() < self.obstacle_p)
        pos = np.zeros((B, K, 2), dtype=np.int64)
        goal = np.zeros((B, K, 2), dtype=np.int64)
        for b in range(B):
            free = np.argwhere(~obst[b])
            sel = free[torch.randperm(len(free), generator=self.g).numpy()[: 2 * K]]
            pos[b] = sel[:K]
            goal[b] = sel[K : 2 * K]
        self.obst = obst
        self.pos = pos
        self.goal = goal
        self.at_goal = (pos == goal).all(axis=2)
        self.done_flag = np.zeros(B, dtype=bool)
        self.steps = 0
        self.history = [self._snap0()] if self.record else None
        return self._build_obs()

    # ------------------------------------------------------------------
    def _occupancy(self):
        B, G, K = self.B, self.G, self.K
        occ = np.zeros((B, G, G), dtype=bool)
        occ[np.arange(B)[:, None], self.pos[:, :, 0], self.pos[:, :, 1]] = True
        return occ

    def _build_obs(self) -> Dict[str, torch.Tensor]:
        B, G, K = self.B, self.G, self.K
        occ = self._occupancy()
        d = (self.goal - self.pos).astype(np.float32)  # (B,K,2)
        manh = np.abs(d).sum(axis=2)  # (B,K)

        tok = np.zeros((B, K, self.token_dim), dtype=np.float32)
        tok[:, :, 0] = self.pos[:, :, 0] / G
        tok[:, :, 1] = self.pos[:, :, 1] / G
        tok[:, :, 2] = self.goal[:, :, 0] / G
        tok[:, :, 3] = self.goal[:, :, 1] / G
        tok[:, :, 4] = d[:, :, 0] / G
        tok[:, :, 5] = d[:, :, 1] / G
        tok[:, :, 6] = manh / (2 * G)
        tok[:, :, 7] = self.at_goal.astype(np.float32)

        token_mask = np.zeros((B, K), dtype=bool)
        value_mask = np.ones((B, K), dtype=bool)

        # candidates: 5 directions
        tgt = self.pos[:, :, None, :] + DIRS[None, None, :, :]  # (B,K,5,2)
        tr, tc = tgt[..., 0], tgt[..., 1]
        in_b = (tr >= 0) & (tr < G) & (tc >= 0) & (tc < G)
        trc = np.clip(tr, 0, G - 1)
        tcc = np.clip(tc, 0, G - 1)
        is_obst = self.obst[np.arange(B)[:, None, None], trc, tcc]
        is_occ = occ[np.arange(B)[:, None, None], trc, tcc]
        dg = (self.goal[:, :, None, :] - tgt).astype(np.float32)
        manh_after = np.abs(dg).sum(axis=3)  # (B,K,5)

        cand = np.zeros((B, K, 5, self.cand_dim), dtype=np.float32)
        cand[:, :, 0, 0] = 1.0  # stay flag
        cand[:, :, :, 1] = dg[..., 0] / G
        cand[:, :, :, 2] = dg[..., 1] / G
        cand[:, :, :, 3] = manh_after / (2 * G)
        cand[:, :, :, 4] = is_obst.astype(np.float32)

        move_valid = in_b & (~is_obst) & (~is_occ)
        move_valid[:, :, 0] = True  # stay always valid
        # frozen at goal: only stay
        frozen = self.at_goal[:, :, None] & (np.arange(5)[None, None, :] > 0)
        move_valid = move_valid & (~frozen)
        cand_mask = ~move_valid
        cand_mask[:, :, 0] = False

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
        B, G, K = self.B, self.G, self.K
        act = actions.detach().cpu().numpy()  # (B,K)
        delta = DIRS[act]  # (B,K,2)
        tgt = self.pos + delta
        # resolve vertex collisions: agents sharing a target cell all stay
        tcode = tgt[:, :, 0] * G + tgt[:, :, 1]
        counts = np.zeros((B, G * G), dtype=np.int64)
        np.add.at(counts, (np.arange(B)[:, None], tcode), 1)
        contested = counts[np.arange(B)[:, None], tcode] > 1
        tgt = np.where(contested[:, :, None], self.pos, tgt)

        at_before = self.at_goal.copy()
        self.pos = tgt
        self.at_goal = (self.pos == self.goal).all(axis=2)
        self.steps += 1
        if self.record:
            self.history.append(self._snap0())

        newly = (~at_before) & self.at_goal
        not_done = (~self.at_goal).sum(axis=1)
        reward = self.goal_bonus * newly.sum(axis=1).astype(np.float32) - 0.1 * not_done
        all_done = self.at_goal.all(axis=1)
        newly_all = all_done & (~self.done_flag)
        reward[newly_all] += self.all_done_bonus
        self.done_flag |= all_done

        done = all_done | (self.steps >= self.max_steps)
        reward_t = torch.as_tensor(reward, dtype=torch.float32, device=self.device)
        done_t = torch.as_tensor(done, dtype=torch.bool, device=self.device)
        return self._build_obs(), reward_t, done_t, {}

    # ------------------------------------------------------------------
    def final_metrics(self) -> Dict[str, float]:
        return {
            "all_reach_rate": float(self.at_goal.all(axis=1).mean()),
            "agent_reach_frac": float(self.at_goal.mean()),
            "avg_steps": float(self.steps),
        }

    def _snap0(self) -> dict:
        return {
            "G": self.G,
            "obst": self.obst[0].copy(),
            "pos": self.pos[0].copy(),
            "goal": self.goal[0].copy(),
            "at_goal": self.at_goal[0].copy(),
        }

    def snapshot(self) -> dict:
        return self._snap0()

    # ------------------------------------------------------------------
    @staticmethod
    def draw_frame(ax, snap, title=""):
        G = snap["G"]
        obst = snap["obst"]
        pos = snap["pos"]
        goal = snap["goal"]
        colors = ["#e6194B", "#3cb44b", "#4363d8", "#f58231", "#911eb4", "#42d4f4"]
        ax.imshow(obst, cmap="Greys", vmin=0, vmax=1, origin="upper", extent=(0, G, G, 0))
        for k in range(len(pos)):
            c = colors[k % len(colors)]
            ax.scatter(goal[k, 1] + 0.5, goal[k, 0] + 0.5, marker="*", s=220, c=c,
                       edgecolors="k", linewidths=0.5, zorder=2)
            ax.scatter(pos[k, 1] + 0.5, pos[k, 0] + 0.5, marker="o", s=160, c=c,
                       edgecolors="k", linewidths=1.0, zorder=3)
        ax.set_xticks(range(G + 1))
        ax.set_yticks(range(G + 1))
        ax.set_xticklabels([])
        ax.set_yticklabels([])
        ax.grid(True, color="#bbbbbb", lw=0.5)
        ax.set_xlim(0, G)
        ax.set_ylim(G, 0)
        ax.set_aspect("equal")
        n_reached = int(snap["at_goal"].sum())
        ax.set_title(f"{title}  reached {n_reached}/{len(pos)}", fontsize=10)
