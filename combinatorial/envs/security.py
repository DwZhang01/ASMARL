"""Security game on a graph: a defender team intercepts a goal-directed
attacker before it reaches a protected target.

This is the adversarial member of the family -- it keeps the parent project's
graph + pursuit structure but swaps the prize: instead of "catch a fleeing
evader" it is "stop an attacker from reaching a high-value target", the classic
Stackelberg / green-security-game framing.

Mapping onto the ASMAT primitive:
    actor agent     -> a defender / patroller
    candidate set   -> {stay} + graph neighbors (variable degree)
    context tokens  -> the attacker + the protected target nodes
    centralized val -> summed over the defender tokens
    adversary       -> a SCRIPTED best-response attacker: greedily steps toward
                       its target along shortest paths while avoiding
                       defender-occupied nodes. (Replacing this heuristic with a
                       learned, self-play / PSRO attacker is the upgrade path --
                       that is exactly the parent project's machinery.)

Reward (shared, defender team): +R on interception, -R if the attacker breaches
a target, with potential-based shaping on the attacker's distance-to-target so
blocking and detouring the attacker is rewarded along the way.
"""

from __future__ import annotations

from typing import Dict

import numpy as np
import torch

from .base import BaseCombEnv
from .graph_utils import build_graph, draw_graph_base


class SecurityEnv(BaseCombEnv):
    def __init__(
        self,
        B: int,
        device: str = "cpu",
        seed: int = 0,
        n_defenders: int = 3,
        n_targets: int = 2,
        n_landmarks: int = 6,
        record: bool = False,
    ) -> None:
        super().__init__(B, device, seed)
        self.gs = build_graph("random", seed=seed, n_landmarks=n_landmarks, n_nodes=30, edge_prob=0.12)
        self.N = self.gs.n_nodes
        self.K = n_defenders
        self.n_targets = n_targets
        self.L = self.gs.anchor.shape[1]
        self.record = record
        self.targets = self.gs.landmarks[:n_targets].copy()  # spread-out protected nodes
        finite = self.gs.dist[self.gs.dist <= self.N]
        self.diam = float(finite.max()) if finite.size else 1.0

        self.n_actors = self.K
        self.max_candidates = self.gs.max_actions
        self.token_dim = self.L + 4
        self.cand_dim = self.L + 3
        self.max_steps = 25

        self.R_int = 10.0
        self.R_breach = 10.0
        self.step_penalty = 0.1
        self.shape_coef = 0.5
        self.animated = True

    # ------------------------------------------------------------------
    def reset(self) -> Dict[str, torch.Tensor]:
        B, N, K = self.B, self.N, self.K
        dist = self.gs.dist
        self.def_pos = np.zeros((B, K), dtype=np.int64)
        self.att_pos = np.zeros(B, dtype=np.int64)
        self.att_target = np.zeros(B, dtype=np.int64)
        target_set = set(self.targets.tolist())
        for b in range(B):
            # attacker spawns >= 3 hops from its (nearest) target
            while True:
                a = int(torch.randint(N, (1,), generator=self.g).item())
                if a in target_set:
                    continue
                dt = dist[a, self.targets]
                if dt.min() >= 3:
                    self.att_pos[b] = a
                    self.att_target[b] = int(self.targets[int(dt.argmin())])
                    break
            free = [v for v in range(N) if v != a and v not in target_set]
            sel = np.array(free)[torch.randperm(len(free), generator=self.g).numpy()[:K]]
            self.def_pos[b] = sel
        self.status = np.zeros(B, dtype=np.int64)  # 0 ongoing, 1 intercepted, 2 breach
        self.done_flag = np.zeros(B, dtype=bool)
        self.steps = 0
        self.history = [self._snap0()] if self.record else None
        return self._build_obs()

    # ------------------------------------------------------------------
    def _build_obs(self) -> Dict[str, torch.Tensor]:
        B, N, K, L = self.B, self.N, self.K, self.L
        anchor = self.gs.anchor
        dist = self.gs.dist
        bidx = np.arange(B)

        T = K + 1 + self.n_targets
        tok = np.zeros((B, T, self.token_dim), dtype=np.float32)
        # defenders
        tok[:, :K, :L] = anchor[self.def_pos]
        tok[:, :K, L] = 1.0
        tok[:, :K, L + 3] = dist[self.def_pos, self.att_pos[:, None]] / self.diam
        # attacker
        tok[:, K, :L] = anchor[self.att_pos]
        tok[:, K, L + 1] = 1.0
        tok[:, K, L + 3] = dist[self.att_pos, self.att_target] / self.diam
        # targets
        tok[:, K + 1:, :L] = anchor[self.targets][None]
        tok[:, K + 1:, L + 2] = 1.0
        tok[:, K + 1:, L + 3] = 1.0

        token_mask = np.zeros((B, T), dtype=bool)
        value_mask = np.zeros((B, T), dtype=bool)
        value_mask[:, :K] = True

        C = self.max_candidates
        slots = self.gs.padded_adj[self.def_pos]  # (B,K,C)
        safe = np.clip(slots, 0, N - 1)
        valid = self.gs.valid_mask[self.def_pos]
        cand = np.zeros((B, K, C, self.cand_dim), dtype=np.float32)
        cand[:, :, :, :L] = anchor[safe] * valid[..., None]
        cand[:, :, 0, L] = 1.0  # stay
        d_att = dist[safe, self.att_pos[:, None, None]] / self.diam  # (B,K,C)
        cand[:, :, :, L + 1] = d_att * valid
        is_target = np.isin(safe, self.targets)
        cand[:, :, :, L + 2] = is_target.astype(np.float32) * valid
        cand_mask = ~valid

        to = lambda a, t: torch.as_tensor(a, dtype=t, device=self.device)
        return {
            "tokens": to(tok, torch.float32),
            "token_mask": to(token_mask, torch.bool),
            "value_mask": to(value_mask, torch.bool),
            "candidates": to(cand, torch.float32),
            "cand_mask": to(cand_mask, torch.bool),
        }

    # ------------------------------------------------------------------
    def _attacker_step(self, intercepted):
        """Greedy shortest-path attacker that avoids defender-occupied nodes."""
        dist = self.gs.dist
        adj = self.gs.adjacency
        for b in range(self.B):
            if intercepted[b] or self.done_flag[b]:
                continue
            a = int(self.att_pos[b])
            t = int(self.att_target[b])
            defs = set(self.def_pos[b].tolist())
            options = [a] + [w for w in adj[a] if w not in defs]
            best = min(options, key=lambda w: dist[w, t])
            self.att_pos[b] = best

    def step(self, actions: torch.Tensor):
        B, N, K = self.B, self.N, self.K
        act = actions.detach().cpu().numpy()
        bidx = np.arange(B)
        dist = self.gs.dist

        # 1. defenders move
        tgt = self.gs.padded_adj[self.def_pos, act]
        tgt = np.where(tgt < 0, self.def_pos, tgt)
        self.def_pos = tgt

        d_before = dist[self.att_pos, self.att_target].astype(np.float32)

        # 2. interception (a defender stepped onto the attacker's node)
        def_at = np.zeros((B, N), dtype=bool)
        def_at[bidx[:, None], self.def_pos] = True
        intercepted = def_at[bidx, self.att_pos] & (~self.done_flag)

        # 3. attacker best-responds
        self._attacker_step(intercepted)
        breach = (self.att_pos == self.att_target) & (~intercepted) & (~self.done_flag)
        d_after = dist[self.att_pos, self.att_target].astype(np.float32)

        # 4. reward
        reward = -self.step_penalty + self.shape_coef * (d_after - d_before)
        reward = reward.astype(np.float32)
        reward[intercepted] = self.R_int
        reward[breach] = -self.R_breach

        self.status[intercepted] = 1
        self.status[breach] = 2
        self.steps += 1
        if self.record:
            self.history.append(self._snap0())

        new_done = intercepted | breach
        self.done_flag |= new_done
        done = self.done_flag | (self.steps >= self.max_steps)
        reward_t = torch.as_tensor(reward, dtype=torch.float32, device=self.device)
        done_t = torch.as_tensor(done, dtype=torch.bool, device=self.device)
        return self._build_obs(), reward_t, done_t, {}

    # ------------------------------------------------------------------
    def final_metrics(self) -> Dict[str, float]:
        return {
            "intercept_rate": float((self.status == 1).mean()),
            "breach_rate": float((self.status == 2).mean()),
            "timeout_rate": float((self.status == 0).mean()),
        }

    def _snap0(self) -> dict:
        return {
            "gs": self.gs,
            "def_pos": self.def_pos[0].copy(),
            "att_pos": int(self.att_pos[0]),
            "att_target": int(self.att_target[0]),
            "targets": self.targets.copy(),
            "status": int(self.status[0]),
        }

    def snapshot(self) -> dict:
        return self._snap0()

    # ------------------------------------------------------------------
    @staticmethod
    def draw_frame(ax, snap, title=""):
        gs = snap["gs"]
        colors = ["#e8e8e8"] * gs.n_nodes
        draw_graph_base(ax, gs, colors)
        pos = gs.pos
        tg = snap["targets"]
        ax.scatter(pos[tg, 0], pos[tg, 1], marker="*", s=300, c="#16A085",
                   edgecolors="k", linewidths=0.6, zorder=3, label="target")
        df = snap["def_pos"]
        ax.scatter(pos[df, 0], pos[df, 1], marker="s", s=150, c="#2196F3",
                   edgecolors="k", linewidths=1.0, zorder=4, label="defender")
        a = snap["att_pos"]
        ax.scatter([pos[a, 0]], [pos[a, 1]], marker="v", s=170, c="#F44336",
                   edgecolors="k", linewidths=1.0, zorder=5, label="attacker")
        status = {0: "patrolling", 1: "INTERCEPTED", 2: "BREACH"}[snap["status"]]
        ax.set_title(f"{title}  [{status}]", fontsize=10)
