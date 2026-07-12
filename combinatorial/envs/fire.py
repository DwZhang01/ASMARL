"""Fire / contamination containment on a graph.

Ported from ``extensions/fire_containment/fire_env.py`` into the standalone
``combinatorial`` ASMAT style (BaseCombEnv + the shared ASMATModel). Same
dynamics as the extension, same per-step ordering:

    actor agent     -> a firefighter (the parent project's "pursuer")
    candidate set   -> {stay} + graph neighbors it can step to (variable degree)
    context tokens  -> the mobile infectors (captured ones are masked)
    centralized val -> summed over the firefighter tokens
    objective       -> clear every infected node AND capture every infector

Mobile infectors leave a *persistent* infection trail (every node they sit on
becomes infected). A firefighter stepping onto an infected node extinguishes it;
co-located with an infector it captures the source. Reward (shared) =
extinguish_r * (#cleared) + capture_r * (#captured) - step_penalty
+ all_clear_bonus when fully contained.
"""

from __future__ import annotations

from typing import Dict

import numpy as np
import torch

from .base import BaseCombEnv
from .graph_utils import build_graph, draw_graph_base


class FireEnv(BaseCombEnv):
    def __init__(
        self,
        B: int,
        device: str = "cpu",
        seed: int = 0,
        graph_kind: str = "grid",
        n_firefighters: int = 3,
        n_infectors: int = 2,
        n_landmarks: int = 6,
        record: bool = False,
    ) -> None:
        super().__init__(B, device, seed)
        self.gs = build_graph(graph_kind, seed=seed, n_landmarks=n_landmarks, rows=6, cols=6)
        self.N = self.gs.n_nodes
        self.K = n_firefighters
        self.M = n_infectors
        self.L = self.gs.anchor.shape[1]
        self.record = record

        self.n_actors = self.K
        self.max_candidates = self.gs.max_actions
        self.token_dim = self.L + 4
        self.cand_dim = self.L + 3
        self.max_steps = 40

        # Reward designed to be farm-proof: a small extinguish gradient, a
        # dominant capture reward (removing the source), and a per-step penalty
        # on *standing* infected nodes so keeping the fire alive is never
        # profitable (the failure mode of a pure per-extinguish reward).
        self.ext_r = 0.2
        self.cap_r = 3.0
        self.infected_penalty = 0.3
        self.step_penalty = 0.02
        self.all_clear_bonus = 10.0
        self.animated = True

    # ------------------------------------------------------------------
    def reset(self) -> Dict[str, torch.Tensor]:
        B, N, K, M = self.B, self.N, self.K, self.M
        scores = torch.rand(B, N, generator=self.g).numpy()
        order = np.argsort(-scores, axis=1)
        self.ff_pos = order[:, :K].copy()
        self.inf_pos = order[:, K : K + M].copy()
        self.captured = np.zeros((B, M), dtype=bool)
        self.infected = np.zeros((B, N), dtype=bool)
        bidx = np.arange(B)[:, None]
        self.infected[bidx, self.inf_pos] = True
        self.done_flag = np.zeros(B, dtype=bool)
        self.steps = 0
        self.history = [self._snap0()] if self.record else None
        return self._build_obs()

    # ------------------------------------------------------------------
    def _ff_at_node(self):
        occ = np.zeros((self.B, self.N), dtype=bool)
        occ[np.arange(self.B)[:, None], self.ff_pos] = True
        return occ

    def _infector_at_node(self):
        occ = np.zeros((self.B, self.N), dtype=bool)
        active = ~self.captured
        b = np.broadcast_to(np.arange(self.B)[:, None], self.inf_pos.shape)
        occ[b[active], self.inf_pos[active]] = True
        return occ

    def _build_obs(self) -> Dict[str, torch.Tensor]:
        B, N, K, M, L = self.B, self.N, self.K, self.M, self.L
        bidx = np.arange(B)[:, None]
        anchor = self.gs.anchor
        global_frac = self.infected.mean(axis=1).astype(np.float32)
        active = ~self.captured

        T = K + M
        tok = np.zeros((B, T, self.token_dim), dtype=np.float32)
        # firefighters
        tok[:, :K, :L] = anchor[self.ff_pos]
        tok[:, :K, L] = 1.0
        tok[:, :K, L + 2] = self.infected[bidx, self.ff_pos].astype(np.float32)
        tok[:, :K, L + 3] = global_frac[:, None]
        # infectors
        af = active.astype(np.float32)[:, :, None]
        tok[:, K:, :L] = anchor[self.inf_pos] * af
        tok[:, K:, L + 1] = active.astype(np.float32)
        tok[:, K:, L + 2] = active.astype(np.float32)  # an active infector sits on an infected node
        tok[:, K:, L + 3] = global_frac[:, None]

        token_mask = np.zeros((B, T), dtype=bool)
        token_mask[:, K:] = self.captured
        value_mask = np.zeros((B, T), dtype=bool)
        value_mask[:, :K] = True

        # candidates: graph neighbors (padded), col 0 = stay
        C = self.max_candidates
        slots = self.gs.padded_adj[self.ff_pos]  # (B,K,C)
        safe = np.clip(slots, 0, N - 1)
        valid = self.gs.valid_mask[self.ff_pos]  # (B,K,C)
        inf_at = self._infector_at_node()

        cand = np.zeros((B, K, C, self.cand_dim), dtype=np.float32)
        cand[:, :, :, :L] = anchor[safe] * valid[..., None]
        cand[:, :, 0, L] = 1.0  # stay flag
        cand[:, :, :, L + 1] = self.infected[bidx[..., None], safe].astype(np.float32) * valid
        cand[:, :, :, L + 2] = inf_at[bidx[..., None], safe].astype(np.float32) * valid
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
    def step(self, actions: torch.Tensor):
        B, N, K, M = self.B, self.N, self.K, self.M
        act = actions.detach().cpu().numpy()
        bidx = np.arange(B)[:, None]

        # 1. refresh infection at infectors' current nodes
        self.infected[bidx, self.inf_pos] |= (~self.captured)

        # 2. move firefighters
        tgt = self.gs.padded_adj[self.ff_pos, act]
        tgt = np.where(tgt < 0, self.ff_pos, tgt)
        self.ff_pos = tgt

        # 3. extinguish
        ff_at = self._ff_at_node()
        extinguished = self.infected & ff_at
        n_ext = extinguished.sum(axis=1).astype(np.float32)
        self.infected &= ~extinguished

        # 4. capture infectors
        newly_cap = (~self.captured) & ff_at[bidx, self.inf_pos]
        self.captured |= newly_cap
        n_cap = newly_cap.sum(axis=1).astype(np.float32)

        # 5. move infectors (random neighbour, prefer to spread)
        scores = torch.rand(B, M, self.max_candidates, generator=self.g).numpy()
        vmask = self.gs.valid_mask[self.inf_pos]
        scores[~vmask] = -np.inf
        scores[:, :, 0] -= 1.0
        slot = scores.argmax(axis=2)
        new_inf = self.gs.padded_adj[self.inf_pos, slot]
        self.inf_pos = np.where(self.captured, self.inf_pos, new_inf)

        # 6. re-infect at new infector nodes
        self.infected[bidx, self.inf_pos] |= (~self.captured)

        self.steps += 1
        if self.record:
            self.history.append(self._snap0())

        n_infected = self.infected.sum(axis=1).astype(np.float32)
        all_clear = (~self.infected.any(axis=1)) & self.captured.all(axis=1)
        newly_clear = all_clear & (~self.done_flag)
        reward = (n_ext * self.ext_r + n_cap * self.cap_r
                  - self.infected_penalty * n_infected
                  - self.step_penalty
                  + newly_clear.astype(np.float32) * self.all_clear_bonus)
        self.done_flag |= all_clear

        done = all_clear | (self.steps >= self.max_steps)
        reward_t = torch.as_tensor(reward, dtype=torch.float32, device=self.device)
        done_t = torch.as_tensor(done, dtype=torch.bool, device=self.device)
        return self._build_obs(), reward_t, done_t, {}

    # ------------------------------------------------------------------
    def final_metrics(self) -> Dict[str, float]:
        all_clear = (~self.infected.any(axis=1)) & self.captured.all(axis=1)
        return {
            "clear_rate": float(all_clear.mean()),
            "infected_remaining": float(self.infected.sum(axis=1).mean()),
            "capture_rate": float(self.captured.mean()),
        }

    def _snap0(self) -> dict:
        return {
            "gs": self.gs,
            "infected": self.infected[0].copy(),
            "ff_pos": self.ff_pos[0].copy(),
            "inf_pos": self.inf_pos[0].copy(),
            "captured": self.captured[0].copy(),
        }

    def snapshot(self) -> dict:
        return self._snap0()

    # ------------------------------------------------------------------
    @staticmethod
    def draw_frame(ax, snap, title=""):
        gs = snap["gs"]
        infected = snap["infected"]
        colors = np.array(["#e8e8e8"] * gs.n_nodes, dtype=object)
        colors[infected] = "#ff7043"  # fire orange
        draw_graph_base(ax, gs, list(colors))
        pos = gs.pos
        ff = snap["ff_pos"]
        ax.scatter(pos[ff, 0], pos[ff, 1], marker="s", s=150, c="#2196F3",
                   edgecolors="k", linewidths=1.0, zorder=4, label="firefighter")
        inf = snap["inf_pos"]
        cap = snap["captured"]
        if (~cap).any():
            ax.scatter(pos[inf[~cap], 0], pos[inf[~cap], 1], marker="v", s=140, c="#B71C1C",
                       edgecolors="k", linewidths=1.0, zorder=4, label="infector")
        if cap.any():
            ax.scatter(pos[inf[cap], 0], pos[inf[cap], 1], marker="v", s=140, c="#F1C40F",
                       edgecolors="k", linewidths=1.0, zorder=4, label="captured")
        ax.set_title(f"{title}  infected={int(infected.sum())} cap={int(cap.sum())}/{len(cap)}",
                     fontsize=10)
