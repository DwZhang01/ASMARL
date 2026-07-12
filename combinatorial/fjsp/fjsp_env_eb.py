"""Event-based FJSP (the FJSP-DRL / L2D-standard formulation).

Instead of unit-time stepping with one actor per machine, this builds the
schedule by *assignment order*: at each step a single dispatcher selects one
(operation, machine) pair to place next; the operation starts at
``max(job_ready_time, machine_free_time)``. There is no time loop -- the episode
is exactly ``J * O`` steps (one per operation), so wall-clock is independent of
the processing-time magnitude and the formulation scales to realistic /
benchmark instance sizes.

ASMAT mapping (single-dispatcher variant of the same primitive):
    actor agent     -> the dispatcher (one global/CLS token)
    candidate set   -> every schedulable (op, machine) pair  (variable length:
                       a not-done job contributes its next op x eligible machines)
    context tokens  -> machines + jobs
    reward          -> -(increment in partial makespan)  (L2D dense reward;
                       telescopes to -makespan)

Variable ``op_count`` batches (e.g. padded Brandimarte instances, or mixed
instance sizes): an env whose jobs are ALL done before the rest of the batch
keeps emitting observations until every env finishes. Per the ``envs/base.py``
contract ("candidate slot 0 is always valid"), ``_build_obs`` unmasks exactly
slot 0 for such finished envs as a dummy action, and ``step`` treats any action
on a finished env as a strict no-op (no state change, reward 0). Rectangular
batches finish all envs simultaneously at step ``J * O``, so this path is never
taken during standard training/eval and their trajectories are unchanged.
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import torch

from envs.base import BaseCombEnv

from .instances import FJSPBatch, generate_fjsp


class FJSPEventEnv(BaseCombEnv):
    def __init__(
        self,
        B: int,
        device: str = "cpu",
        seed: int = 0,
        J: int = 10,
        O: int = 6,
        M: int = 6,
        flex_min: int = 2,
        flex_max: int = 4,
        t_max: int = 20,
        resample: bool = True,
        fixed_batch: Optional[FJSPBatch] = None,
        record: bool = False,
    ) -> None:
        super().__init__(B, device, seed)
        self.J, self.O, self.M = J, O, M
        self.flex_min, self.flex_max, self.t_max = flex_min, flex_max, t_max
        self.resample = resample
        self.fixed_batch = fixed_batch
        self.record = record

        self.n_actors = 1
        self.max_candidates = J * M
        self.token_dim = 7
        self.cand_dim = 9
        self.max_steps = J * O
        self.scale = float(O * t_max)
        self.norm_work = float(O * t_max)
        self.reward_scale = 0.1
        self.animated = False

        self._load_batch(fixed_batch if fixed_batch is not None else self._sample())

    # ------------------------------------------------------------------
    def _sample(self) -> FJSPBatch:
        return generate_fjsp(self.B, self.J, self.O, self.M, self.flex_min,
                             self.flex_max, 1, self.t_max, generator=self.g)

    def _load_batch(self, batch: FJSPBatch) -> None:
        self.elig = batch.elig
        self.proc = batch.proc
        big = self.t_max + 1
        mp = np.where(self.elig, self.proc, big).min(axis=3)
        self.minproc = mp.astype(np.float32)
        self.remwork = np.flip(np.cumsum(np.flip(mp, axis=2), axis=2), axis=2).astype(np.float32)
        self.flex = self.elig.sum(axis=3).astype(np.float32)
        if batch.op_count is None:
            self.op_count = np.full((self.B, self.J), self.O, dtype=np.int64)
        elif batch.op_count.shape[0] == self.B:
            self.op_count = batch.op_count.astype(np.int64)
        else:
            self.op_count = np.broadcast_to(batch.op_count, (self.B, self.J)).astype(np.int64).copy()

    def reset(self) -> Dict[str, torch.Tensor]:
        if self.resample and self.fixed_batch is None:
            self._load_batch(self._sample())
        B, J, M = self.B, self.J, self.M
        self.job_ptr = np.zeros((B, J), dtype=np.int64)
        self.job_ready = np.zeros((B, J), dtype=np.float32)
        self.machine_free = np.zeros((B, M), dtype=np.float32)
        self.steps = 0
        self.schedule = [] if self.record else None
        return self._build_obs()

    # ------------------------------------------------------------------
    def _build_obs(self) -> Dict[str, torch.Tensor]:
        B, J, M = self.B, self.J, self.M
        T = 1 + M + J
        bidx = np.arange(B)[:, None]
        ptr = self.job_ptr
        ptr_c = np.clip(ptr, 0, self.O - 1)
        not_done = ptr < self.op_count
        jr = np.arange(J)[None, :]
        nproc = self.proc[bidx, jr, ptr_c]          # (B,J,M)
        nelig = self.elig[bidx, jr, ptr_c]
        nminp = self.minproc[bidx, jr, ptr_c]        # (B,J)
        nflex = self.flex[bidx, jr, ptr_c]
        rem = np.where(not_done, self.remwork[bidx, jr, ptr_c], 0.0)  # (B,J)

        start = np.maximum(self.job_ready[:, :, None], self.machine_free[:, None, :])  # (B,J,M)
        end = start + nproc
        cmax = np.maximum(self.machine_free.max(1), self.job_ready.max(1))  # (B,)
        frac_done = ptr.sum(1).astype(np.float32) / self.op_count.sum(1)

        tok = np.zeros((B, T, self.token_dim), dtype=np.float32)
        tok[:, 0, 0] = 1.0
        tok[:, 0, 3] = cmax / self.scale
        tok[:, 0, 5] = frac_done
        tok[:, 0, 6] = frac_done
        tok[:, 1:1 + M, 1] = 1.0
        tok[:, 1:1 + M, 3] = self.machine_free / self.scale
        tok[:, 1:1 + M, 5] = frac_done[:, None]
        tok[:, 1 + M:, 2] = 1.0
        tok[:, 1 + M:, 3] = self.job_ready / self.scale
        tok[:, 1 + M:, 4] = rem / self.norm_work
        tok[:, 1 + M:, 5] = frac_done[:, None]
        tok[:, 1 + M:, 6] = ptr / self.O

        token_mask = np.zeros((B, T), dtype=bool)
        token_mask[:, 1 + M:] = ~not_done
        value_mask = np.zeros((B, T), dtype=bool)
        value_mask[:, 0] = True

        valid = not_done[:, :, None] & nelig  # (B,J,M)
        gap = start - self.machine_free[:, None, :]
        is_fast = (nproc <= nminp[:, :, None]) & nelig
        rem_bc = np.broadcast_to(rem[:, :, None], (B, J, M))
        flex_bc = np.broadcast_to(nflex[:, :, None], (B, J, M))
        jr_bc = np.broadcast_to(self.job_ready[:, :, None], (B, J, M))

        feats = np.stack([
            nproc / self.t_max,
            start / self.scale,
            np.broadcast_to(self.machine_free[:, None, :], (B, J, M)) / self.scale,
            jr_bc / self.scale,
            rem_bc / self.norm_work,
            flex_bc / M,
            is_fast.astype(np.float32),
            gap / self.scale,
            end / self.scale,
        ], axis=-1)  # (B,J,M,9)
        cand = feats.reshape(B, 1, J * M, self.cand_dim).astype(np.float32)
        cand_mask = (~valid).reshape(B, 1, J * M)
        # Envs whose jobs are ALL done (possible only in variable-op_count
        # batches finishing at different steps) would emit an all-masked row,
        # which breaks Categorical sampling. Per the base.py contract
        # ("candidate slot 0 is always valid"), expose slot 0 as a dummy
        # action for them; step() turns it into a strict no-op.
        done_envs = (ptr >= self.op_count).all(axis=1)
        if done_envs.any():
            cand_mask[done_envs, :, 0] = False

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
        B, M = self.B, self.M
        a = actions.detach().cpu().numpy().reshape(B)
        bidx = np.arange(B)
        j = a // M
        m = a % M
        # Envs already fully done act on the dummy slot 0 (see _build_obs):
        # strict no-op -- no state change, reward 0. Clip the op index
        # defensively so the gather below never walks past op O-1.
        already_done = (self.job_ptr >= self.op_count).all(axis=1)
        active = ~already_done
        o = np.minimum(self.job_ptr[bidx, j], self.O - 1)
        p = self.proc[bidx, j, o, m].astype(np.float32)

        c_before = np.maximum(self.machine_free.max(1), self.job_ready.max(1))
        start = np.maximum(self.job_ready[bidx, j], self.machine_free[bidx, m])
        end = start + p
        if self.record and active[0]:
            self.schedule.append({"machine": int(m[0]), "job": int(j[0]), "op": int(o[0]),
                                  "start": float(start[0]), "dur": float(p[0])})
        ab = bidx[active]
        self.job_ready[ab, j[active]] = end[active]
        self.machine_free[ab, m[active]] = end[active]
        self.job_ptr[ab, j[active]] += 1
        c_after = np.maximum(self.machine_free.max(1), self.job_ready.max(1))

        reward = np.where(active, -(c_after - c_before) * self.reward_scale, 0.0)
        self.steps += 1
        all_done = (self.job_ptr >= self.op_count).all(axis=1)
        done = all_done | (self.steps >= self.max_steps)
        self.makespan = self.machine_free.max(1).astype(np.float32)
        reward_t = torch.as_tensor(reward, dtype=torch.float32, device=self.device)
        done_t = torch.as_tensor(done, dtype=torch.bool, device=self.device)
        return self._build_obs(), reward_t, done_t, {}

    # ------------------------------------------------------------------
    def final_metrics(self) -> Dict[str, float]:
        ms = self.machine_free.max(1)
        return {"makespan": float(ms.mean()), "makespan_std": float(ms.std())}

    def snapshot(self) -> dict:
        return {"schedule": [dict(s) for s in self.schedule] if self.record else [],
                "M": self.M, "J": self.J, "time": self.steps}

    @staticmethod
    def draw_static(ax, snapshots, title=""):
        from envs.jssp import JSSPEnv
        JSSPEnv.draw_static(ax, snapshots, title=title)
