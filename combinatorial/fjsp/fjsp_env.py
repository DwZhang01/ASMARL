"""Flexible Job-Shop Scheduling environment (formal version).

Upgrades the toy ``envs/jssp.py`` demo to genuine FJSP:

* **Flexible routing**: each operation is eligible on a *subset* of machines,
  with **machine-dependent** processing times. The policy chooses both the
  sequence and the assignment.
* **Assignment contention**: when several free machines pick the same job in one
  step, the fastest (min proc-time) machine wins and the others idle -- the
  flexible-assignment analogue of the parent project's "don't pile up".
* **Distribution training**: a fresh batch of random instances is sampled every
  ``reset`` (``resample=True``); evaluation passes a fixed held-out batch.

Mapping onto the ASMAT primitive is unchanged from the demo: actor = machine,
candidate set = {idle} + ready+eligible operations, value summed over machines.
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import torch

from envs.base import BaseCombEnv

from .instances import FJSPBatch, generate_fjsp


class FJSPEnv(BaseCombEnv):
    def __init__(
        self,
        B: int,
        device: str = "cpu",
        seed: int = 0,
        J: int = 6,
        O: int = 5,
        M: int = 5,
        flex_min: int = 2,
        flex_max: int = 4,
        t_max: int = 9,
        max_steps: int = 80,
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

        self.n_actors = M
        self.max_candidates = J + 1
        self.token_dim = 8
        self.cand_dim = 6
        self.max_steps = max_steps
        self.done_bonus = 5.0
        self.norm_work = O * t_max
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
        mp = np.where(self.elig, self.proc, big).min(axis=3)  # (B,J,O) min proc per op
        self.minproc = mp.astype(np.float32)
        self.remwork = np.flip(np.cumsum(np.flip(mp, axis=2), axis=2), axis=2).astype(np.float32)
        self.flex = self.elig.sum(axis=3).astype(np.float32)  # (B,J,O)

    def reset(self) -> Dict[str, torch.Tensor]:
        if self.resample and self.fixed_batch is None:
            self._load_batch(self._sample())
        B, J, M = self.B, self.J, self.M
        self.job_ptr = np.zeros((B, J), dtype=np.int64)
        self.job_inprog = np.zeros((B, J), dtype=bool)
        self.machine_busy = np.zeros((B, M), dtype=np.int64)
        self.machine_job = np.full((B, M), -1, dtype=np.int64)
        self.machine_op = np.full((B, M), -1, dtype=np.int64)
        self.time = 0
        self.done_flag = np.zeros(B, dtype=bool)
        self.makespan = np.full(B, self.max_steps, dtype=np.float32)
        self.schedule = [] if self.record else None
        return self._build_obs()

    # ------------------------------------------------------------------
    def _next_op(self):
        ptr = self.job_ptr
        ptr_c = np.clip(ptr, 0, self.O - 1)
        bidx = np.arange(self.B)[:, None]
        nproc = self.proc[bidx, np.arange(self.J)[None, :], ptr_c]   # (B,J,M)
        nelig = self.elig[bidx, np.arange(self.J)[None, :], ptr_c]   # (B,J,M)
        nminp = self.minproc[bidx, np.arange(self.J)[None, :], ptr_c]
        nflex = self.flex[bidx, np.arange(self.J)[None, :], ptr_c]
        rem = self.remwork[bidx, np.arange(self.J)[None, :], ptr_c]
        done_job = ptr >= self.O
        ready = (~done_job) & (~self.job_inprog)
        return nproc, nelig, nminp, nflex, rem, done_job, ready

    def _build_obs(self) -> Dict[str, torch.Tensor]:
        B, J, M = self.B, self.J, self.M
        T = M + J
        nproc, nelig, nminp, nflex, rem, done_job, ready = self._next_op()
        machine_free = self.machine_busy == 0
        global_frac = self.job_ptr.sum(axis=1).astype(np.float32) / (J * self.O)
        tnorm = self.time / self.max_steps

        tok = np.zeros((B, T, self.token_dim), dtype=np.float32)
        tok[:, :M, 0] = 1.0
        tok[:, :M, 2] = self.machine_busy / self.t_max
        tok[:, :M, 3] = machine_free.astype(np.float32)
        tok[:, :M, 4] = global_frac[:, None]
        tok[:, :M, 5] = tnorm
        tok[:, M:, 1] = 1.0
        tok[:, M:, 2] = self.job_ptr / self.O
        tok[:, M:, 3] = self.job_inprog.astype(np.float32)
        tok[:, M:, 4] = global_frac[:, None]
        tok[:, M:, 5] = tnorm
        tok[:, M:, 6] = rem / self.norm_work
        tok[:, M:, 7] = nminp / self.t_max

        token_mask = np.zeros((B, T), dtype=bool)
        token_mask[:, M:] = done_job
        value_mask = np.zeros((B, T), dtype=bool)
        value_mask[:, :M] = True

        C = self.max_candidates
        cand = np.zeros((B, M, C, self.cand_dim), dtype=np.float32)
        cand[:, :, 0, 0] = 1.0  # idle
        # per-machine proc time for assigning job j's next op to machine m
        proc_jm = np.transpose(nproc, (0, 2, 1))  # (B,M,J)
        elig_jm = np.transpose(nelig, (0, 2, 1))  # (B,M,J)
        cand[:, :, 1:, 1] = proc_jm / self.t_max
        cand[:, :, 1:, 2] = (self.job_ptr / self.O)[:, None, :]
        cand[:, :, 1:, 3] = (rem / self.norm_work)[:, None, :]
        cand[:, :, 1:, 4] = (nflex / M)[:, None, :]
        is_fastest = (proc_jm <= nminp[:, None, :]) & elig_jm
        cand[:, :, 1:, 5] = is_fastest.astype(np.float32)

        valid = machine_free[:, :, None] & ready[:, None, :] & elig_jm  # (B,M,J)
        cand_mask = np.zeros((B, M, C), dtype=bool)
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
        B, J, M = self.B, self.J, self.M
        act = actions.detach().cpu().numpy()  # (B,M)
        machine_free = self.machine_busy == 0
        start = (act >= 1) & machine_free
        job_sel = np.where(start, act - 1, -1)

        was_done = self.done_flag.copy()
        # start ops with assignment-contention resolution (fastest machine wins)
        for b in range(B):
            chosen = {}  # job -> (machine, proc)
            for m in range(M):
                if not start[b, m]:
                    continue
                j = int(job_sel[b, m])
                o = int(self.job_ptr[b, j])
                p = int(self.proc[b, j, o, m])
                if j not in chosen or p < chosen[j][1]:
                    chosen[j] = (m, p)
            for j, (m, p) in chosen.items():
                o = int(self.job_ptr[b, j])
                self.machine_busy[b, m] = p
                self.machine_job[b, m] = j
                self.machine_op[b, m] = o
                self.job_inprog[b, j] = True
                if self.record and b == 0:
                    self.schedule.append({"machine": m, "job": j, "op": o, "start": self.time, "dur": p})

        # advance one time unit
        self.time += 1
        busy = self.machine_busy > 0
        self.machine_busy[busy] -= 1
        finished = busy & (self.machine_busy == 0)
        bidx = np.arange(B)
        for m in range(M):
            fm = finished[:, m]
            if not fm.any():
                continue
            rows = bidx[fm]
            jobs = self.machine_job[rows, m]
            self.job_ptr[rows, jobs] += 1
            self.job_inprog[rows, jobs] = False
            self.machine_job[rows, m] = -1
            self.machine_op[rows, m] = -1

        all_done = (self.job_ptr >= self.O).all(axis=1)
        reward = np.where(was_done, 0.0, -1.0).astype(np.float32)
        newly = all_done & (~self.done_flag)
        reward[newly] += self.done_bonus
        self.makespan[newly] = self.time
        self.done_flag |= all_done

        done = all_done | (self.time >= self.max_steps)
        reward_t = torch.as_tensor(reward, dtype=torch.float32, device=self.device)
        done_t = torch.as_tensor(done, dtype=torch.bool, device=self.device)
        return self._build_obs(), reward_t, done_t, {}

    # ------------------------------------------------------------------
    def final_metrics(self) -> Dict[str, float]:
        all_done = (self.job_ptr >= self.O).all(axis=1)
        ms = self.makespan[all_done]
        return {
            "completion_rate": float(all_done.mean()),
            "makespan": float(ms.mean()) if ms.size else float("nan"),
        }

    def snapshot(self) -> dict:
        return {"schedule": [dict(s) for s in self.schedule] if self.record else [],
                "M": self.M, "J": self.J, "time": self.time}

    @staticmethod
    def draw_static(ax, snapshots, title=""):
        from envs.jssp import JSSPEnv
        JSSPEnv.draw_static(ax, snapshots, title=title)
