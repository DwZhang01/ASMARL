"""Job-shop scheduling (JSSP) as a set-valued-action Markov game.

Mapping onto the ASMAT primitive:
    actor agent     -> a machine (dispatcher)
    candidate set   -> {idle} + every *ready* operation that needs this machine
                       (variable: an operation is ready only once its job
                       predecessor has finished -- the classic disjunctive-graph
                       readiness set)
    context tokens  -> the jobs (finished jobs are masked out)
    centralized val -> summed over the machine tokens
    objective       -> minimize makespan (reward = -1 per time unit until done)

Each env step is one time unit: free machines (optionally) start a ready op,
then time advances and running ops tick down.
"""

from __future__ import annotations

from typing import Dict

import numpy as np
import torch

from .base import BaseCombEnv


class JSSPEnv(BaseCombEnv):
    def __init__(
        self,
        B: int,
        device: str = "cpu",
        seed: int = 0,
        n_jobs: int = 4,
        n_machines: int = 3,
        max_dur: int = 5,
        record: bool = False,
    ) -> None:
        super().__init__(B, device, seed)
        self.J = n_jobs
        self.M = n_machines
        self.max_dur = max_dur
        self.record = record

        self.n_actors = self.M
        self.max_candidates = self.J + 1  # idle + one per job
        self.token_dim = 8
        self.cand_dim = 6
        self.max_steps = 40
        self.done_bonus = 2.0
        self.animated = False
        self.norm_work = self.M * self.max_dur

    # ------------------------------------------------------------------
    def reset(self) -> Dict[str, torch.Tensor]:
        B, J, M = self.B, self.J, self.M
        # Each job is a random permutation of the M machines, with durations.
        om = np.zeros((B, J, M), dtype=np.int64)
        for b in range(B):
            for j in range(J):
                om[b, j] = torch.randperm(M, generator=self.g).numpy()
        self.op_machine = om
        self.op_dur = torch.randint(1, self.max_dur + 1, (B, J, M), generator=self.g).numpy().astype(np.int64)
        self.remaining = np.flip(np.cumsum(np.flip(self.op_dur, axis=2), axis=2), axis=2).copy()

        self.job_ptr = np.zeros((B, J), dtype=np.int64)
        self.job_inprog = np.zeros((B, J), dtype=bool)
        self.machine_busy = np.zeros((B, M), dtype=np.int64)
        self.machine_job = np.full((B, M), -1, dtype=np.int64)
        self.time = 0
        self.done_flag = np.zeros(B, dtype=bool)
        self.makespan = np.full(B, self.max_steps, dtype=np.float32)
        self.schedule = [] if self.record else None
        return self._build_obs()

    # ------------------------------------------------------------------
    def _next_op(self):
        ptr = self.job_ptr
        ptr_c = np.clip(ptr, 0, self.M - 1)
        nm = np.take_along_axis(self.op_machine, ptr_c[..., None], 2)[..., 0]
        nd = np.take_along_axis(self.op_dur, ptr_c[..., None], 2)[..., 0]
        jr = np.take_along_axis(self.remaining, ptr_c[..., None], 2)[..., 0]
        done_job = ptr >= self.M
        nm = np.where(done_job, -1, nm)
        nd = np.where(done_job, 0, nd).astype(np.float32)
        jr = np.where(done_job, 0, jr).astype(np.float32)
        ready = (~done_job) & (~self.job_inprog)
        return nm, nd, jr, ready, done_job

    def _build_obs(self) -> Dict[str, torch.Tensor]:
        B, J, M = self.B, self.J, self.M
        T = M + J
        nm, nd, jr, ready, done_job = self._next_op()
        machine_free = self.machine_busy == 0
        global_frac = self.job_ptr.sum(axis=1).astype(np.float32) / (J * M)
        tnorm = self.time / self.max_steps

        tok = np.zeros((B, T, self.token_dim), dtype=np.float32)
        tok[:, :M, 0] = 1.0
        tok[:, :M, 2] = self.machine_busy / self.max_dur
        tok[:, :M, 3] = machine_free.astype(np.float32)
        tok[:, :M, 4] = global_frac[:, None]
        tok[:, :M, 5] = tnorm
        tok[:, M:, 1] = 1.0
        tok[:, M:, 2] = self.job_ptr / M
        tok[:, M:, 3] = self.job_inprog.astype(np.float32)
        tok[:, M:, 4] = global_frac[:, None]
        tok[:, M:, 5] = tnorm
        tok[:, M:, 6] = jr / self.norm_work
        tok[:, M:, 7] = nd / self.max_dur

        token_mask = np.zeros((B, T), dtype=bool)
        token_mask[:, M:] = done_job
        value_mask = np.zeros((B, T), dtype=bool)
        value_mask[:, :M] = True

        C = self.max_candidates
        cand = np.zeros((B, M, C, self.cand_dim), dtype=np.float32)
        cand[:, :, 0, 0] = 1.0
        cand[:, :, 0, 5] = (self.machine_busy / self.max_dur)[:, :, None][..., 0]
        cand[:, :, 1:, 1] = (nd / self.max_dur)[:, None, :]
        cand[:, :, 1:, 2] = (self.job_ptr / M)[:, None, :]
        cand[:, :, 1:, 3] = ready.astype(np.float32)[:, None, :]
        cand[:, :, 1:, 4] = (jr / self.norm_work)[:, None, :]

        m_idx = np.arange(M)
        match = nm[:, None, :] == m_idx[None, :, None]  # (B,M,J)
        valid = machine_free[:, :, None] & ready[:, None, :] & match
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
        act = actions.detach().cpu().numpy()  # (B, M)
        bidx = np.arange(B)

        # --- start ops on free machines that chose a job ---
        start = act >= 1
        machine_free = self.machine_busy == 0
        start = start & machine_free  # safety (busy machines can only idle)
        job_sel = np.where(start, act - 1, -1)
        for m in range(M):
            sm = start[:, m]
            if not sm.any():
                continue
            jobs = job_sel[sm, m]
            rows = bidx[sm]
            ptr = self.job_ptr[rows, jobs]
            dur = self.op_dur[rows, jobs, ptr]
            self.machine_busy[rows, m] = dur
            self.machine_job[rows, m] = jobs
            self.job_inprog[rows, jobs] = True
            if self.record and sm[0]:
                self.schedule.append(
                    {"machine": m, "job": int(job_sel[0, m]), "start": self.time, "dur": int(dur[rows == 0][0])}
                )

        # --- advance one time unit ---
        was_done = self.done_flag.copy()
        self.time += 1
        busy = self.machine_busy > 0
        self.machine_busy[busy] -= 1
        finished = busy & (self.machine_busy == 0)
        for m in range(M):
            fm = finished[:, m]
            if not fm.any():
                continue
            rows = bidx[fm]
            jobs = self.machine_job[rows, m]
            self.job_ptr[rows, jobs] += 1
            self.job_inprog[rows, jobs] = False
            self.machine_job[rows, m] = -1

        all_done = (self.job_ptr >= M).all(axis=1)
        reward = np.where(was_done, 0.0, -1.0).astype(np.float32)
        newly_done = all_done & (~self.done_flag)
        reward[newly_done] += self.done_bonus
        self.makespan[newly_done] = self.time
        self.done_flag |= all_done

        done = all_done | (self.time >= self.max_steps)
        reward_t = torch.as_tensor(reward, dtype=torch.float32, device=self.device)
        done_t = torch.as_tensor(done, dtype=torch.bool, device=self.device)
        return self._build_obs(), reward_t, done_t, {}

    # ------------------------------------------------------------------
    def final_metrics(self) -> Dict[str, float]:
        all_done = (self.job_ptr >= self.M).all(axis=1)
        ms = self.makespan[all_done]
        return {
            "completion_rate": float(all_done.mean()),
            "makespan": float(ms.mean()) if ms.size else float("nan"),
            "ops_done_frac": float(self.job_ptr.sum() / (self.B * self.J * self.M)),
        }

    def snapshot(self) -> dict:
        return {
            "schedule": [dict(s) for s in self.schedule] if self.record else [],
            "M": self.M,
            "J": self.J,
            "time": self.time,
        }

    # ------------------------------------------------------------------
    @staticmethod
    def draw_static(ax, snapshots, title=""):
        snap = snapshots[-1]
        sched = snap["schedule"]
        M, J = snap["M"], snap["J"]
        cmap = ["#e6194B", "#3cb44b", "#4363d8", "#f58231", "#911eb4", "#42d4f4", "#f032e6", "#bfef45"]
        makespan = 0
        for s in sched:
            ax.barh(s["machine"], s["dur"], left=s["start"], height=0.6,
                    color=cmap[s["job"] % len(cmap)], edgecolor="k", linewidth=0.5)
            ax.text(s["start"] + s["dur"] / 2, s["machine"], f"J{s['job']}",
                    ha="center", va="center", fontsize=8, color="w")
            makespan = max(makespan, s["start"] + s["dur"])
        ax.axvline(makespan, color="k", ls="--", lw=1)
        ax.set_yticks(range(M))
        ax.set_yticklabels([f"M{m}" for m in range(M)])
        ax.set_xlabel("time")
        ax.set_title(f"{title}\nmakespan = {makespan}", fontsize=10)
        ax.set_xlim(0, max(makespan + 1, 1))
        ax.invert_yaxis()
