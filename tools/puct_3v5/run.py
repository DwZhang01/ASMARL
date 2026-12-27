"""Evaluate the original hybrid planner for a fixed, systematic subset of 3v5 cities."""

import os
import sys
import time
import json
import argparse
from pathlib import Path
from functools import lru_cache

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"
# Configure thread counts before importing the numerical libraries.
import numpy as np  # noqa: E402
import torch  # noqa: E402
from extensions.strong_evader import evaluate as ev  # noqa: E402

torch.set_num_threads(1)
FAMILIES = {
    "ved": "strong/encdec_raw_spread",
    "ed": "strong/encdec_raw_flee",
    "vjt": "strong/joint_raw_post_spread",
    "jt": "strong/joint_raw_post_flee",
    "vgn_dm": "strong/gnn_diam_spread",
    "gn_dm": "osm_gnn_af_sepcrit_mb2048",
}


class PriorOnly(ev.PolicySpec):
    """Diagnostic. Sample the same truncated, smoothed root prior, without backups."""

    def _neural_root_strategy(self, env, pol):
        def sample(ps, es, cap, t, *, root_actions, root_priors):
            # Match FastMultiPUCTPursuer._select_alt's counter, temperature and RNG.
            # Use prior mass in place of the visit counts. No tree is built.
            pol._ctr += 1
            rng = np.random.default_rng((pol.seed * 2_654_435_761 + pol._ctr) % (2**31 - 1))
            mass = np.asarray(root_priors, np.float64) ** (1.0 / pol.root_temp)
            return root_actions[rng.choice(len(mass), p=mass / mass.sum())], {}

        pol.act = sample
        self.record_extras = lambda: {
            "root_only": True,
            "calls": pol._ctr,
            "temperature": pol.root_temp,
        }
        return super()._neural_root_strategy(env, pol)


@lru_cache(maxsize=1)
def data(scale):
    return ev.load_split("ft_" + scale, "cpu")


@lru_cache(maxsize=1)
def build_env(scale, opponent, T, dev):
    # As in the repository evaluator, reuse the environment across cities.
    pool, k, entries, _ = data(scale)
    env = ev.build_eval_env(
        pool,
        k,
        dict(ev.HEADLINE_ENV_CFG, max_steps=T),
        n_pursuers=3,
        n_evaders=5,
        n_envs=16,
        test_entries=entries,
        device=dev,
    )
    env._rng = torch.Generator(device="cpu")
    ev.make_anchor_free(env)
    ev.low_memory_dist_norm(env)
    ev.install_evader(env, opponent)
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return env


def run_city(job):
    gi, model, seed, opponent, scale, sims, modifier, device = job
    torch.set_num_threads(1)
    tag = f"{scale}:{opponent}:{model}:s{seed}:{sims}{modifier}:{gi}"
    _, _, entries, names = data(scale)
    T = 500 if opponent == "flee" or scale == "small" else 2000
    marks = [t for t in (500, 1000, 2000) if t <= T]
    spec = "nroot:checkpoints/" + FAMILIES[model] + f"_s{seed}:{max(sims, 1)}" + modifier
    factory = PriorOnly if sims == 0 else ev.PolicySpec
    policy = factory(model + f"_s{seed}", spec)
    dev = torch.device(device)
    env = build_env(scale, opponent, T, dev)
    policy.prepare(env, dev)
    entry = ev.common.entries_to([dict(entries[gi])], dev)[0]
    env.rebind_graph(entry)
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    print(time.strftime("%H:%M:%S"), "begin", tag, names[gi], device, flush=True)
    start = time.time()
    strategy = policy.strategy(env, entry, gi, 20261108 + gi)
    env._rng.manual_seed(12345 + gi)
    ev.reseed_evader(env, 12345 + gi)
    norm0 = env._agent_dist_norm
    if policy.dist_norm is not None:
        env._agent_dist_norm = policy.dist_norm
    with torch.no_grad():
        clear, caps = ev.run_episodes(env, strategy, T, marks)
    env._agent_dist_norm = norm0
    row = dict(
        key=tag,
        gi=gi,
        graph=names[gi],
        n_nodes=int(env.n_nodes),
        spec=spec if sims else "prior_only:" + spec.split(":", 1)[1].rsplit(":", 1)[0] + modifier,
        device=device,
        scale=scale,
        evader=opponent,
        horizon=T,
        model=model,
        seed=seed,
        sims=sims,
        modifier=modifier,
        policy_seed=20261108 + gi,
        rng=12345 + gi,
        n_episodes=16,
        clear_t=clear.tolist(),
        caps_at={t: c.tolist() for t, c in caps.items()},
        seconds=round(time.time() - start, 2),
        diagnostics=policy.record_extras(),
    )
    print(time.strftime("%H:%M:%S"), "end", tag, sum(clear > 0), row["seconds"], flush=True)
    return row


if __name__ == "__main__":
    import multiprocessing as mp

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models", nargs="+", choices=FAMILIES, default=["ved"])
    p.add_argument("--seeds", nargs="+", type=int, default=[0])
    p.add_argument(
        "--opponents", nargs="+", choices=["flee", "core_spread"], default=["flee", "core_spread"]
    )
    p.add_argument("--cities", type=int, nargs="+", default=list(range(0, 64, 8)))
    p.add_argument("--scale", choices=["small", "medium", "large"], default="large")
    p.add_argument("--sims", type=int, nargs="+", default=[512])
    p.add_argument("--modifier", default="")
    p.add_argument("--device", default="cpu")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    if min(args.sims) < 0 or (0 in args.sims and args.modifier):
        p.error("Use 0 for the unmodified prior-only control, or a positive search budget")
    if args.workers < 1:
        p.error("Specify a positive number of workers")
    out = Path(args.out)
    if out.suffix != ".jsonl" or out.resolve() == (HERE / "trials.jsonl").resolve():
        p.error("Use a .jsonl output path distinct from the archived trials")
    out.parent.mkdir(exist_ok=True, parents=True)
    done = (
        {json.loads(line)["key"] for line in out.read_text().splitlines()}
        if out.exists()
        else set()
    )
    jobs = [
        (i, m, s, e, args.scale, n, args.modifier, args.device)
        for e in args.opponents
        for s in args.seeds
        for m in args.models
        for n in args.sims
        for i in args.cities
        if f"{args.scale}:{e}:{m}:s{s}:{n}{args.modifier}:{i}" not in done
    ]
    if len(set(jobs)) != len(jobs) or not all(0 <= i < 64 for i in args.cities):
        p.error("Select unique jobs and cities 0 to 63")
    if not jobs:
        sys.exit(0)
    data(args.scale)
    def save(rows):
        with out.open("a") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")
                f.flush()

    if args.workers == 1:
        save(map(run_city, jobs))
    else:
        with mp.get_context().Pool(args.workers) as workers:
            save(workers.imap_unordered(run_city, jobs))
