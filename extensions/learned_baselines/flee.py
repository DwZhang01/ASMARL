"""Print, run or verify the December Flee-trained baseline experiments.

Run at the repository root. Commands are printed unless --run or --verify is set.

    python -m extensions.learned_baselines.flee train --methods as_set
    python -m extensions.learned_baselines.flee eval --methods qplex as_qplex
    python -m extensions.learned_baselines.flee scale
    python -m extensions.learned_baselines.flee all --verify

Use the baselines checkpoint and results archives for verification. Training
and evaluation default to CUDA. Select one visible GPU for scale_b. Existing
outputs are skipped by --run. Use a fresh checkout for a complete rerun.
"""
import argparse
import json
import shlex
import subprocess
import sys
from pathlib import Path

OUT = Path("results/flee_20261224")
EXTRA = Path("results/as_flee_final_eval_20261225")
BASE = Path("checkpoints/baselines")
SEEDS = (0, 1, 3)
STEPS = 50_000_000
# Checkpoint tag, training flags, evaluation modifier, scale_b method name.
# The AS-QPLEX sampler in scale_b splits greedy mass evenly among ties.
METHODS = {
    "as_set": ("as_set", "--lr 0.0003", "", None),
    "as_ippo": ("as_ippo_tuned", "--lr 0.001", "", None),
    "as_tarmac": ("as_tarmac_tuned", "--lr 0.001 --comm_rounds 2", "", "TarMAC"),
    "as_qplex": ("as_qplex", "--grad_routing paper", "@Xeps0.05", "QPLEX"),
    "as_commnet": ("as_commnet_tuned", "--lr 0.001 --comm_rounds 2", "", "CommNet"),
    "tarmac": ("tarmac_c3", "--lr 0.0003 --comm_rounds 3", "", "A-TarMAC"),
    "qplex": ("qplex", "--grad_routing paper", "@Xtau0.1", "A-QPLEX"),
    "commnet": ("commnet", "--lr 0.0003 --comm_rounds 2", "", "A-CommNet"),
}


def checkpoint(arch, seed):
    return BASE / f"{METHODS[arch][0]}_flee_s{seed}"


def train(arch):
    module = "qplex" if arch.endswith("qplex") else "train"
    for seed in SEEDS:
        directory = checkpoint(arch, seed)
        args = ["--save_dir", str(directory), "--arch", arch, "--evader", "flee",
                "--seed", str(seed), "--total_timesteps", str(STEPS), "--resume",
                *METHODS[arch][1].split()]
        yield module, args, directory / "ckpt_final.pt", None


def settings(arch):
    tests = ("flee", "core_spread", "core_territory")
    roads = ("ft_small", "ft_medium", "ft_large")
    synthetic = ("synth_ba", "synth_er", "synth_ws")
    for split in roads + synthetic:
        for evader in tests if split in roads else tests[:1]:
            yield split, "3v5", evader
    if arch.startswith("as_"):
        for team in ("10v10", "20v20", "50v50"):
            for evader in tests[:2]:
                yield "ft_large", team, evader
        if METHODS[arch][3]:
            for team in ("3v1", "3v7", "5v5"):
                for split in roads + synthetic:
                    yield split, team, "flee"


def evaluate(arch):
    _, _, modifier, scale_name = METHODS[arch]
    folder = OUT if scale_name else EXTRA
    policies = [
        dict(name=f"{arch}_flee_s{s}", ckpt=str(checkpoint(arch, s) / "ckpt_final.pt"),
             spec=f"ckpt:{checkpoint(arch, s)}{modifier}")
        for s in SEEDS
    ]
    for split, team, evader in settings(arch):
        m, k = map(int, team.split("v"))
        graphs = "0:15" if split.startswith("synth_") else ("0:64:4" if m >= 10 else "0:64")
        # Some Small runs continued to step 2,000. Their paper cutoff is still 500.
        horizon = 500 if evader == "flee" or (folder == EXTRA and split == "ft_small") else 2000
        marks = [500] if horizon == 500 else [500, 1000, 2000]
        path = folder / "eval" / f"{arch}_flee_{team}_{split}_{evader}.json"
        args = ["--split", split, "--graphs", graphs, "--evader", evader, "--horizon",
                str(horizon), "--marks", ",".join(map(str, marks)), "--n_episodes", "16",
                "--n_pursuers", str(m), "--n_evaders", str(k), "--out", str(path)]
        for p in policies:
            args += ["--policy", f"{p['name']}={p['spec']}"]
        meta = dict(split=split, evader=evader, horizon=horizon, marks=marks, n_episodes=16,
                    n_pursuers=m, n_evaders=k, graphs=list(range(*map(int, graphs.split(":")))),
                    start_rng="cpu", rng_base=12345, policy_seed=20261108, rules="sequential",
                    policies=policies)
        yield "evaluate", args, path, meta


def scale(arch):
    name = METHODS[arch][3]
    if not name:
        return
    teams = ("10v10", "20v20", "50v50") if arch.startswith("as_") else ("50v50",)
    for team in (*teams, "1000v1000", "300v3000"):
        m, k = map(int, team.split("v"))
        mega = m > 50
        cities = ["nagoya"] if mega else list(map(str, range(0, 64, 4)))
        batch = 2 if mega else 16
        for evader in (["flee"] if mega else ["flee", "voronoi"]):
            prefix = "eval" if evader == "flee" else "eval-voronoi"
            horizon = (2000 if m == k else 3000) if mega else (500 if evader == "flee" else 2000)
            args = ["--flee-trained", "--methods", name, "--teams", team, "--cities", *cities,
                    "--seeds", *map(str, SEEDS), "--evader", evader, "--out", str(OUT / "scale")]
            records = {}
            for city in cities:
                for seed in SEEDS:
                    file = f"{prefix}_{city}_{team}_{name}_s{seed}_b{batch}_t{horizon}.json"
                    path = OUT / "scale/flee_trained" / file
                    records[path] = dict(m=m, k=k, batch=batch, horizon=horizon, name=name,
                                         seed=seed, ckpt=str(checkpoint(arch, seed)), evader=evader)
            yield "scale_b", args, None, records


def verify(module, args, path, expected):
    if module == "scale_b":
        for file, meta in expected.items():
            row = json.loads(file.read_text())
            if any(row[key] != val for key, val in meta.items()) or any(
                len(row[key]) != meta["batch"] for key in ("captures", "lengths")
            ):
                raise ValueError(f"Unexpected protocol in {file}")
        return len(expected)
    if module == "evaluate":
        data = json.loads(path.read_text())
        if data["meta"] != expected:
            raise ValueError(f"Unexpected protocol in {path}")
        for policy in expected["policies"]:
            rows = data["per_graph"][policy["name"]]
            if ([r["gi"] for r in rows] != expected["graphs"]
                    or any(len(r["clear_t"]) != 16 for r in rows)):
                raise ValueError(f"Incomplete evaluation in {path}")
        return 1

    from importlib import import_module

    expected = vars(import_module("extensions.learned_baselines." + module).parse_args(args))
    cfg = json.loads((path.parent / "config.json").read_text())
    if not path.is_file() or cfg["strong_evader"] != expected or cfg["n_train_graphs"] != 254:
        raise ValueError(f"Missing checkpoint or unexpected training configuration in {path.parent}")
    # Resuming from a snapshot can repeat a few iteration numbers.
    rows = [json.loads(line) for line in (path.parent / "train_log.jsonl").read_text().splitlines()]
    batch = expected["n_envs"] * expected["rollout_length"]
    if ({r["it"] for r in rows} != set(range(STEPS // batch))
            or any(r["step"] != (r["it"] + 1) * batch or r["p_strong"] for r in rows)):
        raise ValueError(f"Incomplete training log in {path.parent}")
    return 1


def main():
    actions = {"train": train, "eval": evaluate, "scale": scale}
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=[*actions, "all"])
    p.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--run", action="store_true", help="Run the commands sequentially")
    mode.add_argument("--verify", action="store_true", help="Check the released records")
    opts = p.parse_args()
    if opts.stage == "scale" and not any(METHODS[a][3] for a in opts.methods):
        p.error("The scale stage covers the CommNet, TarMAC and QPLEX pairs")
    for stage in actions if opts.stage == "all" else [opts.stage]:
        count = 0
        for arch in opts.methods:
            for module, args, path, meta in actions[stage](arch):
                if opts.verify:
                    count += verify(module, args, path, meta)
                    continue
                cmd = [sys.executable, "-m", "extensions.learned_baselines." + module, *args]
                if opts.run and path and path.exists():
                    continue
                print(shlex.join(cmd), flush=True)
                if opts.run:
                    subprocess.run(cmd, check=True)
        if opts.verify:
            print(f"Verified {count} {stage} records")


if __name__ == "__main__":
    main()
