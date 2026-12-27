"""Diagnose the 10v10 pursuer-freeze: per-slot move/stay rates by agent ID.

Hypothesis: the 3v5-trained checkpoint only ever saw pursuer role on sinusoidal
agent IDs {0,1,2} (evaders {3..7}); at 10v10 pursuer IDs 3..9 are OOD and the
policy collapses to `stay` for them. Test A measures per-slot move rates at
10v10 with native arange IDs. Test B remaps IDs (at the obs level) back into
the trained ranges (pursuers cycle {0,1,2}, evaders cycle {3..7}); if move
rates recover for all 10 slots, the ID encoding is the cause.

Run from repo root:  python <this file>
"""
import json
import os
import sys

import torch

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
sys.path.insert(0, REPO)
os.chdir(REPO)

from experiments.arch_compare_500 import common
from experiments.arch_compare_500.eval_arch import build_eval_env, load_model_and_config
from experiments.real_networks.osm_traintest.eval_osm import pad_entries_to_k
from experiments.real_networks.osm_traintest.osm_pool import build_osm_pool

CKPT = "checkpoints/web_demo/1_ASMAT_main_agentdist"
DEVICE = torch.device("cpu")
N_GRAPHS = 4
N_ENVS = 8
MAX_STEPS = 300


def make_lut(table: torch.Tensor) -> torch.Tensor:
    """LUT over ids shifted by +1 so id=-1 (padding/map tokens) maps to -1."""
    lut = torch.full((table.numel() + 1,), -1, dtype=torch.long)
    lut[1:] = table
    return lut


def run(cfg0, K, train_pool, test_entries, gp, ge, id_table=None, tag=""):
    env = build_eval_env(train_pool, K, cfg0, n_pursuers=gp, n_evaders=ge,
                         n_envs=N_ENVS, test_entries=test_entries, device=DEVICE)
    model, _ = load_model_and_config(CKPT, env, DEVICE)
    lut = make_lut(id_table) if id_table is not None else None

    move = torch.zeros(gp)
    move_steps = torch.zeros(1)
    stay = torch.zeros(gp)
    stay_steps = torch.zeros(1)
    caps = []

    for gi in range(N_GRAPHS):
        env.rebind_graph(test_entries[gi])
        env._rng.manual_seed(12345 + gi)
        obs = env.reset()
        done_mask = torch.zeros(N_ENVS, dtype=torch.bool)
        for _t in range(MAX_STEPS):
            if lut is not None:
                obs = dict(obs)
                obs["agent_ids"] = lut[obs["agent_ids"] + 1]
                obs["neighbor_agent_ids"] = lut[obs["neighbor_agent_ids"] + 1]
            prev = env.pursuer_pos.clone()
            with torch.no_grad():
                actions, _, _, _ = model.act(**obs, deterministic=False)
            a2d = actions.view(N_ENVS, gp)
            active = ~done_mask
            stay += ((a2d == 0) & active.unsqueeze(1)).sum(0).float()
            stay_steps += active.sum().float()
            obs, _rew, dones, _infos = env.step(actions)
            valid = active & ~dones  # skip auto-reset frames for position deltas
            move += ((env.pursuer_pos != prev) & valid.unsqueeze(1)).sum(0).float()
            move_steps += valid.sum().float()
            done_mask |= dones
            if done_mask.all():
                break
        caps.append(env.captured.sum(dim=-1).float().mean().item() if not done_mask.all()
                    else float("nan"))

    move_rate = (move / move_steps.clamp(min=1)).numpy()
    stay_rate = (stay / stay_steps.clamp(min=1)).numpy()
    print(f"\n=== {tag} ({gp}v{ge}, ids={'remap' if id_table is not None else 'native arange'}) ===")
    if id_table is not None:
        print(f"  pursuer ids -> {id_table[:gp].tolist()}, evader ids -> {id_table[gp:].tolist()}")
    print(f"  {'slot':>4} {'native_id':>9} {'model_id':>8} {'move_rate':>9} {'stay_rate':>9}")
    for i in range(gp):
        mid = int(id_table[i]) if id_table is not None else i
        print(f"  {i:>4} {i:>9} {mid:>8} {move_rate[i]:>9.3f} {stay_rate[i]:>9.3f}")
    print(f"  mean move_rate={move_rate.mean():.3f}  "
          f"first3={move_rate[:3].mean():.3f}  rest={move_rate[3:].mean() if gp > 3 else float('nan'):.3f}")
    return move_rate, stay_rate


def main():
    with open(os.path.join(CKPT, "config.json")) as f:
        cfg0 = json.load(f)
    K = int(cfg0["global_max_actions"])
    train_pool, ktrain = build_osm_pool("train", n_landmarks=common.N_LANDMARKS, device="cpu")
    test_pool, ktest = build_osm_pool("test", n_landmarks=common.N_LANDMARKS, device="cpu")
    K = max(K, ktrain, ktest)
    train_pool = common.entries_to(train_pool, DEVICE)
    test_entries = common.entries_to(pad_entries_to_k(test_pool, K), DEVICE)
    print(f"[diag] pools loaded, K={K}, test graphs={len(test_entries)}")

    if len(sys.argv) > 1 and sys.argv[1] == "extra":
        # Published-table compositions: does the artifact already contaminate them?
        run(cfg0, K, train_pool, test_entries, 5, 5, tag="D 5v5 native")
        run(cfg0, K, train_pool, test_entries, 3, 7, tag="E 3v7 native")
        return

    # Control: native 3v5 (trained composition)
    run(cfg0, K, train_pool, test_entries, 3, 5, tag="A0 control")

    # Test A: 10v10 with native arange IDs (pursuers 0..9, evaders 10..19)
    run(cfg0, K, train_pool, test_entries, 10, 10, tag="A1 baseline")

    # Test B: 10v10, IDs remapped into the trained ranges
    # pursuers cycle {0,1,2}; evaders cycle {3..7}
    remap = torch.tensor([0, 1, 2, 0, 1, 2, 0, 1, 2, 0,
                          3, 4, 5, 6, 7, 3, 4, 5, 6, 7], dtype=torch.long)
    run(cfg0, K, train_pool, test_entries, 10, 10, id_table=remap, tag="B remap->trained ids")

    # Test C: 10v10, pursuers keep 0..2 native + OOD rest, evaders remapped in-range.
    # Isolates: is it the pursuers' own OOD ids, or the evaders' OOD ids (10..19)?
    remap_c = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7, 8, 9,
                            3, 4, 5, 6, 7, 3, 4, 5, 6, 7], dtype=torch.long)
    run(cfg0, K, train_pool, test_entries, 10, 10, id_table=remap_c, tag="C evader-ids-only remap")


if __name__ == "__main__":
    main()
