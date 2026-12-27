"""CPU tests for the learned-baseline package.

    python -m pytest -q extensions/learned_baselines/tests
"""

from __future__ import annotations

import copy
import types

import pytest
import torch
import torch.nn.functional as F

from experiments.arch_compare_500 import common
from experiments.real_networks.osm_traintest.osm_pool import build_osm_pool
from extensions.agent_dist_only.env_wrap import make_anchor_free
from extensions.learned_baselines import train as lb_train
from extensions.learned_baselines.features import (
    BASE_COLS,
    feature_width,
    install_feature_set,
    transform_obs,
)
from extensions.learned_baselines.models import (
    PRESETS,
    BaselinePolicy,
    fit_slots,
    model_kwargs,
)
from extensions.strong_evader import train as ref_train
from extensions.strong_evader.envs import ConcatEnv, install_evader, set_raw_distances
from ppo_trainer import PPOConfig, PPOTrainer

SCORE = [k for k, v in PRESETS.items() if v["interface"] == "score"]
SLOTS = [k for k, v in PRESETS.items() if v["interface"] == "slots"]


@pytest.fixture(scope="module")
def pool():
    p, gmax = build_osm_pool("train", n_landmarks=common.N_LANDMARKS, device="cpu")
    return common.entries_to(p, "cpu"), gmax


def _env(pool, n_p=3, n_e=5, n_envs=4, seed=0, spec="flee", max_steps=60, features="rel"):
    split, gmax = pool
    env = common.build_env(split, gmax, n_pursuers=n_p, n_evaders=n_e, n_envs=n_envs,
                           max_steps=max_steps, device="cpu", obs_radius=0,
                           evader_avoid_pendant=True, evader_strategy="flee",
                           agent_dist_features=True, seed=seed)
    make_anchor_free(env)
    set_raw_distances(env)
    install_feature_set(env, features)
    install_evader(env, spec, seed=seed)
    return env


def _model(name, env, gmax, **over):
    torch.manual_seed(0)
    kw = model_kwargs(name, feat_dim=env.feat_dim, n_slots=gmax,
                      n_agents=env.n_pursuers + env.n_evaders, **over)
    return BaselinePolicy(**kw)


def _probs(model, obs):
    with torch.no_grad():
        return model.forward(**obs)[2]


# --------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------

@pytest.mark.parametrize("name", list(PRESETS))
def test_act_evaluate_agree_and_respect_mask(pool, name):
    env = _env(pool)
    obs = env.reset()
    model = _model(name, env, pool[1])
    pa = model.per_agent_values
    actions, lp, ent, value = model.act(**obs, agent_values=pa)
    lp2, ent2, value2 = model.evaluate(**obs, actions=actions, agent_values=pa)
    assert torch.allclose(lp, lp2, atol=1e-6) and torch.allclose(ent, ent2, atol=1e-6)
    assert torch.allclose(value, value2, atol=1e-6)
    assert value.shape == ((env.n_envs, env.n_pursuers) if pa else (env.n_envs, 1))
    probs = _probs(model, obs)
    assert float(probs[obs["neighbor_mask"]].abs().max()) == 0.0
    assert torch.allclose(probs.sum(-1), torch.ones(probs.size(0)), atol=1e-5)
    assert not obs["neighbor_mask"].gather(1, actions.unsqueeze(1)).any()


def _permute_slots(obs, perm):
    out = dict(obs)
    for k in ("neighbor_features", "neighbor_agent_ids", "neighbor_mask"):
        out[k] = obs[k][:, perm]
    return out


@pytest.mark.parametrize("name", SCORE)
def test_scoring_is_equivariant_to_candidate_order(pool, name):
    env = _env(pool)
    obs = env.reset()
    model = _model(name, env, pool[1]).eval()
    K = obs["neighbor_mask"].size(1)
    perm = torch.cat([torch.zeros(1, dtype=torch.long),
                      1 + torch.randperm(K - 1, generator=torch.Generator().manual_seed(1))])
    p0, p1 = _probs(model, obs), _probs(model, _permute_slots(obs, perm))
    assert torch.allclose(p0[:, perm], p1, atol=1e-6)


@pytest.mark.parametrize("name", ["mappo", "commnet", "tarmac"])
def test_slot_policies_depend_on_candidate_order(pool, name):
    env = _env(pool)
    obs = env.reset()
    model = _model(name, env, pool[1]).eval()
    deg = (~obs["neighbor_mask"]).sum(1)
    K = obs["neighbor_mask"].size(1)
    perm = torch.arange(K)
    perm[1], perm[2] = 2, 1                      # swap the first two neighbours
    p0, p1 = _probs(model, obs), _probs(model, _permute_slots(obs, perm))
    rows = deg >= 3
    assert bool(rows.any())
    assert not torch.allclose(p0[rows][:, perm], p1[rows], atol=1e-4)


@pytest.mark.parametrize("name", ["as_set", "as_commnet", "as_tarmac", "mappo", "ippo"])
def test_pooled_summary_ignores_evader_order(pool, name):
    env = _env(pool)
    obs = env.reset()
    model = _model(name, env, pool[1]).eval()
    n_p = env.n_pursuers
    order = torch.cat([torch.arange(n_p), n_p + torch.tensor([4, 2, 0, 3, 1])])
    shuffled = dict(obs, agent_features=obs["agent_features"][:, order],
                    agent_ids=obs["agent_ids"][:, order])
    assert torch.allclose(_probs(model, obs), _probs(model, shuffled), atol=1e-6)


def test_fit_slots():
    x = torch.randn(5, 6, 3)
    mask = torch.zeros(5, 6, dtype=torch.bool)
    mask[:, 4:] = True
    xs, ms, cut = fit_slots(x, mask, 9)
    assert xs.shape == (5, 9, 3) and ms.shape == (5, 9) and cut == 0
    assert bool(ms[:, 6:].all()) and float(xs[:, 6:].abs().max()) == 0.0
    mask[2, 4] = False
    xs, ms, cut = fit_slots(x, mask, 4)
    assert xs.shape == (5, 4, 3) and cut == 1


@pytest.mark.parametrize("name", ["mappo", "commnet", "as_set"])
def test_action_width_other_than_training(pool, name):
    env = _env(pool)
    obs = env.reset()
    gmax = pool[1]
    model = _model(name, env, gmax).eval()
    p_full = _probs(model, obs)
    k_small = int((~obs["neighbor_mask"]).sum(1).max())          # every valid slot is kept
    small = dict(obs)
    for k in ("neighbor_features", "neighbor_agent_ids", "neighbor_mask"):
        small[k] = obs[k][:, :k_small]
    assert torch.allclose(_probs(model, small), p_full[:, :k_small], atol=1e-6)

    extra = 5                                                    # wider than the vocabulary
    wide = dict(obs)
    wide["neighbor_features"] = F.pad(obs["neighbor_features"], (0, 0, 0, extra))
    wide["neighbor_agent_ids"] = F.pad(obs["neighbor_agent_ids"], (0, extra), value=-1)
    wide["neighbor_mask"] = F.pad(obs["neighbor_mask"], (0, extra), value=True)
    wide["neighbor_mask"][0, gmax + 1] = False                   # one valid candidate beyond it
    wide["neighbor_features"][0, gmax + 1] = obs["neighbor_features"][0, 1]
    p_wide = _probs(model, wide)
    if PRESETS[name]["interface"] == "slots":
        assert float(p_wide[:, gmax:].abs().max()) == 0.0        # not representable
        assert model.slot_cut_fraction() > 0.0
    else:
        assert float(p_wide[0, gmax + 1]) > 0.0                  # scored like any candidate
        assert model.slot_cut_fraction() is None


@pytest.mark.parametrize("n_p,n_e", [(5, 5), (3, 7), (3, 1)])
def test_team_size_transfer(pool, n_p, n_e):
    train_env = _env(pool)
    env = _env(pool, n_p=n_p, n_e=n_e)
    obs = env.reset()
    for name in PRESETS:
        model = _model(name, train_env, pool[1]).eval()
        actions, _, _, value = model.act(**obs, agent_values=model.per_agent_values)
        assert actions.shape == (env.n_envs * n_p,)
        assert torch.isfinite(value).all()
    concat = _model("mappo", train_env, pool[1], summary="concat").eval()
    with pytest.raises(RuntimeError):
        concat.act(**obs)


def test_communication_changes_with_teammates(pool):
    env = _env(pool)
    obs = env.reset()
    for name in ("commnet", "as_commnet", "tarmac", "as_tarmac"):
        model = _model(name, env, pool[1], summary="none").eval()
        moved = dict(obs, neighbor_features=obs["neighbor_features"].clone())
        moved["neighbor_features"][1] += 1.0                     # pursuer 1 of env 0 only
        p0, p1 = _probs(model, obs), _probs(model, moved)
        assert not torch.allclose(p0[0], p1[0], atol=1e-6)       # pursuer 0 hears it
        assert torch.allclose(p0[3:], p1[3:], atol=1e-6)         # other envs do not
    solo = _model("mappo", env, pool[1], summary="none").eval()
    p0, p1 = _probs(solo, obs), _probs(solo, moved)
    assert torch.allclose(p0[0], p1[0], atol=1e-6)


# --------------------------------------------------------------------------
# Features
# --------------------------------------------------------------------------

def test_peragent_features(pool):
    env = _env(pool)
    obs = env.reset()
    gen = torch.Generator().manual_seed(0)
    for _ in range(25):                                          # get some captures
        valid = env.valid_mask[env.pursuer_pos]
        s = torch.rand(valid.shape, generator=gen).masked_fill(~valid, -1.0)
        obs, *_ = env.step(s.argmax(-1).reshape(-1))
    out = transform_obs(env, obs, "peragent")
    n_p, n_e = env.n_pursuers, env.n_evaders
    assert out["agent_features"].shape[-1] == feature_width("peragent", n_p, n_e, 50) == 12
    apd = env.all_pairs_dist
    for b in range(env.n_envs):
        agents = torch.cat([env.pursuer_pos[b], env.evader_pos[b]])
        live = torch.cat([torch.ones(n_p, dtype=torch.bool), ~env.captured[b]])
        for i in range(n_p):
            row = b * n_p + i
            for k in range(obs["neighbor_mask"].size(1)):
                got = out["neighbor_features"][row, k, 4:]
                if obs["neighbor_mask"][row, k]:
                    assert float(got.abs().max()) == 0.0
                    continue
                v = int(env.padded_adj[env.pursuer_pos[b, i], k])
                want = apd[v, agents].float() * live
                assert torch.equal(got, want)
        for j in range(n_p + n_e):
            want = apd[agents[j], agents].float() * live * live[j]
            assert torch.equal(out["agent_features"][b, j, 4:], want)
    assert torch.equal(out["agent_features"][..., :4], obs["agent_features"][..., :4])


def _env_with_captures(pool):
    env = _env(pool, n_envs=8)
    env.reset()
    gen = torch.Generator().manual_seed(0)
    cap = torch.rand(env.captured.shape, generator=gen) < 0.5
    cap[0] = False                                               # mixed rows
    cap[1] = True
    env.captured = cap.to(env.captured.device)
    return env, env._build_obs()


@pytest.mark.parametrize("name", ["rel", "local", "peragent", "landmark"])
def test_captured_evaders_by_type_column(pool, name):
    """Every feature set marks live evaders in the is_evader column. Captured
    rows are all zero except the landmark block, which the landmark frame
    keeps (paper appendix, fixed agent-slot convention)."""
    from extensions.learned_baselines.models import IS_EVADER_COL
    env, obs = _env_with_captures(pool)
    rows = transform_obs(env, obs, name)["agent_features"][:, env.n_pursuers:]
    assert torch.equal(rows[..., IS_EVADER_COL] > 0.5, ~env.captured)
    cap = env.captured
    assert float(rows[cap][:, :BASE_COLS].abs().max()) == 0.0
    tail = rows[cap][:, BASE_COLS:]
    if name == "landmark":
        assert float(tail.abs().max()) > 0.0                     # block retained
    elif tail.numel():
        assert float(tail.abs().max()) == 0.0


def test_team_summary_ignores_captured_landmark_rows(pool):
    from extensions.learned_baselines.models import TeamSummary
    env, obs = _env_with_captures(pool)
    af = transform_obs(env, obs, "landmark")["agent_features"]
    torch.manual_seed(0)
    ts = TeamSummary(af.size(-1), 32)
    ref = ts(af, env.n_pursuers)
    noisy = af.clone()
    ev = noisy[:, env.n_pursuers:]
    ev[env.captured] = ev[env.captured] + torch.rand_like(ev[env.captured]) * (
        torch.arange(ev.size(-1)) >= BASE_COLS).float()
    assert torch.allclose(ts(noisy, env.n_pursuers), ref)


@pytest.mark.parametrize("name", ["local", "peragent", "landmark"])
def test_installed_feature_set_matches_transform(pool, name):
    a = _env(pool, seed=3)
    b = _env(pool, seed=3, features=name)
    a._rng.manual_seed(7)
    b._rng.manual_seed(7)
    oa, ob = a.reset(), b.reset()
    gen = torch.Generator().manual_seed(1)
    for _ in range(70):                                          # crosses episode ends
        want = transform_obs(a, oa, name)
        for k in ("agent_features", "neighbor_features"):
            assert torch.equal(want[k], ob[k]), k
        assert ob["agent_features"].shape[-1] == b.feat_dim
        valid = a.valid_mask[a.pursuer_pos]
        act = torch.rand(valid.shape, generator=gen).masked_fill(~valid, -1.0).argmax(-1)
        oa, ra, da, ia = a.step(act.reshape(-1))
        ob, rb, db, ib = b.step(act.reshape(-1))
        assert torch.equal(ra, rb) and torch.equal(da, db)
        if ib["terminal_agent_features"] is not None:
            assert ib["terminal_agent_features"].shape[-1] == b.feat_dim


# --------------------------------------------------------------------------
# Training loop
# --------------------------------------------------------------------------

def _setup(pool, arch, tmp_path, features="rel", evader="core_spread"):
    split, gmax = pool
    args = lb_train.parse_args([
        "--save_dir", str(tmp_path), "--arch", arch, "--features", features,
        "--evader", evader, "--device", "cpu", "--n_envs", "8", "--rollout_length", "16",
        "--minibatch_size", "64", "--total_timesteps", "384", "--max_steps", "10",
        "--save_interval", "0", "--snap_interval", "0", "--log_interval", "1000"])
    torch.manual_seed(args.seed)
    cenv = lb_train.build_envs(args, split, gmax, torch.device("cpu"))
    model, desc = lb_train.build_model(args, cenv, gmax)
    config = PPOConfig(
        rollout_length=args.rollout_length, n_envs=args.n_envs, n_epochs=args.n_epochs,
        minibatch_size=args.minibatch_size, gamma=args.gamma, gae_lambda=args.gae_lambda,
        clip_eps=args.clip_eps, vf_coef=args.vf_coef, ent_coef=args.ent_coef,
        max_grad_norm=args.max_grad_norm, anneal_lr=args.anneal_lr, lr=args.lr,
        total_timesteps=args.total_timesteps, save_interval=0,
        per_agent_advantage=bool(desc["per_agent_advantage"]))
    trainer = PPOTrainer(model=model, env=cenv, config=config, device="cpu")
    ent = ref_train.EntropyControl(args.ent_coef, None, 0.5, None, 1.0, 1e-4, 0.3,
                                   config.n_iterations)
    return args, cenv, split, trainer, ent


def test_loop_matches_reference_loop(pool, tmp_path):
    states = []
    for loop, sub in ((ref_train.train_loop, "ref"), (lb_train.train_loop, "new")):
        d = tmp_path / sub
        d.mkdir()
        args, cenv, split, trainer, ent = _setup(pool, "encdec", d)
        assert isinstance(cenv, ConcatEnv) and trainer.config.n_iterations == 3
        loop(trainer, cenv, split, args, ent, 1.0)
        assert bool(trainer.buffer.truncated.any())      # covers the truncation bootstrap
        states.append(copy.deepcopy(trainer.model.state_dict()))
    assert states[0].keys() == states[1].keys()
    for k in states[0]:
        assert torch.equal(states[0][k], states[1][k]), k


@pytest.mark.parametrize("arch", ["as_lin", "as_mlp", "as_set", "as_ippo", "as_tarmac",
                                  "mappo", "ippo", "commnet"])
def test_training_updates_every_arch(pool, tmp_path, arch):
    args, cenv, split, trainer, ent = _setup(pool, arch, tmp_path)
    before = copy.deepcopy(trainer.model.state_dict())
    lb_train.train_loop(trainer, cenv, split, args, ent, 1.0)
    after = trainer.model.state_dict()
    assert all(torch.isfinite(v).all() for v in after.values())
    assert any(not torch.equal(before[k], after[k]) for k in before)
    want = (16, 8, 3) if trainer.per_agent else (16, 8)
    assert tuple(trainer.buffer.values.shape) == want
    assert bool(trainer.buffer.truncated.any())          # the truncation bootstrap ran


@pytest.mark.parametrize("features", ["local", "peragent", "landmark"])
def test_feature_sets_train_with_reference_model(pool, tmp_path, features):
    args, cenv, split, trainer, ent = _setup(pool, "encdec", tmp_path, features=features,
                                             evader="flee")
    assert trainer.model.encoder.input_proj.in_features == cenv.feat_dim
    lb_train.train_loop(trainer, cenv, split, args, ent, 0.0)
    assert all(torch.isfinite(v).all() for v in trainer.model.state_dict().values())


def test_namespace_fields_used_by_reference_loop():
    args = lb_train.parse_args(["--save_dir", "x", "--arch", "mappo"])
    assert isinstance(args, types.SimpleNamespace) or hasattr(args, "swap_every")
    for f in ("swap_every", "seed", "save_dir", "p_schedule", "log_interval",
              "save_interval", "snap_interval"):
        assert hasattr(args, f)
    assert (args.n_sub, args.swap_every, args.max_steps, args.dist_norm) == (1, 1, 500, "raw")
    assert (args.n_envs, args.rollout_length, args.minibatch_size) == (64, 256, 2048)
    assert args.total_timesteps == 50_000_000 and args.anneal_lr


# --------------------------------------------------------------------------
# QPLEX
# --------------------------------------------------------------------------

def test_nstep_collector_matches_bruteforce():
    from extensions.learned_baselines.qplex import NStepCollector

    B, T, n, gamma, n_p = 3, 41, 4, 0.9, 2
    gen = torch.Generator().manual_seed(0)
    rewards = torch.rand(T, B, generator=gen)
    dones = torch.rand(T, B, generator=gen) < 0.15
    terminated = dones & (torch.rand(T, B, generator=gen) < 0.5)

    def obs_at(t, terminal=False):
        tag = torch.full((B, 1, 1), float(t + (0.5 if terminal else 0.0)))
        env = torch.arange(B, dtype=torch.float32).view(B, 1, 1)
        af = torch.cat([tag, env], dim=-1)                                   # (B, 1, 2)
        nf = af.repeat_interleave(n_p, dim=0).repeat(1, 3, 1)                # (B*n_p, 3, 2)
        return {"agent_features": af, "neighbor_features": nf,
                "neighbor_mask": torch.zeros(B * n_p, 3, dtype=torch.bool)}

    col, got = NStepCollector(n, gamma), {}

    def record(batch):
        for b in range(B):
            t0 = int(batch["agent_features"][b, 0, 0])
            got[(t0, b)] = (float(batch["ret"][b]), float(batch["disc"][b]),
                            float(batch["b_agent_features"][b, 0, 0]), bool(batch["b_term"][b]),
                            float(batch["b_neighbor_features"][b * n_p + 1, 2, 0]),
                            int(batch["actions"][b, 1]))

    for t in range(T):
        acts = torch.full((B * n_p,), t)
        out = col.push(obs_at(t), acts, rewards[t], dones[t], terminated[t], obs_at(t + 1),
                       obs_at(t, terminal=True) if bool(dones[t].any()) else None)
        if out is not None:
            record(out)
    for out in col.flush(obs_at(T)):
        record(out)

    assert len(got) == T * B
    for t in range(T):
        for b in range(B):
            ret, disc, boot, term = 0.0, 1.0, None, False
            for j in range(n):
                if t + j >= T:
                    boot = float(T)
                    break
                ret += disc * float(rewards[t + j, b])
                disc *= gamma
                if bool(dones[t + j, b]):
                    boot, term = t + j + 0.5, bool(terminated[t + j, b])
                    break
            else:
                boot = float(t + n)
            if boot is None:
                boot = float(t + n)
            g = got[(t, b)]
            assert g[0] == pytest.approx(ret, abs=1e-5) and g[1] == pytest.approx(disc, abs=1e-6)
            assert g[2] == boot and g[4] == boot and g[3] == term and g[5] == t


def test_mixer_joint_greedy_is_the_joint_argmax():
    import itertools

    from extensions.learned_baselines.qplex import QPLEXMixer

    torch.manual_seed(0)
    n_agents, K = 3, 4
    mixer = QPLEXMixer(n_agents, feat_dim=8, action_dim=K, d_model=16, embed=8, n_heads=2)
    state = torch.randn(1, 8, 8)
    q = torch.randn(n_agents, K)
    q_max = q.max(dim=1).values.unsqueeze(0)
    joint = list(itertools.product(range(K), repeat=n_agents))
    acts = torch.tensor(joint)
    q_taken = q[torch.arange(n_agents).unsqueeze(0), acts]
    with torch.no_grad():
        q_tot = mixer(q_taken, q_max.expand(len(joint), -1), state.expand(len(joint), -1, -1),
                      acts)
    assert joint[int(q_tot.argmax())] == tuple(q.argmax(dim=1).tolist())


def test_qagent_execution_rules(pool):
    from extensions.learned_baselines.qplex import AGENT_PRESET, QAgent, epsilon_greedy

    env = _env(pool, n_envs=64)
    obs = env.reset()
    for arch in AGENT_PRESET:
        torch.manual_seed(0)
        agent = QAgent(**model_kwargs(AGENT_PRESET[arch], feat_dim=8, n_slots=pool[1],
                                      n_agents=8)).eval()
        with torch.no_grad():
            q = agent.q_values(obs["agent_features"], obs["neighbor_features"],
                               obs["neighbor_mask"], 3)
            assert torch.isinf(q[obs["neighbor_mask"]]).all()
            greedy, *_ = agent.act(**obs)
            assert torch.equal(greedy, q.argmax(-1))
            agent.set_execution("eps", 1.0)
            a, *_ = agent.act(**obs)
            assert not obs["neighbor_mask"].gather(1, a.unsqueeze(1)).any()
            assert not torch.equal(a, greedy)
            agent.set_execution("boltzmann", 0.5)
            probs = agent.forward(**obs)[2]
            assert torch.allclose(probs, torch.softmax(q / 0.5, -1), atol=1e-6)
        legal = ~obs["neighbor_mask"]
        counts = torch.zeros_like(q)
        for _ in range(200):
            counts.scatter_add_(1, epsilon_greedy(q, 1.0).unsqueeze(1), torch.ones(q.size(0), 1))
        assert float(counts[~legal].sum()) == 0.0
        assert bool((counts[legal] > 0).float().mean() > 0.95)


@pytest.mark.parametrize("arch", ["qplex", "as_qplex"])
def test_qplex_training_runs(pool, tmp_path, arch):
    from extensions.learned_baselines import qplex

    split, gmax = pool
    args = qplex.parse_args([
        "--save_dir", str(tmp_path), "--arch", arch, "--device", "cpu", "--n_envs", "8",
        "--rollout_length", "16", "--total_timesteps", str(8 * 16 * 4), "--max_steps", "10",
        "--min_replay", "64", "--batch_size", "64", "--update_every", "2",
        "--replay_size", "2000", "--n_step", "3", "--target_interval", "5",
        "--save_interval", "2", "--snap_interval", "0", "--log_interval", "1000"])
    torch.manual_seed(0)
    cenv, learner, _kw = qplex.build(args, split, gmax, torch.device("cpu"))
    replay = qplex.Replay(args.replay_size, torch.device("cpu"))
    before = copy.deepcopy(learner.agent.state_dict())
    state = {"iteration": 0, "global_step": 0}
    qplex.train_loop(learner, cenv, split, args, replay, state)
    assert state["global_step"] == 8 * 16 * 4 and learner.n_updates > 10
    assert replay.size == 8 * 16 * 4 - 8 * (args.n_step - 1)      # the last window stays pending
    after = learner.agent.state_dict()
    assert all(torch.isfinite(v).all() for v in after.values())
    assert any(not torch.equal(before[k], after[k]) for k in before)
    disc = replay.data["disc"][:replay.size]
    assert bool((disc > args.gamma ** args.n_step + 1e-6).any())      # cut by a time limit
    assert bool((disc - args.gamma ** args.n_step).abs().lt(1e-6).any())
    blob = torch.load(tmp_path / "latest.pt", weights_only=False)
    assert blob["iteration"] == 4 and "model_state_dict" in blob


# --------------------------------------------------------------------------
# Sequential assignment and the evaluator
# --------------------------------------------------------------------------

def test_single_evader_observation_and_sticky_target(pool):
    from extensions.learned_baselines.seq_assign import (
        make_seq_assign_strategy,
        pick_targets,
        single_evader_obs,
    )

    env = _env(pool, n_envs=6)
    env.reset()
    tgt = pick_targets(env, torch.full((6,), -1, dtype=torch.long))
    obs1 = single_evader_obs(env, tgt)
    assert obs1["agent_features"].shape == (6, 4, 8) and obs1["agent_ids"].shape == (6, 4)
    assert not env.captured.any()                                    # the env state is restored
    nf, valid = obs1["neighbor_features"], ~obs1["neighbor_mask"]
    assert torch.equal(nf[..., 5][valid], nf[..., 7][valid])         # one evader: min == mean
    d = env.all_pairs_dist[env.evader_pos.gather(1, tgt.unsqueeze(1)), env.pursuer_pos].float()
    assert torch.allclose(obs1["agent_features"][:, 3, 4], d.min(dim=1).values)

    seen = []
    fn = make_seq_assign_strategy(env, lambda o: (seen.append(o), torch.zeros(18, dtype=torch.long))[1])
    fn(None)
    first = fn.state["target"].clone()
    env.step(torch.zeros(18, dtype=torch.long))
    fn(None)
    keep = ~env.captured.gather(1, first.unsqueeze(1)).squeeze(1) & (env.step_count > 0)
    assert torch.equal(fn.state["target"][keep], first[keep])
    assert seen[0]["agent_features"].shape[1] == 4


def test_fit_obs_slots(pool):
    from extensions.learned_baselines.evaluate import fit_obs_slots

    env = _env(pool)
    obs = env.reset()
    wide = fit_obs_slots(obs, 40)
    assert wide["neighbor_features"].shape[1] == 40 and bool(wide["neighbor_mask"][:, 37:].all())
    assert (wide["neighbor_agent_ids"][:, 37:] == -1).all()
    narrow = fit_obs_slots(obs, 5)
    assert narrow["neighbor_mask"].shape[1] == 5
    assert fit_obs_slots(obs, 37) is obs


def test_evaluator_runs_baselines(pool, tmp_path, monkeypatch):
    import json
    import sys

    from extensions.learned_baselines import evaluate as lb_eval
    from extensions.learned_baselines import qplex

    split, gmax = pool
    specs = []
    for arch in ("mappo", "as_set", "as_ippo"):
        d = tmp_path / arch
        d.mkdir()
        args = lb_train.parse_args(["--save_dir", str(d), "--arch", arch, "--device", "cpu"])
        cenv = lb_train.build_envs(lb_train.parse_args(
            ["--save_dir", str(d), "--arch", arch, "--n_envs", "2"]), split, gmax,
            torch.device("cpu"))
        model, desc = lb_train.build_model(args, cenv, gmax)
        torch.save({"model_state_dict": model.state_dict()}, d / "ckpt_final.pt")
        json.dump({**desc, "feature_set": "rel", "normalize_distances": False,
                   "n_pursuers": 3, "n_evaders": 5}, open(d / "config.json", "w"))
        specs += ["--policy", f"{arch}=ckpt:{d}"]
    d = tmp_path / "qplex"
    d.mkdir()
    qargs = qplex.parse_args(["--save_dir", str(d), "--arch", "qplex", "--device", "cpu",
                              "--n_envs", "2"])
    _cenv, learner, kw = qplex.build(qargs, split, gmax, torch.device("cpu"))
    torch.save(learner.state_dict(), d / "ckpt_final.pt")
    json.dump({"variant": "learned_baseline", "algo": "qplex", "model": kw,
               "feature_set": "rel", "normalize_distances": False}, open(d / "config.json", "w"))
    specs += ["--policy", f"q_eps=ckpt:{d}@Xeps0.1", "--policy", f"seq=ckpt:{tmp_path / 'as_set'}@SEQ",
              "--policy", "soft=softspd@T0.35@P0.01"]
    out = tmp_path / "eval.json"
    monkeypatch.setattr(sys, "argv", ["evaluate", "--split", "val", "--evader", "flee",
                                      "--horizon", "12", "--marks", "6,12", "--n_episodes", "2",
                                      "--graphs", "0:2", "--device", "cpu", "--out", str(out),
                                      *specs])
    lb_eval._SPECS.clear()
    lb_eval.main()
    res = json.load(open(out))
    assert set(res["summary"]) == {"mappo", "as_set", "as_ippo", "q_eps", "seq", "soft"}
    for name in res["summary"]:
        assert len(res["per_graph"][name]) == 2
    # fixed-vocabulary policies carry per-graph slot counts of live decisions only
    assert "mappo" in res["slot_cut"] and "q_eps" in res["slot_cut"]
    assert "as_set" not in res["slot_cut"] and "seq" not in res["slot_cut"]
    for name in ("mappo", "q_eps"):
        for rec in res["per_graph"][name]:
            assert 0 < rec["slot_rows"] <= 12 * 2 * 3
            assert 0 <= rec["slot_cut"] <= rec["slot_rows"]
    assert "slot_rows" not in res["per_graph"]["as_set"][0]


def test_qplex_grad_routings_share_q_tot_but_route_gradients_differently():
    """Official routing: agent Q gets w_i; 'paper' routing: lambda_i * w_i."""
    from extensions.learned_baselines.qplex import QPLEXMixer
    torch.manual_seed(0)
    n, feat, act = 3, 8, 6
    base = QPLEXMixer(n, feat, act, d_model=16, embed=8, n_heads=2, grad_routing="paper")
    off = QPLEXMixer(n, feat, act, d_model=16, embed=8, n_heads=2, grad_routing="official")
    off.load_state_dict(base.state_dict())
    feats = torch.randn(5, n + 5, feat)
    actions = torch.randint(0, act, (5, n))
    q_max = torch.randn(5, n)
    out = {}
    for name, m in (("paper", base), ("official", off)):
        q_taken = (q_max - torch.rand(5, n)).requires_grad_(True)
        q_taken.data = q_max.detach() - torch.linspace(0.1, 1.0, 15).view(5, n)
        y = m(q_taken, q_max, feats, actions)
        y.sum().backward()
        out[name] = (y.detach(), q_taken.grad.clone())
    assert torch.allclose(out["paper"][0], out["official"][0], atol=1e-5)
    with torch.no_grad():
        s = base.state(feats, n)
        w = base.w(s).abs() + 1e-10
    assert torch.allclose(out["official"][1], w, atol=1e-5)
    assert not torch.allclose(out["paper"][1], w, atol=1e-5)
