"""CPU tests for the strong-evader package.

    python -m pytest -q extensions/strong_evader/tests
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from experiments.arch_compare_500 import common
from experiments.real_networks.osm_traintest.osm_pool import build_osm_pool
from extensions.agent_dist_only.env_wrap import make_anchor_free
from extensions.strong_evader import evaders as ev
from extensions.strong_evader.envs import ConcatEnv, install_evader, parse_evader_spec
from extensions.strong_evader.evaluate import _joint_topk_exact, run_episodes
from extensions.strong_evader.train import EntropyControl, graph_schedule, p_strong_at


@pytest.fixture(scope="module")
def pool():
    p, gmax = build_osm_pool("train", n_landmarks=common.N_LANDMARKS, device="cpu")
    return common.entries_to(p, "cpu"), gmax


def _env(pool, n_envs=4, seed=0, spec="flee", max_steps=60):
    split, gmax = pool
    env = common.build_env(split, gmax, n_pursuers=3, n_evaders=5, n_envs=n_envs,
                           max_steps=max_steps, device="cpu", obs_radius=0,
                           evader_avoid_pendant=True, evader_strategy="flee",
                           agent_dist_features=True, seed=seed)
    make_anchor_free(env)
    install_evader(env, spec, seed=seed)
    return env


def _rand_actions(env, gen):
    pos = env.pursuer_pos
    valid = env.valid_mask[pos]
    s = torch.rand(valid.shape, generator=gen)
    s.masked_fill_(~valid, -1.0)
    return s.argmax(dim=-1).reshape(-1)


def test_parse_spec():
    assert parse_evader_spec("flee") == ("flee", 0.0)
    assert parse_evader_spec("core_spread") == ("core_spread", 1.0)
    assert parse_evader_spec("core_spread@0.25") == ("core_spread", 0.25)
    assert parse_evader_spec("flee:rt") == ("flee", 0.0)
    assert parse_evader_spec("core_spread@0.25:rt") == ("core_spread", 0.25)
    with pytest.raises(ValueError):
        parse_evader_spec("nope")


@pytest.mark.parametrize("spec", ["flee", "core_spread"])
def test_concat_one_sub_matches_single_env(pool, spec):
    split, _ = pool
    a = _env(pool, spec=spec)
    b = _env(pool, spec=spec)
    a.rebind_graph(split[3])
    cenv = ConcatEnv([b])
    cenv.rebind_sub(0, split[3])
    a._rng.manual_seed(5)
    b._rng.manual_seed(5)
    oa, ob = a.reset(), cenv.reset()
    ga, gb = torch.Generator().manual_seed(1), torch.Generator().manual_seed(1)
    for _ in range(80):
        for k in oa:
            if torch.is_tensor(oa[k]):
                assert torch.equal(oa[k], ob[k]), k
        act = _rand_actions(a, ga)
        assert torch.equal(act, _rand_actions(b, gb))
        oa, ra, da, ia = a.step(act)
        ob, rb, db, ib = cenv.step(act)
        assert torch.equal(ra, rb) and torch.equal(da, db)
        assert torch.equal(ia["truncated"], ib["truncated"])
        if ia["terminal_agent_features"] is not None:
            assert torch.equal(ia["terminal_agent_features"], ib["terminal_agent_features"])


def test_concat_two_subs_match_separate_envs(pool):
    split, _ = pool
    refs = [_env(pool, seed=s, spec="core_spread") for s in (0, 1)]
    subs = [_env(pool, seed=s, spec="core_spread") for s in (0, 1)]
    cenv = ConcatEnv(subs)
    for g, gi in enumerate((7, 11)):
        refs[g].rebind_graph(split[gi])
        cenv.rebind_sub(g, split[gi])
        refs[g]._rng.manual_seed(9 + g)
        subs[g]._rng.manual_seed(9 + g)
    o_ref = [r.reset() for r in refs]
    o_cat = cenv.reset()
    gen = torch.Generator().manual_seed(3)
    for _ in range(70):
        acts = [_rand_actions(r, gen) for r in refs]
        for k in o_cat:
            if torch.is_tensor(o_cat[k]):
                assert torch.equal(o_cat[k], torch.cat([o[k] for o in o_ref])), k
        outs = [r.step(a) for r, a in zip(refs, acts)]
        o_ref = [o[0] for o in outs]
        o_cat, rew, done, info = cenv.step(torch.cat(acts))
        assert torch.equal(rew, torch.cat([o[1] for o in outs]))
        assert torch.equal(done, torch.cat([o[2] for o in outs]))
        assert torch.equal(info["truncated"], torch.cat([o[3]["truncated"] for o in outs]))


def test_mixture_extremes(pool):
    split, _ = pool
    for p, kind in ((1.0, "core_spread"), (0.0, "flee")):
        mix = _env(pool, spec=f"core_spread@{p}")
        pure = _env(pool, spec=kind)
        for e in (mix, pure):
            e.rebind_graph(split[5])
            e._rng.manual_seed(2)
            e.reset()
        gen_a, gen_b = torch.Generator().manual_seed(4), torch.Generator().manual_seed(4)
        for _ in range(50):
            assert torch.equal(mix._compute_flee_targets(), pure._compute_flee_targets())
            mix.step(_rand_actions(mix, gen_a))
            pure.step(_rand_actions(pure, gen_b))


def test_mixture_redraws_per_episode(pool):
    env = _env(pool, n_envs=64, spec="core_spread@0.5")
    env.reset()
    share = env._strong_mask.float().mean().item()
    assert 0.25 < share < 0.75
    env._strong_p = 1.0
    env.reset(env_indices=torch.arange(10))
    assert bool(env._strong_mask[:10].all())


def test_core_data_follows_rebind(pool):
    split, _ = pool
    env = _env(pool, spec="core_spread")
    env.rebind_graph(split[20])
    alive, _ = ev.dismantle(env.adjacency, int(env.n_nodes))
    assert torch.equal(env._core_data.in_core, torch.as_tensor(alive))


def test_exact_kper():
    rng = np.random.default_rng(0)
    per_moves = [np.arange(5), np.arange(5), np.arange(5)]
    per_prior = [rng.dirichlet(np.ones(5)) for _ in range(3)]
    joints, P = _joint_topk_exact(per_moves, per_prior, 64)
    assert len(joints) == 64                     # 4 ** 3 kept, legacy keeps 27
    tops = [set(np.argsort(-pp)[:4].tolist()) for pp in per_prior]
    assert all(all(j[i] in tops[i] for i in range(3)) for j in joints)
    assert np.isclose(P.sum(), 1.0)              # per-pursuer priors renormalised after the cut


def test_run_episodes_marks(pool):
    split, _ = pool
    env = _env(pool, n_envs=8, spec="flee", max_steps=120)
    env.rebind_graph(split[2])
    gen = torch.Generator().manual_seed(0)
    env._rng.manual_seed(0)
    clear_t, caps = run_episodes(env, lambda o, a=None: _rand_actions(env, gen), 120, [30, 120])
    assert clear_t.shape == (8,)
    assert np.all(caps[30] <= caps[120])
    assert np.all((clear_t == -1) | (caps[120] == 5))


def test_schedules():
    off, idx = graph_schedule(10, 4, 20, seed=0)
    assert off == [0, 5, 10, 15]
    seen = {idx(g, 0) for g in range(4)}
    assert len(seen) == 4
    e = EntropyControl(0.01, None, 0.5, 0.5, 1.0, 1e-4, 0.3, 100)
    e.after_update(0.2)
    assert e.c > 0.01
    e2 = EntropyControl(0.02, 0.005, 0.5, None, 1.0, 1e-4, 0.3, 100)
    assert abs(e2.before_update(50) - 0.005) < 1e-12
    assert abs(p_strong_at(25, 100, 0.25, "0.25:1.0:0.5") - 0.625) < 1e-12


def test_simultaneous_rules(pool):
    from extensions.strong_evader.variants import install_simultaneous
    split, _ = pool
    seq = _env(pool, n_envs=1, spec="flee")
    sim = _env(pool, n_envs=1, spec="flee")
    install_simultaneous(sim)
    g = split[4]
    for e in (seq, sim):
        e.rebind_graph(g)
        e.reset()
    D = g["all_pairs_dist"]
    adj = g["adjacency"]
    in2 = seq._in_2core
    # u - v - w with d(u, w) = 2 inside the 2-core: the evader on v can step away.
    u, v = next((a, b) for a in range(int(g["n_nodes"])) for b in adj[a]
                if bool(in2[a]) and bool(in2[b])
                and any(int(D[a, w]) == 2 and bool(in2[w]) for w in adj[b]))
    far = int(torch.argmax(D[u]).item())
    def place(e):
        e.pursuer_pos[:] = torch.tensor([[u, u, u]])
        e.evader_pos[:] = torch.tensor([[v, far, far, far, far]])
        e.captured[:] = torch.tensor([[False, False, True, True, True]])
    slot = int((g["padded_adj"][u] == v).nonzero()[0])
    act = torch.tensor([slot, 0, 0])
    for e in (seq, sim):
        place(e)
        e.step(act.clone())
    assert bool(seq.captured[0, 0])            # sequential: landing on the evader catches it
    assert int(sim.evader_pos[0, 0]) != v      # simultaneous: it decided before the move ...
    assert not bool(sim.captured[0, 0])        # ... and escaped
    # Traversing the same edge in opposite directions is a capture.
    place(sim)
    sim._compute_flee_targets = lambda: torch.tensor([u, far, far, far, far])
    sim.step(act.clone())
    assert bool(sim.captured[0, 0])


def test_conflict_free_reservation(pool):
    from extensions.strong_evader.variants import colocated, make_conflict_free_strategy

    class Uniform(torch.nn.Module):
        def forward(self, af, ai, nf, nai, n_p, am, nm):
            logits = torch.zeros(nm.shape).masked_fill(nm, float("-inf"))
            return None, logits, torch.softmax(logits, dim=-1)

    split, _ = pool
    env = _env(pool, n_envs=32, spec="flee")
    env.rebind_graph(split[9])
    obs = env.reset()
    torch.manual_seed(0)
    fn = make_conflict_free_strategy(env, Uniform())
    n_co = 0
    for _ in range(40):
        obs, _r, _d, _i = env.step(fn(obs))
        n_co += int(colocated(env.pursuer_pos).sum())
    assert n_co <= 2                            # only at fully blocked vertices


@pytest.mark.parametrize("temperature", [1.0, 0.5, 0.01, 0.0])
def test_conflict_free_confident_policy(pool, temperature):
    """Every pursuer is near-certain of one shared vertex (softmax of the other
    slots underflows to 0): reservation must still send the later pursuers to
    a different legal vertex instead of falling back to the claimed one."""
    from extensions.strong_evader.variants import make_conflict_free_strategy

    split, _ = pool
    env = _env(pool, n_envs=8, spec="flee")
    env.rebind_graph(split[9])
    env.reset()
    # put all pursuers on one vertex with at least n_p non-stay neighbours
    deg = env.valid_mask.sum(dim=1)
    v = int(torch.nonzero(deg > env.n_pursuers + 1)[0])
    env.pursuer_pos[:] = v
    obs = env._build_obs()
    target_slot = 1                              # first real neighbour

    class Confident(torch.nn.Module):
        def forward(self, af, ai, nf, nai, n_p, am, nm):
            logits = torch.zeros(nm.shape)
            logits[:, target_slot] = 200.0       # exp(-200) underflows in fp32
            logits = logits.masked_fill(nm, float("-inf"))
            probs = torch.softmax(logits, dim=-1)
            assert (probs[~nm] == 0).sum() > 0
            return None, logits, probs

    torch.manual_seed(0)
    acts = make_conflict_free_strategy(env, Confident(), temperature)(obs)
    acts = acts.view(env.n_envs, env.n_pursuers)
    dest = env.padded_adj[v][acts]               # (B, n_p) target vertices
    for b in range(env.n_envs):
        assert len(set(dest[b].tolist())) == env.n_pursuers


def test_low_memory_dist_norm_matches(pool):
    from extensions.strong_evader.evaluate import low_memory_dist_norm
    split, _ = pool
    env = _env(pool, spec="flee")
    for gi in (0, 17, 101):
        env.rebind_graph(split[gi])
        ref = env._agent_dist_norm
        low_memory_dist_norm(env)
        env.rebind_graph(split[gi])
        assert env._agent_dist_norm == ref


def test_raw_distances_persist(pool):
    from extensions.strong_evader.envs import set_raw_distances
    split, _ = pool
    env = _env(pool, spec="flee")
    env.rebind_graph(split[3])
    assert env._agent_dist_norm > 1.0
    set_raw_distances(env)
    assert env._agent_dist_norm == 1.0
    env.rebind_graph(split[40])
    assert env._agent_dist_norm == 1.0
    obs = env.reset()
    # d_min_pursuer of a pursuer's own vertex is 0; raw hop counts are integers
    d = obs["agent_features"][..., 4:8]
    assert torch.allclose(d[..., :2], d[..., :2].round())


@pytest.mark.parametrize("gi", [2, 77])
def test_rebind_huge_matches_core_rebind(pool, gi):
    from extensions.strong_evader.huge import entry_from_pool, rebind_huge
    split, _ = pool
    ref = _env(pool, n_envs=6, spec="flee", max_steps=80)
    hug = _env(pool, n_envs=6, spec="flee", max_steps=80)
    ref.rebind_graph(split[gi])
    e = entry_from_pool(split[gi])
    rebind_huge(hug, e, apsp_device=e["apsp"])
    assert hug.all_pairs_dist.dtype == torch.uint8
    assert ref._agent_dist_norm == hug._agent_dist_norm
    assert torch.equal(ref._in_2core, hug._in_2core)
    assert torch.equal(ref._dist_to_2core.float(), hug._dist_to_2core.float())
    ref._rng.manual_seed(3)
    hug._rng.manual_seed(3)
    oa, ob = ref.reset(), hug.reset()
    ga, gb = torch.Generator().manual_seed(5), torch.Generator().manual_seed(5)
    for _ in range(80):
        for k in oa:
            if torch.is_tensor(oa[k]):
                assert torch.allclose(oa[k].float(), ob[k].float()), k
        assert torch.equal(ref._compute_flee_targets(), hug._compute_flee_targets())
        oa, ra, da, _ = ref.step(_rand_actions(ref, ga))
        ob, rb, db, _ = hug.step(_rand_actions(hug, gb))
        assert torch.equal(ra, rb) and torch.equal(da, db)


def test_dist_clip_saturates_and_restores(pool):
    from extensions.strong_evader.envs import set_raw_distances
    from extensions.strong_evader.evaluate import install_dist_clip
    split, _ = pool
    env = _env(pool, spec="flee")
    env.rebind_graph(split[40])
    set_raw_distances(env)
    env._rng.manual_seed(5)
    ref = env.reset()
    assert float(ref["agent_features"][..., 4:8].max()) > 3.0
    restore = install_dist_clip(env, 3.0)
    env._rng.manual_seed(5)
    obs = env.reset()
    assert float(obs["agent_features"][..., 4:8].max()) <= 3.0
    assert float(obs["neighbor_features"][..., 4:8].max()) <= 3.0
    torch.testing.assert_close(obs["agent_features"][..., 4:8],
                               ref["agent_features"][..., 4:8].clamp(max=3.0))
    restore()
    assert "_agent_dist_node_maps" not in env.__dict__
    env._rng.manual_seed(5)
    again = env.reset()
    torch.testing.assert_close(again["agent_features"], ref["agent_features"])


def test_id_table_follows_team_size():
    """A joint checkpoint trained at one team size loads at another, weights unchanged."""
    from extensions.joint_all.model_sepcritic_ar import JointAllARSepCriticModel
    from extensions.strong_evader.evaluate import match_id_table

    def build(max_agents):
        torch.manual_seed(max_agents)
        return JointAllARSepCriticModel(
            d_anchor=4, d_model=32, n_heads=2, n_layers=1, max_agents=max_agents,
            agent_dist_features=True, zero_agent_id=True)

    saved = build(3 + 5 + 16).state_dict()
    for size in (3 + 7 + 16, 2 + 2 + 16):          # larger and smaller teams
        model = build(size)
        with pytest.raises(RuntimeError):
            model.load_state_dict(saved)
        model.load_state_dict(match_id_table(model, saved))
        for key, value in model.state_dict().items():
            if key.endswith("agent_id_enc.pe"):
                n = min(len(value), len(saved[key]))
                assert len(value) == size and torch.equal(value[:n], saved[key][:n])
            else:
                assert torch.equal(value, saved[key]), key
    same = build(3 + 5 + 16)
    assert match_id_table(same, saved) is saved        # same size: untouched
    broken = dict(saved)
    key = next(k for k in saved if k.endswith("agent_id_enc.pe"))
    broken[key] = saved[key] + 1.0
    with pytest.raises(RuntimeError):
        match_id_table(build(3 + 7 + 16), broken)


@pytest.mark.parametrize("mode", ["raw", "diameter"])
def test_wrapper_dist_norm(pool, mode, monkeypatch):
    """The joint/GNN wrappers keep or drop the diameter scaling and record it."""
    import io
    import json
    import sys

    import extensions.strong_evader.train_joint_raw as raw

    split, gmax = pool
    monkeypatch.setattr(sys, "argv", ["prog", "--seed", "0", "--dist_norm", mode, "--ar"])
    monkeypatch.setattr(raw, "DIST_NORM", raw.pop_dist_norm())
    monkeypatch.setattr(raw, "EVADER", "core_spread")
    assert sys.argv == ["prog", "--seed", "0", "--ar"]
    env = raw.build_env_raw(split, gmax, n_pursuers=3, n_evaders=5, n_envs=2, max_steps=20,
                            device="cpu", obs_radius=0, evader_avoid_pendant=True,
                            evader_strategy="flee", agent_dist_features=True, seed=0)
    env.rebind_graph(split[3])
    assert env.normalize_distances == (mode == "diameter")
    assert (env._agent_dist_norm > 1.0) == (mode == "diameter")
    assert env._evader_spec == "core_spread"
    buf = io.StringIO()
    raw.RawConfigJson().dump({"normalize_distances": True, "x": 1}, buf)
    assert json.loads(buf.getvalue()) == {
        "normalize_distances": mode == "diameter", "dist_norm": mode,
        "strong_evader": "core_spread", "x": 1}


def test_wrapper_dist_norm_rejects_unknown(monkeypatch):
    import sys

    import extensions.strong_evader.train_joint_raw as raw

    monkeypatch.setattr(sys, "argv", ["prog", "--dist_norm", "hops"])
    with pytest.raises(SystemExit):
        raw.pop_dist_norm()
    monkeypatch.setattr(sys, "argv", ["prog"])
    assert raw.pop_dist_norm() == "raw"


# ---- embedding LayerNorm switch (embed_ln.py) ----

def _gnn(seed=0):
    from extensions.gnn_pointer.model_sepcritic import GNNSepCriticModel
    torch.manual_seed(seed)
    return GNNSepCriticModel(d_anchor=0, d_model=32, n_layers=2, agent_dist_features=True)


def _joint(seed=0):
    from extensions.joint_all.model_sepcritic_ar import JointAllARSepCriticModel
    torch.manual_seed(seed)
    return JointAllARSepCriticModel(d_anchor=0, d_model=32, n_heads=4, n_layers=2,
                                    agent_dist_features=True, zero_agent_id=True)


@pytest.mark.parametrize("build,names", [(_gnn, ["actor_proj", "critic_proj"]),
                                         (_joint, ["input_proj", "critic_proj"])])
def test_embed_ln_wraps_projections_and_keeps_the_initial_weights(build, names):
    from extensions.strong_evader.embed_ln import add_embed_ln
    plain, wrapped = build(), build()
    assert add_embed_ln(wrapped) == names
    state, ref = wrapped.state_dict(), plain.state_dict()
    for name in names:
        proj = getattr(wrapped, name)
        assert isinstance(proj[0], torch.nn.Linear) and isinstance(proj[1], torch.nn.LayerNorm)
        assert torch.equal(state[f"{name}.0.weight"], ref[f"{name}.weight"])
    # every other parameter keeps its name and its seeded value
    for key, value in ref.items():
        if key.split(".")[0] not in names:
            assert torch.equal(state[key], value), key
    # a second call finds nothing left to wrap
    with pytest.raises(ValueError):
        add_embed_ln(wrapped)
    # weights round-trip into a freshly wrapped model
    other = build(seed=1)
    add_embed_ln(other)
    other.load_state_dict(state)


def test_embed_ln_bounds_the_projection_under_large_inputs():
    from extensions.strong_evader.embed_ln import add_embed_ln
    plain, wrapped = _gnn(), _gnn()
    add_embed_ln(wrapped)
    x = torch.rand(5, 7, 8)
    small, large = wrapped.actor_proj(x), wrapped.actor_proj(100 * x)
    assert large.norm(dim=-1).max() <= 1.01 * 32 ** 0.5
    assert small.norm(dim=-1).max() <= 1.01 * 32 ** 0.5
    assert plain.actor_proj(100 * x).norm(dim=-1).max() > 3 * plain.actor_proj(x).norm(dim=-1).max()


def test_patch_class_wraps_new_instances_once():
    from extensions.strong_evader.embed_ln import patch_class

    class Toy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.input_proj = torch.nn.Linear(8, 16)

    patch_class(Toy)
    patch_class(Toy)
    toy = Toy()
    assert isinstance(toy.input_proj, torch.nn.Sequential) and len(toy.input_proj) == 2


# ---- post-norm switch (post_norm.py) ----

def test_transformer_block_post_norm_order():
    from mat_score import TransformerBlock
    torch.manual_seed(0)
    blk = TransformerBlock(16, 4)
    x = torch.randn(2, 5, 16)
    pre = blk(x)
    h = blk.ln1(x)
    assert torch.allclose(pre, x + blk.self_attn(h, h, h, None) + blk.ffn(blk.ln2(x + blk.self_attn(h, h, h, None))))
    blk.norm_first = False
    y = blk.ln1(x + blk.self_attn(x, x, x, None))
    assert torch.allclose(blk(x), blk.ln2(y + blk.ffn(y)))


def _gnn_obs(n_nodes=9, batch=2, scale=1.0):
    adj = torch.full((n_nodes, 3), -1, dtype=torch.long)
    for v in range(n_nodes):           # a path graph with a self slot
        adj[v, 0] = v
        if v > 0:
            adj[v, 1] = v - 1
        if v < n_nodes - 1:
            adj[v, 2] = v + 1
    return {"node_features": scale * torch.rand(batch, n_nodes, 8),
            "padded_adj": adj.clamp(min=0), "valid_mask": adj >= 0}


@pytest.mark.parametrize("build", [_gnn, _joint])
def test_post_norm_keeps_parameters_and_default_is_pre_norm(build):
    from extensions.strong_evader.post_norm import set_post_norm
    pre, post = build(), build()
    assert set_post_norm(post) >= 1
    for (k, a), (k2, b) in zip(pre.state_dict().items(), post.state_dict().items()):
        assert k == k2 and torch.equal(a, b)
    if build is _gnn:
        assert getattr(pre, "norm_first", True) and not post.norm_first
    else:
        from mat_score import TransformerBlock
        blocks = [m for m in post.modules() if isinstance(m, TransformerBlock)]
        assert blocks and not any(m.norm_first for m in blocks)
        assert all(m.norm_first for m in pre.modules() if isinstance(m, TransformerBlock))


def test_post_norm_gnn_stream_is_bounded_under_large_inputs():
    from extensions.strong_evader.post_norm import set_post_norm
    pre, post = _gnn(), _gnn()
    set_post_norm(post)
    obs = _gnn_obs(scale=100.0)
    with torch.no_grad():
        h_post = post._encode_actor(obs)
        h_pre = pre._encode_actor(obs)
    assert h_post.norm(dim=-1).max() <= 1.01 * 32 ** 0.5     # LayerNorm output, unit affine
    assert h_pre.norm(dim=-1).max() > 3 * 32 ** 0.5           # pre-norm stream grows with input


@pytest.mark.parametrize("kind", ["flee", "core_spread"])
def test_random_ties_only_reorder_equal_moves(pool, kind):
    """``kind:rt`` picks among the deterministic evader's equally good moves:
    a zero hook reproduces the deterministic targets, every random choice
    stays optimal (a +0.4 bonus on it, below one score unit, makes the
    deterministic rule pick it), and ties do occur."""
    split, _ = pool
    env = _env(pool, n_envs=16, spec=kind + ":rt")
    assert env._evader_spec == kind + ":rt"
    gen = torch.Generator().manual_seed(1)
    n_diff = n_checked = 0
    for gi in (3, 9, 40):
        env.rebind_graph(split[gi])
        env.reset()
        for _ in range(15):
            hook = env._evader_tie_noise
            env._evader_tie_noise = lambda shape: torch.zeros(shape)
            t_det = env._compute_flee_targets()
            env._evader_tie_noise = hook
            t_rnd = env._compute_flee_targets()
            nbr = env.padded_adj[env.evader_pos.reshape(-1)]          # (B*n_e, W)
            slot = (nbr == t_rnd.unsqueeze(-1)).float().argmax(dim=-1)
            bonus = 0.4 * torch.nn.functional.one_hot(slot, nbr.size(-1)).float()
            env._evader_tie_noise = lambda shape: bonus.view(shape)
            assert torch.equal(env._compute_flee_targets(), t_rnd)
            env._evader_tie_noise = hook
            live = ~env.captured.reshape(-1)
            n_diff += int((t_det != t_rnd)[live].sum())
            n_checked += int(live.sum())
            env.step(_rand_actions(env, gen))
    assert n_checked > 0 and n_diff > 0


def test_random_ties_absent_by_default(pool):
    env = _env(pool, spec="core_spread")
    assert getattr(env, "_evader_tie_noise", None) is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_cpu_generator_gives_the_same_starts_on_every_device(pool):
    """evaluate.py swaps in a CPU spawn generator so CPU and GPU rows share starts."""
    split, gmax = pool
    starts = {}
    for dev in ("cpu", "cuda"):
        env = common.build_env(split, gmax, n_pursuers=3, n_evaders=5, n_envs=8,
                               max_steps=60, device=dev, obs_radius=0,
                               evader_avoid_pendant=True, evader_strategy="flee",
                               agent_dist_features=True, seed=0)
        env.rebind_graph(common.entries_to([dict(split[5])], dev)[0])
        env._rng = torch.Generator(device="cpu")
        env._rng.manual_seed(12345)
        env.reset()
        starts[dev] = (env.pursuer_pos.cpu(), env.evader_pos.cpu())
    assert torch.equal(starts["cpu"][0], starts["cuda"][0])
    assert torch.equal(starts["cpu"][1], starts["cuda"][1])
