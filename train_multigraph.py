"""Multi-graph PPO training for MATScore.

This is a self-contained driver that trains the same model architecture as
``train.py`` but cycles through a pool of different random graphs. The goal
is to teach the policy graph-invariant pursuit strategies instead of
memorizing one specific graph's topology — which is the failure mode we
observed in cross-graph evaluation at the v0.2.0-flee-spd milestone.

Design:
    * At startup we generate N random graphs with the same
      (n_nodes, edge_prob) but different seeds. For each graph we
      pre-compute everything the env needs: landmarks, anchor distances,
      padded adjacency, valid mask, and all-pairs SPD. All tensors are
      padded to a *global* max_actions so they can be hot-swapped without
      touching the rollout buffer shape.
    * A single VecGraphPursuitEvasionEnv is built on the graph that owns
      the largest max_degree (so env.max_actions == global_max_actions).
      Its internal tensors are then swapped on the fly via
      ``swap_env_to_graph``.
    * Every ``--swap_every`` PPO iterations we swap to the next graph
      (round-robin) and call env.reset() so the next rollout uses fresh
      positions on the new graph. Inside a single rollout all envs share
      one graph; across iterations we cycle through the whole pool.
    * The training loop is inlined here rather than calling
      ``PPOTrainer.train()`` so the graph swap happens at a natural
      boundary between rollouts.

Usage::

    # Train a fresh model on 10 graphs, swap every iteration (diverse signal)
    python train_multigraph.py \
        --graph_pool_size 10 --swap_every 1 \
        --n_nodes 2000 --edge_prob 0.001 \
        --n_landmarks 20 --n_pursuers 3 --n_evaders 10 \
        --total_timesteps 100000000 --n_envs 32 --rollout_length 1024 \
        --minibatch_size 4096 --device cuda --seed 0 --wandb

    # Fine-tune the v0.2.0-flee-spd BEST checkpoint on a multi-graph pool
    python train_multigraph.py \
        --resume checkpoints/newflee_p3e10_n2000_100M_s0_cont/BEST.pt \
        --graph_pool_size 10 --swap_every 1 \
        --total_timesteps 50000000 --device cuda --seed 0 --wandb
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time

import torch
import torch.nn.functional as F

from mat_score import MATScore
from graph_pe_env import (
    VecGraphPursuitEvasionEnv,
    build_padded_adjacency,
    compute_all_pairs_distances,
    compute_anchor_distances,
    connect_leaves,
    create_random_graph,
    select_landmarks,
)
from ppo_trainer import PPOTrainer, PPOConfig


# =============================================================================
# Graph pool
# =============================================================================

def build_graph_pool(
    *,
    n_nodes_list: list[int],
    seeds_per_size: int,
    edge_prob: float,
    graph_seed_start: int,
    n_landmarks: int,
    landmark_strategy: str,
    normalize_distances: bool,
    allow_stay: bool,
    device: torch.device,
    remove_leaves: bool = False,
) -> tuple[list[dict], int]:
    """Generate a pool of random graphs with pre-computed per-graph tensors.

    Each (n_nodes, seed) pair produces one pool entry. All padded_adj and
    valid_mask tensors are padded to the global max_actions (the largest
    max_actions across the pool), so pool entries are hot-swappable on a
    single env instance without rebuilding the rollout buffer. n_nodes
    itself may differ across entries — the env's ``n_nodes`` attribute is
    updated at swap time.

    Returns:
        (pool, global_max_actions)
        Each pool entry dict has keys:
            adjacency, graph_seed, n_nodes, landmarks, anchor_distances,
            padded_adj, valid_mask, all_pairs_dist, native_max_actions,
            max_degree.
    """
    print(f"Building graph pool: sizes={n_nodes_list}, "
          f"seeds_per_size={seeds_per_size}, edge_prob={edge_prob}")

    # FIX (C4): keep d_anchor FIXED across the whole pool. select_landmarks clamps
    # to min(n_landmarks, n_nodes), so a graph with n_nodes <= n_landmarks would
    # silently get fewer anchor columns and break hot-swapping (variable d_anchor).
    # The intended design is "every graph -> n_landmarks-dim anchor vector", so we
    # forbid small graphs from entering the pool rather than corrupt the features.
    too_small = [n for n in n_nodes_list if n <= n_landmarks]
    if too_small:
        raise ValueError(
            f"Graph sizes {too_small} are <= n_landmarks ({n_landmarks}); they would "
            f"produce a smaller d_anchor and break the fixed-anchor mixed pool. Use "
            f"larger graphs, or (for deliberate small-graph experiments) lower "
            f"--n_landmarks below the smallest n_nodes."
        )

    # Pass 1: create adjacencies, compute per-graph max_degree / max_actions
    raw = []
    running_seed = graph_seed_start
    for n_nodes in n_nodes_list:
        for _ in range(seeds_per_size):
            adj = create_random_graph(n_nodes, edge_prob, seed=running_seed)
            # Leaf removal is keyed on the graph's OWN seed, so eval scripts
            # can rebuild the identical leaf-free instance from
            # (graph seed, remove_leaves) alone — same convention as train.py.
            if remove_leaves:
                adj = connect_leaves(adj, min_degree=2, seed=running_seed)
            max_deg = max(len(adj[i]) for i in range(n_nodes))
            raw.append({
                "adjacency": adj,
                "seed": running_seed,
                "n_nodes": n_nodes,
                "max_degree": max_deg,
            })
            running_seed += 1
    global_max_actions = max(r["max_degree"] for r in raw) + (1 if allow_stay else 0)
    print(f"  total graphs: {len(raw)}  "
          f"max_degree range [{min(r['max_degree'] for r in raw)}, "
          f"{max(r['max_degree'] for r in raw)}]  "
          f"-> global max_actions = {global_max_actions}")

    # Pass 2: landmarks / anchor / padded_adj / all_pairs per graph, pad to global
    pool: list[dict] = []
    t0 = time.time()
    n_graphs = len(raw)
    for i, r in enumerate(raw):
        adj = r["adjacency"]
        # Landmark selection is keyed on the graph's OWN seed (same convention
        # as connect_leaves above), so an eval script can reproduce a pool
        # entry's landmarks exactly by building the env with seed=graph_seed.
        # Only the "random" strategy consumes the RNG (previously it drew from
        # the GLOBAL random module, making pool landmarks irreproducible);
        # "spread"/"degree" are deterministic and byte-identical either way.
        landmarks = select_landmarks(
            adj, n_landmarks, landmark_strategy, rng=random.Random(r["seed"])
        )

        anchor = compute_anchor_distances(adj, landmarks)
        if normalize_distances:
            mx = anchor.max()
            if mx > 0:
                anchor = anchor / mx

        padded_adj, valid_mask, native_max_act = build_padded_adjacency(adj, allow_stay)
        if native_max_act < global_max_actions:
            pad = global_max_actions - native_max_act
            padded_adj = F.pad(padded_adj, (0, pad), value=-1)
            valid_mask = F.pad(valid_mask, (0, pad), value=False)

        all_pairs = compute_all_pairs_distances(adj)

        pool.append({
            "adjacency": adj,
            "graph_seed": r["seed"],
            "n_nodes": r["n_nodes"],
            "landmarks": landmarks,
            "anchor_distances": anchor.to(device),
            "padded_adj": padded_adj.to(device),
            "valid_mask": valid_mask.to(device),
            "all_pairs_dist": all_pairs.to(device),
            "native_max_actions": native_max_act,
            "max_degree": r["max_degree"],
        })
        if (i + 1) % max(1, n_graphs // 10) == 0 or i + 1 == n_graphs:
            print(f"  prepared {i+1}/{n_graphs}  (n={r['n_nodes']}, seed={r['seed']}) "
                  f"elapsed {time.time()-t0:.1f}s")

    # FIX (C7): every pool entry must share one d_anchor (anchor column count) so
    # entries are hot-swappable on a single model/buffer. The C4 guard above
    # guarantees it; assert here to fail loud if that invariant is ever violated.
    d_anchors = {p["anchor_distances"].shape[1] for p in pool}
    if len(d_anchors) != 1:
        raise AssertionError(
            f"Inconsistent d_anchor across pool entries: {sorted(d_anchors)}. "
            f"All graphs must yield exactly n_landmarks anchor columns."
        )

    return pool, global_max_actions


def swap_env_to_graph(env: VecGraphPursuitEvasionEnv, entry: dict) -> None:
    """Hot-swap an env's graph-dependent tensors to point at a pool entry.

    Also updates ``env.n_nodes`` so that subsequent calls to
    ``env.reset()`` sample positions from the correct range. Does NOT
    reset positions / step_count itself; the caller should call
    ``env.reset()`` after this if they want a clean next episode.

    Delegates to ``env.rebind_graph`` so the per-graph structures that depend on
    the graph -- the ``evader_avoid_pendant`` 2-core masks and the ``obs_radius``
    reachability ball -- are recomputed for the new graph instead of left stale.
    With ``obs_radius == 0`` and ``evader_avoid_pendant == False`` this is the
    original 7-tensor swap, byte-for-byte.
    """
    env.rebind_graph(entry)


# =============================================================================
# Training loop (PPO with graph rotation)
# =============================================================================

class _HistoryRoller:
    """Maintains the rolling agent-feature history window during rollout.

    Holds the last ``history_len`` frames of the AGENT tokens (first
    ``n_real_agents`` obs tokens; map tokens excluded) per env, injects them
    into the obs dict before ``act``/``store``, and shifts in the current frame
    after each step.  On ``done`` (and on graph swap via :meth:`reset_all`) the
    window is cleared so attention never crosses an episode boundary.  Mirrors
    the per-step temporal input the :class:`TemporalCentralizedEncoder` expects.
    """

    def __init__(self, n_envs, history_len, n_real_agents, feat_dim, device):
        self.B, self.Wp, self.na, self.d = n_envs, history_len, n_real_agents, feat_dim
        self.device = device
        self.reset_all()

    def reset_all(self):
        self.hist = torch.zeros(self.B, self.Wp, self.na, self.d, device=self.device)
        self.mask = torch.ones(self.B, self.Wp, dtype=torch.bool, device=self.device)

    def inject(self, obs):
        obs["agent_feat_history"] = self.hist
        obs["history_mask"] = self.mask
        return obs

    def update(self, obs, dones):
        frame = obs["agent_features"][:, : self.na].detach()        # (B, na, d)
        self.hist = torch.cat([self.hist[:, 1:], frame.unsqueeze(1)], dim=1)
        new_valid = torch.zeros(self.B, 1, dtype=torch.bool, device=self.device)
        self.mask = torch.cat([self.mask[:, 1:], new_valid], dim=1)
        if bool(dones.any()):
            self.mask[dones] = True   # next episode starts with an empty window


def train_multigraph_loop(
    trainer: PPOTrainer,
    pool: list[dict],
    swap_every: int,
    wandb_log: bool,
    save_dir: str,
    save_interval: int,
    log_interval: int,
) -> dict[str, list]:
    """Run PPO with a graph swap every ``swap_every`` iterations (round-robin).

    Returns the same history dict as ``PPOTrainer.train()``.
    """
    cfg = trainer.config
    env = trainer.env
    model = trainer.model
    buffer = trainer.buffer

    history: dict[str, list] = {
        "iteration": [], "global_step": [], "policy_loss": [], "value_loss": [],
        "entropy": [], "approx_kl": [], "clip_fraction": [],
        "mean_episode_reward": [], "mean_episode_length": [], "fps": [],
        "graph_seed": [],
    }

    # FIX (L16): honour a resumed iteration counter. The old loop always ran
    # range(0, n_iterations) and overwrote trainer.iteration, so a resumed run
    # restarted graph rotation from pool[0] and re-used ckpt_iter{N} names
    # (clobbering the prior run's checkpoints). Start from the restored iteration
    # and seed the round-robin pool index from it so rotation stays continuous.
    # A checkpoint stores the iteration that had just finished when it was
    # saved, so a resumed run (global_step > 0) continues with the next one.
    resumed = int(getattr(trainer, "global_step", 0)) > 0
    start_iter = int(getattr(trainer, "iteration", 0)) + 1 if resumed else 0
    cur_pool_idx = (start_iter // swap_every) % len(pool)
    swap_env_to_graph(env, pool[cur_pool_idx])
    obs = env.reset()

    # Cross-timestep history window (history_window>0): a rolling per-env window
    # of past agent-token frames, injected into the obs before act/store and
    # cleared on episode end / graph swap. None when the model is memoryless.
    roller = None
    if int(getattr(model, "history_window", 0)) > 0:
        roller = _HistoryRoller(
            # Use env.feat_dim (== d_anchor+4, or d_anchor+8 with
            # agent_dist_features) rather than a hardcoded d_anchor+4, so a
            # history window combined with agent-distance features allocates the
            # correct width instead of silently truncating it. Identical for the
            # default anchor-only feature set; no current run combines the two.
            n_envs=cfg.n_envs, history_len=buffer.history_len,
            n_real_agents=env.n_agents, feat_dim=env.feat_dim,
            device=trainer.device,
        )

    # Credit-assignment mode (mirrors PPOTrainer.train). Both flags default
    # False, in which case every branch below reduces to the original code
    # path byte-for-byte. getattr keeps duck-typed trainers working.
    per_agent = bool(getattr(trainer, "per_agent", False))
    dueling = bool(getattr(trainer, "dueling", False))
    if per_agent and roller is not None:
        raise NotImplementedError(
            "per_agent_advantage + history_window>0 is not wired through the "
            "multigraph bootstrap paths yet; run with history_window=0."
        )

    for iteration in range(start_iter, cfg.n_iterations):
        trainer.iteration = iteration
        t_start = time.time()

        # ---- Graph swap (round-robin) ----
        # The graph of start_iter is already loaded above, so a resumed run
        # does not swap a second time on its first iteration.
        if iteration > start_iter and iteration % swap_every == 0:
            cur_pool_idx = (cur_pool_idx + 1) % len(pool)
            swap_env_to_graph(env, pool[cur_pool_idx])
            obs = env.reset()  # fresh positions on the new graph
            if roller is not None:
                roller.reset_all()  # new graph -> new episodes, empty history
        cur_graph_seed = pool[cur_pool_idx]["graph_seed"]

        # ---- Collect rollout (same as PPOTrainer.train) ----
        buffer.reset()
        for step in range(cfg.rollout_length):
            if roller is not None:
                obs = roller.inject(obs)  # add agent_feat_history / history_mask
            with torch.no_grad():
                if per_agent:
                    # v_sum then carries the per-agent values (B, N_p).
                    actions, log_probs, entropy, v_sum = model.act(
                        **obs, agent_values=True
                    )
                else:
                    actions, log_probs, entropy, v_sum = model.act(**obs)
            next_obs, rewards, dones, infos = env.step(actions)

            # FIX (C2/C6): bootstrap V(s_terminal) for time-limit truncations,
            # mirroring PPOTrainer.train (keeps the multigraph loop consistent).
            truncated = infos.get("truncated")
            if per_agent:
                terminal_values = torch.zeros(
                    cfg.n_envs, buffer.n_p, device=trainer.device
                )
            else:
                terminal_values = torch.zeros(cfg.n_envs, device=trainer.device)
            if truncated is not None and bool(truncated.any()):
                with torch.no_grad():
                    # Pass agent_mask so the obs_radius map tokens (padding) do not
                    # pollute the bootstrap value via encoder self-attention. With
                    # obs_radius==0 terminal_agent_mask is absent and this is a no-op.
                    # The terminal state is the pre-reset frame t; its history
                    # window is the CURRENT roller state (not yet updated below).
                    # History kwargs only for history models. Autoregressive /
                    # MaskedMAPPO get_value do not accept them (and run history-
                    # free), so passing None would TypeError -- gate on the roller.
                    hist_kw = ({"agent_feat_history": roller.hist,
                                "history_mask": roller.mask} if roller is not None else {})
                    if per_agent:
                        tv = model.get_value(
                            infos["terminal_agent_features"],
                            infos["terminal_agent_ids"],
                            agent_mask=infos.get("terminal_agent_mask"),
                            agent_values=True, n_pursuers=buffer.n_p,
                            **hist_kw,
                        )  # (B, N_p)
                        terminal_values = tv * truncated.float().unsqueeze(-1)
                    else:
                        tv = model.get_value(
                            infos["terminal_agent_features"],
                            infos["terminal_agent_ids"],
                            agent_mask=infos.get("terminal_agent_mask"),
                            **hist_kw,
                        ).squeeze(-1)
                        terminal_values = tv * truncated.float()

            buffer.store(obs, actions, log_probs, v_sum, rewards, dones,
                         truncated=truncated, terminal_values=terminal_values)
            if roller is not None:
                roller.update(obs, dones)  # shift in frame t, clear done envs
            obs = next_obs
            trainer.global_step += cfg.n_envs
            if dones.any() and infos["episode_reward"] is not None:
                trainer.episode_rewards.extend(infos["episode_reward"].tolist())
                trainer.episode_lengths.extend(infos["episode_length"].tolist())

        with torch.no_grad():
            hist_kw = ({"agent_feat_history": roller.hist,
                        "history_mask": roller.mask} if roller is not None else {})
            if per_agent:
                last_value = model.get_value(
                    obs["agent_features"], obs["agent_ids"],
                    agent_mask=obs.get("agent_mask"),
                    agent_values=True, n_pursuers=buffer.n_p,
                    **hist_kw,
                )  # (B, N_p)
            else:
                last_value = model.get_value(
                    obs["agent_features"], obs["agent_ids"],
                    agent_mask=obs.get("agent_mask"),
                    **hist_kw,
                )
        buffer.compute_gae(last_value, cfg.gamma, cfg.gae_lambda)

        # Freeze the dueling critic's counterfactual correction once per
        # rollout (mirrors PPOTrainer.train); PPO epochs then optimize a
        # fixed advantage, preserving clipped-surrogate semantics.
        dueling_adv_std = (
            trainer._inject_dueling_advantages() if dueling else 0.0
        )

        # ---- PPO update ----
        metrics = trainer._ppo_update()
        if dueling:
            metrics["dueling_advantage_std"] = dueling_adv_std

        # ---- Logging ----
        elapsed = time.time() - t_start
        fps = cfg.batch_size / elapsed
        if trainer.episode_rewards:
            recent_r = trainer.episode_rewards[-100:]
            recent_l = trainer.episode_lengths[-100:]
            mean_reward = sum(recent_r) / len(recent_r)
            mean_length = sum(recent_l) / len(recent_l)
        else:
            mean_reward = 0.0
            mean_length = 0.0

        history["iteration"].append(iteration)
        history["global_step"].append(trainer.global_step)
        history["policy_loss"].append(metrics["policy_loss"])
        history["value_loss"].append(metrics["value_loss"])
        history["entropy"].append(metrics["entropy"])
        history["approx_kl"].append(metrics["approx_kl"])
        history["clip_fraction"].append(metrics["clip_fraction"])
        history["mean_episode_reward"].append(mean_reward)
        history["mean_episode_length"].append(mean_length)
        history["fps"].append(fps)
        history["graph_seed"].append(cur_graph_seed)

        log_msg = (f"iter={iteration:>4d} | steps={trainer.global_step:>9d} "
                   f"| graph_seed={cur_graph_seed} "
                   f"| fps={fps:>6.0f} "
                   f"| r={mean_reward:>6.2f} | len={mean_length:>6.1f} "
                   f"| π_loss={metrics['policy_loss']:>7.4f} "
                   f"| v_loss={metrics['value_loss']:>7.4f} "
                   f"| ent={metrics['entropy']:>5.3f} "
                   f"| kl={metrics['approx_kl']:>6.4f} "
                   f"| clip={metrics['clip_fraction']:>5.3f}")
        if dueling:
            log_msg += (f" | q_loss={metrics.get('dueling_q_loss', 0.0):>7.4f}"
                        f" | cf_std={metrics.get('dueling_advantage_std', 0.0):>6.3f}")
        if iteration % log_interval == 0:
            print(log_msg)
            if wandb_log:
                import wandb
                wandb.log({
                    "train/policy_loss": metrics["policy_loss"],
                    "train/value_loss": metrics["value_loss"],
                    "train/entropy": metrics["entropy"],
                    "train/approx_kl": metrics["approx_kl"],
                    "train/clip_fraction": metrics["clip_fraction"],
                    "train/fps": fps,
                    "train/graph_seed": cur_graph_seed,
                    "episode/mean_reward": mean_reward,
                    "episode/mean_length": mean_length,
                }, step=trainer.global_step)

        # FIX (L15/L16): only save intermediates when save_interval > 0, and name
        # by global_step so a resumed run does not clobber prior checkpoints.
        if save_interval > 0 and iteration > 0 and iteration % save_interval == 0:
            path = os.path.join(save_dir, f"ckpt_step{trainer.global_step}.pt")
            trainer.save_checkpoint(path)
            print(f"  → Saved checkpoint: {path}")

    return history


# =============================================================================
# CLI + main
# =============================================================================

def parse_args():
    p = argparse.ArgumentParser(description="Multi-graph PPO training for MATScore")

    # Graph pool
    p.add_argument("--n_nodes_list", type=str, default="2000",
                   help='Comma-separated list of graph sizes, e.g. '
                        '"500,1000,2000,4000". For each size, --seeds_per_size '
                        'graphs are generated (total pool size = '
                        'len(n_nodes_list) * seeds_per_size).')
    p.add_argument("--seeds_per_size", type=int, default=3,
                   help="Number of random-seed graphs per node-count")
    p.add_argument("--graph_seed_start", type=int, default=0,
                   help="Base seed; each pool entry uses a unique consecutive seed")
    p.add_argument("--swap_every", type=int, default=1,
                   help="Swap graph every N PPO iterations (1 = every iter)")

    # Environment
    p.add_argument("--edge_prob", type=float, default=0.001)
    p.add_argument("--n_landmarks", type=int, default=20)
    p.add_argument("--landmark_strategy", type=str, default="spread",
                   choices=["degree", "random", "spread"])
    p.add_argument("--n_pursuers", type=int, default=3)
    p.add_argument("--n_evaders", type=int, default=10)
    p.add_argument("--max_steps", type=int, default=1000)
    p.add_argument("--capture_reward", type=float, default=10.0)
    p.add_argument("--step_penalty", type=float, default=0.1)
    p.add_argument("--all_captured_bonus", type=float, default=5.0)
    p.add_argument("--evader_strategy", type=str, default="flee",
                   choices=["stationary", "random", "flee"])
    p.add_argument("--evader_mix", type=str, default=None,
                   help='Optional mix like "flee:0.7,random:0.2,stationary:0.1"')
    # BooleanOptionalAction so these can actually be turned OFF from the CLI
    # (--no-normalize_distances / --no-allow_stay); the old store_true +
    # default=True form was impossible to disable.
    p.add_argument("--normalize_distances", action=argparse.BooleanOptionalAction,
                   default=True)
    p.add_argument("--allow_stay", action=argparse.BooleanOptionalAction,
                   default=True)
    p.add_argument("--remove_leaves", action="store_true",
                   help="Eliminate degree-1 leaves in every pool graph "
                        "(connect_leaves keyed on each graph's own seed; "
                        "recorded in config.json for eval replay).")
    p.add_argument("--capture_distance", type=int, default=0,
                   help="Capture radius in graph hops (0 = original same-node rule).")

    # Model
    p.add_argument("--d_model", type=int, default=128)
    p.add_argument("--n_heads", type=int, default=4)
    p.add_argument("--n_encoder_layers", type=int, default=2)
    p.add_argument("--n_decoder_sa_layers", type=int, default=1)
    p.add_argument("--n_decoder_ca_layers", type=int, default=1)

    # PPO
    p.add_argument("--n_envs", type=int, default=32)
    p.add_argument("--rollout_length", type=int, default=1024)
    p.add_argument("--n_epochs", type=int, default=4)
    p.add_argument("--minibatch_size", type=int, default=4096)
    p.add_argument("--lr", type=float, default=3e-4)
    # gamma default 0.995 matches the project's mixed-pool convention (effective
    # discount horizon ~200 steps). With the long max_steps used for big graphs,
    # a smaller gamma (e.g. 0.99 -> horizon ~100) attenuates the sparse terminal
    # capture reward to near-zero at episode start; PPOTrainer prints a warning
    # when 1/(1-gamma) is far below max_steps. All experiment drivers
    # (train_osm.py etc.) set gamma explicitly, so this default is only a
    # safer baseline for a bare `python train_multigraph.py` invocation.
    p.add_argument("--gamma", type=float, default=0.995)
    p.add_argument("--gae_lambda", type=float, default=0.95)
    p.add_argument("--clip_eps", type=float, default=0.2)
    p.add_argument("--vf_coef", type=float, default=0.5)
    p.add_argument("--ent_coef", type=float, default=0.01)
    p.add_argument("--max_grad_norm", type=float, default=0.5)
    p.add_argument("--total_timesteps", type=int, default=100_000_000)
    # Optional PPO stabilizers (default-off => behaviour identical to before)
    p.add_argument("--target_kl", type=float, default=None,
                   help="Early-stop remaining update epochs once approx_kl > "
                        "1.5 * target_kl. Default None = off.")
    p.add_argument("--anneal_lr", action="store_true",
                   help="Linearly decay the learning rate to 0 over the run.")
    p.add_argument("--clip_value_loss", action="store_true",
                   help="PPO-style value clipping around the rollout value.")

    # Infrastructure
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--seed", type=int, default=0,
                   help="Seed for torch/random RNG (NOT the graph seeds — "
                        "those come from --graph_seed_start)")
    p.add_argument("--deterministic", action="store_true",
                   help="Enable CUDA/cuDNN deterministic algorithms (FIX L17).")
    p.add_argument("--save_dir", type=str, default="checkpoints/multigraph_default")
    p.add_argument("--save_interval", type=int, default=-1,
                   help="Iterations between checkpoints. -1 = auto from "
                        "--n_checkpoints; 0 = only ckpt_final (no intermediates).")
    p.add_argument("--n_checkpoints", type=int, default=10)
    p.add_argument("--log_interval", type=int, default=1)
    p.add_argument("--resume", type=str, default=None,
                   help="Path to a .pt checkpoint to resume from (model+optim+step).")
    p.add_argument("--wandb", action="store_true")
    p.add_argument("--wandb_project", type=str, default="gpe_mat")
    p.add_argument("--wandb_name", type=str, default=None)

    return p.parse_args()


def main():
    args = parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = torch.device(args.device)
    # FIX (L17): optional CUDA/cuDNN determinism for GPU reproducibility.
    if getattr(args, "deterministic", False):
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    # --- Parse pool spec ---
    n_nodes_list = [int(s.strip()) for s in args.n_nodes_list.split(",") if s.strip()]
    if not n_nodes_list:
        raise ValueError(f"--n_nodes_list parsed to empty: {args.n_nodes_list!r}")

    # --- Graph pool ---
    pool, global_max_actions = build_graph_pool(
        n_nodes_list=n_nodes_list,
        seeds_per_size=args.seeds_per_size,
        edge_prob=args.edge_prob,
        graph_seed_start=args.graph_seed_start,
        n_landmarks=args.n_landmarks,
        landmark_strategy=args.landmark_strategy,
        normalize_distances=args.normalize_distances,
        allow_stay=args.allow_stay,
        device=device,
        remove_leaves=args.remove_leaves,
    )

    # --- Resolve evader_strategy (str or dict) ---
    evader_strategy_arg: str | dict[str, float]
    if args.evader_mix:
        mix: dict[str, float] = {}
        for part in args.evader_mix.split(","):
            name, w = part.split(":")
            mix[name.strip()] = float(w)
        evader_strategy_arg = mix
        print(f"Evader mix: {mix}")
    else:
        evader_strategy_arg = args.evader_strategy

    # --- Build env on the graph with the largest native max_actions ---
    # This guarantees env.max_actions == global_max_actions, so all pool
    # entries (pre-padded to that value) can be hot-swapped.
    init_idx = max(range(len(pool)), key=lambda i: pool[i]["native_max_actions"])
    env = VecGraphPursuitEvasionEnv(
        adjacency=pool[init_idx]["adjacency"],
        n_landmarks=args.n_landmarks,
        n_pursuers=args.n_pursuers,
        n_evaders=args.n_evaders,
        n_envs=args.n_envs,
        max_steps=args.max_steps,
        capture_reward=args.capture_reward,
        step_penalty=args.step_penalty,
        all_captured_bonus=args.all_captured_bonus,
        capture_distance=args.capture_distance,
        allow_stay=args.allow_stay,
        evader_strategy=evader_strategy_arg,
        landmark_strategy=args.landmark_strategy,
        normalize_distances=args.normalize_distances,
        device=device,
        seed=args.seed,
    )
    assert env.max_actions == global_max_actions, (
        f"env.max_actions={env.max_actions} != global={global_max_actions}; "
        f"init_idx={init_idx} may be wrong"
    )
    print(f"Env: {env}")
    print(f"Graph pool ready. Model sees d_anchor={env.d_anchor}, "
          f"max_actions={env.max_actions}.")

    # --- Model ---
    model = MATScore(
        d_anchor=env.d_anchor,
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_encoder_layers=args.n_encoder_layers,
        n_decoder_self_attn_layers=args.n_decoder_sa_layers,
        n_decoder_cross_attn_layers=args.n_decoder_ca_layers,
        max_agents=args.n_pursuers + args.n_evaders + 16,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model: {n_params:,} parameters, d_model={args.d_model}")

    # --- PPO config ---
    config = PPOConfig(
        rollout_length=args.rollout_length,
        n_envs=args.n_envs,
        n_epochs=args.n_epochs,
        minibatch_size=args.minibatch_size,
        gamma=args.gamma,
        gae_lambda=args.gae_lambda,
        clip_eps=args.clip_eps,
        vf_coef=args.vf_coef,
        ent_coef=args.ent_coef,
        max_grad_norm=args.max_grad_norm,
        target_kl=args.target_kl,
        anneal_lr=args.anneal_lr,
        clip_value_loss=args.clip_value_loss,
        lr=args.lr,
        total_timesteps=args.total_timesteps,
        log_interval=args.log_interval,
        save_interval=args.save_interval,
    )
    # FIX (L15): <= 0 means "final only", never divide by zero.
    if args.save_interval < 0 and args.n_checkpoints > 0:
        eff = max(1, config.n_iterations // args.n_checkpoints)
        config.save_interval = eff
        args.save_interval = eff
    elif args.save_interval <= 0:
        config.save_interval = 0
        args.save_interval = 0

    print(f"PPO: {config.n_iterations} iterations, batch={config.batch_size}, "
          f"minibatch={config.minibatch_size}")
    pool_size = len(pool)
    print(f"Pool: {pool_size} graphs ({len(n_nodes_list)} sizes x "
          f"{args.seeds_per_size} seeds), swap every {args.swap_every} iter "
          f"(=> each graph trained on ~{config.n_iterations/pool_size/args.swap_every:.0f} "
          f"full rotations of {args.swap_every} iterations each)")

    # --- Save dir / config snapshot ---
    # FIX (C3): the old snapshot wrote only n_nodes_list/edge_prob, so single-graph
    # eval scripts (compare_strategies / visualize) crashed with KeyError on the
    # missing graph_type / n_nodes keys. Add a representative graph spec so a
    # checkpoint can be loaded and evaluated on one in-distribution random graph
    # (a representative pool size + a training-pool seed).
    os.makedirs(args.save_dir, exist_ok=True)
    cfg_snapshot = {
        **vars(args),
        "global_max_actions": global_max_actions,
        "graph_type": "random",
        "n_nodes": n_nodes_list[0],          # representative pool size
        "eval_graph_seed": args.graph_seed_start,  # a real training-pool instance
    }
    with open(os.path.join(args.save_dir, "config.json"), "w") as f:
        json.dump(cfg_snapshot, f, indent=2)

    # --- Trainer ---
    trainer = PPOTrainer(model=model, env=env, config=config, device=device)

    # --- wandb ---
    if args.wandb:
        import wandb
        sizes_tag = "_".join(str(s) for s in n_nodes_list)
        run_name = args.wandb_name or (
            f"multigraph_n{sizes_tag}_sp{args.seeds_per_size}"
            f"_sw{args.swap_every}_p{args.n_pursuers}e{args.n_evaders}_s{args.seed}"
        )
        wandb.init(
            project=args.wandb_project,
            name=run_name,
            config={**vars(args), "global_max_actions": global_max_actions},
        )
        wandb.watch(model, log_freq=100)

    # --- Resume ---
    if args.resume:
        trainer.load_checkpoint(args.resume)
        print(f"Resumed from {args.resume}: "
              f"global_step={trainer.global_step:,}, "
              f"prev_iteration={trainer.iteration}")

    # --- Train ---
    t_start = time.time()
    train_multigraph_loop(
        trainer=trainer,
        pool=pool,
        swap_every=args.swap_every,
        wandb_log=args.wandb,
        save_dir=args.save_dir,
        save_interval=args.save_interval,
        log_interval=args.log_interval,
    )
    elapsed = time.time() - t_start

    final_path = os.path.join(args.save_dir, "ckpt_final.pt")
    trainer.save_checkpoint(final_path)
    print(f"\nTraining complete in {elapsed:.1f}s")
    print(f"Final checkpoint: {final_path}")

    if args.wandb:
        import wandb
        wandb.finish()


if __name__ == "__main__":
    main()
