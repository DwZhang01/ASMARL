# Reproducing the AS-MARL paper and supplement

Use the [v3 release](https://github.com/DwZhang01/ASMARL/releases/tag/paper-artifacts-v3) with this checkout. The [download guide](ARTIFACTS.md) lists the files and verification steps. Run commands from the repository root. All paths starting with `results/` below appear **after extracting the results archive**. Some archived scripts retain earlier paper numbering and labels. The table numbers on this page follow the revised manuscript.

## Where to start

- **Check the reported numbers.** Extract the results archive. Run `python tools/summarize_paper.py --table all > tables.csv` with NumPy. This produces 551 rows for IV, VI, S8, S14, S19 and S22. Select a single table with `--table IV`. The [reference CSV](https://github.com/DwZhang01/ASMARL/releases/download/paper-artifacts-v3/PAPER_TABLES.csv) uses the same ordering and precision.
- **Run policies.** Extract the main checkpoint archive and follow the [CPU example](../README.md#quick-start). The [model card](CHECKPOINT_MODEL_CARD.md) identifies training commands and checkpoint directories. The [weight index](https://github.com/DwZhang01/ASMARL/releases/download/paper-artifacts-v3/CHECKPOINT_INDEX.csv) identifies the other model archives by directory.
- **Inspect the data.** Run `python tools/package_osm.py` to check the 546 graph files. Read the [split guide](../experiments/real_networks/dataset/README.md) before using the historical manifests.
- **Replay an episode.** With the results archive extracted, run `python -m experiments.real_networks.render_replay_gifs --out replays --clips nagoya_1000v1000`. The renderer uses recorded positions, road edges and capture masks. Add `--stride 1` for one frame per step.

### Interpreting the records

In the 3v5 matrix, `meta` records the graph split, team, evader, random seeds, horizon, evaluation marks and policy specifications. Within `per_graph`, `clear_t` gives the first all-capture step or -1 for an uncleared episode. At a cutoff T, **Cap** is the percentage with 0 < clear_t ≤ T, **Frac** is the average percentage of evaders captured in `caps_at[T]`, and **Len** averages the first all-capture time with misses counted as T. Some records extend beyond the reported cutoff.

The main evaluation uses 16 matched starts per city. It averages cities within each seed before reporting means and sample standard deviations across training seeds. Unless noted otherwise, cross-method comparisons jointly resample cities and independently resample training seeds per method (10,000 bootstrap replicates). Within-model contrasts (Appendix C-B and Tables S17 [20,000 paired replicates], S23 and S27) retain seed pairing, and Fig. S5 uses 4,000 city resamples. Check each protocol for exceptions, including the older ablations and smaller city panels. Individual GIFs illustrate one run and can differ from table means.

The main matrix is under `results/strong_evader/final_20261202/`. Additional Flee-trained baselines appear under `results/flee_20261224/` and `results/as_flee_final_eval_20261225/eval/`. The historical model key `as_set` and the label AS-MLP-set mean AS-MAPPO. In the scale experiments the short names can denote scoring variants. The [table generator](../tools/summarize_paper.py) maps those labels explicitly.

## Main paper

| Item | Code or record |
|---|---|
| Tables I–II | Method comparison and notation. The game and action masks are in [graph_pe_env.py](../graph_pe_env.py). |
| Table III | [Model configurations](CHECKPOINT_MODEL_CARD.md), weight tensors and `python results/revision_20261217/throughput/summarize.py`. Training times extrapolate from 300 iterations per method on one RTX 5090. |
| Table IV | `python tools/summarize_paper.py --table IV` |
| Table V | `python results/revision_20261207/paper/supp_tables.py`, section `tab:controlled`. Independent checks for the 45 comparisons are in `results/rev2_interface_20261223/comparisons.tsv`. |
| Table VI | `python tools/summarize_paper.py --table VI`. Records cover every fourth Large city at 10v10, 20v20 and 50v50. Flee-trained AS-CommNet and AS-TarMAC at 50v50 and AS-QPLEX at all three sizes use the matched per-city records in `results/flee_20261224/scale/flee_trained/` (splitting greedy probability uniformly across tied maxima for AS-QPLEX). |
| Table VII | The command below prints both latency blocks. Append `--regime batch16` for the batched LaTeX rows. |
| Figures 1–2 | [Architecture](../assets/fig_architecture.png) and [scale examples](../experiments/real_networks/render_scale_examples.py). |
| Figures 3–4 | [Strip renderer](../experiments/real_networks/render_strips_v3.py) and `results/revision_20261215/strips/`. The Florence episode is `florence_vor/s99_r12345_e13.npz` and Nagoya uses `nagoya_1000v1000.npz`. |

```bash
python -m extensions.puct_baseline.summarize_team_grid --json \
  results/revision_20261210/latency/team_latency_grid_gpu.json \
  results/revision_20261210/latency/team_latency_grid_ref.json --latex
```

## Supplementary material

| Table | Evidence and command |
|---|---|
| S1 | `python -m experiments.real_networks.osm_traintest.measure_structure` recomputes all seven rows. Degree uses the exact edge and vertex counts. |
| S2–S4 | Training configurations, `results/learned_baselines/val/`, `results/revision_20261210/hp/` and `results/revision_20261211/val/`. Run `python results/revision_20261217/tuning_decisions.py` for the selected settings. |
| S5 | `python -m extensions.learned_baselines.permutation_audit --double` with main and baseline weights. Compare with `results/rev2_interface_20261223/permutation_audit.csv`. |
| S6–S7 | `results/revision_20261207/paper/supp_tables.py` block `tab:baselines-full` and `results/revision_20261217/controlled_rest.py`. |
| S8 | `python tools/summarize_paper.py --table S8` for Flee transfer across OSM and synthetic graphs. |
| S9–S13 | Run the ablation commands below. The records are in `experiments/real_networks/osm_traintest/results_fresh/` and `extensions/puct_baseline/results/soft_anchor_s*/`. |
| S14–S15 | `python tools/summarize_paper.py --table S14` and the `tab:main-val` block of `results/revision_20261207/paper/supp_tables.py`. |
| S16 | `python results/followup_20261206/depth/aggregate.py` (Voronoi entries report `Frac500`; per-city counts are in `results/tpami_fill_20261228/stats/s16_voronoi.csv`). For timing use `python results/followup_20261206/depth/bench_table.py bench_flee.json bench_flee_big.json`. |
| S17 | `python tools/puct_3v5/report.py` joins the main matrix to 2,640 additional batches, covering all 64 Large test cities and five training seeds in every row (`--extra` adds the 128-simulation and 32 above-median-diameter comparisons from Appendix H-E). See the [search guide](../tools/puct_3v5/). |
| S18 | `python results/revision_20261217/compositions_table.py` reads the original composition transfers and sequential assignment controls. For the AS-CommNet, AS-TarMAC and AS-QPLEX rows, use `cap` and `cap_sd` in `results/as_tables_20261223/additional_transfer.csv` (episode records under `results/as_tables_20261223/composition/`). |
| S19 | `python tools/summarize_paper.py --table S19` for the Large Flee panel (using `results/flee_20261224/scale/flee_trained/` for Flee-trained AS-TarMAC at 50v50 and AS-QPLEX at 10v10, 20v20 and 50v50). |
| S20 | `python tools/summarize_scale.py S20`. The fixed and scored 50v50 records are in `results/rev2_interface_20261223/{controls,eval}/`, `results/scheme_b_20261223/` and `results/flee_20261224/scale/flee_trained/`. |
| S21 | `python tools/summarize_scale.py S21a` and `python tools/summarize_scale.py S21b`. The metropolitan experiments use `results/followup_20261204/scale/` for panel (a), plus `results/scheme_b_20261223/`, the Flee scale runs and `results/tpami_fill_20261228/mega/` (Voronoi-trained fixed-vocabulary CommNet in Nagoya; 1.84–2.10 GiB peak PyTorch GPU allocation with on-demand row caching) for panel (b). |
| S22 | `python tools/summarize_paper.py --table S22` for ER, BA and WS graphs. |
| S23 | `python -m results.revision_20261219.summarize --encdec` and the same command without `--encdec` compare grouped and native decoding. |
| S24–S25 | `results/revision_20261210/latency/policy_latency.json`, the peak memory rows of the Table VII command, `results/rev2_interface_20261223/memory.json` and `results/as_tables_20261223/s31_check.json`. |
| S26–S27 | `python results/revision_20261215/agg_br.py` and `python results/revision_20261208/agg/br_adapt3.py`. Weights for the [learned evaders](../extensions/learned_evader/) and adapted pursuers are in the evader and variant archives. |
| S28–S29 | The simultaneous-move section of `results/final_followup_20261203/aggregate.py` and section C1 of `results/revision_20261207/evidence2.py`. |
| S30–S31 | `python -m extensions.belief_sensing.aggregate results/belief_sensing/final_20261206/out --latex`. |
| S32 | `python results/revision_20261217/dyn_table.py`. The AS-GNN evaluator reads live distances, so its frozen-map entries remain blank. |
| S33 | `python results/revision_20261208/agg/lifelong5.py` reads the streaming capture records. |
| S34 | `python results/revision_20261207/exit/aggregate_exit.py` summarizes the escape-vertex experiments. |

The older configuration studies retain population standard deviations. These commands print S9, S10, S12 and S13 in order. The last command rebuilds the Soft-Landmark summary for S11 from the individual cities.

```bash
for table in t4 t3 s12 notrunk; do
  python -m experiments.real_networks.osm_traintest.aggregate_fresh \
    --table "$table" --latex --ddof 0
done
python extensions/puct_baseline/summarize_soft_anchor_grid.py
```

Figures S1–S3 illustrate the observation and network designs. The training curves in S4 use [plot_training_curves.py](../extensions/learned_baselines/plot_training_curves.py) and training logs. S5 uses `results/strong_evader/final_20261202/plot_sim_sweep.py`. S6 uses `nagoya_300v3000.npz`. For S7 see the [sensing](../experiments/real_networks/render_sensing_strip.py), [dynamic](../extensions/dynagraph/make_fig_frames.py), [lifelong](../extensions/lifelong_pe/make_lifelong_strip.py) and [exit](../extensions/exit_game/make_exit_strip.py) renderers.

## Running further experiments

The shared evaluator supports `ft_small`, `ft_medium`, `ft_large`, `val`, `val_medium`, `val_large` and synthetic splits. It builds missing pools locally. Set `ASMARL_FT_CACHE` to relocate final-test caches or `ASMARL_HUGE_APSP` to relocate the metropolitan all-pairs distance files. These are about 11 GiB per metropolitan graph. Use a machine with enough CPU memory, GPU memory and scratch space for the selected graph and team size. To run the metropolitan policy, see [scale_eval.py](../extensions/strong_evader/scale_eval.py).

With the baseline weights and results extracted, run `python -m extensions.learned_baselines.flee all --verify` to check the 24 added training runs and their evaluations. Omit `--verify` to print commands. Add `--run` only when you intend to launch the experiments. When regenerating the historical interface summaries, use `python results/rev2_interface_20261223/tabulate.py --full` to include both opponents. The dated job scripts in the results archive document the original runs. They assume specific device counts and queue layouts.

The [regression tests](../tests/) run with `python -m pytest -q tests extensions` after installing pytest. Some checks require the released models or CUDA. Aggregating stored records is independent of GPU scheduling. New runs can differ with hardware and random sampling, particularly for timing and long trajectories.

## Release verification

The release check used a fresh extraction. All 536 weights matched the index and loaded with PyTorch on CPU. The three Flee policies ran on matched Adelaide starts. The graph verifier checked every indexed JSON, and the seven S1 rows matched the manuscript. Running the S5 permutation experiment with `--double` reproduced the stored CSV. The S12 generator reproduced all seven ablation rows.

The release check compared Tables IV–VII, S6, S8, S12, S14–S17 and S19–S22 against the revised manuscript, including the full 64-city, five-seed Table S17 matrix (2,640 batches), the unified large-team records in Tables VI and S19, and the Voronoi-trained fixed-vocabulary CommNet runs in Table S21(b). The replays were regenerated from the released trajectories. These checks use archived evaluations and a small inference run. A full retraining campaign was outside the release check.
