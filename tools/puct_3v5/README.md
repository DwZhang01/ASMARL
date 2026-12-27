# Table S17 · Blending and tree search

From the repository root, extract the results archive and run

```bash
python tools/puct_3v5/report.py > s17.csv
```

The report needs Python and NumPy. It combines the original 3v5 Large test records
in `results/strong_evader/final_20261202/` with the 664 additional city batches
in `trials.jsonl`. Each batch contains 16 starts. The script checks city names,
start seeds and planner call counts before computing the five rows.
Cap is a percentage and Len is the mean episode length, including timeouts.
The last six columns report paired differences in percentage points and 95%
intervals from 20,000 bootstrap samples over training seeds and cities.
The blank cells reflect missing full-panel blend evaluations against Voronoi.

## Optional replay

To regenerate the additional batches, install the training dependencies and
extract the main checkpoints. The repository includes the OSM graphs. These Bash commands can take
substantial time. They use CPU by default. Add `--device cuda:0` to a
`run.py` command for GPU inference. Reruns can differ across devices.

```bash
p=tools/puct_3v5
out=results/replay_s17.jsonl
python "$p/run.py" --out "$out" --models ved vjt vgn_dm --sims 512 0
python "$p/run.py" --out "$out" --models ed jt gn_dm --sims 0
python "$p/run.py" --out "$out" --models ved --seeds 1 3 --sims 512 0
python "$p/run.py" --out "$out" --models ved --seeds 42 99 --opponents flee --sims 512 0
python "$p/run.py" --out "$out" --models ed jt gn_dm --opponents flee --sims 0 --cities {0..63}
python "$p/run.py" --out "$out" --models ed --seeds 1 3 42 99 --opponents flee --sims 0 --cities {0..63}
python "$p/report.py" --trials "$out" > replay_s17.csv
```

Each command skips batches already present in the output. Use one writer at a
time. The default city panel contains indices 0, 8, …, 56. The models `ed`,
`jt` and `gn_dm` are the Flee-trained encoder-decoder, joint and AS-GNN models.
A `v` prefix selects Voronoi training. Zero simulations sample the blended
prior without tree search. The remaining direct and pure-search measurements,
and Flee-trained hybrid measurements, come from the results archive.
