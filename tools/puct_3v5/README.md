# Table S17 · Blending and tree search

From the repository root, extract the results archive and run

```bash
python tools/puct_3v5/report.py > s17.csv
python tools/puct_3v5/report.py --extra > s17_extra.csv
```

The report needs Python and NumPy. It combines the original 3v5 Large test records
in `results/strong_evader/final_20261202/` with the 2,640 additional city batches
in `trials.jsonl`. Each batch contains 16 starts. The script checks city names,
start seeds and planner call counts before computing the five rows, each covering
all 64 Large test cities and five training seeds (`0, 1, 3, 42, 99`).
Cap is a percentage and Len is the mean episode length, including timeouts.
The last six columns report paired differences in percentage points and 95%
intervals from 20,000 bootstrap samples over training seeds and cities.
Passing `--extra` adds a `sims` column, `blend_minus_hybrid_Len` (and its 95%
interval), and the two Appendix H-E comparisons: 128 simulations for Flee-trained
`enc-dec` against Flee, and the 32 above-median-diameter cities (`> 86.5` hops)
for Flee-trained `AS-GNN` against Flee.

## Optional replay

To regenerate the additional batches, install the training dependencies and
extract the main checkpoints. The repository includes the OSM graphs. These Bash
commands can take substantial time. They use CPU by default. Add `--device cuda:0`
to a `run.py` command for GPU inference. Reruns can differ across devices.

```bash
p=tools/puct_3v5
out=results/replay_s17.jsonl
python "$p/run.py" --out "$out" --models ved --seeds 0 1 3 42 99 --opponents flee core_spread --sims 512 0 --cities {0..63}
python "$p/run.py" --out "$out" --models ed --seeds 0 1 3 42 99 --opponents flee core_spread --sims 0 --cities {0..63}
python "$p/run.py" --out "$out" --models gn_dm --seeds 0 --opponents flee --sims 0 --cities {0..63}
python "$p/run.py" --out "$out" --models gn_dm --seeds 1 3 42 99 --opponents flee --sims 512 0 --cities {0..63}
python "$p/report.py" --trials "$out" > replay_s17.csv
```

Each command skips batches already present in the output. Use one writer at a
time. The models `ed` and `gn_dm` are the Flee-trained encoder-decoder and AS-GNN
models; `ved` is the Voronoi-trained encoder-decoder. Zero simulations sample the
blended prior without tree search. The remaining direct and pure-search
measurements, and Flee-trained hybrid measurements (plus `gn_dm` seed 0), come
from the results archive.
