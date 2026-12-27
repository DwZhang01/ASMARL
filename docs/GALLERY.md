# Gallery from the original submission

Map data © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright).

The scale and composition animations below use the same adopted seed-0 **AS-MAT (enc-dec)**
checkpoint (`osm_aiayn_rel_noid_s0`): anchor-free candidate scoring, relative agent-distance
features, `obs_radius=0`, and no agent-ID encoding. The extreme-team panel uses **AS-GNN**, whose
degree-bounded graph aggregation supports native variable-team deployment without folding or
grouping. Its occupancy and distance-feature distributions can still shift as team size grows.
Both policies were trained on the Small OSM pool at 3v5; every GIF renders every environment
timestep at 20 FPS, with no temporal subsampling. In scale/composition filenames, `seedN` denotes
the rollout-initialization seed; the training checkpoint remains seed 0.

### Scale transfer across distinct held-out cities

These 12 clips use 12 distinct final-test city graphs—four per scale—with no city repeated across
tiers. None occurs in the training or validation roster. The panel therefore illustrates both
graph-scale and geographic transfer rather than a paired within-city scale comparison. All clips
use the paper's 3-pursuer / 5-evader setting.

**Small examples — 298–567 vertices shown:** Adelaide · Guangzhou · Rio de Janeiro · Rotterdam

<p align="center">
  <img src="../assets/gallery/small/adelaide_3v5_seed0_cap5.gif" width="24.5%" alt="AS-MAT 3v5 on Small Adelaide, 567 vertices"><img src="../assets/gallery/small/guangzhou_3v5_seed0_cap5.gif" width="24.5%" alt="AS-MAT 3v5 on Small Guangzhou, 298 vertices"><img src="../assets/gallery/small/rio_de_janeiro_3v5_seed0_cap5.gif" width="24.5%" alt="AS-MAT 3v5 on Small Rio de Janeiro, 309 vertices"><img src="../assets/gallery/small/rotterdam_3v5_seed0_cap5.gif" width="24.5%" alt="AS-MAT 3v5 on Small Rotterdam, 320 vertices">
</p>
<p align="center"><sub>Left to right: Adelaide (567) · Guangzhou (298) · Rio de Janeiro (309) · Rotterdam (320)</sub></p>

**Medium examples — 2,141–2,631 vertices shown:** Alexandria · Austin · Busan · Curitiba

<p align="center">
  <img src="../assets/gallery/medium/alexandria_3v5_seed0_cap5.gif" width="24.5%" alt="AS-MAT 3v5 on Medium Alexandria, 2141 vertices"><img src="../assets/gallery/medium/austin_3v5_seed0_cap5.gif" width="24.5%" alt="AS-MAT 3v5 on Medium Austin, 2229 vertices"><img src="../assets/gallery/medium/busan_3v5_seed0_cap5.gif" width="24.5%" alt="AS-MAT 3v5 on Medium Busan, 2631 vertices"><img src="../assets/gallery/medium/curitiba_3v5_seed0_cap5.gif" width="24.5%" alt="AS-MAT 3v5 on Medium Curitiba, 2515 vertices">
</p>
<p align="center"><sub>Left to right: Alexandria (2,141) · Austin (2,229) · Busan (2,631) · Curitiba (2,515)</sub></p>

**Large examples — 5,795–9,473 vertices shown:** Calgary · Doha · Florence · Sapporo

<p align="center">
  <img src="../assets/gallery/large/calgary_3v5_seed5_cap5.gif" width="24.5%" alt="AS-MAT 3v5 on Large Calgary, 5795 vertices"><img src="../assets/gallery/large/doha_3v5_seed1_cap5.gif" width="24.5%" alt="AS-MAT 3v5 on Large Doha, 9136 vertices"><img src="../assets/gallery/large/florence_3v5_seed12_cap5.gif" width="24.5%" alt="AS-MAT 3v5 on Large Florence, 6109 vertices"><img src="../assets/gallery/large/sapporo_3v5_seed13_cap5.gif" width="24.5%" alt="AS-MAT 3v5 on Large Sapporo, 9473 vertices">
</p>
<p align="center"><sub>Left to right: Calgary (5,795) · Doha (9,136) · Florence (6,109) · Sapporo (9,473)</sub></p>

### One policy, changed team composition

<p align="center">
  <img src="../assets/gallery/compositions/valencia_3v1_seed9_cap1.gif" width="24.5%" alt="AS-MAT 3v1 on Valencia"><img src="../assets/gallery/compositions/valencia_3v5_seed0_cap5.gif" width="24.5%" alt="AS-MAT 3v5 on Valencia"><img src="../assets/gallery/compositions/valencia_3v7_seed0_cap7.gif" width="24.5%" alt="AS-MAT 3v7 on Valencia"><img src="../assets/gallery/compositions/valencia_5v5_seed0_cap5.gif" width="24.5%" alt="AS-MAT 5v5 on Valencia"><br>
  <sub>Left to right: <strong>3v1</strong> · <strong>3v5</strong> · <strong>3v7</strong> · <strong>5v5</strong></sub>
</p>

The same weights are used for all four compositions on the unseen Small Valencia graph
(723 vertices); neither the policy nor its feature layout is changed.

### Extreme team-size transfer

<p align="center">
  <img src="../assets/gallery/bigteam/amsterdam_10v10_asgnn_s3.gif" width="32.5%" alt="AS-GNN 10v10 on Medium Amsterdam"><img src="../assets/gallery/bigteam/barcelona_20v20_asgnn_s3.gif" width="32.5%" alt="AS-GNN 20v20 on Medium Barcelona"><img src="../assets/gallery/bigteam/sao_paulo_50v50_asgnn_s3.gif" width="32.5%" alt="AS-GNN 50v50 on Large Sao Paulo"><br>
  <sub>Left to right: <strong>Amsterdam · 10v10</strong> (1,967 vertices) · <strong>Barcelona · 20v20</strong> (2,073 vertices) · <strong>S&atilde;o Paulo · 50v50</strong> (5,430 vertices)</sub>
</p>

The original five-seed Large final-test study reported the following AS-GNN rates for large teams.
97.6%, 96.9%, and 97.9% all-capture at 10v10, 20v20, and 50v50, respectively. It deploys natively
without team folding or grouped inference. Gallery episodes are qualitative examples only; paper
metrics use the full matched-start protocol. Recreate the AS-MAT scale/composition gallery with
[`render_encdec_gallery.py`](../experiments/real_networks/render_encdec_gallery.py) and the AS-GNN
team-size gallery with [`render_gnn_gifs.py`](../experiments/real_networks/render_gnn_gifs.py).

## Paper extensions

The same interface supports departures from the static, fully observed episodic game. With the
exception of the exit game, the paper evaluates existing checkpoints without retraining.

<p align="center">
  <img src="../assets/extensions/limited_sensing.gif" width="49%" alt="Limited-sensing pursuit with last-seen beliefs"><img src="../assets/extensions/dynamic_roads.gif" width="49%" alt="Pursuit with dynamically closing road junctions"><br>
  <sub>Left: <strong>Limited sensing</strong> · Right: <strong>Changing roads</strong></sub>
</p>

- **Limited sensing.** Out-of-range evaders are represented by team-shared last-seen beliefs.
  [Code](../experiments/real_networks/osm_traintest/eval_sensing.py)
- **Changing roads.** Edge or junction closures evolve during an episode; legality and graph
  features update live. [Code](../extensions/dynagraph/)

<p align="center">
  <img src="../assets/extensions/lifelong_pursuit.gif" width="49%" alt="Lifelong pursuit with evader respawns"><img src="../assets/extensions/exit_game.gif" width="49%" alt="Pursuit with designated escape vertices"><br>
  <sub>Left: <strong>Lifelong pursuit</strong> · Right: <strong>Escape vertices</strong></sub>
</p>

- **Lifelong pursuit.** Captured evaders respawn and policies are evaluated by capture throughput.
  [Code](../extensions/lifelong_pe/)
- **Escape vertices.** Pursuers must balance active capture against guarding designated exits.
  [Code](../extensions/exit_game/)
