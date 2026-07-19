# dynagraph: theory framing and paper placement notes (2026-07-16)

Working notes distilled from the dynagraph study, written to be lifted into
TPAMI text. Numbers referenced below are in RUNS.md; all pursuit runs are
3 pursuers vs 5 evaders unless stated, deterministic 2-core greedy flee
(avoid_pendant, snapshot reference), stochastic eval, 54 held-out Small
cities / 22 Medium / 22 Huge.

## 1. Formal setup (main text, ~1 paragraph + eq)

Model the road network as an edge-Markovian evolving graph (EMEG): a fixed
node set V and base edge set E, where each edge (and optionally node)
carries an independent two-state Markov chain advanced every `c` env steps;
an ON element turns OFF w.p. `p_off`, OFF turns ON w.p. `p_on`, so the
snapshot G_t is always a spanning subgraph of G with stationary closure
fraction rho = p_off / (p_off + p_on) and mean closure dwell 1/p_on events.
This is the standard evolving-graph model of Clementi et al. [VERIFY: A.
Clementi et al., "Flooding time in edge-Markovian dynamic graphs", PODC
2008]; pursuit on temporal graphs is at least as hard as the static
EXPTIME-complete game, and cop-number results on temporal graphs show the
problem becomes harder still [VERIFY: Erlebach & Spooner, cops-and-robbers
on temporal / periodic graphs; Morawietz et al., "A Timecop's Work Is
Harder Than You Think", MFCS 2020 -- check exact statements before citing].

Timing contract: obs_t is built on G_t, joint actions execute on G_t, then
the process advances to G_{t+1}. Agents never traverse an edge they did not
observe as open.

## 2. Zero-shot transfer statement (main text, proposition-style)

The policy touches the graph only through the feature map
phi(G_t, x_t) = (landmark-distance rows, agent-distance aggregates, local
occupancy flags, the current neighbor slot set). A static-graph policy
therefore plays any graph process without retraining whenever
(i) actions are executed on the observed snapshot (timing contract above);
(ii) the feature range under dynamics is contained in the trained range --
guaranteed by clamping snapshot distances at the base diameter and freezing
the anchor / agent-distance normalizers to the base graph (unreachable
reads as "maximally far", never as an out-of-scale sentinel);
(iii) the decision interface is width-independent -- the action-scoring
decoder scores whatever neighbor set the snapshot presents.
This is a property of the action-scoring family (AS-MAT, AIAYN enc-dec,
anchor or agent-distance features all transfer; fixed-slot heads like
MAPPO-mask violate (iii)). Empirics: capture stays ~100% with Len drift
52 -> 61 across rho in [0, 0.2] for both variants.

## 3. Why blinking helps the pursuers: 2-core contraction (appendix figure)

The flee evader's viability rests on escape-cycle structure: it confines
itself to the 2-core (pendant trees are 1-pursuer traps). Under Bernoulli
edge deletion the snapshot 2-core contracts much faster than connectivity
degrades (measured on the 54 held-out cities, 3 samples each):

| rho | 2-core node frac | largest-CC frac |
|---|---|---|
| 0    | 0.855 | 1.000 |
| 0.02 | 0.844 | 0.994 |
| 0.05 | 0.825 | 0.986 |
| 0.10 | 0.785 | 0.967 |
| 0.20 | 0.684 | 0.908 |
| 0.30 | 0.529 | 0.716 |

Deletion pushes sparse road graphs toward forest-like structure, and trees
are 1-cop-win: the evader loses escape structure long before the pursuers
lose reachability. This explains (a) why every pursuer strategy improves
with rho (Hungarian 11% -> 100% full-clear), (b) why capture rate saturates
and capture TIME is the informative metric, and (c) why the discriminating
band is rho <= 0.1. Node closures remove whole junctions (all incident
edges) and additionally create temporary sanctuaries / pursuer traps, which
is why they are the only axis that also slows the model (Len 57 -> 71).

## 4. Replanning instability under a fluctuating metric (appendix table)

Decomposition at rho = 0.1 (matched trajectories, 6 cities / 16 eps;
full-54 run queued): live-info heuristics with the conservative
wait-when-unreachable rule vs base-map fallback vs fully frozen map:

| info protocol | Hungarian | Greedy |
|---|---|---|
| live + wait | 84.4 / 215 | 56.2 / 330 |
| live + base fallback | 87.5 / 205 | 57.3 / 325 |
| frozen offline map | 94.8 / 170 | 91.7 / 222 |

The waiting rule explains only a small share; the bulk is plan churn:
myopic replanning on a fluctuating metric keeps switching targets and
directions, while the frozen map acts as a stable potential field
(persistent pursuit averages transient closures out). The learned policy
shows the opposite sign -- it is FASTER with live information (57.2 vs
64.3) -- i.e. it exploits real-time closures instead of being destabilized
by them. Framing: this is a baseline-robustness observation about reactive
shortest-path heuristics, not a defect of the learned policy; a
hysteresis/committed variant of Hungarian is the natural stronger baseline
(future work).

## 5. Information protocols (main text, 2-3 sentences + appendix)

Three regimes, all supported: live map (real-time closure info), frozen
offline map (feature_graph=base: features on the base metric, only action
legality and 1-hop sight are live), and -- future -- k-hop delayed closure
sensing (the last-seen-graph analogue of the sensing_radius protocol). The
headline robustness claim: with a frozen offline map the model loses only
7-10 Len at rho in [0.1, 0.2] and keeps 100% clear; matched-information
comparisons (model live vs heuristics live; model frozen vs heuristics
frozen) keep the 2-3.4x Len lead everywhere on Small/Medium.

## 6. Evaluation methodology (appendix, short)

The graph process is exogenous with its own RNG stream: at a fixed seed,
every strategy sees the identical closure realization AND identical spawn
sequence (common random numbers -> paired comparison, lower variance).
rho = 0 is regression-tested step-identical to the static env, so static
rows are byte-comparable to the paper's existing protocol. Distances are
recomputed per change event via the core rebind hook; per-event cost is one
all-pairs BFS (policy-side deployment needs only (m+k+L)-source BFS, which
is linear in edges -- the full APSP serves the flee opponent and oracle
baselines).

## 7. Placement recommendation

MAIN TEXT (one subsection, ~0.75 page + one table): setup para (Sec. 1),
transfer conditions (Sec. 2, compressed), one table = Small + Medium x
{static, edge rho=0.1 slow, node 0.05} x {AS-MAT, AIAYN, Hungarian,
Greedy}, and 2-3 sentences on the frozen-map robustness + node-closure
mechanism. Slow regime (change_every=10) as the presented protocol.
Multi-seed error bars from the queued 5-seed rows before any table lands.

APPENDIX: full rho grid (fast blink), dwell/change_every notes, pendant_ref
A/B, 2-core contraction table (Sec. 3), replanning decomposition (Sec. 4),
anchor-arm robustness, frozen-map full table, methodology (Sec. 6), Huge
tier.

EXCLUDE from tables (legitimately): the frozen-map HEURISTIC cells as a
headline comparison -- the live-vs-frozen heuristic delta mixes the waiting
artifact with plan churn; report them only inside the appendix
decomposition where the mechanism is explained. Never compare model-live
against heuristic-frozen or vice versa.

REPORT HONESTLY (do not drop): the Huge-tier inversion (blinking rescues
Hungarian 0 -> 92% past the model's 67 -> 71). Present as the scale
boundary of the zero-shot claim: the advantage holds through Medium
(~5x the training size) and inverts at ~20x, which motivates dynamic
fine-tuning at scale. Strengthened 22-city / 16-ep run queued; report with
that sample. A reviewer who reruns Huge would find this in an afternoon;
scoping the claim explicitly is strictly better than silence.

## 8. Experiment gaps

Queued (run_phase3_sweep.sh): compositions 3v1/3v7/5v5 under dynamics;
waiting-rule decomposition full 54; 5-seed model rows (AS-MAT + AIAYN);
Huge 22 cities x 16 eps.
Future: GNN wiring for a three-family dynamic table; hysteresis Hungarian;
k-hop delayed closure sensing; dynamic fine-tune at Medium/Huge scale;
denser rho grid near the discriminating band; Medium node row for AS-MAT.
