# GNN+Pointer 基线训练效率评估与优化空间分析

日期：2026-07-02。测量环境：RTX 5090 (32GB, GPU1)，PyTorch 2.10.0+cu128，分支 `cmp`。
测量脚本：`extensions/gnn_pointer/profile_gnn.py`（新增，核心代码未改动）；原始数据 JSON 位于 `extensions/gnn_pointer/logs/profile_*.json`。
iter 画像中 rollout 的对手为默认 flee（deterministic 2-core greedy flee，avoid_pendant 开启），与 `train_gnn.py` 训练配置一致。

**落地状态（同日实施）**：SpMM 稀疏聚合已直接替换进 `model.py` / `cross_model.py`（无开关、无近似，state_dict 不变），三级验证全部通过；训练冒烟实测端到端 4.3 倍（平均 1291 → 约 5556 steps/s）。详见第 7 节。

## 摘要（TL;DR）

1. 训练慢的判断属实：小 OSM 池 50M 步，GNN+Pointer 实际耗时 10.4 至 11.1 小时，而环境配置对应的 ASMAT (obs_radius=0) 仅 1.5 小时，慢约 7 倍。本次画像在中位城市上测得 1327 steps/s，与生产运行平均值（50M / 10.76h = 1291 steps/s）吻合，画像可信。
2. 瓶颈不在环境、不在 rollout，而在 PPO 更新阶段的整图 GraphSAGE 前向+反向：占单次迭代耗时的 87% 至 90%（backward 约 57-59%，forward 约 29-33%）。rollout 的 act 前向仅占 8%，env.step 仅占 1-3%。
3. 根因有三层，全部可以在**数学严格等价**（前向 1e-7、梯度 3e-7 量级一致，已逐参数校验）的前提下消除：
   - 稠密 gather 聚合实体化 (B, N, A, d) 邻居张量，显存与带宽都被放大 A 倍；
   - A 是全池统一 padding 宽度 37（由 cairo_downtown__n 一个度 36 的节点决定），而中位城市原生宽度只有 8，平均度只有 2.98，无效计算 4.6 倍（对真实边 9.2 倍）；
   - 每个样本对全部 N 个节点做消息传递，但 loss 只读 8 个 agent 节点和约 3A 个候选节点，其 L-hop 感受野（ball）实测饱和在 M ≈ 200-260 个节点，与 N 无关。
4. 实测三种等价实现：**稀疏聚合 SpMM 是当前训练规模（小 OSM 池）的首选**，更新路径快 5.4 倍（N=312）至 8.4 倍（N=795），显存降到 1/5；叠加 bf16 后快 11.6 倍（N=312）。局部子图前向（local）在小图上不如 SpMM（ball 覆盖率 63%/32%，且仍继承 A=37 padding），**交叉点实测在 N≈2000**：N=1723 两者打平，N=7118 上 local 反超 SpMM 4.6 倍。
5. 规模可行性边界：n≈7000（huge 池）上 dense 连 minibatch=256 都 OOM（训练不可行）；SpMM 可行（97.6ms、13.4GB）；local 21.4ms、2.9GB，且成本与 N 基本无关（由饱和的 ball 大小 M≈250-360 决定），是未来大图直训/微调的唯一可扩展路径。
6. 端到端折算（Amdahl，保持全部超参、minibatch=256、数值等价）：50M 步 10.76h 预计降到约 2.2-2.3h（SpMM fp32）或约 1.4-1.5h（SpMM+bf16），与 ASMAT (obs_radius=0) 同量级。若再把 minibatch 放大到 1024-2048（SpMM 后显存允许，但这改变 PPO 优化动力学，属于非等价改动，需要 A/B 验证），吞吐还有约 1.4-1.7 倍余量。
7. 显存："minibatch 只能开 256"（train_gnn.py 里的注释）完全是稠密 gather 实现造成的：dense 在 N=795 城市 K=1024 就 OOM（需要 28.7GB 额外分配），而 SpMM 在 K=2048 也只用 11.7GB。SpMM 后同卡可以并行跑 3-4 个 seed。

## 1 现状画像：一次真实训练迭代的钱花在哪

复刻 `train_gnn.py` 的完整迭代（T=256，n_envs=64，minibatch=256，4 epochs，agent_dist_features 开启，flee 对手），分段计时（CUDA 同步）：

| 分段 | small 中位城市 (N=312, ms/次) | 占比 | small 最大城市 (N=795, ms/次) | 占比 |
|---|---|---|---|---|
| update backward+step (`up_bwd`) | 28.5 | 59.2% | 61.6 | 57.0% |
| update forward (`up_fwd`) | 13.7 | 28.5% | 35.1 | 32.5% |
| rollout act 前向 (`ro_act`) | 3.7 | 7.6% | 8.8 | 8.1% |
| env.step (`ro_env`) | 1.3 | 2.6% | 1.3 | 1.2% |
| minibatch obs 重建 (`up_obs`) | 0.46 | 1.0% | 0.56 | 0.5% |
| rollout obs 构建 (`ro_obs`) | 0.27 | 0.6% | 0.27 | 0.3% |
| 其余（GAE、日志 .item()、截断 bootstrap、图切换 6ms/迭代） | 合计 | <1% | 合计 | <1% |

- FPS：中位城市 1327 steps/s，最大城市 593 steps/s（生产运行为 254 城轮询，平均 1291 steps/s，与中位城市测值一致）。
- 峰值显存：中位城市 3.37GB，最大城市 8.55GB（训练运行的峰值由池内最大城市决定）。
- 结论：**PPO 更新阶段的整图前向+反向占 87-90%**。obs 重建、GAE、日志同步、图切换均可忽略，不值得优化。`train_gnn_cross.py`（GNN 编码器 + 交叉注意力解码器，11.74h）共享同一个整图 GraphSAGE 编码器，瓶颈相同。

与其他基线的实测训练成本对照（同为 50M 步、同环境、5090）：

| 变体 | 实际墙钟 |
|---|---|
| GNN+Pointer（agent_dist，5 seeds） | 10.68 - 11.05 h |
| GNN+Pointer（anchor，5 seeds） | 10.35 - 10.60 h |
| GNN-cross 变体 | 11.74 h |
| ASMAT (obs_radius=1) | 4.20 - 4.67 h |
| **ASMAT (obs_radius=0，与 GNN 环境配置对应)** | **1.49 - 1.56 h** |
| MAPPO-mask | 2.56 - 2.67 h |

## 2 成本解剖：三层浪费

设 B 为批大小，N 为节点数，A 为 padding 宽度（=37），d=128，L=3 层。

**第一层：稠密 gather 实体化。** `GraphSAGELayer.forward` 用 `h[:, padded_adj]` 取邻居，物化 (B, N, A, d) 张量。K=256、N=312 时单层就是 256×312×37×128×4B ≈ 1.5GB，反向还要保存中间乘积，实测峰值 3.4GB（N=795 时 8.5GB）。GraphSAGE 的线性层 FLOPs 本身很小（约 5 GFLOP/层，5090 上不到 0.1ms），**整个更新是带宽受限的，时间全花在搬运这个膨胀张量上**。

**第二层：全池 padding。** `osm_pool` 把所有城市的 `padded_adj` 统一 pad 到池内最大宽度 gmax=37（cairo_downtown__n 的一个度 36 路口）。池内城市原生宽度中位数是 8，平均度 2.98：

- gather 工作量相对原生宽度膨胀：中位 4.62 倍（均值 4.49 倍）；
- 相对真实边数（平均度+1）：中位 9.19 倍。

**第三层：整图前向 vs 读出集。** loss 只读 8 个 agent 节点（value）和每个 pursuer 的候选槽（pointer）。3 层 GNN 下这些读出节点的感受野是 L-hop ball，实测 M(max)：N=312 时 196、N=795 时 253，随 N 增大趋于饱和（约 250-350，取决于 agent 分布而非图大小）。即 N=312 时约 37% 的节点计算是浪费，N=795 时 68%，n≈1700 时约 85%，n≈6300 时约 96%。

**排除项（实测确认不重要）：** `_forward` 里 value head 对全部 N 个节点计算、候选 gather 用 `h.repeat_interleave` 复制 (B·n_p, N, d)，这两处看着浪费，但 `dense_qf` 变体（只修这两处）与 dense 差别 <3%，因为编码器 gather 才是大头。obs 每 minibatch 重建（positions-only buffer 的代价）只有 0.17-0.26ms，设计是对的。

## 3 三种数学等价实现：实测

四个变体（`profile_gnn.py`）：`dense` = 现行实现；`dense_qf` = 现行编码器 + head 侧两处小修；`spmm` = 行归一化稀疏 CSR 聚合 h ← D^-1 (A+I) h，不物化任何 (B,N,A,d) 张量，天然免疫 padding；`local` = 已验证的 agent-ball 局部前向改成可训练版（去掉 no_grad）。

### 3.1 正确性（对 dense fp32 逐参数校验）

| 变体 | max\|Δv\| | max\|Δlogit\| | 梯度 max 绝对差 | 梯度 max 相对差 | 判定 |
|---|---|---|---|---|---|
| dense_qf | 4.2e-07 | 0.0 | 1.4e-06 | 2.5e-07 | 精确 |
| spmm | 5.1e-07 | 2.1e-07 | 1.4e-06 | 3.5e-07 | 精确 |
| local | 5.4e-07 | 2.7e-07 | 9.5e-07 | 3.6e-07 | 精确 |

两点说明：
- `action_head` 末层 bias 的梯度在数学上恒为 0（softmax 平移不变性），其数值是 1e-9 级浮点噪声，相对差度量对其排除（阈值 |ref|max > 1e-4），其余全部参数的梯度相对差都在 3e-7 量级，即 fp32 噪声水平。
- local 的**训练梯度**也精确的原因：loss 只依赖读出节点的第 L 层输出，第 l 层值只需要在距读出集 ≤ L-l 的范围内精确（边界节点的错误值追不上收缩的需求边界，与前向 PoC 同一论证）；参数只通过这个依赖锥影响 loss，而局部子图完整复现了该锥。dropout=0（训练配置默认值）下严格成立。

### 3.2 act 路径（rollout 用，no-grad，B=64）

| 变体 | N=312 | 峰值显存 | N=795 | 峰值显存 |
|---|---|---|---|---|
| dense | 3.43 ms | 780 MB | 8.54 ms | 1958 MB |
| spmm | **0.43 ms (8.0x)** | **87 MB** | **0.88 ms (9.8x)** | **192 MB** |
| local | 2.49 ms | 502 MB | 3.07 ms | 659 MB |

### 3.3 update 路径（fwd+bwd，K=256）

| 变体 | N=312 fp32 | N=312 bf16 | N=795 fp32 | N=795 bf16 |
|---|---|---|---|---|
| dense | 41.1 ms / 3363 MB | 36.4 ms / 3274 MB | 95.3 ms / 8537 MB | 92.9 ms / 8310 MB |
| dense_qf | 40.1 ms | 36.2 ms | 94.2 ms | 91.9 ms |
| spmm | **7.5 ms / 671 MB** | **3.6 ms / 484 MB** | **11.4 ms / 1609 MB** | **9.3 ms / 1204 MB** |
| local | 25.2 ms / 2117 MB | 21.4 ms | 32.4 ms / 2870 MB | 31.7 ms |

- SpMM fp32 对 dense fp32：5.4 倍（N=312）/ 8.4 倍（N=795），显存 1/5。
- SpMM+bf16 对 dense fp32：11.6 倍（N=312）/ 10.3 倍（N=795）。bf16 对 dense 几乎无效（仍是 gather 带宽受限），对 SpMM 有效（线性层进入 bf16；稀疏乘保持 fp32，经自定义 autograd Function 显式反向，cuSPARSE 不支持混合精度）。
- bf16 的数值影响只在正常训练噪声范围（logit 差 1e-2 量级），非严格等价，建议作为第二档开关。

### 3.4 minibatch 扩展性（fwd+bwd，samples/s）

| 变体 | K=256 | K=1024 | K=2048 |
|---|---|---|---|
| dense (N=312) | 6.2k/s (3.4GB) | 9.9k/s (13.4GB) | OOM |
| spmm (N=312) | 34.0k/s (0.7GB) | 48.0k/s (2.4GB) | **58.6k/s (4.7GB)** |
| local (N=312) | 9.9k/s (2.2GB) | 11.5k/s (8.5GB) | 10.8k/s (18.1GB) |
| dense (N=795) | 2.7k/s (8.6GB) | OOM | OOM |
| spmm (N=795) | 22.5k/s (1.7GB) | 22.0k/s (6.0GB) | 22.9k/s (11.7GB) |
| local (N=795) | 8.0k/s (2.9GB) | 7.7k/s (11.6GB) | 7.8k/s (23.2GB) |

train_gnn.py 注释里"ASMAT 的 minibatch=2048 需要约 30GB/层，只能开 256"的约束在 SpMM 下不复存在：K=2048 全池最大城市也只要 11.7GB。K=256→2048 对 SpMM 还有 1.7 倍吞吐余量（N=312；N=795 时已打平，瓶颈转为稀疏乘本身）。

### 3.5 local 与 spmm 的适用域：交叉点实测在 N ≈ 2000

update 路径（fwd+bwd，K=256，fp32）随图规模的对比：

| N（城市） | dense | spmm | local | 胜者 |
|---|---|---|---|---|
| 312 (small 中位) | 41.1 ms | **7.5 ms** | 25.2 ms | spmm 3.3x 优于 local |
| 795 (small 最大) | 95.3 ms | **11.4 ms** | 32.4 ms | spmm 2.8x |
| 1723 (large 中位) | 161.0 ms | **23.5 ms** | 28.8 ms | 基本打平 |
| 7118 (huge 中位) | OOM | 97.6 ms | **21.4 ms** | local 4.6x 优于 spmm |

- 小图上 local 输的原因：ball 覆盖率太高（M/N = 63% @ N=312、32% @ N=795），子图内 gather 仍用池 padding 宽度，且每 minibatch 重做 BFS+打包。
- local 的成本与 N 基本无关（全程 21-32 ms，由 M ≈ 200-360 和 padding 宽度决定），所以 N 越大相对优势越大；推理端此前已在 Table 2/3 协议上逐状态 bit-close 验证（`eval_local_forward.py`，N=10k 网格 18 倍）。
- 两者正交可组合：ball 内改用稀疏/原生宽度聚合；ball 与打包可按 rollout 预计算一次、4 个 epoch 复用（当前实现是每 minibatch 重算）。只有计划做 large/huge 直训或 warm-start 微调时才值得实现训练版 local。

## 4 large / huge 规模：训练可行性边界

**large 池（n 均值约 1739，caracas_centro N=1723，padded_A=28）**，完整迭代画像：FPS 355（update 占 90%，其中 backward 56.8%、forward 33.2%），峰值显存 14.6GB。此前 osm_large 从零直训失败的那次运行，就是在按这个代价烧卡：dense 在 K=1024 需要额外 23.6GB，直接 OOM。SpMM 后同配置更新路径 6.9 倍（161→23.5 ms），迭代折算约 6.3 倍（FPS 355 → 约 2200），峰值显存 14.6GB → 约 3.4GB。**后续按计划做 warm-start 微调时，这一步应先落地。**

**huge 池（n 均值约 7000，测试集中位城市 N=7118，padded_A=11）**：

| 变体 | act (B=64) | update K=256 | update 显存 | K 扩展性 |
|---|---|---|---|---|
| dense | 47.1 ms / 10.0GB | **OOM（训练不可行）** | 需 +17.4GB | 全 OOM |
| spmm | 9.3 ms / 1.7GB | 97.6 ms | 13.4GB | K=1024 OOM |
| local | **2.4 ms / 0.8GB** | **21.4 ms** | **2.9GB** | K=2048 仍 10.3k/s、22GB |

local 的 ball M=323-360，只算 5% 的节点；n≈7000 规模上唯一能放大 minibatch 的路径是 local（spmm 的 (K,N,d) 激活在 K=1024 也会 OOM，此规模连 obs 全图特征本身都有 2GB 量级，见 P4）。梯度精确性在全部三个规模均逐参数复验通过（相对差 3e-7 至 5e-7）。

## 5 端到端折算与建议路线图

用第 1 节的分段占比做 Amdahl 折算（保持 minibatch=256、全部超参不变、数值等价）：

| 方案 | 中位城市迭代加速 | 50M 步预计墙钟（现 10.76h） |
|---|---|---|
| SpMM fp32（update+act 都换） | 4.6x | 约 2.3 h |
| SpMM + bf16 | 7.6x | 约 1.4 h |
| 上述 + K=1024（非等价，需 A/B） | 约 10x | 约 1.1 h |

（N=795 城市折算为 7.2x / 8.4x，池内大城市收益更高；按池平均取保守值 4.5-5x / 7-7.5x，即 2.2-2.4h / 1.4-1.6h。）

优先级建议：

- **P0：SpMM 聚合（已完成，2026-07-02 直接替换进源码，无开关，见第 7 节）**。`model.py` 的 encode 与两处 head、`cross_model.py` 的 `_encode_nodes` 全部切换；`_GraphAggCache` 在 `rebind_graph` 换图时按张量身份自动重建 CSR（约 1ms）。旧 checkpoint 直接互通。
- **P1：bf16 autocast 开关**。对 SpMM 路径再拿 2 倍（N=312），实现里稀疏乘需保持 fp32（`profile_gnn.py` 的 `_SpmmFixed` 已给出可复用的写法）。非严格等价，建议与 P0 分开验证。
- **P2：放大 minibatch 至 1024**（可选，非等价）：SpMM 后显存允许，吞吐再 +40%；PPO 动力学改变（每 epoch 更新次数变少），需要重验一次收敛质量，或按线性缩放调 lr。
- **P3：local 训练版**：留到 large/huge 直训或 warm-start 微调提上日程时再做（配合 osm_large 失败后的微调计划），届时与 SpMM 组合并把 ball 预计算按 rollout 摊销。
- **P4：obs 构建 ball 化**（仅 huge 规模需要）：`build_gnn_obs_from_state` 物化 (B, N, d_in) 全图特征，n≈6300、K=2048 时仅 obs 就 2.7GB；local 化训练时应只为 ball 内节点 gather 特征。
- **不值得做**：value head 后移/去 repeat_interleave 单独做（<3%）；obs 重建、GAE、日志、图切换优化（合计 <2%）；torch.compile（收益预计有限且与动态 N/A 形状不友好，未测）。

风险与注意事项：
- cuSPARSE CSR 在 torch 2.10 标记 beta（导入时有 UserWarning），本次全部基准未见异常；如遇问题可回退 COO（脚本已内置 fallback）。
- 现行 dense gather 的反向本身用 atomicAdd（非确定性）；SpMM 反向换成显式 agg^T 稀疏乘，非确定性来源不增加。`--deterministic` 复现流程不受影响。
- 权重、checkpoint 格式完全不变：这是纯前向实现替换，任何新旧组合（旧 ckpt + 新前向 / 新 ckpt + 旧前向）都合法。

## 6 测量记录（依 compute 记录规约）

- 本次 profiling 与落地验证共消耗：单卡 RTX 5090 (GPU1) 约 0.8 GPU 小时。
- 复现命令（源码切换后，脚本中 `dense`/`dense_qf` 行走保留的 legacy gather 参照路径，`spmm` 行即生产 `model._forward`，兼作回归检查）：
  ```bash
  CUDA_VISIBLE_DEVICES=1 python -m extensions.gnn_pointer.profile_gnn \
      --dataset small --graph median --mode both --agent_dist_features
  # --dataset large|huge --graph median|max ；--mode micro 只跑微基准
  ```
- 生产锚点：`checkpoints/osm_gnn_agentdist_s{0,1,3,42,99}/config.json` 的 `train_wallclock_s`（10.68-11.05h）；ASMAT 对照 `checkpoints/osm_asmat_or0_s*`（1.49-1.56h）。

## 7 落地记录（2026-07-02 当日实施，无开关直接替换）

改动文件：

- `extensions/gnn_pointer/model.py`：新增 `build_agg_matrices`（行归一化 D^-1 (A+I)，CSR，COO 兜底）、`_SpmmAgg`（自定义 autograd Function，反向为显式 agg^T 稀疏乘，autocast 安全）、`_GraphAggCache`（按 (padded_adj, valid_mask) 张量身份的单槽缓存，`rebind_graph`/`set_graph` 换图自然失效，重建约 1ms）与共享编码函数 `sage_encode`（节点主序 (N,B,d)，每层稀疏乘零拷贝 reshape）。`GNNPointerModel.encode` 切换为稀疏聚合；`_forward` / `get_value` 的 value/pointer head 改为先 gather 再计算（去掉全图 value head 与 `repeat_interleave` 复制）。`GraphSAGELayer.forward` 保留原 gather 实现作为参照路径；参数结构与 state_dict 完全不变。
- `extensions/gnn_pointer/cross_model.py`：`_encode_nodes` 改用共享 `sage_encode`（同一缓存机制）。
- `extensions/gnn_pointer/train_gnn.py`：仅更新过时的 minibatch 显存注释（默认 256 不变，保持与已发表配方可比）。
- `extensions/gnn_pointer/profile_gnn.py`：转为 legacy-vs-production 回归工具。

验证（全部通过）：

1. 数值等价（随机权重，santiago N=312）：新生产路径对 legacy 前向 max|Δv|=5.1e-07、max|Δlogit|=2.1e-07，逐参数梯度相对差 3.5e-07（fp32 噪声级）；更新路径 7.7ms / 710MB（legacy 41.1ms / 3363MB）。
2. 真实 checkpoint 回归：`osm_gnn_agentdist_s0` 严格模式加载成功（证明 state_dict 兼容）；3 个 held-out 城市（N=158/305/702）各 300 步真实 flee 轨迹共 14400 个状态上，max|Δlogit| ≤ 3.1e-05、max|Δv| ≤ 1.1e-05，与此前 local-forward 在真实轨迹上的量级一致，远低于决策边界。
3. 训练冒烟：1M 步（61 迭代，池轮询）3 分钟完成，reward 50.9→53.8、len 203→60-105、熵 1.40→0.86、KL/clip 正常、无 NaN；FPS 4227-8248（随城市大小波动），平均约 5556 steps/s，为生产平均值 1291 的 4.3 倍，与第 5 节折算预测一致。50M 步按此约 2.5h。
4. `test_cross_smoke.py` 全部 PASS（obs 与核心 env 逐槽一致 + act/evaluate/get_value + backward，两种特征配置）。

性质声明：本次替换**数学无损（无任何近似）但非逐位一致**：浮点求和顺序改变（cuSPARSE 加权求和 vs gather-乘-求和），差异 1e-7 量级，对训练的影响等同更换一个 BLAS 算法版本。旧 checkpoint 与新代码、新 checkpoint 与旧前向完全互通。bf16 与更大 minibatch 属非无损选项，均未启用。
