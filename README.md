# FedLoRA 单卡联邦语言实验

在 Llama 3.2 1B Base 和两组 FedDPA FLAN 数据上比较九种 LoRA 方法。每组正式实验有 8 个客户端、20 轮训练，按最终轮的 ROUGE-1 报告个性化性能 P 和测试时个性化性能 TTP。

[环境准备与冒烟](#环境准备与冒烟) · [正式训练](#正式训练) · [旧实验续训与回滚](docs/evaluation-resume.md) · [单卡性能测试](#单卡性能测试) · [结果与报告](#结果与报告) · [实验协议](#实验协议) · [本地回归测试](#本地回归测试)

## 环境准备与冒烟

目标环境为 AutoDL 单张 RTX 4090 D、Ubuntu 22.04、Python 3.12、PyTorch 2.8.0+cu128。项目依赖固定 Flower 1.44.0、Ray Core 2.56.0 和 Transformers 4.57.6。以下命令沿用 AutoDL 镜像中的 PyTorch，并安装报告绘图及 GPU 采样依赖。

```bash
git clone https://github.com/zhangwenkai0909/FedLoRA.git
cd FedLoRA
export XDG_CACHE_HOME=/root/autodl-tmp/cache
export HF_HOME="$XDG_CACHE_HOME/huggingface"
export PIP_CACHE_DIR="$XDG_CACHE_HOME/pip"
python -m venv --system-site-packages /root/venvs/fedlora
source /root/venvs/fedlora/bin/activate
python -m pip install -e '.[plots,profile]'
python -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(), torch.cuda.is_bf16_supported())'
```

用已获 Meta 授权的 Hugging Face 账号下载固定版本的 Base 权重，约 2.47 GB。已有该版本快照时，从 `--check` 开始即可。两组预处理数据和校验清单已随仓库提供。[模型快照](https://huggingface.co/meta-llama/Llama-3.2-1B/tree/4e20de362430cd3b72f300e6b0f18e50e7166e08) · [数据来源](https://github.com/Lydia-yang/FedDPA/tree/cf638c11ecf931b2a3be841d3062912b855f3a8d/data)

```bash
hf auth login
hf download meta-llama/Llama-3.2-1B \
  --revision 4e20de362430cd3b72f300e6b0f18e50e7166e08 \
  --include 'config.json' 'generation_config.json' 'model.safetensors' 'tokenizer*.json' 'special_tokens_map.json' \
  --local-dir /root/models/Llama-3.2-1B
export HF_HUB_OFFLINE=1
python run_flan.py --check --dataset dataset1 dataset2
```

用真实模型在 Dataset 1 上跑九种方法的两轮冒烟。每端使用 8 条训练样本、4 条测试样本，第二轮会走到 FedDPA 的私有训练和 FedALT 的跨轮状态恢复。结果写入独立目录。

```bash
python run_flan.py --smoke --dataset dataset1 --method all --parallel-clients 2 \
  --eval-batch-size 4 --parallel-eval-clients 2 \
  --output /root/autodl-tmp/results/smoke-ray2
```

## 正式训练

### 后台训练、监控与自动关机

首次正式训练使用下面的 tmux 脚本。当前工作区选择 Dataset 1、九种方法及 4 个训练 Worker。已有正式结果时，从原有任务计划和最近完整轮继续。参见[当前 AutoDL 实验续训、监控与回滚](docs/evaluation-resume.md)。[选择任务与并发数](#选择任务与并发数)

**训练和报告导出全部成功后，脚本默认关闭整台 AutoDL 实例。** 需要保留实例时，将 `SHUTDOWN_ON_SUCCESS` 改为 `0`。任务失败时实例保持运行，错误保存在本次结果目录的 `train.log` 中。[AutoDL 后台运行说明](https://api.autodl.com/docs/daemon/) · [AutoDL 自动关机说明](https://api.autodl.com/docs/save_money/)

先在仓库根目录创建会话。如果镜像缺少 tmux，可用 `apt-get update && apt-get install -y tmux` 安装。

```bash
tmux new -s fedlora
```

在新会话的 Bash 终端执行整段命令。启动时记下打印的结果目录，监控、恢复和导出都使用这个目录。

```bash
(
  set -eo pipefail
  SHUTDOWN_ON_SUCCESS=1
  source /root/venvs/fedlora/bin/activate
  export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
  export XDG_CACHE_HOME=/root/autodl-tmp/cache
  export HF_HOME="$XDG_CACHE_HOME/huggingface"

  mkdir -p /root/autodl-tmp/results
  OUT=$(mktemp -d /root/autodl-tmp/results/formal-XXXXXXXX)
  echo "本次结果目录：$OUT"
  python run_flan.py --output "$OUT" --report 2>&1 | tee "$OUT/train.log"

  if [ "$SHUTDOWN_ON_SUCCESS" = 1 ]; then
    sync
    /usr/bin/shutdown
  fi
)
```

| 训练中要做的事 | 操作 |
|---|---|
| 断开 SSH，保留训练 | 先按 `Ctrl+B`，松开后按 `D`。重连用 `tmux attach -t fedlora`。 |
| 查看客户端进度 | 在另一终端执行 `tail -f /实际结果目录/train.log`。服务端显示数据集、方法、轮次及运行和排队的客户端 ID。 |
| 查看 loss 和剩余时间 | 带客户端 ID 的日志在首步、末步和训练期间约每 10 秒输出步数、loss、用时、ETA 和进程显存峰值。需要保留所有 Worker 日志行时，可在启动前执行 `export RAY_DEDUP_LOGS=0`。 |
| 查看整卡显存和磁盘 | `watch -n 5 nvidia-smi` 查看 GPU，`df -h /root/autodl-tmp` 查看数据盘剩余空间。 |

### 选择任务与并发数

| 设置位置 | 控制内容 |
|---|---|
| [pyproject.toml](pyproject.toml) 的 `[tool.fedlora.training]` | 当前选择 Dataset 1 和九种方法。各个「数据集 × 方法」组合依次运行，各保留一个结果子目录。 |
| [configs/flan.toml](configs/flan.toml) 的 `[experiment]` | 模型路径、种子、训练预算和并发资源。正式训练默认 CUDA、BF16、`clients = 8`、`parallel_clients = 4`、`worker_cpus = 2`。 |
| 后台脚本中的 `python run_flan.py` 命令 | 可追加参数临时覆盖相应设置。例如 `--dataset dataset2 --method fedit fedlora_qr --parallel-clients 4` 仅运行 Dataset 2 的两种方法，每轮仍有 8 个客户端。 |

固定任务选择时，可将 `pyproject.toml` 中的训练计划改为以下内容。两项列表均须非空、无重复，`methods = ["all"]` 选中九种方法。显式传入 `--config` 时，该文件的 `[experiment].dataset` 提供默认数据集，`--dataset` 可进一步覆盖。

```toml
[tool.fedlora.training]
datasets = ["dataset1", "dataset2"]
methods = ["fedit", "fedlora_qr"]
```

`--parallel-clients` 接受 1–8。取 1 时在主进程串行训练。取 4 时，Ray ActorPool 将整轮 8 个客户端的 Flower 消息派给 4 个持久化 Actor，空闲 Actor 接手等待中的客户端。每个 Actor 独立持有一个模型，按客户端 ID 和轮次恢复参数及随机种子。服务端收齐本轮全部回复后按 ID 排序聚合。Local-LoRA 各端独立训练，Centralized 始终使用一个合并训练池。

实际 Actor 数最多等于参与客户端数。每个 Actor 默认预留 2 个逻辑 CPU，4 并发需要 8 个可调度 CPU。单卡逻辑 GPU 份额约为 `1 / Actor 数`，按 Ray 的资源精度向下取整。所有 Actor 共享整卡显存，份额仅用于调度。并发训练前释放主进程的初始化模型。评估复用训练 Actor，默认用 1 个。个性化模型按模型所属客户端分工，共享模型按互不重叠的测试任务分工。无量化配置下闲置 Actor 的基座暂存于 CPU，量化权重保留在原设备。主机内存还需容纳 Ray Object Store 中的编码数据及公共 QR 基。

### 评估并发与 CPU 线程

| 参数 | 默认值 | 生效阶段 |
|---|---:|---|
| `--eval-batch-size` | 0 | 0 沿用训练 micro-batch，正整数单独指定每批生成样本数。 |
| `--parallel-eval-clients` | 1 | 最多 8 个评估执行槽，实际数量受客户端数限制。训练并发数单独配置。 |
| `--train-cpu-threads` | 1 | 每个训练 Worker 的 PyTorch CPU 线程数，也用于集中式训练。 |
| `--aggregation-cpu-threads` | 1 | 服务端聚合，包括 FlexLoRA 的 CPU SVD。 |
| `--eval-cpu-threads` | 1 | 每个评估执行槽的 PyTorch CPU 线程数。 |

训练、聚合和评估分阶段执行。Ray 按同时活跃的 Worker 预留逻辑 CPU，PyTorch 在进入相应阶段时切换线程数。18 vCPU 下，4 个评估 Worker 各用 4 线程需要 16 个线程，各用 8 线程则超额。服务端按模型归属、测试端和原始样本编号核对预测后统一写文件。日志中的 `eval_owner`、`task`、`samples`、`elapsed_s`、`eta_s` 为当前评估执行槽的进度。共享模型的 owner 显示为 None。

### 从检查点恢复

恢复当前方法时，使用最近一个完整轮的 `checkpoint.pt`。独立重评可使用任一保留的检查点。两种操作均读取该运行记录的数据集、方法和配置。

```bash
python run_flan.py --resume /path/to/run/round-012/checkpoint.pt
python run_flan.py --evaluate /path/to/run/round-020/checkpoint.pt
```

服务端在客户端结果收齐、聚合和评估完成后保存完整轮，默认保留最近两轮权重，逐轮预测和指标持续保留。`--keep-checkpoints 0` 保留全部权重，单个稠密 FP32 Q/V 更新约 320 MiB。恢复时先验证原始完整签名，再检查模型、数据、协议、源码和运行环境。已登记源码版本之间的迁移或执行参数切换，要用新设置重评最近完整轮，核对全部逐样本文本和指标后才开始下一轮。每次迁移留存独立审计目录。模型和数据目录可以重定位。针对 formal-PbGW5gKG 的快照、性能扫描、续训和回滚命令见[操作手册](docs/evaluation-resume.md)。

## 单卡性能测试

**只测评估**时运行下列命令。示例使用已有 FedDPA 权重，每个组合评估前 4 个模型在前 4 个任务上各 16 条样本，共 256 次预测。性能对照取同一子集，以原训练 micro-batch、1 个执行槽和 1 个线程重新计时；文本和 ROUGE 差异对照旧轮真实保存的预测。完整参数扫描与指标说明见[评估性能测试](docs/evaluation-resume.md#评估性能测试)。

```bash
python profile_evaluation.py --checkpoint "$CKPT" --output /root/autodl-tmp/results/eval-profiles \
  --clients 4 --samples-per-task 16 --eval-batch-size 4 8 16 32 \
  --parallel-eval-clients 1 2 4 --eval-cpu-threads 1 2 4 8
```

**只测训练**时使用原有的 FedIT 性能入口。在 AutoDL 同一张空闲 GPU 上比较 1、2、4、6 并发。每档都训练同一批 8 个客户端，完成 FedIT 第一轮的 1,200 个优化步。默认每 Actor 预留 2 个逻辑 CPU，6 并发需要 12 个可调度 CPU，也可用 `--worker-cpus` 为整组测量统一指定预留量。

```bash
python profile_fedit_memory.py --dataset dataset1 --concurrency 1 2 4 6 \
  --output /root/autodl-tmp/results/concurrency-profiles
```

新目录下的 `benchmark.json` 逐档记录以下指标。计时起于模型和 Actor 就绪后，覆盖消息分发、排队、本地训练和结果收集，止于聚合前。各档核对逐端样本数、步数与目标 token 数。OOM 或监控异常时保留已完成的测量，记录失败原因并以非零状态退出。

| 关注点 | 如何读数 |
|---|---|
| 哪档完成得最快 | 看 `training_wall_seconds`、目标 tokens/s、优化步/s 和 `speedup_vs_serial`。加速比等于串行墙钟时间除以本档墙钟时间。 |
| 整卡还剩多少空间 | NVML 按物理 GPU UUID 每约 0.2 秒采样已用显存和利用率。整卡采样峰值包含同卡其他进程，也可能漏过短暂尖峰。 |
| 哪个进程用量最高 | 按 PID 查看 PyTorch 的 `peak_allocated_bytes` 和 `peak_reserved_bytes`。不同进程的峰值可能出现在不同时刻。 |
| 主机开销 | 同时查看整机平均 CPU 使用率和系统内存峰值。 |

只测一个客户端的分配器峰值时，执行 `python profile_fedit_memory.py --dataset dataset1 --client 0`，客户端编号为 0–7。该命令使用所选端的 300 条样本完成 150 步训练，默认将 JSON 写入 `/root/autodl-tmp/results/flan/memory-profiles/`。`before_training_allocated_bytes` 是训练前基座占用，`extra_peak_allocated_bytes` 是本地训练带来的增量，`peak_reserved_bytes` 含分配器缓存。

## 结果与报告

`--report` 在正式训练结束后把最终比较表和收敛图导出到本次结果根目录。对已有结果，可在 CPU 或 GPU 环境运行 `python -m fedlora_lab.report /实际结果目录`。重建报告时保留 `task-plans/`、各运行的 `config.json` 和逐轮 `evaluation.json`。

| 位置 | 文件与用途 |
|---|---|
| 结果根目录 | `comparison.csv` 汇总每种方法的最终 P、TTP 及相对对照的差值。`task-plans/` 记录任务计划，`execution_manifest.json` 给出各方法、各轮的完整配置和源码指纹。 |
| 结果根目录，按数据集 | `table_dataset1.csv`、`table_dataset1.png` 展示八项任务及 Average，`convergence_dataset1.png` 并排展示 P、TTP。Dataset 2 文件名对应使用 `dataset2`。 |
| 结果根目录，按指标 | `convergence_P.png`、`convergence_TTP.png` 从第 1 轮开始，按数据集分面。只运行 Local-LoRA 时导出 P 图。 |
| 方法子目录 | `config.json` 保存参数、哈希与环境，`budget.json` 保存训练样本数、步数、秩和公共基大小。 |
| 方法子目录的 `round-XXX/` | `evaluation.json` 保存评估矩阵和指标，`predictions.jsonl` 保存逐样本预测、参考答案与分数，`round.json` 保存各端训练与通信统计，`checkpoint.pt` 用于恢复与重评。新版另存 `execution.json` 和 `evaluation_profile.json`。 |

### 读 P 和 TTP

`cross_client_matrix` 的元素 $R_{ij}$ 表示客户端 $i$ 的部署模型在任务 $j$ 上的平均 ROUGE-1 F1。每条预测和参考答案先转小写，提取 ASCII 字母与数字词，按 unigram 多重集计算 F1，随后在任务内取平均。

- **P** 是八个对角元素 $R_{ii}$ 的等权平均，独立对照为 Local-LoRA。**TTP** 是全部 64 个元素的等权平均，包含本地任务，集中式对照为 Centralized。
- 分任务表中，第 $i$ 列的 P 为 $R_{ii}$，TTP 为模型 $i$ 在八个任务上的行均值。共享模型每轮生成 1,600 条预测，P 与 TTP 相等。个性化模型完整评估需生成 12,800 条。FedDPA 预热轮评估共享模型，Local-LoRA 仅评估本地任务，其 TTP 和交叉矩阵为 `null`。
- JSON 和 `comparison.csv` 使用 0–1 分值，分任务表和曲线使用百分制。Average 在舍入前计算，图表加粗各任务显示到两位小数的最高分。配对差值 `P_minus_local`、`TTP_minus_centralized` 为同数据集、同种子的差值均值，缺少对应对照时留空。[FedDPA 表 1、表 2 与图 3](https://arxiv.org/pdf/2403.19211#page=8)

默认种子为 42。在同一结果根目录用 `--seed 43` 等补跑相同任务，可汇总多种子均值和样本标准差。曲线阴影为 ±1 个样本标准差，单种子只画折线。报告按已保存的任务计划核对完整轮次，每个数据集内各方法须有相同的种子集合，同一组合和种子只保留一次正式运行。旧版结果目录缺少任务计划时，按其中已有的正式运行汇总。

### 读每轮耗时

| `round.json` 字段 | 测量范围 |
|---|---|
| `training_wall_seconds` | 从准备本轮客户端任务到收齐并整理结果的墙钟时间，含启用的本地验证。 |
| `client_training_seconds_sum` | 各客户端本地训练时间之和，并发时区间可以重叠。 |
| `aggregation_time`、`evaluation_time` | 分别计时。QR 聚合耗时含下行和客户端 SVD，评估耗时含闲置 Worker 释放显存的过程。 |
| `peak_gpu_memory` | 本轮记录到的最大单进程 PyTorch 已分配显存，单位为字节。整卡用量见单卡性能测试的 NVML 采样。 |

## 实验协议

两组数据分别训练和报告。每组沿用作者的 8 个客户端及原始样本顺序，每端 300 条训练样本、200 条测试样本，共 2,400 条训练和 1,600 条测试样本。默认验证集占比为 0，按最终轮比较。需从固定数据版本重建时，在新目录运行 `python -m fedlora_lab.flan.data prepare --dataset dataset1 --root /path/to/new-data`，训练时用 `--data-root` 指定该目录。

| 客户端 | Dataset 1 | Dataset 2 |
|---|---|---|
| 0 | glue_qqp | paws_wiki |
| 1 | snli | hellaswag |
| 2 | web_nlg_en | qnli |
| 3 | fix_punct | word_segment |
| 4 | cola | gigaword |
| 5 | wic | bool_q |
| 6 | definite_pronoun_resolution | sentiment140 |
| 7 | trec | arc_easy |

| 配置 | 正式默认值 |
|---|---|
| 模型 | 约 1.24B 参数，16 层，隐藏维度 2048，冻结基座和输出头，BF16、无量化、梯度检查点 |
| LoRA | 每层 q_proj、v_proj；rank 8、α 16、dropout 0.05。A 高斯初始化，方差 1/in_features；B 初始为零；适配器主参数 FP32 |
| SFT | alpaca_short 提示，训练上下文上限 512，仅答案与 EOS 参与 token 平均交叉熵 |
| 优化器 | AdamW、恒定学习率 0.0003、weight decay 0、梯度裁剪 1 |
| 联邦预算 | 全员参与，20 轮，每端每轮 10 epoch，micro-batch 4、累积 5、有效 batch 20 |
| 集中式预算 | compute_matched，合并训练池并保留优化器；20 个评估点。每条基线每组均为 24,000 次优化更新、480,000 次训练样本访问 |
| 生成 | 确定性 4-beam，开启 KV cache；每组上限为 max(配置的 generation_tokens, 该组训练答案最大 token 数含 EOS)，当前配置下限 160，对同组所有方法固定 |

每端每轮 150 个优化步，FedDPA 的两个阶段共享这份预算。主比较的训练步数和数据访问量相同。`paper_aligned`（集中式 50 epoch）、异构秩和量化实验使用独立结果目录。

### 九种方法

| 方法 | 本地训练、聚合与部署 |
|---|---|
| `centralized` | 合并训练分区训练一个 LoRA，跨评估点保留 AdamW 状态。 |
| `local` | 各端沿用自己的适配器，初始化、每轮优化器重置、采样顺序和步数与 FedIT 对齐，联邦通信量为零。 |
| `fedit` | 训练 A、B，服务端按样本数分别平均两个因子。 |
| `ffalora` | 各端按共同种子固定 A，只训练和传输 B。 |
| `flexlora` | 聚合加权 BA，为各端下发对应秩的 SVD 因子，评估完整加权更新。主比较中各端秩均为 8。 |
| `flora` | 服务端堆叠客户端因子，跨轮累积完整更新，用于下一轮训练和本轮评估。 |
| `feddpa` | FedDPA-T 首轮训练共享 LoRA。此后固定共享分支，以 0.5 权重训练私有分支 75 步，再独立训练共享分支 75 步，仅上传共享分支。推理时从本端训练集确定性抽取 5 条指令，用共享适配器提取末 token 表示，将平均余弦相似度裁剪到 [0,1] 后乘 0.5，得到本地分支权重。 |
| `fedalt` | 保留本地 LoRA 和各 Q/V 层的双路 token 路由器。冻结其余客户端的聚合分支，只上传本地 A、B。服务端为每端分别平均其余 7 端的因子，首轮对端增量为零。 |
| `fedlora_qr` | 在固定的公共 QR 基中训练 P、A。服务端逐方向为每个接收端计算权重并下发完整平衡因子，由客户端按自己的秩截断、部署并续训。 |

一个 rank-8 LoRA 有 851,968 个参数，FFA-LoRA 每端训练 327,680 个，FedALT 每端另训练 131,072 个路由器参数。FedDPA 原作者的脚本可为两个阶段分别分配完整预算，本实验统一按每端 150 步比较。[FedDPA 论文](https://arxiv.org/abs/2403.19211) · [FedDPA 实现](https://github.com/Lydia-yang/FedDPA/tree/cf638c11ecf931b2a3be841d3062912b855f3a8d/code) · [FedALT 论文](https://arxiv.org/abs/2503.11880) · [FedALT 实现](https://github.com/WttDayDayKing/FedALT/tree/646a8468214c38db7d48c5428bdf4d0cf2cc9361)

<details>
<summary>FedLoRA v2.1 明文聚合公式、通信量与消融参数</summary>

1. **公共基与初始化。** 每个 Q/V 投影从预训练权重在 CPU FP32 上计算一次完整正交基 $Q$，固定 QR 对角线符号。$P$ 初始化为零，$A$ 与 FedIT 使用相同的初始化及种子。前向增量为 $(\alpha/r)QPA$，主实验 $r=8$、$\alpha=16$。
2. **方向权重。** 上传本地 $P_i,A_i$。令 $c_{ij}=(P_iA_i)_{j,:}$、$e_{ij}=\|c_{ij}\|^2$，以交叉 Gram 计算 $t_{ihj}=p_{ij}(A_iA_h^T)p_{hj}^T$。对其他端取 $w_{ihj}=\eta\,(n_h/\sum n)\,2\max(0,t_{ihj})/(e_{ij}+e_{hj}+\epsilon)$，自身取剩余权重。默认 $\eta=1$、$\epsilon=10^{-12}$。行统计使用未缩放的 $PA$，负相关和正交方向的跨端贡献为零。
3. **聚合与截断。** 按列拼接加权 P、按行堆叠 A 的乘积精确表示聚合矩阵，秩至多为各端秩之和，正式设置为 64。服务端在等价小矩阵上做 FP64 薄 SVD，发送保留全部分量的 FP32 平衡因子。客户端再做薄 SVD，取前 $r_i$ 项，将奇异值平方根分给 P、A，用于本轮评估和下轮训练。
4. **通信与耗时。** 1B 模型公共 Q 共 272 MiB，见 `budget.json` 的 `public_basis_bytes`。Actor 使用所分发基底的设备副本，恢复时核对各层指纹。按轮通信计入传输的 ArrayRecord。`round.json` 保存各层平均自身权重 `mean_self_weight_by_layer`、上下行字节及客户端截断耗时 `client_svd_seconds`。
5. **消融实验。** `--method fedlora_qr --qr-eta 0` 关闭跨端贡献，保留 QR 参数化和每轮 SVD。异构秩可用 `--method fedlora_qr --qr-ranks 4 4 8 8 8 8 16 16`，缩放仍按默认基础秩计算。

</details>

## 本地回归测试

```bash
python -m unittest discover -s tests -v
```

测试用随机小型 Llama 和独立 CPU/FP32 配置验证九种方法的训练、聚合、生成和恢复，并用两个真实 Ray CPU Actor 检查排队、私有状态、训练预算、串并行结果及异常清理。无 GPU 时，CUDA 分配器和整卡监控测试会标记为跳过。真实 1B 模型的显存峰值和吞吐量需在 AutoDL 实测。
