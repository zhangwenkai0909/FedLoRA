# FedLoRA 单卡联邦语言实验

在同一份 Llama 3.2 1B Base 和 FedDPA FLAN 上比较九种方法。比较表按所选数据集和方法逐行列出最终轮结果，主指标为个性化性能 P 和测试时个性化性能 TTP。目标环境为 AutoDL 单张支持 BF16 的 NVIDIA GPU，Ubuntu 22.04、Python 3.12、PyTorch 2.8.0、CUDA 12.8。正式配置见 [configs/flan.toml](configs/flan.toml)。

## 1. 在 AutoDL 准备环境与模型

拉取私有仓库后在仓库根目录执行。代码、两组预处理好的数据和模型放系统盘，实验输出和下载缓存放数据盘。

```bash
git clone https://github.com/zhangwenkai0909/FedLoRA.git
cd FedLoRA
export DISK=/root/autodl-tmp
export XDG_CACHE_HOME="$DISK/cache"
export HF_HOME="$XDG_CACHE_HOME/huggingface"
export PIP_CACHE_DIR="$XDG_CACHE_HOME/pip"
python -m venv --system-site-packages /root/venvs/fedlora
source /root/venvs/fedlora/bin/activate
python -m pip install -e '.[plots]'
python -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(), torch.cuda.is_bf16_supported())'
```

用已获 Meta 授权的 Hugging Face 账号下载 Base 模型。已有相同版本的完整模型目录也可直接复制到下列位置。

```bash
hf auth login
hf download meta-llama/Llama-3.2-1B \
  --revision 4e20de362430cd3b72f300e6b0f18e50e7166e08 \
  --include 'config.json' 'generation_config.json' 'model.safetensors' 'tokenizer*.json' 'special_tokens_map.json' \
  --local-dir /root/models/Llama-3.2-1B
export HF_HUB_OFFLINE=1
python run_flan.py --check --dataset dataset1
python run_flan.py --check --dataset dataset2
```

启动前检查权重及 tokenizer 指纹、正式数据和输出长度。两组 JSONL 与来源清单随 Git 分发。若需从作者固定版本重建，可在一个新目录执行 `python -m fedlora_lab.flan.data prepare --dataset dataset1 --root /path/to/new-data`，随后用 `--data-root` 指定该目录。模型权重约 2.47 GB，准备好的两组数据合计约 3.2 MiB。[模型文件](https://huggingface.co/meta-llama/Llama-3.2-1B/tree/4e20de362430cd3b72f300e6b0f18e50e7166e08) · [原始数据](https://github.com/Lydia-yang/FedDPA/tree/cf638c11ecf931b2a3be841d3062912b855f3a8d/data)

## 2. 选择本次训练的数据集与基线

编辑仓库根目录 `pyproject.toml` 中的 `[tool.fedlora.training]`。默认选中两个数据集和全部九种方法。下面的例子会在同一张 GPU 上顺序训练 4 次，每个数据集与方法组合各有一个结果目录。

```toml
[tool.fedlora.training]
datasets = ["dataset1", "dataset2"]
methods = ["fedit", "fedlora_qr"]
```

只跑其中一组时，把 `datasets` 改为 `["dataset1"]` 或 `["dataset2"]`。方法可从第 4 节的九个标识中任选，或用 `methods = ["all"]`。两项列表都需要至少一个值，同一项只能出现一次。学习率、轮数、模型路径等仍在 `configs/flan.toml` 中配置。

```bash
# 使用 pyproject.toml 中的选择，训练完成后导出表格与收敛图
python run_flan.py --report
# 临时只跑 Dataset 2 的两种方法
python run_flan.py --dataset dataset2 --method fedit fedlora_qr
```

命令行的 `--dataset`、`--method` 分别覆盖对应列表；只传一项时，另一项沿用项目选择。显式传入 `--config` 时，该文件的 `[experiment].dataset` 优先于项目的数据集列表。`--check` 和 `--smoke` 同样支持任务选择；`--resume` 和 `--evaluate` 始终使用检查点记录的单个数据集与方法。

先用实际 1B 模型跑 smoke。两个客户端、两轮、每端 8 条训练与 4 条测试样本，第二轮覆盖 FedDPA 私有训练和 FedALT 的其他端聚合。

```bash
python run_flan.py --smoke --dataset dataset1 --method all --output /root/autodl-tmp/results/smoke
```

### AutoDL 后台训练、监控与自动关机

通过 VS Code 或 SSH 登录 AutoDL 后，在仓库根目录执行 `tmux new -s fedlora`。如果未安装 tmux，先执行 `apt-get update && apt-get install -y tmux`。随后在新会话的 Bash 终端运行下面的整段命令。本次选中的组合共用一张 GPU 顺序执行；每次启动都会在数据盘创建独立结果目录。[AutoDL 后台运行说明](https://api.autodl.com/docs/daemon/)

需要在训练成功后自动关闭**整台实例**时，将第一行的 `0` 改为 `1`。保持 `0` 时实例会继续运行。下方脚本会先为选中的数据集和基线导出比较表与适用的收敛图，再执行可选关机。任一训练或汇总步骤失败，实例保持运行并继续计费，错误保存在本次的 `train.log`。[AutoDL 自动关机说明](https://api.autodl.com/docs/save_money/)

```bash
SHUTDOWN_ON_SUCCESS=0
(
  set -e
  source /root/venvs/fedlora/bin/activate
  export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
  export XDG_CACHE_HOME=/root/autodl-tmp/cache
  export HF_HOME="$XDG_CACHE_HOME/huggingface"

  mkdir -p /root/autodl-tmp/results
  OUT=$(mktemp -d /root/autodl-tmp/results/formal-XXXXXXXX)
  echo "本次结果目录：$OUT"
  exec >> "$OUT/train.log" 2>&1

  python run_flan.py --output "$OUT" --report
  if [ "$SHUTDOWN_ON_SUCCESS" = 1 ]; then
    sync
    /usr/bin/shutdown
  fi
)
```

| 操作 | 在 AutoDL 上怎么做 |
|---|---|
| 离开训练会话 | 先按 `Ctrl+B`，松开，再按 `D`。此后关闭 VS Code 或 SSH，训练会继续。 |
| 重新连接会话 | `tmux attach -t fedlora` |
| 观察训练进度 | 在另一个终端执行 `tail -f /实际结果目录/train.log`，路径使用启动时打印的值。 |
| 查看 GPU 和数据盘 | `watch -n 5 nvidia-smi` 查看显存与利用率；`df -h /root/autodl-tmp` 查看剩余空间。 |
| 实例重启后续训 | 重新激活虚拟环境，从当前方法最近完整轮的 checkpoint 执行下方的 `--resume` 命令。 |

默认 seed 42。多种子实验可在同一 OUT 下增加 seed 43、44，对同一数据集重跑相同的选定方法，命令加 `--seed 43` 或 `--seed 44`。比较器按数据集配对种子，拒绝协议差异、缺失已选方法、重复种子及缺失最终轮；输出 P、TTP 均值及跨种子样本标准差，单种子时标准差留空。每次启动创建独立的运行目录。中断时在原目录续跑当前方法，然后对尚未运行的方法分别使用 `--method 方法名`。避免在同一 OUT 中重复启动已完成的数据集和种子。

```bash
python run_flan.py --resume /path/to/run/round-012/checkpoint.pt
python run_flan.py --evaluate /path/to/run/round-020/checkpoint.pt
```

默认每个运行保留最近两轮可恢复的 checkpoint，先完成新一轮落盘再移除较早的权重，所有轮次保留预测和指标。可用 `--keep-checkpoints 0` 保留全部权重。单个稠密 FP32 Q/V 更新约 320 MiB；在 50 GB 数据盘上建议保留默认值，并在增加种子前检查剩余空间。恢复会核对方法、模型、数据、运行环境与代码版本，支持用参数重新指定模型和数据目录。

### 在 AutoDL 测一个 FedIT 客户端的训练显存峰值

激活训练环境并在仓库根目录执行：

```bash
python profile_fedit_memory.py --dataset dataset1 --client 0
```

每次启动一个独立进程，加载正式配置的模型和数据，只执行所选客户端的第 1 轮本地 FedIT 训练。默认 300 条训练样本、150 个优化步、micro-batch 4、BF16、梯度检查点开启。客户端编号为 0–7；测试另一个任务可换编号再运行。每个客户端的序列长度分布不同。无聚合、生成评估或训练检查点。可用 `--model-path`、`--data-root` 覆盖资产路径。

终端以 GiB 显示结果，JSON 默认写入 `/root/autodl-tmp/results/flan/memory-profiles/`，保留原始字节数。`before_training_allocated` 为加载基座后的训练前占用，`peak_allocated` 是含基座和训练临时张量的总峰值，`extra_peak_allocated` 是相对训练前的增量。`peak_reserved` 包含 PyTorch 分配器缓存。两种峰值仅覆盖训练区间的 PyTorch 显存；CUDA 上下文及其他进程的占用可在另一终端用 `nvidia-smi` 观察。

## 3. 数据、模型和公平预算

每组数据有 8 个客户端，每端对应一个任务，保留作者的 300 条训练与 200 条测试样本及各自顺序。每组共 2,400 条训练与 1,600 条测试。两组独立训练、独立报告。验证集占比为 0，按预先指定的最终轮比较。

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
| 生成 | 确定性 4-beam，开启 KV cache；每组上限为 max(128, 该组训练答案最大 token 数含 EOS)，对同组所有方法固定 |

训练样本数能被有效 batch 整除，每端每轮 150 步。FedDPA 的两个阶段共享这 150 步。九种方法的训练步数和数据曝光量一致，参数量、推理开销和通信量由各方法决定。可选的 `paper_aligned`（集中式 50 epoch）、异构 FlexLoRA 秩、量化和其他覆盖项应在独立输出目录中运行。

## 4. 基线装配

| 方法名 | 本地训练、通信与部署模型 |
|---|---|
| centralized | 汇总全部训练数据，训练一个 LoRA，跨评估点保留 AdamW 状态。 |
| local | Local-LoRA。八个客户端各自维护适配器，只用本端的训练分区；初始权重、每轮 AdamW 重置、样本顺序和步数与 FedIT 对齐。跨轮沿用本端权重，无聚合与通信。每端只在自己的测试集上打分，八端等权得到 P。 |
| fedit | 客户端训练 A/B，服务器按训练样本数分别平均两个因子。 |
| ffalora | A 由共同种子固定，仅训练和传输 B。 |
| flexlora | 聚合加权 BA，向各端下发适配其秩的 SVD 因子；评估使用完整加权更新。主比较使用同构 rank 8。 |
| flora | 堆叠客户端因子并累积各轮的完整更新，全局评估保留历史。 |
| feddpa | FedDPA-T。第 1 轮训练共享 LoRA；其后先固定上轮全局分支，以 0.5 权重训练持续保留的本地分支 75 步，再独立训练共享分支 75 步，仅上传共享分支。推理时按论文 §4.3 使用全局适配器对指令取末 token 表示，对每个测试输入从本端训练集确定性抽取 5 条指令，以平均余弦相似度限制到 [0,1] 再乘 0.5，得到本地分支权重。固定抽样确保重新评估一致。 |
| fedalt | 每端跨轮保留本地 LoRA 和每个 Q/V 投影的无偏置双路 token 路由器。训练本地分支和路由器，冻结 RoTW。只上传本地 A/B；服务器分别平均其余 7 端的 A/B 并发回，首轮 RoTW 增量为零。部署本端适配器、私有路由器与本轮新聚合的 RoTW。 |
| fedlora_qr | FedLoRA v2.1（本文方法，原始明文公式）。每层固定公共 QR 基；逐方向计算每个目标客户端的协作权重，服务端下发完整加权结果的薄 SVD 因子，客户端截断、部署和续训。 |

一个 rank-8 LoRA 有 851,968 个参数，FFA-LoRA 每端训练 327,680 个；FedALT 每端另训练 131,072 个路由器参数。FedDPA 保留两套适配器，分阶段更新。这是统一 1B/FLAN 预算上的算法比较；FedDPA 的阶段步数按统一预算分配，原作者的运行脚本可对两个阶段分别给完整预算。[FedDPA 论文](https://arxiv.org/abs/2403.19211) · [FedDPA 作者实现](https://github.com/Lydia-yang/FedDPA/tree/cf638c11ecf931b2a3be841d3062912b855f3a8d/code) · [FedALT 论文](https://arxiv.org/abs/2503.11880) · [FedALT 作者实现](https://github.com/WttDayDayKing/FedALT/tree/646a8468214c38db7d48c5428bdf4d0cf2cc9361)

### FedLoRA v2.1 明文主实验

单独验证命令为 `python run_flan.py --method fedlora_qr --dataset dataset1`。Dataset 2 替换为 `dataset2`；`--method all` 自动包含本方法。推荐从新的 OUT 启动同一代码版本的九方法比较，旧版八方法的独立结果目录仍可生成原比较表和收敛图。

1. 每个 Q/V 投影从相同预训练权重在 CPU FP32 上计算一次完整正交基 Q，固定 QR 对角线符号，并由模拟客户端共享。P 初始化为零，A 与 FedIT 使用相同初始化及种子，仅优化 P、A。前向增量为 $(\alpha/r)QPA$；主实验 $r=8$、$\alpha=16$，缩放为 2。每端 851,968 个可训练参数，训练轮数、优化器重置、数据访问和生成协议见第 3 节。
2. 上行上传本轮本地训练结束的 P、A。令 $c_{ij}=(P_iA_i)_{j,:}$，$e_{ij}=\|c_{ij}\|^2$。交叉 Gram 给出 $t_{ihj}=p_{ij}(A_iA_h^T)p_{hj}^T$。对其他端取 $w_{ihj}=\eta\,(n_h/\sum n)\,2\max(0,t_{ihj})/(e_{ij}+e_{hj}+\epsilon)$，自身取剩余权重。正式使用 $\eta=1$、$\epsilon=10^{-12}$。行统计均基于未缩放的 $PA$，负相关和正交方向的跨端贡献为零。此项实验为全明文，无选密协商或 CKKS。
3. 按行加权后，聚合矩阵可精确写为按列拼接的加权 P 乘以按行堆叠的 A，秩至多为各端秩之和（正式设置为 64）。服务端在等价的小矩阵上做 FP64 薄 SVD，发送保留全部分量的平衡因子（FP32）。客户端收到完整因子后再做薄 SVD，只在此处截取前 $r_i$ 项，按奇异值平方根分到 P、A。每一轮的 P、TTP 都用这组已截断的个性化参数计算，再从同一组参数继续训练。
4. 两组数据分别报告最终 P、TTP、相对 Local-LoRA 和集中式 LoRA 的差值及逐轮曲线。另从 `round.json` 读取每端每层各方向的平均自身权重 `mean_self_weight_by_layer`，与上行/下行字节及 `client_svd_seconds` 一起解释性能与开销。`aggregation_time` 包含本轮服务器聚合、下行和客户端截断。公共 Q 的一次性 FP32 大小记在 `budget.json/public_basis_bytes`（1B 模型为 272 MiB）；单机共享同一份 Q，恢复时校验逐层基底指纹，按轮通信只计实际传输的 ArrayRecord。
5. 单独消融时可用 `--method fedlora_qr --qr-eta 0`，关闭跨端贡献并保留 QR 参数化和每轮 SVD，以区分方向协作的贡献。异构秩可用 `--qr-ranks 4 4 8 8 8 8 16 16`，各端前向仍统一使用 α / 配置基础 rank（默认 2），在独立 OUT 运行。以上覆盖项独立于同构主比较。

## 5. 指标与结果文件

每轮的 `evaluation.json` 含 `cross_client_matrix`、`P`、`TTP`。矩阵第 i 行第 j 列是部署给客户端 i 的模型在任务 j 上的平均 ROUGE-1 F1。先按样本算多重集 unigram F1，再在任务内求平均。分数 0–1，文本转小写，提取 ASCII 字母和数字词，无词干化。

- **P** 为 8 个对角元素的等权平均。**TTP** 为全部 64 个元素的等权平均，包含本地任务。结果文件还保存最差客户端和对角线总体标准差。
- 五种共享模型只需生成一次 1,600 条预测，同一行扩展为 8 行，P 与 TTP 相等。FedDPA、FedALT、FedLoRA v2.1 的个性化模型逐端对所有任务推理，每完整轮生成 12,800 条预测。FedDPA 的共享预热轮复用共享模型评估。
- `config.json` 记录配置、模型与数据哈希、代码与运行环境；`budget.json` 记录步数、样本数与秩；`round.json` 记录训练损失、token、步数、参数量、通信字节、耗时与 GPU 峰值；`predictions.jsonl` 记录模型端、任务端、预测、参考答案及分数。
- **P 的本地对照**为 `local`（每轮 8 × 200 条预测），**TTP 的集中式对照**为 `centralized`。联邦方法可以超过任一对照。Local-LoRA 仅测本地任务，TTP 与交叉矩阵为 null，CSV 中未测项留空。单独运行示例为 `python run_flan.py --dataset dataset1 --method local`。
- 汇总表的 `P_minus_local` 与 `TTP_minus_centralized` 给出同一数据集、相同种子上的配对差值均值，单位与 ROUGE-1 F1 相同。正值代表超过对应对照。任务未选 `local` 或 `centralized` 时，对应的差值列留空，其余实测分数照常汇总。
- `comparison.csv` 是最终横向比较入口。两个数据集分别解释，同一数据集同时查看 P 和 TTP。论文原表使用的骨干、训练预算和 ROUGE 汇总口径可能不同。

离线回归命令为 `python -m unittest discover -s tests -v`。测试临时创建随机小型 Llama，覆盖九种方法的训练、聚合、生成、断点恢复和独立重评。真实 1B 的显存、吞吐和分数以 AutoDL 实测为准。

### 最终轮分任务表和并排收敛图

每个选中的数据集导出三份文件，Dataset 1 的文件名如下。Dataset 2 的文件名中使用 `dataset2`。

| 文件 | 内容 |
|---|---|
| `table_dataset1.png` | 按 Personalization 和 Test-Time Personalization 分区，每行一种方法、每列一个客户端（以其本地任务命名），末列为 Average。每个分区逐列加粗显示到两位小数的最高分，包括并列。 |
| `table_dataset1.csv` | 同一张表的数值版本，列名为八个原始任务 ID，单位为 ROUGE-1 F1 × 100。 |
| `convergence_dataset1.png` | 同一数据集的两个面板，左边是逐轮 P，右边是逐轮 TTP。仅选择 Local-LoRA 时生成 P 单面板。 |

以第 i 列为例，P 是该客户端模型在自身任务上的分数 $R_{ii}$；TTP 是**同一个客户端模型**在全部八项任务上的均值 $\sum_j R_{ij}/8$。因此共享模型的 TTP 在八个客户端列上相同；Local-LoRA 只出现在 P 分区。Average 在舍入前计算，并与 `comparison.csv` 中同一方法的指标换算到 0–100 后核对。多种子时先按对应客户端取各配对种子的均值。百分制 ROUGE-1 F1 沿用仓库的评估协议。表和图的排版参考 [FedDPA 表 1、表 2 和图 3](https://arxiv.org/pdf/2403.19211#page=8)。

### 逐轮收敛曲线

沿用 FedDPA 第 6.1 节图 3 的两个评估视角。每种方法在同一次训练中逐轮保存测试结果。绘图从第 1 轮开始，横轴为联邦方法已完成的通信轮数；集中式 LoRA 和 Local-LoRA 画在对应训练进度的评估点，实际通信量均为零。纵轴为本实验的 ROUGE-1 F1，绘图时乘以 100。图上的 70 对应 JSON 中的 0.70。[FedDPA 论文图 3](https://arxiv.org/pdf/2403.19211#page=9)

- `convergence_P.png` 展示各方法在客户端自身任务上的宏平均，每个数据集只画该任务选择的方法。
- `convergence_TTP.png` 展示各方法在全部客户端任务上的宏平均，含自己的任务。Local-LoRA 按协议只测 P，只选 Local-LoRA 的数据集仅出现在 P 图；若所有数据集都只选了它，则只输出 P 图。

每张图按数据集分面；每个点是该轮已记录的实测分数。多个配对种子取均值，阴影为跨种子 ±1 个样本标准差。单种子只画折线。第 2 节的后台脚本会自动导出结果。已有选定任务的训练结果时，可在项目根目录单独运行：

```bash
python -m pip install -e '.[plots]'
OUT=/实际结果目录
python -m fedlora_lab.report "$OUT"
```

每次正式训练启动时都会把最终生效的数据集、方法和种子保存到结果目录的 `task-plans/`，包括命令行覆盖。请连同各运行的 `config.json` 和每轮的 `round-XXX/evaluation.json` 一起保留。之后编辑 `pyproject.toml` 不会改变历史报告。

一个结果目录对应一份报告；分批补跑或增加种子时，该目录内记录的任务合并汇总，每个数据集内的方法须有相同的种子集合。旧版结果没有任务记录时，按目录中已有的正式运行汇总。比较表校验最终轮和任务完整性，收敛图还会逐轮检查；某个已计划的组合缺失时会指出缺项。绘图可在 CPU 上完成。
