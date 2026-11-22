# FedLoRA：Llama 3.2 1B Base + FedDPA FLAN

本实验比较集中式 LoRA、FedIT、FFA-LoRA、FlexLoRA 和 FLoRA。五种方法使用同一份 Llama Base、tokenizer、指令模板和生成评测。默认训练 Dataset 1。单 GPU 顺序运行客户端，Flower 传递各端适配器；集中式方法直接训练一个模型。

## 1. AutoDL 环境与授权模型

使用 GPU 模式的 Ubuntu 22.04 / Python 3.12 / PyTorch 2.8.0 / CUDA 12.8 镜像。以下命令从项目根目录执行。模型和数据只在准备阶段需要联网。

```bash
export DISK=/root/autodl-tmp
python -m venv --system-site-packages "$DISK/envs/fedlora"
source "$DISK/envs/fedlora/bin/activate"
python -m pip install -e .
python -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0), torch.cuda.is_bf16_supported())'
export HF_HOME="$DISK/hf-cache"
hf auth login
hf download meta-llama/Llama-3.2-1B \
  --revision 4e20de362430cd3b72f300e6b0f18e50e7166e08 \
  --include 'config.json' 'generation_config.json' 'model.safetensors' 'tokenizer*.json' 'special_tokens_map.json' \
  --local-dir "$DISK/models/Llama-3.2-1B"
```

在 AutoDL 终端登录已获 Meta 授权的账号，使用有受限仓库读取权限的 token；已有完整快照可以直接复制。程序校验上述官方版本的权重、模型配置和 tokenizer 身份，模型缺失时提示本地路径。训练参数见 [configs/flan.toml](configs/flan.toml)。扩展到其他 Llama Base 时显式指定 `--model-name` 和 `--model-path`，代码按每层真实的 Q/V 形状初始化，包括 GQA 的非方形 V 投影。扩展模型的权重和 tokenizer 文件指纹也写入实验配置。[官方模型](https://huggingface.co/meta-llama/Llama-3.2-1B)

## 2. 官方 FLAN 数据与校验

```bash
for ds in dataset1 dataset2; do
  python -m fedlora_lab.flan.data prepare --dataset "$ds" --root "$DISK/data/flan"
  python -m fedlora_lab.flan.data validate --dataset "$ds" --root "$DISK/data/flan"
done
export HF_HUB_OFFLINE=1
python run_flan.py --check
```

准备工具读取 FedDPA 提交 `cf638c11ecf931b2a3be841d3062912b855f3a8d` 的八个训练 JSON 和一个合并测试 JSONL，也可用 `--source /path/to/FedDPA` 读取本地 checkout。项目已在本机准备过的 `data/flan/` 可整体上传到数据盘。每行保留原始 `instruction`、`output`、`task`、`category`，可选 `input`。每个原训练文件只含一个任务，按任务名映射到实验 ID 并保留原文件内部顺序。测试按任务分组。检查源文件组合哈希、转换文件 SHA-256、数量、任务、空指令/答案、全组重复提示（含跨 split）；`manifest.json` 记录来源文件和对应客户端。该检查识别规范化文本重复，语义近重复需另做审计。[原始数据](https://github.com/Lydia-yang/FedDPA/tree/cf638c11ecf931b2a3be841d3062912b855f3a8d/data)

| 客户端 | Dataset 1 | Dataset 2 |
|---:|---|---|
| 0 | glue_qqp | paws_wiki |
| 1 | snli | hellaswag |
| 2 | web_nlg_en | qnli |
| 3 | fix_punct | word_segment |
| 4 | cola | gigaword |
| 5 | wic | bool_q |
| 6 | definite_pronoun_resolution | sentiment140 |
| 7 | trec | arc_easy |

每组 8 个客户端，每端 300 条训练和 200 条测试，共 2,400 / 1,600 条。集中式合并八端训练分区；联邦方法每端仅访问本端训练分区。默认 `--validation-ratio 0`，验证损失记为 null；非零时按 `seed + client_id` 从本端训练数据留出，实际数量记录于 `budget.json`。

## 3. 指令、模型与优化预算

模型为约 1.24B 参数的 Llama 3.2 1B 预训练 Base。冻结骨干和输出头，每层 Q/V 插入 LoRA。正式默认 r=8、α=16、dropout=0.05、无可训练 bias。16 层、隐藏宽度 2048、V 输出宽度 512 时，普通方法每端可训练 851,968 个参数，FFA-LoRA 仅训练 B，为 327,680 个。日志逐端实测可训练量；异构 Rank 使用实际客户端值。

使用官方 `alpaca_short` 模板。依次写入 `### Instruction:`、可选的 `### Input:` 和 `### Response:` 段，每个标题后换行，段之间空一行。训练和生成共用同一提示构造器。训练右填充，生成左填充；从 tokenizer 读取 EOS、pad（缺少 pad 则使用 EOS）。Causal LM 交叉熵仅统计移位后的答案 token 和真实 EOS。提示和 padding 标记为 -100。超长时保留答案和终止符、截短提示左侧；若答案本身过长，保留答案前缀与 EOS。生成时输入仅含提示，解码仅取新生成部分。[官方模板](https://github.com/Lydia-yang/FedDPA/blob/cf638c11ecf931b2a3be841d3062912b855f3a8d/code/templates/alpaca_short.json)

| 选项 | 默认协议 |
|---|---|
| 参与 | 8 端，每轮全部参与，按 ID 顺序模拟，种子 42 |
| 联邦预算 | 20 轮，每轮每端 10 个 epoch |
| 批量 | micro-batch 4，累积 8，名义有效 batch 32。每个 epoch 的尾组单独更新，按实际有效答案 token 数归一 |
| 优化 | AdamW，学习率 0.0003，固定调度，betas=(0.9, 0.999)，eps=1e-8，weight decay=0，梯度范数裁剪 1 |
| 上下文与精度 | 训练最多 512 token，开启 gradient checkpointing。CUDA 优先 BF16，不支持时切换 FP16。LoRA 前向与骨干使用相应计算精度，优化器更新 FP32 主参数。FP16 使用动态损失缩放 |
| 可选量化 | 默认 `none`。要单独试验，先安装 `python -m pip install -e '.[quantized]'`，再显式传 `--quantization 4bit` 或 `8bit`。量化与非量化单独报告 |
| `paper_aligned` | 联邦采用上述 20×10，集中式在合并数据上连续训练 50 个 epoch，20 个评测/保存点共享同一优化器。原始完整划分下，集中式 3,750 步，联邦各端合计 16,000 步 |
| `compute_matched` | 集中式总优化步数等于各客户端每轮步数之和乘轮数，包含尾批；同例中集中式也是 16,000 步。该口径对齐更新次数，另记实际有效 token 数 |
| 生成 | 默认确定性 beam search（4 beams），基础上限 128。数据准备审计发现 Dataset 1 测试答案最长 104 个空白分词、646 个字符。实际 token 数以指定 tokenizer 为准，启动时扫描两种 split 并记录最大值；默认取 max(128, 训练集中最长答案 token 数含 EOS)，不根据测试答案修改上限。可显式指定 `--generation-tokens`，各方法须一致；预测日志标记触顶样本 |

FedIT 分别加权平均 A/B；FFA 固定 A，仅下发和上传 B；FlexLoRA 聚合加权 BA 并按端秩分解，评估使用完整聚合增量；FLoRA 保留堆叠和历轮累计增量，不截断回 r=8。服务器聚合使用实际训练样本数加权。在异构 FlexLoRA 中按 α/r 换算 B 的单位，使服务器的聚合结果等于真实缩放增量的加权和。单机全参与 FLoRA 各端收到相同的栈，同步后的共同基座增量缓存一次。每次本地训练重新初始化优化器和本端适配器状态。集中式跨评测点保留优化器。[基线代码](fedlora_lab/baselines) · [FedDPA 论文](https://arxiv.org/abs/2403.19211)

## 4. 训练、断点恢复和独立评估

```bash
# 加载真实本地 Base，2 端 × 8 条训练 / 4 条测试，1 轮、1 epoch，逐条验证五种方法
python run_flan.py --smoke --method all

# Dataset 1 完整协议。all 依次运行五种方法，可改用单个算法名
python run_flan.py --method all --dataset dataset1 --budget paper_aligned
# 相同计算步数的独立对照
python run_flan.py --method all --dataset dataset1 --budget compute_matched
# Dataset 2；异构 FlexLoRA 另建实验
python run_flan.py --method fedit --dataset dataset2
python run_flan.py --method flexlora --flex-ranks 4 4 8 8 8 8 16 16

# 将 CKPT 设置为日志打印的实验目录内、最新已完成轮次的 checkpoint.pt
python run_flan.py --resume "$CKPT"
python run_flan.py --evaluate "$CKPT"
```

默认结果目录为 `/root/autodl-tmp/results/flan`，可用 `--output` 覆盖；设备支持 `--device cuda:0`，种子、轮数、秩等见 `python run_flan.py --help`。配置文件可通过 `--config` 替换。每轮完整保存后再发布目录，中途退出从上一完整轮恢复；集中式优化器、FP16 scaler、服务器完整增量、FLoRA 最新栈及客户端已应用的共同基座一并保存。移动数据或模型路径可显式覆盖，恢复会核对配置与资产身份。检查点包含 FP32 稠密 Q/V 增量：1B 每个完整增量约 320 MiB，保留五种方法全部 20 轮需预留数十 GiB 数据盘空间。正式训练前先测本机耗时、磁盘与显存。

## 5. 指标、日志与个性化扩展

- `config.json` 与 `budget.json` 记录实验协议、资产哈希、运行库、设备、精度、答案长度、各端实际样本数及计划优化步数。
- `round-XXX/round.json` 记录各端训练损失、验证损失、有效 token 数、优化步数、实际可训练参数、上下行 ArrayRecord 字节、训练耗时；轮级记录聚合时间、完整全局增量的逐层数值秩（PyTorch FP32 默认容差）、CUDA 峰值分配字节。集中式训练通信为 0。模型首次部署、原始数据集中收集、评估生成和检查点 I/O 独立于训练通信量。
- `predictions.jsonl` 逐样本保存轮次、客户端、任务、预测、参考答案和 ROUGE-1。`evaluation.json` 保存逐端均值、八端等权均值、最差端和端间总体标准差。分数为 0–1。归一化使用小写 ASCII 字母/数字 unigram，多重集重合计算逐例 **F1**，无词干化，空预测得 0。FedDPA 官方脚本调用 T5 的 ROUGE；T5 实现报告 bootstrap 中位 F-measure ×100。本项目采用确定性逐例算术平均，模型、解码上限及统计口径均须随结果说明。[官方评测脚本](https://github.com/Lydia-yang/FedDPA/blob/cf638c11ecf931b2a3be841d3062912b855f3a8d/code/metric.py) · [T5 实现](https://github.com/google-research/text-to-text-transfer-transformer/blob/main/t5/evaluation/metrics.py)
- 同一全局模型对八端分别评估，标记为 `global`。未来方法可向 [evaluate](fedlora_lab/flan/evaluation.py) 传 `activate(i)` 回调来加载第 i 个个性化模型，依次评估全部客户端，生成“模型端 × 测试端”矩阵，对角线为本地性能。可选 `local_scores[i]` 应来自相同划分、种子、预算和生成协议的独立本地模型；程序报告对角线相对该控制的逐端增益、平均增益和严格负增益比例。本阶段未添加本地控制或后适配算法。
- 重复实验可使用下面的命令。汇总器只接受相同配置、不同种子的正式运行，给出最终一轮宏平均 ROUGE-1 的跨种子均值和样本标准差。

```bash
for seed in 42 43 44; do
  python run_flan.py --method fedit --seed "$seed" --output "$DISK/results/flan-repeats"
done
python -m fedlora_lab.flan.summarize "$DISK"/results/flan-repeats/fedit-*
```

接口变更和验证范围见[修改记录](docs/flan-changes.md)。
