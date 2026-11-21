# HiLoRA 个性化视觉实验

`run_vision.py` 使用 Flower ServerApp、ClientApp 和独立的客户端 Context，在单进程中顺序调度 PyTorch ViT。GPU 上常驻一份基座，CPU 保存各客户端的私有状态。这个入口用于单机模拟；项目原来的 `flwr run .` 和 `run_cpu.py` 仍运行语言模型实验。

## 论文设置与第一组实验

HiLoRA 以 ImageNet-21K 预训练的 ViT-Base 为骨干，适配每层注意力的 Q、V。CIFAR-100 的三种划分为 GL–Dir(0.3)、SC–Dir(3) 和 Patho(10)；DomainNet 使用 6 个域中频次最高的 10 类，各客户端只含一个域，域内做 Dirichlet(0.6) 标签划分。下表列出了论文配置和建议起步值。[正文 §5、表 1–2](https://arxiv.org/html/2603.02785v1) · [官方补充材料 D](https://openaccess.thecvf.com/content/CVPR2026/supplemental/Peng_HiLoRA_Hierarchical_Low-Rank_CVPR_2026_supplemental.pdf)

| 项目 | 论文 | 第一组建议 |
|---|---|---|
| 数据 | CIFAR-100 / DomainNet | CIFAR-100，GL–Dir(0.3) |
| 客户端 | 100 / 90，预留 20% 未见端 | 20 个，16 个训练、4 个留出 |
| 预算 | 总计 50 轮；每轮本地 epoch 分别为 1 / 2 | 10 轮，每轮 1 epoch，每端最多 256 个训练样本 |
| HiLoRA 各阶段轮数上限 | 根 25、簇 15、叶 10 | 根 5、簇 3、叶 2 |
| 优化器与 LoRA | AdamW，秩 16，batch 64；两个数据集学习率分别为 1e-4 / 3e-4 | 同秩和学习率，micro-batch 16，梯度累积 4 次 |
| 评估 | 已见端平均准确率与 P10；未见端本地适配 5 epochs 后的准确率 | 同样的口径；先用 1 个种子调试，再用 3 个配对种子 |

论文使用 A100 80GB。起步方案估算可选单张 RTX 3090 或 4090 24GB、主机内存至少 32GB，CIFAR-100 用 50GB 可扩容数据盘。若处理完整 DomainNet 压缩包，按压缩包、解压图像、检查点三者实际占用规划容量；只存筛选出的 10 类能明显减少磁盘需求。单卡吞吐和峰值显存请以第一轮实测为准。[AutoDL 显卡规格](https://api.autodl.com/docs/gpu/) · [AutoDL 数据盘](https://www.autodl.com/docs/local_disk/)

## 运行

先从项目根目录验证环境。这个命令使用随机初始化的小 ViT、合成图像和缩短的适配预算，全程离线。

```bash
python run_vision.py --smoke
```

在 AutoDL 上使用有 CUDA 的项目虚拟环境。模型目录放 Transformers 可读取的 ViT 骨干权重、`config.json` 和 `preprocessor_config.json`。可选 `google/vit-base-patch16-224-in21k`；分类头由程序确定性初始化。CIFAR-100 使用官方 Python 版，解压后的结构为 `<data-dir>/cifar-100-python/{train,test,meta}`。入口只读取本地文件。[ViT 模型卡](https://huggingface.co/google/vit-base-patch16-224-in21k) · [CIFAR-100 数据说明](https://www.cs.toronto.edu/~kriz/cifar.html)

```bash
python run_vision.py --device cuda \
  --model-dir /root/autodl-tmp/models/vit-base-patch16-224-in21k \
  --data-dir /root/autodl-tmp/data --dataset cifar100 --partition gl \
  --clients 20 --rounds 10 --tiers 5 3 2 --rank 16 --batch 16 --accumulation 4 \
  --train-cap 256 --method local fedit fedsa fedalt hilora \
  --output /root/autodl-tmp/results/vision
```

`--method all` 运行八种方法，包括四条已有基线。所有方法复用同一份初始化分类头、样本索引及训练/留出客户端名单。默认对联邦训练客户端全参与，每个客户端从官方训练部分留出 10% 验证，官方测试样本按同一个客户标签先验单独分配。`--seed` 控制训练；`--split-seed` 独立控制数据划分与留出身份。要比较种子可用 42、43、44，保持 `--split-seed 42`。用 `--train-cap` 和 `--test-cap` 缩小样本数，默认使用全部。每次调用生成新的结果目录。

更接近论文规模的 CIFAR-100 实验可用 `--clients 100 --rounds 50 --tiers 25 15 10 --kmin 5 --kmax 30 --batch 16 --accumulation 4`，去掉样本上限，分别运行 `--partition gl`、`sc`、`patho`。SC 按补充材料为每端指定一个超类，再在其细类内划分；20 个客户端恰好每超类一个，留出会导致某些超类在联邦训练中完全缺席，比较层级共享时建议扩到 100 个客户端。

DomainNet 可沿用相同模型与输出目录参数，改用 `--dataset domainnet --data-dir /root/autodl-tmp/domainnet --clients 90 --partition gl`。数据根目录支持两种形式：

- 原始六域图像 `<domain>/<class>/<image>`，搭配根目录或 `splits/` 下的六对 `<domain>_train.txt`、`<domain>_test.txt`。文件每行是相对图像路径和原始标签。加载器以训练清单的出现次数确定前十类，对测试集复用同一类映射。
- 已整理好的 `train/<domain>/<class>/<image>` 和 `test/<domain>/<class>/<image>`。

## 基线与比较口径

| 命令名 | 训练与模型评估 |
|---|---|
| `local` | 仅本地训练适配器与分类头，无联邦聚合。未见端从同一初始骨干和分类头开始。 |
| `fedit`、`ffalora` | 分别平均 A/B；或共同固定 A、仅更新 B。已见端评估最终共享模型。 |
| `flexlora` | 按样本数平均各端 BA，分解后向训练客户端下发秩 r 的因子，已见端评估完整共享更新。 |
| `flora` | 堆叠加权客户端因子。完整参与的客户端合入上一轮堆叠，重新初始化当轮适配器。模拟器让相同的合并基座共用一份缓存。 |
| `fedsa` | 各端训练两个因子，共享 A，本地持续保存 B。新客户端从共享 A 和零 B 开始适配。 |
| `fedalt` | 端内保留个人 A/B 和逐 token 路由器；冻结其他客户端因子的等权平均。新客户端以训练客户端平均因子充当 RoW 分支，再训练个人分支和路由器。 |
| `hilora` | 依次优化根、簇、叶。根与簇按样本数在乘积空间聚合，截断 SVD 后令 B=U、A=ΣVᵀ；下层训练时冻结上层并惩罚 B 子空间重叠。对根阶段每端 B 做归一化与 EMA（0.9），按主角度距离进行谱聚类，以 eigengap 选择簇数。阶段相对增量阈值默认 0.03。新端用本地训练集做 20 步探测，匹配簇，再更新自己的叶。 |

论文的九条基线是 Local-LoRA、FedIT、FlexLoRA、FedSA-LoRA、FDLoRA、FedDPA-F、FedDPA-T、PF2LoRA 和 FedALT。本项目的视觉比较覆盖其中五条，另加入 HiLoRA 本身及原项目的 FFA-LoRA、FLoRA。后四种尚未实现的论文基线为 FDLoRA、FedDPA-F、FedDPA-T、PF2LoRA。[HiLoRA §5.1](https://arxiv.org/html/2603.02785v1)

**实现中的实验选择。** 本项目统一使用 100 类或 10 类分类头，无论单个客户端包含多少类别；普通共享方法按样本数聚合分类头，Local-LoRA 端内保留，HiLoRA 仅在根阶段训练共享头，之后冻结。LoRA 缩放固定为 1。Local-LoRA 默认使用与其他方法相同的本地训练轮数；论文另报告了前 20 个本地 epoch 中的最佳结果。常规方法未见端的起点是最终可部署模型，FedALT 的新端初始化是本项目明确选定的扩展。HiLoRA 的 20 次路由探测更新在 5 个适配 epoch 之外，输出的适配前准确率已经完成路由。缩小的客户端数、样本上限和聚类搜索范围都影响绝对准确率。

## 查看结果

- `comparison.csv` 汇总各方法的已见端宏平均、已见端第 10 百分位、未见端适配前/后宏平均、训练通信字节、耗时和 CUDA 峰值分配量。准确率范围为 0–1。通信按训练中实际传递的 Flower 数组统计，包括分类头与重复发送的冻结父层；不含初始部署、探测和最终评估。
- `config.json`、`partitions.json` 保存运行设置、类别、域、已见/未见 ID 和每端的训练、验证、测试索引。
- 各方法下的 `clients.csv` 保留逐端准确率和测试样本数，`rounds.csv` 记录阶段与累计通信；DomainNet 的 `domains.csv` 报告各域的已见端宏平均。比较个性化收益时，可按客户端 ID 与 `local` 或 `fedit` 做配对相减。
- 按需传 `--save` 保存最终训练适配器、分类头、簇和必要的私有状态。默认只保存指标。更换机器时保留模型与数据的相同版本。
