# 视觉 LoRA 集中式与联邦实验

`run_vision.py` 使用 Flower ServerApp、ClientApp 和独立的客户端 Context，在单进程中顺序调度 PyTorch ViT。GPU 上常驻一份基座。集中式对照在汇总训练集上直接更新一个适配器和分类头。这个入口用于单机模拟；项目原来的 `flwr run .` 和 `run_cpu.py` 仍运行语言模型实验。

## 论文设置与第一组实验

HiLoRA 以 ImageNet-21K 预训练的 ViT-Base 为骨干，适配每层注意力的 Q、V。CIFAR-100 的三种划分为 GL–Dir(0.3)、SC–Dir(3) 和 Patho(10)；DomainNet 使用 6 个域中频次最高的 10 类，各客户端只含一个域，域内做 Dirichlet(0.6) 标签划分。下表列出了论文配置和建议起步值。[正文 §5、表 1–2](https://arxiv.org/html/2603.02785v1) · [官方补充材料 D](https://openaccess.thecvf.com/content/CVPR2026/supplemental/Peng_HiLoRA_Hierarchical_Low-Rank_CVPR_2026_supplemental.pdf)

| 项目 | 论文 | 第一组建议 |
|---|---|---|
| 数据 | CIFAR-100 / DomainNet | CIFAR-100，GL–Dir(0.3) |
| 客户端 | 100 / 90，预留 20% 未见端 | 20 个，16 个训练、4 个留出 |
| 预算 | 总计 50 轮；每轮本地 epoch 分别为 1 / 2 | 10 轮，每轮 1 epoch，每端最多 256 个训练样本 |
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
  --clients 20 --rounds 10 --rank 16 --batch 16 --accumulation 4 \
  --train-cap 256 --method all \
  --output /root/autodl-tmp/results/vision
```

`--method all` 运行集中式 LoRA 与四条联邦基线。所有方法复用同一份初始化分类头和数据划分。默认对联邦训练客户端全参与，每个客户端从官方训练部分留出 10% 验证，官方测试样本按同一个客户标签先验单独分配。`--seed` 控制训练；`--split-seed` 独立控制数据划分与留出身份。要比较种子可用 42、43、44，保持 `--split-seed 42`。用 `--train-cap` 和 `--test-cap` 缩小样本数，默认使用全部。每次调用生成新的结果目录。

更接近论文规模的 CIFAR-100 实验可用 `--clients 100 --rounds 50 --batch 16 --accumulation 4`，去掉样本上限，分别运行 `--partition gl`、`sc`、`patho`。SC 按补充材料为每端指定一个超类，再在其细类内划分；20 个客户端恰好每超类一个，留出会导致某些超类在联邦训练中完全缺席，扩大客户端数量可增加每个超类的覆盖。

DomainNet 可沿用相同模型与输出目录参数，改用 `--dataset domainnet --data-dir /root/autodl-tmp/domainnet --clients 90 --partition gl`。数据根目录支持两种形式：

- 原始六域图像 `<domain>/<class>/<image>`，搭配根目录或 `splits/` 下的六对 `<domain>_train.txt`、`<domain>_test.txt`。文件每行是相对图像路径和原始标签。加载器以训练清单的出现次数确定前十类，对测试集复用同一类映射。
- 已整理好的 `train/<domain>/<class>/<image>` 和 `test/<domain>/<class>/<image>`。

## 基线与比较口径

| 命令名 | 训练与模型评估 |
|---|---|
| `centralized` | 将所有客户端的训练分区合并、打乱，在一个模型上连续训练 LoRA 与分类头。所有轮次共享一个 AdamW 优化器，训练通信字节为 0。 |
| `fedit`、`ffalora` | 分别平均 A/B；或共同固定 A、仅更新 B。已见端评估最终共享模型。 |
| `flexlora` | 按样本数平均各端 BA，分解后向训练客户端下发秩 r 的因子，已见端评估完整共享更新。 |
| `flora` | 堆叠加权客户端因子。完整参与的客户端合入上一轮堆叠，重新初始化当轮适配器。模拟器让相同的合并基座共用一份缓存。 |

集中式训练包含联邦实验预留客户端的训练分区。每个客户端的验证集和测试集只用于评估；设置 `--train-cap` 后，集中式训练汇总同一划分内各端截取后的样本。训练预算为 `rounds × epochs` 个完整遍历。集中式模型在所有客户端上直接评估，逐端结果标记为 `pooled`。

## 查看结果

- `comparison.csv` 中的 `all_test_accuracy` 是各方法在全部客户端测试集上的样本加权准确率，采用适配前预测。`training_examples` 给出实际训练样本数。四条联邦基线还报告已见端宏平均、已见端第 10 百分位、未见端适配前/后宏平均、训练通信字节、耗时和 CUDA 峰值分配量。准确率范围为 0–1。通信按训练中实际传递的 Flower 数组统计，包括分类头。初始部署、集中数据收集与最终评估单独于训练通信口径。
- `config.json`、`partitions.json` 保存运行设置、类别、域、已见/未见 ID 和每端的训练、验证、测试索引。
- 各方法下的 `clients.csv` 保留逐端准确率和测试样本数，`rounds.csv` 记录阶段与累计通信；DomainNet 的 `domains.csv` 报告各域的已见端宏平均（集中式报告该域全部客户端宏平均）。比较个性化收益时，可按客户端 ID 与 `centralized` 或 `fedit` 做配对相减。
- 按需传 `--save` 保存最终训练适配器、分类头及聚合更新。默认只保存指标。更换机器时保留模型与数据的相同版本。
