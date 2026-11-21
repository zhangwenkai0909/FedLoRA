# 语言模型基线实验

在同一份预训练 GPT-Neo 和影评数据上比较集中式 LoRA、FedIT、FlexLoRA、FFA-LoRA 和 FLoRA。默认使用 CPU、两个全程参与的客户端、三轮通信，每轮本地训练一个 epoch。运行参数位于 `pyproject.toml`。

## 运行

从项目根目录运行。首次克隆后，先在 Python 3.11 虚拟环境中执行 `pip install -e .`。语言模型实验需要运行 `python prepare_assets.py` 下载模型、分词器和数据，或从已有机器复制 `assets/`。训练阶段仅从本地加载。

```bash
.venv/bin/python run_cpu.py                       # 全部五种方法
.venv/bin/python run_cpu.py --method centralized # 全部训练短评汇总训练
.venv/bin/python run_cpu.py --method flexlora    # 单条基线
.venv/bin/python run_cpu.py --method flora --low-rank 2 --high-rank 6 --rounds 5
.venv/bin/python -m unittest discover -s tests -v
```

`run_cpu.py` 在一个进程里用 Flower 的 ServerApp、ClientApp、Message 和 ArrayRecord 顺序执行训练。两个逻辑客户端各有独立的 Context、数据分区和本地模型。此入口适合内存较少的 CPU 机器。

在内存较充足的机器上，可选用标准 Flower Ray 仿真。本机约 1.9 GiB 内存，已通过单进程入口完成四条基线，Ray 多进程验证因内存压力中止。使用 Ray 时从项目根目录执行以下命令，让两个虚拟节点共用一个 CPU worker。客户端和服务端都需要能访问传入的绝对路径。

```bash
source .venv/bin/activate
export NO_PROXY="localhost,127.0.0.1${NO_PROXY:+,$NO_PROXY}"
flwr run . --run-config "root=\"$PWD\" method=\"all\"" \
  --federation-config 'num_supernodes=2 init_args_num_cpus=1 client_resources_num_cpus=1 client_resources_num_gpus=0.0' --stream
```

新机器上可以复制项目代码和整个 `assets/`，在新的 Python 3.11 虚拟环境中执行 `pip install -e .`。也可以在有网络时执行 `python prepare_assets.py` 重建资源。Flower 的标准仿真入口会另外准备应用依赖环境。

## 数据、模型和评价

- 基座模型是 [TinyStories-1M](https://huggingface.co/roneneldan/TinyStories-1M)。使用它自带的 tokenizer，冻结基座和语言模型输出头，仅在 8 层注意力的 Q、V 投影上训练 LoRA。所有客户端的缩放系数都设置为 1，即 α 等于本地秩。
- 从 [Rotten Tomatoes](https://huggingface.co/datasets/cornell-movie-review-data/rotten_tomatoes) 官方训练集和测试集分别固定抽取 128 和 64 条短评，每个集合正负样本各半。客户端 0 持有前 48 条训练样本，客户端 1 持有其余 80 条。采样脚本固定随机种子为 42，数据版本与抽样文件哈希在 `assets/manifest.json`。训练命令的 `--seed` 控制适配器初始化和批次顺序，保留这一份抽样数据。
- 每条影评最多取 40 个 token，追加同一情感判断指令。在下一词位置比较 ` bad` 和 ` good` 两个候选 token 的 logits，用二分类交叉熵训练和测试。第 0 轮评估原始基座，此后每轮在服务端评估一次全局模型。这个小实验用于验证算法实现，正式比较效果还需扩大数据规模并使用多个随机种子。

## 集中式对照与四种聚合规则

`centralized` 用一个模型和一个 AdamW 优化器在全部 128 条训练短评上连续训练 `rounds × epochs` 个 epoch，每轮评估同一份 64 条测试短评。使用 `--rank` 控制 LoRA 秩，训练通信字节为 0。`config.json` 的 `training_examples` 记录训练集大小。

服务器以客户端训练样本数占比作为权重。设第 i 个客户端的 LoRA 更新为 BᵢAᵢ。

| 方法 | 默认客户端秩 | 服务器和下一轮客户端的行为 |
|---|---|---|
| FedIT | 4、4 | 分别加权平均 A 和 B，下发两个平均因子。[论文](https://arxiv.org/abs/2305.05644) |
| FlexLoRA | 2、6 | 加权平均完整的 BᵢAᵢ，在服务端评估完整更新。每个投影每轮做一次 SVD，按目标秩截断，客户端接收 A=Vᵀ、B=UΣ 的相应分块。[论文](https://arxiv.org/abs/2402.11505) |
| FFA-LoRA | 4、4 | 用共享种子生成相同且始终冻结的 A，客户端只训练 B，双向只交换 B，服务器按样本数平均 B。[论文](https://proceedings.iclr.cc/paper_files/paper/2024/hash/4e243e95c913b367775d71d7182b99d9-Abstract-Conference.html) |
| FLoRA | 2、6 | 沿秩维纵向拼接 Aᵢ、横向拼接加权 Bᵢ，使乘积等于本轮加权更新。下一轮客户端将上一轮的栈合入各自保存的基座增量，再初始化新的本地适配器。[论文](https://arxiv.org/abs/2409.05976) |

当前比较保留各基线的默认秩设定。要对照相同客户端秩，可以运行 `run_cpu.py --rank 4 --low-rank 4 --high-rank 4`。FFA-LoRA 冻结 A，所以即便同秩，可训练参数量仍然较少。

## 查看结果

每次运行都会打印独立的 `results/run-*/` 目录。每条基线的子目录包含：

| 文件 | 内容 |
|---|---|
| `metrics.csv` | 每轮样本加权的本地训练损失、全局测试损失、准确率、上下行 ArrayRecord 字节数。字节数包括数组序列化元数据与键名，排除控制消息、协议开销和模型首次部署。 |
| `config.json` | 本次超参数、实际客户端秩、模型及数据版本。 |
| `delta.pt` | 最后一轮全局模型相对原始基座的增量，按完整投影名称保存。加载相同基座后，将每个增量加至对应的权重即可恢复。 |

例如，从本地基座和保存的增量重新计算测试指标：

```python
import torch
from fedlora_lab.language.task import evaluate

torch.set_num_threads(1)
delta = torch.load("results/<运行目录>/flora/delta.pt", weights_only=True)
print(evaluate(".", delta, batch_size=8))
```
