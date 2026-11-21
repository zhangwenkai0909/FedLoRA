# FedLoRA 实验

基于 Flower 和 PyTorch 的联邦 LoRA 实验。语言实验使用小型 GPT-Neo 在 CPU 上比较集中式 LoRA 与四种联邦聚合方法。视觉实验使用 ViT 比较 CIFAR-100 和 DomainNet 上的个性化效果。

| 实验 | 运行入口 | 运行说明 |
|---|---|---|
| 语言模型基线 | `python run_cpu.py` | [模型与数据准备、四种聚合方法、结果读取](docs/language.md) |
| 个性化视觉实验 | `python run_vision.py` | [集中式对照、客户端划分、AutoDL 单卡训练与评估](docs/vision.md) |

## 目录

```text
fedlora_lab/
  aggregation.py     共享的 LoRA 初始化与聚合
  local_grid.py      Flower 单进程客户端调度
  language/          语言实验的 Flower 应用、训练和评估
  vision/            视觉实验的应用、数据划分、模型和基线聚合
tests/               聚合、数据划分和个性化算法的单元测试
docs/                两类实验的详细指南
prepare_assets.py    准备语言实验的模型、分词器和样本
pyproject.toml       依赖、软件包和 Flower 仿真配置
```

本地语言资源保存在 `assets/`。语言实验将输出写入 `results/run-*/`，视觉实验默认写入 `results/vision/`。本地迁移压缩包放在 `dist/`。这些目录都由 Git 忽略。

## 快速验证

在项目根目录、已安装项目依赖的 Python 3.11 环境中运行以下命令。视觉冒烟测试使用随机小模型和合成图像，可在 CPU 上离线运行。

```bash
python -m unittest discover -s tests -v
python run_vision.py --smoke
```

在新环境中先安装与设备匹配的 PyTorch，再运行 `python -m pip install -e .`。语言实验需要先准备 `assets/`，真实视觉实验通过 `--model-dir` 和 `--data-dir` 指定本地模型和数据。
