# FedDPA FLAN 接入记录

| 文件 | 修改及理由 |
|---|---|
| `configs/flan.toml`、`run_flan.py` | 新增一套 Llama Base 统一配置及训练、检查、恢复、评估入口，区分同构、异构、正式和 smoke 预算。 |
| `fedlora_lab/flan/data.py` | 官方客户端文件顺序与论文表不同，按实际任务重标编号。复用训练文件与测试 JSONL，记录来源、摘要和数量，拒绝重复提示及跨集泄漏。 |
| `fedlora_lab/flan/model.py` | 新增标准生成式监督训练、response-only mask、token 加权梯度累积、混合精度和可选量化。基座始终冻结。 |
| `fedlora_lab/flan/runner.py` | 训练入口单卡顺序调度，复用 Flower LocalGrid、ClientApp、ServerApp、LayerState 和已有四种联邦聚合；适配 α/r、每端数据隔离、集中式连续优化器、完整全局模型评估及按轮检查点。 |
| `fedlora_lab/flan/evaluation.py`、`summarize.py` | 新增生成解码、逐样本 ROUGE-1、客户端矩阵接口与正式实验多种子汇总。 |
| `tests/test_flan.py`、`tests/test_flan_integration.py` | 验证 response/EOS/padding 掩码、训练内验证划分、LoRA 缩放与固定 A、unigram 多重集 F1；小型 Llama 集成测试逐基线比对恢复后的权重与生成结果，并验证 8×8 评价接口。 |
| `pyproject.toml`、`README.md` | 打包新增模块，声明可选量化依赖，记录授权下载、版本固定、运行、监测和恢复方式。 |

以上为首版五基线的接入记录。当前七基线协议、FedDPA-T 与 FedALT 装配及 GPU 启动方式见 [README](../README.md)。

**验证环境**：公开数据取自固定的 FedDPA 提交，两组均通过 8×300/200 校验。CPU 集成检查使用本地随机初始化的小型 Llama 因果模型和测试 tokenizer；五种方法运行训练、聚合、生成和保存。该检查验证代码路径，真实 1B Base 的授权加载、GPU 显存/吞吐、量化和正式精度需在部署实例实测。

另用同一随机小模型、完整 Dataset 1、每端 1 epoch 与短生成上限运行五种方法各一轮：每种方法读取 2,400 条训练样本，得到 8 个客户端分数与 1,600 条预测。此项是全量数据流校验，不作为预训练模型的性能结果。
