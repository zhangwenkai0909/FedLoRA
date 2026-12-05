# AutoDL 已有正式实验的评估、续训与回滚

以下命令针对 Dataset 1、seed 42 和结果目录 `/root/autodl-tmp/results/formal-PbGW5gKG`。工具从配置与已提交的轮目录确定进度。如果 FedDPA 在交接时已经完成，会直接进入剩余方法。已经完成的五种基线继续使用原结果。

## 准备工作副本

保留运行中进程所在的旧代码目录与原 Python 环境，把新版代码同步至**另一目录**。等原任务结束或由操作者完成交接，确认原结果目录已停止写入、GPU 空闲后，再运行后续步骤。在新版仓库根目录的终端启动 `tmux new -s fedlora-continue`，在新会话依次执行以下代码块。

```bash
source /root/venvs/fedlora/bin/activate
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 RAY_DEDUP_LOGS=0
export NEW_PROJECT="$PWD"
export PYTHONPATH="$NEW_PROJECT${PYTHONPATH:+:$PYTHONPATH}"
export OLD=/root/autodl-tmp/results/formal-PbGW5gKG
df -h /root/autodl-tmp
du -sh "$OLD"
OUT=$(mktemp -d /root/autodl-tmp/results/continued-XXXXXXXX) &&
cp -a --reflink=auto "$OLD/." "$OUT/" &&
CKPT=$(python continue_flan.py --root "$OUT" --print-checkpoint) &&
printf '工作目录 %s\n旧版 FedDPA 检查点 %s\n' "$OUT" "$CKPT"
```

文件系统支持 reflink 时使用写时复制，其他情况下需要足够空间容纳一份完整副本。记下 `OUT`，重连时可用 `tmux attach -t fedlora-continue`。后续训练、重评和报告都写入工作副本。复制失败时应先完成复制。沿用现有 torch、Flower、Ray、Transformers 版本，如仅缺 NVML 或绘图依赖，可按主 README 的 profile、plots 可选依赖安装。

## 评估性能测试

确保 `CKPT` 指向已有私有 LoRA 的 FedDPA 轮次。脚本读取签名和权重，在独立目录对比相同样本，不训练模型。

```bash
python profile_evaluation.py --checkpoint "$CKPT" \
  --clients 4 --samples-per-task 16 \
  --eval-batch-size 4 8 16 32 --parallel-eval-clients 1 2 4 --eval-cpu-threads 1 2 4 8 \
  --output /root/autodl-tmp/results/eval-profiles
```

`--clients N` 同时指定前 N 个模型归属端和前 N 个测试分区，共享模型只预测后者。FedDPA 检索仍使用原训练端的完整参考集合和原始测试索引。省略两个子集选项即可测完整测试集。每次运行生成唯一的 `evaluation-*/benchmark.json` 及各组合的预测文件。完整测试集还会给出相对于原 `round.json` 实测评估时间的 `speedup_vs_archived_full_round`，子集测试此项为空。

| 输出 | 含义 |
|---|---|
| `wall_seconds`、`speedup`、`predictions_per_second`、`generated_tokens_per_second` | 模型和执行槽就绪后的评估墙钟时间，包含调度、生成、汇总及落盘。每种设置从冷 token ID 缓存开始。基准是本次测得的原 micro-batch、单槽单线程。 |
| `device_mean_utilization_pct`、`device_peak_used_bytes`、`process_peak_allocated_bytes` | 前两项为 NVML 对物理 GPU 的周期采样，最后一项为单进程 PyTorch 分配峰值的最大值。测试按原训练并发数和本次评估并发数创建执行槽，计时包含闲置 Actor 暂存到 CPU 的过程。正式训练的热缓存和其他 GPU 进程会影响实际读数。 |
| `system_mean_cpu_pct`、`system_peak_used_bytes` | 主机整体 CPU 与内存采样。CPU 比例的分母为系统可见核心数。 |
| `tokenization_seconds`、`generation_seconds`、`mixing_seconds`、`metric_seconds`、`write_seconds` | 各 Worker 的阶段耗时累加，文件由服务端写入。并发区间重叠。评估性能测试会在 CUDA 混合阶段边界同步，以便计时。 |
| `comparison` | 与已归档同一批样本的文本一致率、变更条数、P/TTP 差值、逐个模型和任务的 ROUGE-1 差值、最大逐样本差值。Local-LoRA 的 TTP 为 null。 |
| `status` | `complete` 有测量结果，`skipped` 记录客户端或 CPU 资源不足，`oom` 记录内存不足后继续下一组。失败的组合保持其原始设置。 |

18 vCPU 上，4 个评估槽各 8 个线程超额，将记录为跳过。小样本一致只能作为筛选依据。应同时查看吞吐、设备显存峰值和文本差异。选择候选后可单独重评一轮，结果写到方法目录下新的 `eval-*/comparison.json`：

```bash
# 示例候选。根据本机 benchmark.json 的结果设置下列数值。
EVAL=(--eval-batch-size 8 --parallel-eval-clients 2 --eval-cpu-threads 2)
CPU=(--train-cpu-threads 1 --aggregation-cpu-threads 1)
python run_flan.py --evaluate "$CKPT" "${EVAL[@]}" "${CPU[@]}"
```

## 续训、统一报告和成功后关机

下面整段命令先处理 FedDPA，再处理 FedALT、Local-LoRA、FedLoRA-QR。第一次进入新版或改变执行设置时，程序会完整重评最近已提交的一轮。任何逐条文本或指标差异都会终止本次迁移，详见 `migration-*/comparison.json`。可以在同一工作副本选择更接近旧版的设置重试，例如 `--eval-batch-size 0 --parallel-eval-clients 1 --eval-cpu-threads 1`，或使用下方回滚流程。

```bash
(
  set -euo pipefail
  : "${OUT:?请先设置工作副本路径}"
  EVAL=(--eval-batch-size 8 --parallel-eval-clients 2 --eval-cpu-threads 2)
  CPU=(--train-cpu-threads 1 --aggregation-cpu-threads 1)
  python continue_flan.py --root "$OUT" --methods feddpa "${EVAL[@]}" "${CPU[@]}"
  python continue_flan.py --root "$OUT" --methods fedalt local fedlora_qr "${EVAL[@]}" "${CPU[@]}"
  python -m fedlora_lab.report "$OUT"
) 2>&1 | tee -a "$OUT/continue.log"
status=("${PIPESTATUS[@]}")
if [[ ${status[0]} == 0 && ${status[1]} == 0 ]]; then
  sync && /usr/bin/shutdown
fi
```

以上命令在训练、报告导出和日志保存均成功时关闭实例。只想恢复 FedDPA 时，使用下面的完整单方法命令。它与批处理脚本中的第一步二选一：

```bash
CKPT=$(python continue_flan.py --root "$OUT" --print-checkpoint) &&
python run_flan.py --resume "$CKPT" --train-cpu-threads 1 --aggregation-cpu-threads 1 \
  --eval-batch-size 8 --parallel-eval-clients 2 --eval-cpu-threads 2
```

在另一终端用 `tail -f /实际工作副本路径/continue.log` 查看进度。批处理检查归档计划，跳过已完成项，从已开始项的最近完整轮恢复。新方法从 FedDPA 原始配置继承模型、数据、种子、训练预算和生成长度规则。重新运行同一批命令时继续已有进度。

## 校验与审计

- 首先重算与旧版相同的完整签名。随后逐项检查当前的模型与 tokenizer 文件哈希、数据清单、软件与设备环境、种子、训练与评估协议。源码兼容表登记的是旧版提交 `39c972059b165b6a93a8f791aefc0d1f2e82aa96` 和本次审阅版本的完整源码清单摘要。未登记的源码变更会拒绝跨版本恢复。机器上若有自定义算法源码，须核对其差异。
- 签名变更时，在独立迁移目录记录迁移前后完整配置、源码摘要、签名和逐样本对照。校验通过后从下一轮继续。检查点包含服务器层参数、客户端私有状态、对端因子、FLoRA 历史以及集中式训练所需的优化器与 scaler。FedDPA 的本地优化器沿用原有每阶段创建的行为。
- 原 `config.json` 和先前完整轮都保留。新轮在临时目录中完成后一次性提交，并写入 `execution.json`。统一报告继续检查任务、配对种子和实验协议，在 `execution_manifest.json` 中按生效轮次保存完整配置，包括 Ray、PyTorch、源码指纹和线程设置。
- 一轮校准仅说明已比较的 checkpoint 与样本得到相同结果。后续模型、GPU kernel、批量形状和并行浮点归约仍可能产生差异。正式性能数据需在 4090 D 上测量。

## 回滚到旧版继续同一实验

原实验目录和旧代码环境一直保留。回滚从原始快照中的最后一个完整轮开始，新版工作副本及诊断日志可以另行保留。以下代码在新版仓库的 tmux 终端执行，单独创建旧源码 checkout 和另一份结果副本。若原实验使用经过本地修改的源码，请把 `LEGACY` 指向当时保留的完整源码目录，沿用其 Python 环境。旧程序仍会核验原有签名。

```bash
(
  set -euo pipefail
  source /root/venvs/fedlora/bin/activate
  NEW_PROJECT="$PWD"
  OLD=/root/autodl-tmp/results/formal-PbGW5gKG
  ROLLBACK=$(mktemp -d /root/autodl-tmp/results/rollback-XXXXXXXX)
  LEGACY=$(mktemp -d /root/autodl-tmp/fedlora-legacy-XXXXXXXX)
  git worktree add --detach "$LEGACY" 39c972059b165b6a93a8f791aefc0d1f2e82aa96
  cp -a --reflink=auto "$OLD/." "$ROLLBACK/"
  export PYTHONPATH="$LEGACY" HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
  python "$NEW_PROJECT/continue_flan.py" --project "$LEGACY" --root "$ROLLBACK" \
    --methods feddpa fedalt local fedlora_qr 2>&1 | tee -a "$ROLLBACK/continue.log"
  cd "$LEGACY"
  python -m fedlora_lab.report "$ROLLBACK"
  sync && /usr/bin/shutdown
)
```
