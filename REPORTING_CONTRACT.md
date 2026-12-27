# 评估与可视化模块交接说明

适用路径：

```text
src/eval_metrics.py       # 下载 eval_metrics.py 后放这里
scripts/plot_results.py   # 下载 plot_results.py 后放这里
 tests/test_eval_metrics.py # 下载 test_eval_metrics.py 后放这里
```

本模块只负责**汇总评价指标、检查实验日志、画图和生成结果表**；不负责训练、路由实现，也不生成任何实验结果。所有数字必须来自真实运行的 `train.py`。

## 1. 与仓库 README 的接口对应

README 中 `SwitchMoE.forward()` 返回的 `stats` 应有：

```python
{
    "pre_counts":      [int, ...],  # 容量裁剪前，每个专家选中的 token 数，长度 E
    "accepted_counts": [int, ...],  # 容量裁剪后实际接收数，长度 E
    "dropped_count":   int,        # 被容量裁掉的 token 数
    "total_tokens":    int,        # 本批参与路由的输入 token 数，通常 B*L
}
```

建议在训练/验证/测试各自的整轮范围内累加这些整数，**不要先对每批比例求平均**。Dense 模型的 `stats` 用空字典 `{}`。

质量统计必须排除每条序列的首个随机目标；下面的实现假设 `logits` 与 `targets` 都保留 `[B,L]` 这两个位置维度，并忽略 `targets[:, 0]`。路由统计则覆盖前向输入的所有 token，包括首位置。因此，MoE 的路由 `total_tokens` 应为所有 batch 的 `B*L` 总和，而质量统计的 `target_tokens` 通常是所有有效的 `B*(L-1)` 总和。

## 2. 训练端调用约定

训练、验证、测试分别新建一个 accumulator。Dense 传 `num_experts=None`；MoE 传专家数 `E`。为每个 batch 调用一次：

```python
from src.eval_metrics import SplitMetrics

meter = SplitMetrics(num_experts=4)  # Dense 改成 None
for input_ids, targets in loader:
    logits, aux_loss, stats = model(input_ids)
    # 训练目标另行使用 CE + alpha * aux_loss；此处只记未加辅助损失的 token CE
    meter.update_logits(logits, targets, stats=stats)

split_record = meter.snapshot()
```

Dense 可以传返回的空 `stats`；也可以传 `None`。MoE 的验证和测试必须提供路由 stats。`train` split 的路由日志可以省略，但若提供，应同样为整轮累计的原始计数。

每个 epoch 记录 `train` 与 `val` 的 `snapshot()`。根据**未四舍五入的验证 CE**选最优 epoch（并列取最早）；然后加载该 epoch 的 checkpoint，在测试集上只评估一次，写入 `test`。

## 3. 每个训练种子一个 `metrics.json`

```json
{
  "schema_version": 1,
  "config": {
    "model": "moe",
    "seed": 42,
    "num_experts": 4,
    "aux_coef": 0.01,
    "capacity_factor": 1.25
  },
  "num_params": 123456,
  "epochs": [
    {
      "epoch": 1,
      "train": {
        "nll_sum": 100.0,
        "correct": 20,
        "target_tokens": 30
      },
      "val": {
        "nll_sum": 40.0,
        "correct": 12,
        "target_tokens": 15,
        "routing": {
          "pre_counts": [120, 120, 120, 120],
          "accepted_counts": [120, 120, 120, 120],
          "dropped_count": 0,
          "total_tokens": 480
        }
      }
    }
  ],
  "best_epoch": 1,
  "test": {
    "nll_sum": 40.0,
    "correct": 12,
    "target_tokens": 15,
    "routing": {
      "pre_counts": [120, 120, 120, 120],
      "accepted_counts": [120, 120, 120, 120],
      "dropped_count": 0,
      "total_tokens": 480
    }
  },
  "metadata": {
    "data_seed": 2026,
    "dataset_sizes": {"train": 4096, "val": 512, "test": 512},
    "noise_prob": 0.05,
    "seq_len": 32,
    "batch_size": 32,
    "eval_batch_size": 32,
    "d_model": 64,
    "d_ff": 128,
    "n_heads": 4,
    "n_layers": 1,
    "lr": 0.0003,
    "device": "cpu",
    "torch_version": "实际运行版本"
  }
}
```

上面数值只是**格式示例，不是实验结果**；请换成训练代码实际累计的计数。Dense 的 `config` 只需 `model: "dense"` 和 `seed`，`num_experts`、`aux_coef`、`capacity_factor` 会记录为 `null`；Dense 的 `val` 和 `test` 不写 `routing`。`num_params` 是模型总参数数量，按固定的同一口径计算。metadata 尽量完整，否则报告会明确提示无法核验的控制变量。

也可用 `write_run(output_dir, config=..., num_params=..., epochs=..., best_epoch=..., test=..., metadata=...)` 检查并原子写入 `output_dir/metrics.json`；它不会覆盖已有文件，避免不小心把不同种子写到一起。

建议目录结构：

```text
results/
  A-dense-seed42/metrics.json
  A-dense-seed43/metrics.json
  A-dense-seed44/metrics.json
  B-noaux-seed42/metrics.json
  C-aux-seed42/metrics.json
```

目录名不用于判断实验组，脚本按 `config` 识别组别。同一个 `config` 组/seed 只能保留一个最终运行；1-epoch smoke test 不要混进正式结果目录。

## 4. 生成报告

在仓库根目录运行：

```bash
python -m pytest tests/test_eval_metrics.py -q
python scripts/plot_results.py --results-dir results
```

默认在 `results/report/` 写入：

- `per_seed.csv`：每个实验种子的原始质量、路由与参数统计；
- `summary.csv` / `summary.json`：各组按种子等权汇总，包含均值和样本标准差；
- `epochs.csv`：逐轮 train/val 曲线数据；
- `expert_load.csv`：每个种子的专家计数和比例；
- `paired_bc.csv`：B、C 共同种子上的逐种子差值（若有共同种子）；
- `summary.md`：报告表、口径与局限说明；
- `ce_curves.png`、`expert_load.png`，以及数据齐全时的 `ablations.png`。

只检查 CSV/JSON 而暂时不安装 matplotlib：

```bash
python scripts/plot_results.py --results-dir results --no-plots
```

脚本检查 JSON 字段、计数守恒、最优 epoch、重复 seed、对照组控制变量和验证/测试 token 数；发现问题会停止并指出对应日志路径。组别没有实际运行记录时会写“待测”，不会补造结果。
