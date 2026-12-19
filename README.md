# 基于 PyTorch 的 Switch Transformer 稀疏 MoE 组件复现与负载均衡实验

## 小组成员及分工

| 姓名 | 学号 | 负责模块 |
| --- | --- | --- |
| 尤一涵 | 241250104 | 论文原理、Top-1 Router、FFN Expert、容量限制、负载均衡损失与组件测试 |
| 张浩宇 | 241250012 | 合成序列数据、Dense/MoE 小型 Transformer、训练验证与命令行接口 |
| 徐志坤 | 241250038 | 对比实验、消融实验、可视化、指标汇总与复现核验 |

**项目状态：立项及仓库初始化模板。** 核心算法、模型训练和正式实验尚未完成；以下命令和指标表中的待实现内容须在实际完成后更新，不得将此模板当作最终实验成果。

## 1. 选题背景

混合专家模型（Mixture of Experts, MoE）使用路由器对输入 token 选择专家，从而在增加模型总参数量时限制每次前向计算实际激活的专家数。我们选择复现 Fedus、Zoph 和 Shazeer 的论文 *Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity*（JMLR, 2022）第 2.2 节提出的 Switch 层，重点研究 Top-1 路由、专家容量与负载均衡机制，使用单机 PyTorch 完成小规模验证。

研究问题：

1. 在相同隐藏维度与单专家 FFN 宽度下，Dense FFN 与稀疏 MoE 的质量指标、总参数及计算路径有什么差异？
2. 加入负载均衡辅助损失后，专家负载分布和 token 溢出情况是否发生改善？
3. 容量系数、专家数量如何影响质量与专家利用情况？

本项目不是完整的 Switch Transformer 原模型复现。我们不使用 C4、T5 全规模模型、多设备专家并行或原论文速度结论；合成任务的结果只用于验证组件机制。

## 2. 方法与模型设计

### 2.1 Top-1 Switch 层

设输入为 `x: [B, L, d_model]`，将前两维展平为 T=B×L 个 token；路由器输出 `[T, E]` 的 logits，其中 E 为专家数量。

- **Router：** 对每个 token 计算 p(x)=softmax(W_r x)，选出 i*=argmax p_i(x)。
- **Experts：** E 个独立的两层 FFN（Linear → GELU → Linear），每个 token 仅送入它选中的专家。
- **门控输出：** y(x)=p_i*(x) × Expert_i*(x)。保留被选中的 Softmax 概率；不要令其恒为 1。
- **容量约束：** 每个专家处理至多 C=ceil(capacity_factor × T/E) 个 token，按输入顺序保留前 C 个。超容量 token 的专家分支输出为零，由外层残差保留输入表示；不要在 MoE 内部和 Transformer 外部重复添加残差。
- **实现：** 依据专家索引收集 token，分别经过对应 FFN，再 scatter/写回匹配的位置。不要对每个 token 计算全部专家后再掩码，否则并非真正稀疏激活。

### 2.2 负载均衡损失

令 f_i 为容量裁剪前选中专家 i 的 token 比例，P_i 为全部 token 对专家 i 的平均路由概率。

```text
f_i = mean(1[argmax(p) == i])
P_i = mean(p_i)
L_balance = E × sum_i(f_i × P_i)
L_total = L_CE + alpha × L_balance
```

这里的 L_balance 不含 alpha；训练时仅乘一次 alpha，起始值 alpha=0.01（论文第 2.2 节）。f_i 不可微，P_i 可微，保持后者梯度。均匀路由时 L_balance=1，而非 0。

### 2.3 小型模型与数据

使用一个轻量级因果 Transformer 做下一 token 预测：

```text
Token embedding + positional embedding
  → causal self-attention + residual
  → LayerNorm → Dense FFN / Top-1 MoE FFN → residual
  → LM head → token logits
```

- 词表：0–31 为内容 token，32–35 为四种规则标记。
- 每个样本为长度 33 的序列：1 个规则标记、1 个随机初始内容 token、31 个后续内容 token。按规则分别执行 (x+1)%32、(x*3+1)%32、x XOR 7、(x+5)%32；可用固定 5% 概率替换为均匀随机内容 token，以增加不确定性。
- 输入前 32 个 token，目标后 32 个 token。首个随机内容 token 的预测不参与 CE 或准确率统计；规则标记仍参与前向及路由。数据不含真实个人信息。
- 训练/验证/测试分别独立生成 4096/512/512 条序列，固定数据生成种子，防止将测试集用于调参。所有比较复用相同数据划分、噪声和评价口径；不同训练种子只改变初始化和训练顺序。
- 初始参数建议：d_model=64，attention heads=4，FFN hidden=128，1 层 Transformer，batch=32，AdamW，学习率 3e-4，训练 10 epochs，E=4，capacity factor=1.25；先以 1 个 epoch smoke test 确认流程。算力不足可缩小数据集，但保持各对照组一致。

### 2.4 模块契约（先约定，再并行开发）

```python
# src/moe.py（待实现）
class SwitchMoE(torch.nn.Module):
    def __init__(self, d_model, d_ff, num_experts, capacity_factor):
        ...
    def forward(self, x):
        # x / y: [B, L, d_model]
        # aux_loss: scalar, 未乘 alpha
        # stats: pre_counts、accepted_counts (每专家 E 项), dropped_count, total_tokens
        return y, aux_loss, stats
```

`src/model.py` 中模型 `forward(input_ids)` 统一返回 `(logits, aux_loss, stats)`；Dense 基线 aux_loss=0，stats 为空字典。训练端统一计算 CE 与总损失，记录每个 epoch 的验证 CE、PPL、准确率与路由统计。按整轮累加计数再计算比例，避免末批尺寸不等造成偏差。

## 3. 仓库目录

初始化模板实际含 README、依赖清单、忽略规则、环境检查脚本与预留目录。下列带星号的内容由对应成员实现。

```text
switch-moe-reproduction/
├── README.md
├── .gitignore
├── requirements.txt
├── src/
│   ├── __init__.py
│   ├── moe.py          * Router / Expert / SwitchMoE
│   ├── data.py         * 合成序列与 DataLoader
│   ├── model.py        * Dense / MoE 因果 Transformer
│   └── train.py        * 训练、验证、测试及 CLI
├── scripts/
│   ├── check_env.py    已提供
│   └── plot_results.py * 绘制曲线与负载分布
├── tests/
│   ├── test_moe.py     * 路由、容量、残差、梯度测试
│   └── test_model.py   * 因果 mask、输出尺寸、训练 smoke test
└── results/            * 保存真实 CSV/JSON 与 PNG（不提交模型权重）
```

## 4. 环境依赖与运行方法

建议 Python 3.10 或 3.11（PyTorch 2.x），可在 CPU 或 CUDA GPU 上运行。以下依赖范围为初始建议，团队完成后记录实际验证的 Python/PyTorch 版本、设备和依赖版本。

```bash
python -m venv .venv
# macOS/Linux 激活
source .venv/bin/activate
# Windows PowerShell 改用：.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python scripts/check_env.py
```

以下是计划中的命令行接口，待 `src/train.py`、`scripts/plot_results.py` 和测试脚本实现后运行并核对：

```bash
# Dense 基线
python -m src.train --model dense --seed 42 --epochs 10 --output-dir results/dense-s42
# Switch MoE，不使用辅助损失（消融对照）
python -m src.train --model moe --seed 42 --epochs 10 --num-experts 4 --aux-coef 0 --capacity-factor 1.25 --output-dir results/moe-no-aux-s42
# Switch MoE，使用辅助损失
python -m src.train --model moe --seed 42 --epochs 10 --num-experts 4 --aux-coef 0.01 --capacity-factor 1.25 --output-dir results/moe-aux-s42
# 比较容量系数（其余条件不变）
python -m src.train --model moe --seed 42 --epochs 10 --num-experts 4 --aux-coef 0.01 --capacity-factor 1.0 --output-dir results/moe-cap1-s42
python -m src.train --model moe --seed 42 --epochs 10 --num-experts 4 --aux-coef 0.01 --capacity-factor 2.0 --output-dir results/moe-cap2-s42
# 测试及结果图
python -m pytest -q
python scripts/plot_results.py --results-dir results
```

建议先把 `--epochs 10` 改为 `--epochs 1` 跑通流程。正式实验至少对三个核心配置重复种子 42、43、44，更新 output-dir 防止覆盖。若运行时间紧张，则诚实注明单种子结果与局限。

## 5. 实验计划与评价指标

| 实验 | 模型 | E | alpha | 容量系数 |
| --- | --- | ---: | ---: | ---: |
| A | Dense | — | — | — |
| B | MoE | 4 | 0 | 1.25 |
| C | MoE | 4 | 0.01 | 1.25 |
| D（扩展） | MoE | 4 | 0.01 | 1.0 / 2.0 |
| E（扩展） | MoE | 2 / 8 | 0.01 | 1.25 |

固定 attention、FFN 单专家尺寸、数据、batch、训练轮次与 optimizer。A 与 B/C 是单 token 专家 FFN 宽度相同的对照，MoE 总参数更多；不宣称总参数量匹配。若时间允许，另加近似总参数量匹配的 Dense 宽度对照。

**质量：** 测试 CE（按有效目标 token 数加权平均、不含辅助损失）、PPL=exp(CE)、下一 token 准确率。根据验证 CE 选 checkpoint，仅对最终确定配置评估测试集。

**路由：** 容量前每个专家的 token 比例、实际处理量、负载变异系数 CV=std(各专家路由比例)/mean(各专家路由比例)、溢出率=dropped_count/total_tokens。CV 越低表示分配越均匀，并不必然意味着质量更好。

**效率：** 总可训练参数量、单个 token 的 FFN 激活路径（Dense 1 个 FFN，成功路由的 MoE token 1 个专家 FFN，溢出 token 0 个）、同设备推理耗时或 tokens/s（可选，固定 batch/长度、预热后重复测量；CUDA 需同步）。MoE 动态分发存在开销，不能保证实测速率更快。

### 5.1 结果表（待真实实验填写）

| 配置 | 测试 CE ↓ | PPL ↓ | 准确率 ↑ | 总参数 | 路由 CV ↓ | 溢出率 ↓ |
| --- | --- | --- | --- | --- | --- | --- |
| Dense | 待测 | 待测 | 待测 | 待测 | 不适用 | 不适用 |
| MoE (alpha=0) | 待测 | 待测 | 待测 | 待测 | 待测 | 待测 |
| MoE (alpha=0.01) | 待测 | 待测 | 待测 | 待测 | 待测 | 待测 |

最终填写每个核心配置的均值与标准差（多种子时），并在 `results/` 保存原始日志、每个 seed 的数据和图表。不得直接引用论文指标冒充本项目结果。

### 5.2 建议图表

1. Dense/MoE 的验证 CE 曲线（横轴 epoch，纵轴 CE）。
2. MoE 有/无辅助损失的容量前专家负载柱状图（4 个专家）。
3. 容量系数与溢出率、PPL 的对照表或曲线。
4. 总参数量与单 token 激活 FFN 数量的对比（可选）。

### 5.3 预期现象与局限

负载均衡辅助损失有望使路由分布更均匀，但须以实际实验检验；溢出率还会受容量系数影响。MoE 不一定比 Dense 在此合成任务上表现更好，也不一定速度更快。如果结果不符合预期，应分析路由坍塌、训练轮次和容量裁剪，而非删去不利结果。

## 6. 复现自检

- [ ] 路由概率和为 1，所有 token 在容量前仅选一个专家。
- [ ] 每个专家实际处理数 ≤ C，处理数加溢出数等于总 token 数。
- [ ] MoE 输出形状等于输入；溢出位置专家分支输出为零，外层残差正确。
- [ ] 均匀路由构造的 L_balance≈1；router 与被激活专家可接收梯度。
- [ ] Dense/MoE 共享相同模型接口、数据划分和指标定义。
- [ ] 训练/测试及正式实验命令可在全新 clone 后运行。
- [ ] 主分支包含真实指标、图表、实际环境版本和引用许可说明。

## 7. 参考资料与许可

1. Fedus, W., Zoph, B., & Shazeer, N. (2022). [Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity](https://jmlr.org/papers/v23/21-0998.html). *Journal of Machine Learning Research*, 23(120), 1–39. [论文 PDF / arXiv](https://arxiv.org/abs/2101.03961)，重点阅读 §2.2 及附录 F。
2. [PyTorch 文档](https://docs.pytorch.org/docs/stable/index.html)，用于框架 API 查询。
3. [GitHub 仓库创建文档](https://docs.github.com/en/repositories/creating-and-managing-repositories/creating-a-new-repository)。

计划采用自主编写的小型实现和合成数据，不使用外部预训练模型。若后来引入第三方源码或模型，需要写明来源 URL、版本/commit、许可证和修改说明，并遵守分发条件。第三方依赖的许可证遵循其原项目；本仓库的代码许可证由全体成员协商后添加，模板未自动授权。

## 8. 提交前检查

截止时间：2027 年 1 月 8 日 23:59（以课程发出的要求为准）。确认仓库设为 Public，根目录 README 包含真实姓名学号与分工、背景、方法、依赖、命令、实际实验结果和参考资料；主分支正常运行；三人各自账号提交负责模块；清理数据、权重、临时文件与密钥。将公开仓库首页 URL 提交到 Moodle，不提交 ZIP。
