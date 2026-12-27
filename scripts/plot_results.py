"""Build CSV, JSON, Markdown and PNG reports from finished metrics.json logs."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.eval_metrics import EXPERIMENTS, experiment_id, validate_run

CORE = ("A", "B", "C")
LABELS = {
    "A": "A Dense", "B": "B MoE (alpha=0)", "C": "C MoE (alpha=0.01)",
    "D1": "D1 MoE (c=1.0)", "D2": "D2 MoE (c=2.0)",
    "E2": "E2 MoE (E=2)", "E8": "E8 MoE (E=8)",
}
QUALITY = ("ce", "ppl", "accuracy", "target_tokens")
ROUTING = ("route_cv", "overflow_rate", "avg_ffn_paths")
SPLIT_FIELDS = QUALITY + ROUTING
MEASURES = ("num_params",) + tuple(f"{split}_{key}" for split in ("val", "test") for key in SPLIT_FIELDS)
RUN_FIELDS = ("experiment", "seed", "model", "num_experts", "aux_coef", "capacity_factor", "epochs", "best_epoch", "source")
CONTROL_FIELDS = (
    "data_seed", "dataset_sizes", "noise_prob", "seq_len", "batch_size", "eval_batch_size",
    "d_model", "d_ff", "n_heads", "n_layers", "lr", "device", "torch_version",
)
PAIRED_FIELDS = ("test_ce", "test_ppl", "test_accuracy", "test_route_cv", "test_overflow_rate")


def label(group_id):
    return LABELS.get(group_id, group_id)


def group_order(group_id):
    order = list(EXPERIMENTS)
    return (order.index(group_id), "") if group_id in EXPERIMENTS else (len(order), group_id)


def load_runs(directory):
    if not directory.is_dir():
        raise ValueError(f"Results directory does not exist: {directory}")
    paths = sorted(directory.rglob("metrics.json"))
    if not paths:
        raise ValueError(f"No metrics.json under {directory}. Run training or specify the correct results directory.")
    runs, seen = [], {}
    for path in paths:
        try:
            run = validate_run(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, ValueError, OverflowError) as error:
            raise ValueError(f"Invalid run at {path}: {error}") from error
        group_id = experiment_id(run["config"])
        key = (group_id, run["config"]["seed"])
        if key in seen:
            raise ValueError(f"Duplicate experiment/seed {key}: {seen[key]} and {path}. Separate smoke and final runs.")
        seen[key] = path
        run.update(experiment=group_id, source=path.relative_to(directory).as_posix())
        runs.append(run)
    return sorted(runs, key=lambda r: (group_order(r["experiment"]), r["config"]["seed"]))


def check_comparison(runs):
    if len({len(run["epochs"]) for run in runs}) != 1:
        raise ValueError("Different epoch budgets in one report. Use separate input directories.")
    val_sizes = {epoch["val"]["target_tokens"] for run in runs for epoch in run["epochs"]}
    test_sizes = {run["test"]["target_tokens"] for run in runs}
    if len(val_sizes) != 1 or len(test_sizes) != 1:
        raise ValueError("Validation/test target counts differ. Check the dataset and evaluation mask.")
    missing = []
    for key in CONTROL_FIELDS:
        known = [run["metadata"][key] for run in runs if run["metadata"].get(key) is not None]
        if known and any(value != known[0] for value in known[1:]):
            raise ValueError(f"Inconsistent metadata.{key} across runs. Do not pool these runs.")
        if len(known) != len(runs):
            missing.append(key)
    warnings = []
    if missing:
        warnings.append("部分运行缺少下列控制变量的记录，无法仅凭日志核验一致性：" + "、".join(missing) + "。")
    core_seeds = [{r["config"]["seed"] for r in runs if r["experiment"] == name} for name in CORE]
    missing_core = [name for name, seeds in zip(CORE, core_seeds) if not seeds]
    if missing_core:
        warnings.append("核心组未齐全，待测：" + "、".join(missing_core) + "。")
    elif not core_seeds[0] == core_seeds[1] == core_seeds[2]:
        warnings.append("A/B/C 的种子集合不同；正式三组对照请补齐同一组种子。")
    return warnings


def moments(values):
    values = [v for v in values if v is not None]
    return {"mean": mean(values) if values else None, "sd": stdev(values) if len(values) > 1 else None}


def selected_val(run):
    return run["epochs"][run["best_epoch"] - 1]["val"]


def flatten(prefix, split):
    return {f"{prefix}_{key}": split[key] for key in SPLIT_FIELDS}


def per_run_rows(runs):
    return [dict(experiment=r["experiment"], **r["config"], epochs=len(r["epochs"]),
                 best_epoch=r["best_epoch"], source=r["source"], num_params=r["num_params"],
                 **flatten("val", selected_val(r)), **flatten("test", r["test"])) for r in runs]


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["experiment"]].append(row)
    result = []
    for group_id, group in groups.items():
        first = group[0]
        if any(row["num_params"] != first["num_params"] for row in group):
            raise ValueError(f"Inconsistent trainable parameter counts within {group_id}")
        result.append(dict(experiment=group_id, seeds=[row["seed"] for row in group],
                           config={k: first[k] for k in ("model", "num_experts", "aux_coef", "capacity_factor")},
                           epochs=first["epochs"], stats={key: moments(row[key] for row in group) for key in MEASURES}))
    return result


def summary_rows(summary):
    for group in summary:
        row = dict(experiment=group["experiment"], n=len(group["seeds"]),
                   seeds=",".join(map(str, group["seeds"])), epochs=group["epochs"], **group["config"])
        for metric, statistics in group["stats"].items():
            for name, value in statistics.items():
                row[f"{metric}_{name}"] = value
        yield row


def paired_differences(rows):
    by_key = {(row["experiment"], row["seed"]): row for row in rows}
    b = {seed for group, seed in by_key if group == "B"}
    c = {seed for group, seed in by_key if group == "C"}
    pairs = [dict(seed=seed, **{key: by_key["C", seed][key] - by_key["B", seed][key]
                                for key in PAIRED_FIELDS}) for seed in sorted(b & c)]
    return dict(rows=pairs, stats={key: moments(row[key] for row in pairs) for key in PAIRED_FIELDS})


def epoch_rows(runs):
    for run in runs:
        for epoch in run["epochs"]:
            for name in ("train", "val"):
                yield dict(experiment=run["experiment"], seed=run["config"]["seed"], epoch=epoch["epoch"],
                           split=name, **{key: epoch[name][key] for key in SPLIT_FIELDS})


def expert_rows(runs):
    for run in runs:
        for split, metrics in (("val", selected_val(run)), ("test", run["test"])):
            route = metrics["routing"]
            if route is None:
                continue
            for i, pre in enumerate(route["pre_counts"]):
                yield dict(experiment=run["experiment"], seed=run["config"]["seed"], epoch=run["best_epoch"],
                           split=split, expert=i, pre_count=pre, accepted_count=route["accepted_counts"][i],
                           pre_fraction=route["pre_fractions"][i], accepted_fraction=route["accepted_fractions"][i],
                           dropped_tokens=route["dropped_count"], routed_tokens=route["total_tokens"])


def write_csv(path, rows, fields):
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def format_stat(stats, *, scale=1.0, digits=4, signed=False):
    value, sd = stats["mean"], stats["sd"]
    if value is None:
        return "—"
    fmt = f"{('+' if signed else '')}.{digits}f"
    text = format(value * scale, fmt)
    return text if sd is None else f"{text} ± {sd * scale:.{digits}f}"


def markdown(summary, paired, figures, warnings):
    by_id = {g["experiment"]: g for g in summary}
    lines = [
        "# Switch MoE 实验结果", "",
        "以各运行验证 CE 最低的 checkpoint 为准；测试数值来自该 checkpoint。",
        "每组按训练种子等权汇总，n≥2 时为均值 ± 样本标准差；单种子不报标准差。", "",
        "| 配置 | 种子（n） | 最优验证 CE ↓ | 测试 CE ↓ | 测试 PPL ↓ | 测试准确率 (%) ↑ | 测试容量前 CV ↓ | 测试溢出率 (%) ↓ | 可训练参数 | 测试 FFN 路径/token |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for group_id in sorted(set(CORE) | set(by_id), key=group_order):
        group = by_id.get(group_id)
        if group is None:
            row = [label(group_id), "0", *(["待测"] * 4),
                   "—" if group_id == "A" else "待测", "—" if group_id == "A" else "待测", "待测", "待测"]
        else:
            stats = group["stats"]
            seeds = ", ".join(map(str, group["seeds"]))
            row = [label(group_id), f"{seeds}（{len(group['seeds'])}）",
                   *(format_stat(stats[k]) for k in ("val_ce", "test_ce")),
                   format_stat(stats["test_ppl"], digits=3),
                   format_stat(stats["test_accuracy"], scale=100, digits=2),
                   format_stat(stats["test_route_cv"]),
                   format_stat(stats["test_overflow_rate"], scale=100, digits=2),
                   f"{int(stats['num_params']['mean']):,}", format_stat(stats["test_avg_ffn_paths"])]
        lines.append("| " + " | ".join(row) + " |")
    if paired["rows"]:
        seeds = ", ".join(str(row["seed"]) for row in paired["rows"])
        lines += ["", "## 辅助损失对照：同种子 C − B", "", f"共同种子：{seeds}。负的 CV/溢出率差值表示 C 更低。", "",
                  "| 测试 CE 差 | 测试 PPL 差 | 准确率差 (百分点) | 容量前 CV 差 | 溢出率差 (百分点) |",
                  "| ---: | ---: | ---: | ---: | ---: |"]
        scales = (1, 1, 100, 1, 100)
        lines.append("| " + " | ".join(format_stat(paired["stats"][key], scale=scale, signed=True)
                                        for key, scale in zip(PAIRED_FIELDS, scales)) + " |")
    if figures:
        lines.extend(("", "## 图表", ""))
        for name, description in figures:
            lines.extend((f"![{description}]({name})", ""))
    lines += ["", "## 口径与局限", "",
              "- 质量 CE/PPL/准确率排除辅助损失与每条序列首个随机目标；路由统计包含全部输入位置。",
              "- 专家柱状图的后容量占比仍除以全部路由 token，因此每组的后容量占比之和为 1 − 溢出率。",
              "- 专家编号不跨种子对齐。跨种子平均柱状图可能掩盖不同种子的偏斜，请结合逐种子 CSV 和容量前 CV。",
              "- 若有消融图，每行只用该系列各组的共同种子；组别汇总表则使用该组的全部已运行种子。",
              "- FFN 路径数与总参数不是 FLOPs 或实测速度；同单专家宽度不意味着总参数量匹配。",
              "- 本结果只验证单机合成任务上的组件行为，不外推到大规模 Switch 模型。", ""]
    if warnings:
        lines += ["## 可复现性检查", "", *(f"- {text}" for text in warnings), ""]
    return "\n".join(lines)


def make_figures(runs, directory):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    groups = defaultdict(list)
    for run in runs:
        groups[run["experiment"]].append(run)
    figures = []

    def save(fig, name, caption):
        fig.savefig(directory / name, dpi=160, bbox_inches="tight")
        plt.close(fig)
        figures.append((name, caption))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), layout="constrained")
    for ax, split, title in zip(axes, ("train", "val"), ("Training CE", "Validation CE")):
        for group_id, group in groups.items():
            epochs = list(range(1, len(group[0]["epochs"]) + 1))
            samples = [moments(r["epochs"][i - 1][split]["ce"] for r in group) for i in epochs]
            means = [stat["mean"] for stat in samples]
            line, = ax.plot(epochs, means, marker="o", markersize=3, label=f"{label(group_id)} (n={len(group)})")
            if len(group) > 1:
                sds = [stat["sd"] for stat in samples]
                ax.fill_between(epochs, [m - s for m, s in zip(means, sds)],
                                [m + s for m, s in zip(means, sds)], color=line.get_color(), alpha=0.12)
        ax.set(title=title, xlabel="Epoch", ylabel="Token-mean CE (no auxiliary loss)")
        ax.set_xticks(epochs)
        ax.grid(axis="y", alpha=0.2)
    axes[1].legend(fontsize=8)
    save(fig, "ce_curves.png", "训练与验证 CE（训练种子均值，同色阴影为样本标准差）")

    moe = [(group_id, group) for group_id, group in groups.items() if group[0]["config"]["model"] == "moe"]
    if moe:
        ncols = min(2, len(moe))
        nrows = (len(moe) + ncols - 1) // ncols
        fig, grid = plt.subplots(nrows, ncols, figsize=(5.4 * ncols, 3.4 * nrows),
                                 layout="constrained", sharey=True, squeeze=False)
        for ax, (group_id, group) in zip(grid.flat, moe):
            indices = list(range(group[0]["config"]["num_experts"]))
            for field, offset, legend, color in (("pre_fractions", -0.18, "Before capacity", "#0072B2"),
                                                 ("accepted_fractions", 0.18, "Accepted", "#D55E00")):
                samples = [moments(r["test"]["routing"][field][i] * 100 for r in group) for i in indices]
                err = [s["sd"] for s in samples] if len(group) > 1 else None
                ax.bar([i + offset for i in indices], [s["mean"] for s in samples], width=0.34,
                       yerr=err, capsize=2, color=color, label=legend)
            ax.axhline(100 / len(indices), linestyle=":", linewidth=1.1, color="0.3", label="Uniform pre-load")
            ax.set_xticks(indices)
            ax.set(title=f"{label(group_id)} (n={len(group)})", xlabel="Expert", ylabel="% of all routed tokens")
            ax.set_ylim(bottom=0)
            ax.legend(fontsize=8)
        for ax in list(grid.flat)[len(moe):]:
            ax.set_visible(False)
        fig.suptitle("Test expert load at best validation checkpoint")
        save(fig, "expert_load.png", "测试集专家负载：裁剪前与实际接收占比")

    families = []
    for ids, xlabel, key in ((["D1", "C", "D2"], "Capacity factor", "capacity_factor"),
                             (["E2", "C", "E8"], "Number of experts", "num_experts")):
        present = [groups[i] for i in ids if i in groups]
        if len(present) < 2:
            continue
        common = set.intersection(*({r["config"]["seed"] for r in group} for group in present))
        if common:
            families.append((present, common, xlabel, key))
    if families:
        fig, grid = plt.subplots(len(families), 2, figsize=(10, 3.5 * len(families)),
                                 layout="constrained", squeeze=False)
        for axes, (series, seeds, xlabel, key) in zip(grid, families):
            x = [group[0]["config"][key] for group in series]
            for ax, metric, ylabel, scale in zip(axes, ("ppl", "overflow_rate"), ("Test PPL", "Test overflow (%)"), (1, 100)):
                points = [moments(r["test"][metric] * scale for r in group if r["config"]["seed"] in seeds)
                          for group in series]
                errors = [p["sd"] for p in points] if len(seeds) > 1 else None
                ax.errorbar(x, [p["mean"] for p in points], yerr=errors, marker="o", capsize=3)
                ax.set_xticks(x)
                ax.set(xlabel=xlabel, ylabel=ylabel, title="Shared seeds: " + ", ".join(map(str, sorted(seeds))))
                if metric == "overflow_rate":
                    ax.set_ylim(bottom=0)
                ax.grid(axis="y", alpha=0.2)
        save(fig, "ablations.png", "容量、专家数量消融（各系列仅用共同种子）")
    return figures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--out-dir", type=Path, help="default: <results-dir>/report")
    parser.add_argument("--no-plots", action="store_true", help="write tables only (no Matplotlib import)")
    args = parser.parse_args()
    try:
        runs = load_runs(args.results_dir)
        warnings = check_comparison(runs)
        rows = per_run_rows(runs)
        summary = summarize(rows)
        paired = paired_differences(rows)
        out = args.out_dir or (args.results_dir / "report")
        out.mkdir(parents=True, exist_ok=True)
        figures = [] if args.no_plots else make_figures(runs, out)
        write_csv(out / "per_seed.csv", rows, RUN_FIELDS + MEASURES)
        group_fields = ("experiment", "n", "seeds", "epochs", "model", "num_experts", "aux_coef", "capacity_factor")
        moment_fields = tuple(f"{key}_{stat}" for key in MEASURES for stat in ("mean", "sd"))
        write_csv(out / "summary.csv", summary_rows(summary), group_fields + moment_fields)
        write_csv(out / "epochs.csv", epoch_rows(runs), ("experiment", "seed", "epoch", "split") + SPLIT_FIELDS)
        write_csv(out / "expert_load.csv", expert_rows(runs), ("experiment", "seed", "epoch", "split", "expert",
                  "pre_count", "accepted_count", "pre_fraction", "accepted_fraction", "dropped_tokens", "routed_tokens"))
        if paired["rows"]:
            write_csv(out / "paired_bc.csv", paired["rows"], ("seed",) + PAIRED_FIELDS)
        payload = dict(schema_version=1, runs=runs, groups=summary, paired_C_minus_B=paired, warnings=warnings)
        (out / "summary.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        (out / "summary.md").write_text(markdown(summary, paired, figures, warnings), encoding="utf-8")
    except (ImportError, OSError, ValueError, OverflowError) as error:
        parser.error(str(error))
    print(f"Wrote report for {len(runs)} runs to {out}")
    for warning in warnings:
        print(f"Warning: {warning}")


if __name__ == "__main__":
    main()
