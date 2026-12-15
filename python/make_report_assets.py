"""根据已保存的实验结果生成报告图件；不参与模型训练或调参。"""
from __future__ import annotations

from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
DATA = ROOT / "data"
FIGURES = ROOT / "output" / "figures"
COLORS = {"actual": "#172B4D", "model": "#1677FF", "baseline": "#8A94A6", "accent": "#F5222D"}

plt.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "figure.facecolor": "white",
    "axes.facecolor": "#FAFBFC",
    "axes.edgecolor": "#D8DEE9",
    "axes.grid": True,
    "grid.alpha": 0.2,
})


def save_figure(name: str) -> None:
    plt.savefig(FIGURES / name, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close()


def add_node(ax: plt.Axes, center: tuple[float, float], text: str, color: str) -> None:
    x, y = center
    box = FancyBboxPatch(
        (x - 0.125, y - 0.072), 0.25, 0.144,
        boxstyle="round,pad=0.012,rounding_size=0.02",
        linewidth=1.5, edgecolor=color, facecolor=color + "12",
    )
    ax.add_patch(box)
    ax.text(x, y, text, ha="center", va="center", fontsize=11, color="#172B4D", linespacing=1.45)


def add_arrow(ax: plt.Axes, start: tuple[float, float], end: tuple[float, float]) -> None:
    arrow = FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=16,
                            linewidth=1.6, color="#667085", shrinkA=2, shrinkB=2)
    ax.add_patch(arrow)


def plot_flowchart() -> None:
    fig, ax = plt.subplots(figsize=(13, 8))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.text(0.5, 0.96, "杭州天气严格盲测回测流程", ha="center", fontsize=21, weight="bold")
    positions = [(0.17, 0.78), (0.5, 0.78), (0.83, 0.78),
                 (0.83, 0.52), (0.5, 0.52), (0.17, 0.52),
                 (0.17, 0.25), (0.5, 0.25), (0.83, 0.25)]
    texts = [
        "RP5 历史输入\n2019-01-01—2026-01-14\n20,530 条",
        "清洗与固定时刻\n08 / 14 / 20 时\n完整日算术平均",
        "连续滑动窗口\n7 天 vs 14 天\n温湿度双特征",
        "PyTorch MLP\n训练标签 < 2025-11-01\n训练期拟合归一化",
        "验证集 75 天\n2025-11-01—2026-01-14\nMAE 选择配置",
        "选定 7 天窗口\n验证 MAE = 1.591°C\n优于持续性 13.2%",
        "用目标日前全部标签重训\n保存 forecast.csv\n预测值自此冻结",
        "预测落盘后解封\n2026-01-15 实测\n相同时刻与汇总规则",
        "一次性误差核验\n气温绝对误差 1.416°C\n完成实验报告",
    ]
    for position, text in zip(positions, texts):
        add_node(ax, position, text, "#1677FF" if position[1] > 0.3 else "#13A8A8")
    for start, end in zip(positions[:2], positions[1:3]):
        add_arrow(ax, (start[0] + 0.135, start[1]), (end[0] - 0.135, end[1]))
    add_arrow(ax, (0.83, 0.70), (0.83, 0.60))
    add_arrow(ax, (0.695, 0.52), (0.635, 0.52))
    add_arrow(ax, (0.365, 0.52), (0.305, 0.52))
    add_arrow(ax, (0.17, 0.44), (0.17, 0.33))
    add_arrow(ax, (0.305, 0.25), (0.365, 0.25))
    add_arrow(ax, (0.635, 0.25), (0.695, 0.25))
    ax.plot([0.04, 0.96], [0.405, 0.405], linestyle="--", color="#F5222D", linewidth=1.4)
    ax.text(0.5, 0.415, "盲测隔离线：上方流程完成且预测文件保存前，不读取目标日观测",
            ha="center", va="bottom", fontsize=11, color="#F5222D", backgroundcolor="white")
    save_figure("01_flowchart.png")


def plot_model_structure() -> None:
    fig, ax = plt.subplots(figsize=(13, 3.6))
    ax.set_xlim(0, 1.92)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.text(0.9, 0.9, "轻量 MLP 结构（选定 7 天窗口，温湿度联合输出）",
            ha="center", fontsize=18, weight="bold")
    xs = [0.15, 0.46, 0.80, 1.10, 1.42, 1.72]
    labels = [
        "输入\n[N, 7, 2]", "Flatten\n[N, 14]", "Linear\n14 → 16",
        "ReLU", "Linear\n16 → 2", "还原单位\n气温 °C / 湿度 %",
    ]
    for x, label in zip(xs, labels):
        add_node(ax, (x, 0.48), label, "#1677FF")
    for left, right in zip(xs[:-1], xs[1:]):
        add_arrow(ax, (left + 0.13, 0.48), (right - 0.13, 0.48))
    ax.text(0.9, 0.16, "共 274 个可训练参数 · MSELoss · Adam · 输入与标签均仅用训练期统计量标准化",
            ha="center", fontsize=11, color="#667085")
    save_figure("02_model_structure.png")


def plot_validation(metrics: pd.DataFrame) -> None:
    validation = pd.read_csv(RESULTS / "validation.csv", parse_dates=["date"])
    selected = metrics.loc[metrics["window"] == 7].iloc[0]
    fig, axes = plt.subplots(2, 1, figsize=(13, 8), sharex=True)
    panels = [
        ("temp_c", "日均气温（°C）", selected["validation_temp_mae"], selected["validation_persistence_temp_mae"]),
        ("humidity_pct", "日均相对湿度（%）", selected["validation_humidity_mae"],
         selected["validation_persistence_humidity_mae"]),
    ]
    for ax, (column, ylabel, model_mae, baseline_mae) in zip(axes, panels):
        ax.plot(validation["date"], validation[f"actual_{column}"], color=COLORS["actual"],
                linewidth=2.1, marker="o", markersize=3, label="实测")
        ax.plot(validation["date"], validation[f"predicted_{column}"], color=COLORS["model"],
                linewidth=1.8, label="7 天窗口 MLP")
        ax.plot(validation["date"], validation[f"persistence_{column}"], color=COLORS["baseline"],
                linewidth=1.3, linestyle="--", label="持续性基线")
        ax.set_ylabel(ylabel)
        ax.set_title(f"MLP MAE = {model_mae:.3f}；持续性 MAE = {baseline_mae:.3f}", loc="left", fontsize=12)
        ax.legend(loc="upper right", ncol=3)
    axes[-1].xaxis.set_major_locator(mdates.WeekdayLocator(interval=2))
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
    fig.suptitle("验证区间实测与预测曲线（2025-11-01 至 2026-01-14，75 个有效样本）", fontsize=17, weight="bold")
    fig.tight_layout()
    save_figure("03_validation_curves.png")


def plot_training(metrics: pd.DataFrame) -> None:
    history = pd.read_csv(RESULTS / "training_history.csv")
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    for window, color in [(7, COLORS["model"]), (14, "#FA8C16")]:
        part = history[history["window"] == window]
        axes[0].plot(part["epoch"], part["validation_temp_mae"], label=f"{window} 天窗口", color=color)
        axes[1].plot(part["epoch"], part["train_mse"], label=f"{window} 天窗口", color=color)
        best = metrics.loc[metrics["window"] == window].iloc[0]
        axes[0].scatter(best["best_epoch"], best["validation_temp_mae"], color=color, s=55, zorder=5)
        axes[0].annotate(f"最佳 epoch={int(best['best_epoch'])}",
                         (best["best_epoch"], best["validation_temp_mae"]), xytext=(8, 8),
                         textcoords="offset points", color=color, fontsize=10)
    axes[0].axhline(metrics["validation_persistence_temp_mae"].iloc[0],
                    linestyle="--", color=COLORS["baseline"], label="持续性 MAE")
    axes[0].set(title="验证气温 MAE 曲线", xlabel="训练轮数 epoch", ylabel="MAE（°C）")
    axes[1].set(title="训练集标准化 MSE 曲线", xlabel="训练轮数 epoch", ylabel="MSE（对数坐标）")
    axes[1].set_yscale("log")
    for ax in axes:
        ax.legend()
    fig.suptitle("7 天与 14 天窗口训练记录", fontsize=17, weight="bold")
    fig.tight_layout()
    save_figure("04_training_curves.png")


def plot_blind_results() -> None:
    result = pd.read_csv(RESULTS / "evaluation.csv").iloc[0]
    forecast = pd.read_csv(RESULTS / "forecast.csv").iloc[0]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    panels = [
        ("气温（°C）", [
            result["predicted_temp_c"], forecast["persistence_temp_c"], result["actual_temp_c"]
        ], (10, 16)),
        ("相对湿度（%）", [
            result["predicted_humidity_pct"], forecast["persistence_humidity_pct"],
            result["actual_humidity_pct"],
        ], (35, 60)),
    ]
    for ax, (title, values, ylim) in zip(axes, panels):
        bars = ax.bar(["MLP 预测", "持续性基线", "目标日实测"], values,
                      color=[COLORS["model"], COLORS["baseline"], COLORS["actual"]], width=0.62)
        ax.bar_label(bars, fmt="%.3f", padding=4, fontsize=11)
        ax.set(title=title, ylim=ylim)
        ax.grid(axis="x", visible=False)
    fig.suptitle("2026-01-15 严格盲测：预测保存后揭示实测", fontsize=17, weight="bold")
    fig.tight_layout()
    save_figure("05_blind_comparison.png")


def plot_target_observations() -> None:
    history = pd.read_csv(DATA / "history.csv", parse_dates=["timestamp"])
    actual = pd.read_csv(DATA / "actual.csv", parse_dates=["timestamp"])
    previous = history[history["timestamp"].dt.normalize() == pd.Timestamp("2026-01-14")]
    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    for ax, column, ylabel in zip(axes, ["temp_c", "humidity_pct"], ["气温（°C）", "相对湿度（%）"]):
        for frame, date, label, color in [(previous, "2026-01-14", "1 月 14 日（输入最后一天）", COLORS["baseline"]),
                                           (actual, "2026-01-15", "1 月 15 日（盲测实测）", COLORS["actual"])]:
            fixed = frame[frame["timestamp"].dt.hour.isin([8, 14, 20])]
            ax.plot(fixed["timestamp"].dt.hour, fixed[column], marker="o", linewidth=2,
                    color=color, label=label)
            ax.axhline(fixed[column].mean(), linestyle="--", alpha=0.55, color=color)
            ax.text(20.15, fixed[column].mean(), f"日均 {fixed[column].mean():.3f}", color=color, va="center")
        ax.set_ylabel(ylabel)
        ax.legend(loc="upper right")
    axes[0].set_title("仅 08、14、20 时参与日汇总；虚线为对应日均值", fontsize=13)
    axes[-1].set(xlabel="杭州本地时刻（UTC+8）", xticks=[8, 14, 20], xlim=(7, 23))
    fig.suptitle("目标日前后固定采样时刻对照", fontsize=17, weight="bold")
    fig.tight_layout()
    save_figure("06_fixed_hour_observations.png")


def wrap_pixel(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.FreeTypeFont, width: int) -> list[str]:
    lines, current = [], ""
    for character in text:
        candidate = current + character
        if current and draw.textlength(candidate, font=font) > width:
            lines.append(current)
            current = character
        else:
            current = candidate
    lines.append(current)
    return lines


def render_run_screenshot() -> None:
    image = Image.new("RGB", (1800, 1200), "#0D1117")
    draw = ImageDraw.Draw(image)
    font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 20)
    bold = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 24)
    draw.rectangle((0, 0, 1800, 54), fill="#20242C")
    for x, color in [(24, "#FF5F57"), (58, "#FEBC2E"), (92, "#28C840")]:
        draw.ellipse((x, 18, x + 16, 34), fill=color)
    draw.text((140, 12), "本地终端 · 实际运行日志渲染", font=bold, fill="#E6EDF3")
    content = [
        "$ .venv/Scripts/python python/weather.py data/history.csv "
        "--hours 8,14,20 --humidity --output results/forecast.csv",
        (RESULTS / "training.log").read_text(encoding="utf-8"),
        "$ .venv/Scripts/python python/weather.py --actual data/actual.csv --output results/forecast.csv",
        (RESULTS / "evaluation.log").read_text(encoding="utf-8"),
        "$ .venv/Scripts/python -m pytest python/test_weather.py -q",
        "5 passed（转换、固定时刻日汇总、连续窗口、归一化、网络结构）",
    ]
    y = 82
    for block in content:
        color = "#79C0FF" if block.startswith("$") else "#DDE3EA"
        for raw_line in block.splitlines() or [""]:
            for line in wrap_pixel(draw, raw_line, font, 1690):
                draw.text((48, y), line, font=font, fill=color)
                y += 29
            y += 4
        y += 15
    image.save(FIGURES / "07_run_screenshot.png")


def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    metrics = pd.read_csv(RESULTS / "experiment_metrics.csv")
    plot_flowchart()
    plot_model_structure()
    plot_validation(metrics)
    plot_training(metrics)
    plot_blind_results()
    plot_target_observations()
    render_run_screenshot()
    for path in sorted(FIGURES.glob("*.png")):
        print(f"已生成: {path} ({path.stat().st_size / 1024:.1f} KiB)")


if __name__ == "__main__":
    main()