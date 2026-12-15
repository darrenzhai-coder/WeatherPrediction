"""生成 ECMWF 历史预报改进实验的报告图件。"""
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results/nwp"
FIGURES = ROOT / "output/figures"
COLORS = {
    "actual": "#172B4D", "residual": "#1677FF", "raw": "#13A8A8",
    "bias": "#FA8C16", "original": "#8A94A6", "persistence": "#C0C6CF",
}
plt.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
    "axes.unicode_minus": False, "axes.grid": True, "grid.alpha": 0.2,
    "axes.facecolor": "#FAFBFC", "figure.facecolor": "white",
})


def save(name: str) -> None:
    plt.savefig(FIGURES / name, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close()


def node(ax: plt.Axes, x: float, y: float, text: str, color: str = "#1677FF") -> None:
    patch = FancyBboxPatch(
        (x - 0.095, y - 0.065), 0.19, 0.13,
        boxstyle="round,pad=0.012,rounding_size=0.018",
        edgecolor=color, facecolor=color + "12", linewidth=1.5,
    )
    ax.add_patch(patch)
    ax.text(x, y, text, ha="center", va="center", fontsize=10.5, linespacing=1.4)


def arrow(ax: plt.Axes, start: tuple[float, float], end: tuple[float, float]) -> None:
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=15,
                                 linewidth=1.5, color="#667085"))


def plot_flowchart() -> None:
    fig, ax = plt.subplots(figsize=(13, 6.5))
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    ax.text(0.5, 0.95, "ECMWF 历史数值预报残差校正流程", ha="center", fontsize=20, weight="bold")
    positions = [(0.15, 0.73), (0.38, 0.73), (0.62, 0.73), (0.85, 0.73),
                 (0.85, 0.38), (0.62, 0.38), (0.38, 0.38), (0.15, 0.38)]
    texts = [
        "ECMWF IFS HRES\n每日 00 UTC 起报\n380 次运行完整",
        "目标日固定时刻\n08 / 14 / 20 时\n提前 24 / 30 / 36 h",
        "构造 13 个特征\n预报 + 前日实测\n季节与局地偏差",
        "候选模型\n原始 / 平均偏差\n121 参数残差 MLP",
        "原验证段 75 日\n只按验证 MAE\n选择残差 MLP",
        "目标日前 373 标签\n按第 144 轮重训\n保存并冻结预测",
        "目标日统一核验\n气温误差 0.748°C\n湿度误差 1.703 pct",
        "原盲测结果保留\n本实验为外部预报\n事后扩展回测",
    ]
    for (x, y), text in zip(positions, texts):
        node(ax, x, y, text, "#1677FF" if y > 0.5 else "#13A8A8")
    for start, end in zip(positions[:3], positions[1:4]):
        arrow(ax, (start[0] + 0.105, start[1]), (end[0] - 0.105, end[1]))
    arrow(ax, (0.85, 0.65), (0.85, 0.46))
    for start, end in zip(positions[4:7], positions[5:8]):
        arrow(ax, (start[0] - 0.105, start[1]), (end[0] + 0.105, end[1]))
    save("08_nwp_flowchart.png")


def plot_validation() -> None:
    frame = pd.read_csv(RESULTS / "validation.csv", parse_dates=["date"])
    metrics = pd.read_csv(RESULTS / "experiment_metrics.csv").set_index("model")
    humidity = pd.read_csv(RESULTS / "humidity_metrics.csv").set_index("model")
    fig, axes = plt.subplots(2, 1, figsize=(13, 8), sharex=True)
    temp_columns = [
        ("actual_temp_c", "实测", "actual", "-"),
        ("ecmwf_raw_temp_c", "ECMWF 原始", "raw", "-"),
        ("ecmwf_residual_mlp_temp_c", "残差 MLP", "residual", "-"),
        ("original_mlp_temp_c", "原历史 MLP", "original", "--"),
    ]
    for column, label, color, style in temp_columns:
        axes[0].plot(frame["date"], frame[column], label=label, color=COLORS[color],
                     linestyle=style, linewidth=2 if color in ("actual", "residual") else 1.4)
    axes[0].set_ylabel("日均气温（°C）")
    axes[0].set_title(
        f"残差 MLP MAE={metrics.loc['ecmwf_residual_mlp'].iloc[0]:.3f}；"
        f"ECMWF={metrics.loc['ecmwf_raw'].iloc[0]:.3f}；"
        f"原模型={metrics.loc['original_history_mlp'].iloc[0]:.3f}", loc="left"
    )
    axes[0].legend(ncol=4)
    axes[1].plot(frame["date"], frame["actual_humidity_pct"], label="实测",
                 color=COLORS["actual"], linewidth=2)
    axes[1].plot(frame["date"], frame["ecmwf_raw_humidity_pct"], label="ECMWF 原始",
                 color=COLORS["raw"], linewidth=1.5)
    axes[1].plot(frame["date"], frame["ecmwf_bias_humidity_pct"], label="平均偏差校正",
                 color=COLORS["bias"], linewidth=1.8)
    axes[1].set_ylabel("日均相对湿度（%）")
    axes[1].set_title(
        f"平均偏差校正 MAE={humidity.loc['ecmwf_train_bias'].iloc[0]:.3f}；"
        f"ECMWF 原始={humidity.loc['ecmwf_raw'].iloc[0]:.3f}", loc="left"
    )
    axes[1].legend(ncol=3)
    axes[1].xaxis.set_major_locator(mdates.WeekdayLocator(interval=2))
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
    fig.suptitle("NWP 改进实验验证曲线（2025-11-01 至 2026-01-14）", fontsize=17, weight="bold")
    fig.tight_layout()
    save("09_nwp_validation_curves.png")


def plot_target_comparison() -> None:
    improved = pd.read_csv(RESULTS / "evaluation.csv").iloc[0]
    forecast = pd.read_csv(RESULTS / "forecast.csv").iloc[0]
    original = pd.read_csv(ROOT / "results/evaluation.csv").iloc[0]
    original_forecast = pd.read_csv(ROOT / "results/forecast.csv").iloc[0]
    actual_temp = improved["actual_temp_c"]
    actual_humidity = improved["actual_humidity_pct"]
    temp_values = [
        original["predicted_temp_c"], original_forecast["persistence_temp_c"],
        forecast["nwp_temp_c"], improved["predicted_temp_c"], actual_temp,
    ]
    humidity_values = [
        original["predicted_humidity_pct"], original_forecast["persistence_humidity_pct"],
        forecast["nwp_humidity_pct"], improved["predicted_humidity_pct"], actual_humidity,
    ]
    labels = ["原历史 MLP", "持续性", "ECMWF 原始", "改进预测", "实测"]
    colors = [COLORS["original"], COLORS["persistence"], COLORS["raw"],
              COLORS["residual"], COLORS["actual"]]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, title, values in zip(axes, ["气温（°C）", "相对湿度（%）"],
                                 [temp_values, humidity_values]):
        bars = ax.bar(labels, values, color=colors, width=0.68)
        ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=9)
        ax.set_title(title)
        ax.tick_params(axis="x", rotation=18)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylim(11.5, 16.2)
    axes[1].set_ylim(40, 56)
    fig.suptitle("2026-01-15 改进前后预测对照", fontsize=17, weight="bold")
    fig.tight_layout()
    save("10_nwp_target_comparison.png")


def plot_training() -> None:
    history = pd.read_csv(RESULTS / "training_history.csv")
    metrics = pd.read_csv(RESULTS / "experiment_metrics.csv").set_index("model")
    best_epoch = int(history.loc[history["validation_temp_mae"].idxmin(), "epoch"])
    best_mae = history["validation_temp_mae"].min()
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.7))
    axes[0].plot(history["epoch"], history["validation_temp_mae"],
                 color=COLORS["residual"], label="残差 MLP")
    axes[0].scatter(best_epoch, best_mae, color=COLORS["residual"], s=50, zorder=5)
    axes[0].annotate(f"最佳 epoch={best_epoch}", (best_epoch, best_mae), xytext=(8, 8),
                     textcoords="offset points", color=COLORS["residual"])
    for model, label, color in (("ecmwf_raw", "ECMWF 原始", "raw"),
                                ("ecmwf_train_bias", "平均偏差校正", "bias"),
                                ("original_history_mlp", "原历史 MLP", "original")):
        axes[0].axhline(metrics.loc[model].iloc[0], linestyle="--", label=label, color=COLORS[color])
    axes[0].set(xlabel="epoch", ylabel="验证气温 MAE（°C）", title="验证误差")
    axes[0].legend(fontsize=9)
    axes[1].plot(history["epoch"], history["train_mse"], color=COLORS["residual"])
    axes[1].set(xlabel="epoch", ylabel="标准化残差 MSE", title="训练损失")
    axes[1].set_yscale("log")
    fig.suptitle("残差 MLP 训练记录（121 个参数）", fontsize=17, weight="bold")
    fig.tight_layout()
    save("11_nwp_training_curves.png")


def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    plot_flowchart()
    plot_validation()
    plot_target_comparison()
    plot_training()
    for path in sorted(FIGURES.glob("*_nwp_*.png")):
        print(f"已生成: {path} ({path.stat().st_size / 1024:.1f} KiB)")


if __name__ == "__main__":
    main()