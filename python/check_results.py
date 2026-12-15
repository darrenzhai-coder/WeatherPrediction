"""对最终交付做独立一致性检查，不修改预测或实测文件。"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    forecast = pd.read_csv(ROOT / "results/forecast.csv").iloc[0]
    actual = pd.read_csv(ROOT / "data/actual.csv", parse_dates=["timestamp"])
    evaluation = pd.read_csv(ROOT / "results/evaluation.csv").iloc[0]
    metrics = pd.read_csv(ROOT / "results/experiment_metrics.csv")
    validation = pd.read_csv(ROOT / "results/validation.csv", parse_dates=["date"])

    assert forecast["history_through"] == "2026-01-14 23:59:59"
    assert forecast["window_days"] == 7
    assert len(validation) == 75
    assert validation["date"].min() == pd.Timestamp("2025-11-01")
    assert validation["date"].max() == pd.Timestamp("2026-01-14")
    assert metrics.loc[metrics["validation_temp_mae"].idxmin(), "window"] == 7

    fixed = actual[actual["timestamp"].dt.hour.isin([8, 14, 20])]
    expected_temp = fixed["temp_c"].mean()
    expected_humidity = fixed["humidity_pct"].mean()
    assert abs(expected_temp - evaluation["actual_temp_c"]) < 1e-6
    assert abs(expected_humidity - evaluation["actual_humidity_pct"]) < 1e-6
    assert abs(evaluation["model_abs_error_c"] - abs(
        forecast["predicted_temp_c"] - expected_temp)) < 1e-6
    for number in range(1, 8):
        matches = list((ROOT / "output/figures").glob(f"{number:02d}_*.png"))
        assert len(matches) == 1 and matches[0].stat().st_size > 10_000
    print("交付一致性检查通过：预测冻结、75 日验证、固定时刻汇总、误差计算和 7 幅图件均一致。")
    print(f"最终盲测：预测 {forecast['predicted_temp_c']:.3f}°C，实测 {expected_temp:.3f}°C，"
          f"绝对误差 {evaluation['model_abs_error_c']:.3f}°C。")

    nwp_forecast = pd.read_csv(ROOT / "results/nwp/forecast.csv").iloc[0]
    nwp_evaluation = pd.read_csv(ROOT / "results/nwp/evaluation.csv").iloc[0]
    nwp_metrics = pd.read_csv(ROOT / "results/nwp/experiment_metrics.csv")
    nwp_validation = pd.read_csv(ROOT / "results/nwp/validation.csv", parse_dates=["date"])
    nwp_data = pd.read_csv(ROOT / "data/nwp_ecmwf_single_run00.csv")
    assert forecast["predicted_temp_c"] == 13.117243
    assert nwp_forecast["model"] == "ecmwf_residual_mlp"
    assert nwp_forecast["humidity_model"] == "ecmwf_train_bias"
    assert nwp_forecast["history_through"] == "2026-01-14 23:59:59"
    assert len(nwp_validation) == 75
    assert nwp_metrics.loc[nwp_metrics["validation_temp_mae"].idxmin(), "model"] == "ecmwf_residual_mlp"
    assert abs(nwp_evaluation["model_abs_error_c"] - abs(
        nwp_forecast["predicted_temp_c"] - expected_temp)) < 1e-6
    assert len(nwp_data) == 2280
    assert (nwp_data.groupby("target_date").size() == 6).sum() == 380
    target_rows = nwp_data[(nwp_data["target_date"] == "2026-01-15") &
                           (nwp_data["role"] == "target_day")].sort_values("hour_local")
    assert target_rows["lead_hours"].tolist() == [24, 30, 36]
    for number in range(8, 12):
        matches = list((ROOT / "output/figures").glob(f"{number:02d}_*.png"))
        assert len(matches) == 1 and matches[0].stat().st_size > 10_000
    print(f"NWP 改进检查通过：380 次运行、75 日验证、24/30/36 小时提前期和 4 幅图件均一致。")
    print(f"改进回测：预测 {nwp_forecast['predicted_temp_c']:.3f}°C，"
          f"绝对误差 {nwp_evaluation['model_abs_error_c']:.3f}°C；原盲测文件未改变。")


if __name__ == "__main__":
    main()