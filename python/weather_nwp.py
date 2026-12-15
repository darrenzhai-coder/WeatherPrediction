"""用 ECMWF 00 UTC 历史预报和轻量残差 MLP 改进日均天气回测。"""
from __future__ import annotations

import argparse
import copy
import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from weather import summarize_daily

ROOT = Path(__file__).resolve().parents[1]
TRAIN_END = pd.Timestamp("2025-11-01")
VALIDATION_END = pd.Timestamp("2026-01-14")
TARGET_DATE = pd.Timestamp("2026-01-15")


@dataclass(frozen=True)
class FeatureRow:
    date: pd.Timestamp
    nwp_temp: float
    temp_14_minus_08: float
    temp_20_minus_14: float
    nwp_humidity: float
    nwp_pressure: float
    nwp_cloud: float
    nwp_wind: float
    previous_obs_temp: float
    previous_obs_humidity: float
    run_day_temp: float
    previous_obs_minus_run: float
    doy_sin: float
    doy_cos: float
    actual_temp: float
    actual_humidity: float
    persistence_temp: float
    persistence_humidity: float

    def values(self) -> np.ndarray:
        return np.array([
            self.nwp_temp, self.temp_14_minus_08, self.temp_20_minus_14,
            self.nwp_humidity, self.nwp_pressure, self.nwp_cloud, self.nwp_wind,
            self.previous_obs_temp, self.previous_obs_humidity, self.run_day_temp,
            self.previous_obs_minus_run, self.doy_sin, self.doy_cos,
        ], dtype=np.float32)


@dataclass(frozen=True)
class ArrayScaler:
    mean: np.ndarray
    std: np.ndarray

    def transform(self, values: np.ndarray) -> np.ndarray:
        return (values - self.mean) / self.std

    def inverse(self, values: np.ndarray) -> np.ndarray:
        return values * self.std + self.mean


@dataclass(frozen=True)
class ResidualTrainResult:
    model: nn.Module
    x_scaler: ArrayScaler
    y_scaler: ArrayScaler
    history: pd.DataFrame
    best_epoch: int
    best_validation_mae: float


class ResidualMLP(nn.Module):
    def __init__(self, inputs: int = 13, hidden: int = 8) -> None:
        super().__init__()
        self.linear1 = nn.Linear(inputs, hidden)
        self.relu = nn.ReLU()
        self.linear2 = nn.Linear(hidden, 1)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.linear2(self.relu(self.linear1(values)))


def fit_array_scaler(values: np.ndarray) -> ArrayScaler:
    return ArrayScaler(values.mean(axis=0), np.maximum(values.std(axis=0), 1e-6))


def build_feature_row(
    target_date: pd.Timestamp, group: pd.DataFrame, daily: pd.DataFrame
) -> FeatureRow | None:
    previous_date = target_date - pd.Timedelta(days=1)
    if previous_date not in daily.index:
        return None
    target = group[group["role"] == "target_day"].sort_values("hour_local")
    run_day = group[group["role"] == "run_day"].sort_values("hour_local")
    if len(target) != 3 or len(run_day) != 3:
        return None
    if target["lead_hours"].tolist() != [24, 30, 36]:
        raise ValueError(f"{target_date.date()} 的目标预报提前期不是 24/30/36 小时")
    if run_day["lead_hours"].tolist() != [0, 6, 12]:
        raise ValueError(f"{target_date.date()} 的起报日提前期不正确")
    previous = daily.loc[previous_date]
    angle = 2 * np.pi * target_date.dayofyear / 365.25
    actual = daily.loc[target_date] if target_date in daily.index else None
    nwp_temp = float(target["temp_c"].mean())
    run_temp = float(run_day["temp_c"].mean())
    return FeatureRow(
        date=target_date,
        nwp_temp=nwp_temp,
        temp_14_minus_08=float(target.iloc[1]["temp_c"] - target.iloc[0]["temp_c"]),
        temp_20_minus_14=float(target.iloc[2]["temp_c"] - target.iloc[1]["temp_c"]),
        nwp_humidity=float(target["humidity_pct"].mean()),
        nwp_pressure=float(target["pressure_hpa"].mean()),
        nwp_cloud=float(target["cloud_pct"].mean()),
        nwp_wind=float(target["wind_kmh"].mean()),
        previous_obs_temp=float(previous["temp_c"]),
        previous_obs_humidity=float(previous["humidity_pct"]),
        run_day_temp=run_temp,
        previous_obs_minus_run=float(previous["temp_c"] - run_temp),
        doy_sin=float(np.sin(angle)),
        doy_cos=float(np.cos(angle)),
        actual_temp=float(actual["temp_c"]) if actual is not None else np.nan,
        actual_humidity=float(actual["humidity_pct"]) if actual is not None else np.nan,
        persistence_temp=float(previous["temp_c"]),
        persistence_humidity=float(previous["humidity_pct"]),
    )


def build_feature_frame(nwp: pd.DataFrame, daily: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for date_text, group in nwp.groupby("target_date", sort=True):
        row = build_feature_row(pd.Timestamp(date_text), group, daily)
        if row is not None:
            rows.append(row)
    if not rows:
        raise ValueError("没有可用于建模的完整 NWP/观测样本")
    return pd.DataFrame([asdict(row) for row in rows]).set_index("date").sort_index()


def arrays(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    feature_names = [
        "nwp_temp", "temp_14_minus_08", "temp_20_minus_14", "nwp_humidity",
        "nwp_pressure", "nwp_cloud", "nwp_wind", "previous_obs_temp",
        "previous_obs_humidity", "run_day_temp", "previous_obs_minus_run",
        "doy_sin", "doy_cos",
    ]
    x = frame[feature_names].to_numpy(dtype=np.float32)
    y = (frame["actual_temp"].to_numpy() - frame["nwp_temp"].to_numpy()).reshape(-1, 1).astype(np.float32)
    return x, y


def predict_residual(result: ResidualTrainResult, values: np.ndarray) -> np.ndarray:
    with torch.no_grad():
        scaled = result.x_scaler.transform(values).astype(np.float32)
        residual = result.model(torch.from_numpy(scaled)).numpy()
    return result.y_scaler.inverse(residual).ravel()


def train_residual(
    train: pd.DataFrame, validation: pd.DataFrame | None, epochs: int | None = None
) -> ResidualTrainResult:
    train_x, train_y = arrays(train)
    torch.manual_seed(42)
    torch.set_num_threads(1)
    x_scaler = fit_array_scaler(train_x)
    y_scaler = fit_array_scaler(train_y)
    tensor_x = torch.from_numpy(x_scaler.transform(train_x).astype(np.float32))
    tensor_y = torch.from_numpy(y_scaler.transform(train_y).astype(np.float32))
    model = ResidualMLP(inputs=train_x.shape[1])
    optimizer = torch.optim.Adam(model.parameters(), lr=0.005)
    loss_function = nn.MSELoss()
    validation_x = arrays(validation)[0] if validation is not None else None
    total_epochs = epochs or 500
    best_score = float("inf")
    best_epoch = total_epochs
    best_state = None
    stale = 0
    records = []
    for epoch in range(1, total_epochs + 1):
        model.train()
        optimizer.zero_grad()
        loss = loss_function(model(tensor_x), tensor_y)
        loss.backward()
        optimizer.step()
        record = {"epoch": epoch, "train_mse": float(loss.detach())}
        if validation is not None:
            model.eval()
            residual = predict_residual(
                ResidualTrainResult(model, x_scaler, y_scaler, pd.DataFrame(), epoch, 0.0),
                validation_x,
            )
            predicted = validation["nwp_temp"].to_numpy() + residual
            score = float(np.mean(np.abs(predicted - validation["actual_temp"].to_numpy())))
            record["validation_temp_mae"] = score
            if score < best_score - 1e-6:
                best_score = score
                best_epoch = epoch
                best_state = copy.deepcopy(model.state_dict())
                stale = 0
            else:
                stale += 1
        records.append(record)
        if validation is not None and stale >= 60:
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return ResidualTrainResult(model, x_scaler, y_scaler, pd.DataFrame(records), best_epoch, best_score)


def mae(predicted: np.ndarray, actual: np.ndarray) -> float:
    return float(np.mean(np.abs(predicted - actual)))


def run(args: argparse.Namespace) -> None:
    history = pd.read_csv(args.history)
    daily = summarize_daily(history, (8, 14, 20), True).frame
    nwp = pd.read_csv(args.nwp)
    features = build_feature_frame(nwp, daily)
    if TARGET_DATE not in features.index:
        raise ValueError("缺少目标日 NWP 特征")
    labelled = features[features["actual_temp"].notna()]
    train = labelled[labelled.index < TRAIN_END]
    validation = labelled[(labelled.index >= TRAIN_END) & (labelled.index <= VALIDATION_END)]
    target = features.loc[[TARGET_DATE]]
    if len(validation) != 75:
        raise ValueError(f"验证样本应为 75，实际为 {len(validation)}")

    result = train_residual(train, validation)
    val_mlp = validation["nwp_temp"].to_numpy() + predict_residual(result, arrays(validation)[0])
    val_raw = validation["nwp_temp"].to_numpy()
    temp_bias = float((train["actual_temp"] - train["nwp_temp"]).mean())
    val_bias = val_raw + temp_bias
    original_validation = pd.read_csv(ROOT / "results/validation.csv", parse_dates=["date"]).set_index("date")
    original_validation = original_validation.loc[validation.index]
    val_original = original_validation["predicted_temp_c"].to_numpy()
    actual_temp = validation["actual_temp"].to_numpy()
    val_predictions = {
        "ecmwf_raw": val_raw,
        "ecmwf_train_bias": val_bias,
        "ecmwf_residual_mlp": val_mlp,
        "original_history_mlp": val_original,
    }
    metrics = []
    for name, predicted in val_predictions.items():
        metrics.append({"model": name, "validation_temp_mae": mae(predicted, actual_temp)})
    metrics.append({
        "model": "persistence",
        "validation_temp_mae": mae(validation["persistence_temp"].to_numpy(), actual_temp),
    })
    selected = min(metrics, key=lambda item: item["validation_temp_mae"])["model"]

    if selected == "ecmwf_residual_mlp":
        final = train_residual(labelled, None, epochs=result.best_epoch)
        target_temp = float(target["nwp_temp"].iloc[0] + predict_residual(final, arrays(target)[0])[0])
    elif selected == "ecmwf_train_bias":
        final_bias = float((labelled["actual_temp"] - labelled["nwp_temp"]).mean())
        target_temp = float(target["nwp_temp"].iloc[0] + final_bias)
    elif selected == "ecmwf_raw":
        target_temp = float(target["nwp_temp"].iloc[0])
    elif selected == "persistence":
        target_temp = float(target["persistence_temp"].iloc[0])
    else:
        target_temp = float(pd.read_csv(ROOT / "results/forecast.csv")["predicted_temp_c"].iloc[0])

    humidity_raw = validation["nwp_humidity"].to_numpy()
    humidity_bias = float((train["actual_humidity"] - train["nwp_humidity"]).mean())
    humidity_actual = validation["actual_humidity"].to_numpy()
    humidity_metrics = {
        "ecmwf_raw": mae(humidity_raw, humidity_actual),
        "ecmwf_train_bias": mae(humidity_raw + humidity_bias, humidity_actual),
        "original_history_mlp": mae(original_validation["predicted_humidity_pct"].to_numpy(), humidity_actual),
    }
    humidity_selected = min(humidity_metrics, key=humidity_metrics.get)
    if humidity_selected == "ecmwf_train_bias":
        final_humidity_bias = float((labelled["actual_humidity"] - labelled["nwp_humidity"]).mean())
        target_humidity = float(target["nwp_humidity"].iloc[0] + final_humidity_bias)
    elif humidity_selected == "ecmwf_raw":
        target_humidity = float(target["nwp_humidity"].iloc[0])
    else:
        target_humidity = float(pd.read_csv(ROOT / "results/forecast.csv")["predicted_humidity_pct"].iloc[0])

    output = args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    forecast = {
        "timestamp": TARGET_DATE.strftime("%Y-%m-%d %H:%M:%S"),
        "predicted_temp_c": target_temp,
        "persistence_temp_c": float(target["persistence_temp"].iloc[0]),
        "predicted_humidity_pct": target_humidity,
        "persistence_humidity_pct": float(target["persistence_humidity"].iloc[0]),
        "nwp_temp_c": float(target["nwp_temp"].iloc[0]),
        "nwp_humidity_pct": float(target["nwp_humidity"].iloc[0]),
        "sample_hours": "8,14,20",
        "model": selected,
        "humidity_model": humidity_selected,
        "history_through": "2026-01-14 23:59:59",
    }
    pd.DataFrame([forecast]).to_csv(output, index=False, float_format="%.6f")
    validation_output = pd.DataFrame({
        "date": validation.index,
        "actual_temp_c": actual_temp,
        "ecmwf_raw_temp_c": val_raw,
        "ecmwf_bias_temp_c": val_bias,
        "ecmwf_residual_mlp_temp_c": val_mlp,
        "original_mlp_temp_c": val_original,
        "persistence_temp_c": validation["persistence_temp"].to_numpy(),
        "actual_humidity_pct": humidity_actual,
        "ecmwf_raw_humidity_pct": humidity_raw,
        "ecmwf_bias_humidity_pct": humidity_raw + humidity_bias,
    })
    validation_output.to_csv(output.parent / "validation.csv", index=False, float_format="%.6f")
    metrics_frame = pd.DataFrame(metrics)
    metrics_frame.to_csv(output.parent / "experiment_metrics.csv", index=False, float_format="%.6f")
    pd.DataFrame([{"model": key, "validation_humidity_mae": value}
                  for key, value in humidity_metrics.items()]).to_csv(
        output.parent / "humidity_metrics.csv", index=False, float_format="%.6f"
    )
    result.history.to_csv(output.parent / "training_history.csv", index=False)
    metadata = {
        "forecast_created_at_utc": datetime.now(timezone.utc).isoformat(),
        "selected_temp_model": selected,
        "selected_humidity_model": humidity_selected,
        "residual_mlp_best_epoch": result.best_epoch,
        "train_samples": len(train), "validation_samples": len(validation),
        "nwp_run": "ECMWF IFS HRES 00 UTC; target leads 24/30/36 hours",
        "selection_rule": "仅按 2025-11-01..2026-01-14 验证 MAE；未读取 data/actual.csv",
        "original_blind_note": "原 RP5-only 盲测保持不变；本实验为目标日已揭示后的外部预报改进回测",
        "torch_version": torch.__version__,
    }
    (output.parent / "run_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(metrics_frame.to_string(index=False))
    print("湿度验证:", humidity_metrics)
    print(f"气温选择: {selected}；湿度选择: {humidity_selected}")
    print(pd.DataFrame([forecast]).to_string(index=False))
    print(f"改进预测已保存: {output}；尚未在本流程读取目标日实测")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, default=ROOT / "data/history.csv")
    parser.add_argument("--nwp", type=Path, default=ROOT / "data/nwp_ecmwf_single_run00.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "results/nwp/forecast.csv")
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()