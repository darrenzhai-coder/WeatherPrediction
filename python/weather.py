"""使用固定时刻日均值、滑动窗口和轻量 PyTorch MLP 回测杭州天气。"""
from __future__ import annotations

import argparse
import copy
import json
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

TRAIN_END = np.datetime64("2025-11-01")
VALIDATION_END = np.datetime64("2026-01-14")
TARGET_DATE = pd.Timestamp("2026-01-15")


@dataclass(frozen=True)
class RunConfig:
    window: int = 7
    hidden: int = 16
    max_epochs: int = 300
    patience: int = 50
    learning_rate: float = 0.01
    seed: int = 42


@dataclass(frozen=True)
class DailyData:
    frame: pd.DataFrame
    source_rows: int
    skipped_days: int


@dataclass(frozen=True)
class Dataset:
    x: np.ndarray
    y: np.ndarray
    dates: np.ndarray
    baseline: np.ndarray


@dataclass(frozen=True)
class Scaler:
    mean: np.ndarray
    std: np.ndarray

    def transform(self, values: np.ndarray) -> np.ndarray:
        return (values - self.mean) / self.std

    def inverse(self, values: np.ndarray) -> np.ndarray:
        return values * self.std + self.mean


@dataclass(frozen=True)
class TrainResult:
    model: nn.Module
    x_scaler: Scaler
    y_scaler: Scaler
    history: pd.DataFrame
    best_epoch: int
    best_validation_temp_mae: float


class TinyMLP(nn.Module):
    """题目要求的 Flatten → Linear → ReLU → Linear。"""

    def __init__(self, window: int, features: int, hidden: int, outputs: int) -> None:
        super().__init__()
        self.flatten = nn.Flatten()
        self.linear1 = nn.Linear(window * features, hidden)
        self.relu = nn.ReLU()
        self.linear2 = nn.Linear(hidden, outputs)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.linear2(self.relu(self.linear1(self.flatten(values))))


def fit_scaler(values: np.ndarray) -> Scaler:
    flattened = values.reshape(-1, values.shape[-1])
    return Scaler(flattened.mean(axis=0), np.maximum(flattened.std(axis=0), 1e-6))


def summarize_daily(frame: pd.DataFrame, hours: tuple[int, ...], humidity: bool) -> DailyData:
    required_columns = ["temp_c"] + (["humidity_pct"] if humidity else [])
    data = frame.copy()
    data["timestamp"] = pd.to_datetime(data["timestamp"])
    data = data[data["timestamp"].dt.hour.isin(hours)].copy()
    data["date"] = data["timestamp"].dt.normalize()
    records = []
    skipped = 0
    for date, group in data.groupby("date", sort=True):
        observed_hours = set(group["timestamp"].dt.hour)
        if len(group) != len(hours) or observed_hours != set(hours):
            skipped += 1
            continue
        values = group[required_columns].apply(pd.to_numeric, errors="coerce")
        if values.isna().any().any():
            skipped += 1
            continue
        record = {"date": date}
        for column in required_columns:
            record[column] = float(values[column].mean())
        records.append(record)
    if not records:
        raise ValueError("没有满足固定采样时刻且无缺测的完整日期")
    daily = pd.DataFrame(records).set_index("date").sort_index()
    return DailyData(daily, len(frame), skipped)


def make_samples(daily: pd.DataFrame, window: int) -> Dataset:
    values = daily.to_numpy(dtype=np.float32)
    dates = daily.index
    xs, ys, labels, baselines = [], [], [], []
    for index in range(window, len(daily)):
        expected = pd.date_range(dates[index] - pd.Timedelta(days=window), periods=window, freq="D")
        if not dates[index - window : index].equals(expected):
            continue
        xs.append(values[index - window : index])
        ys.append(values[index])
        labels.append(dates[index])
        baselines.append(values[index - 1])
    features = daily.shape[1]
    return Dataset(
        np.asarray(xs, dtype=np.float32).reshape(-1, window, features),
        np.asarray(ys, dtype=np.float32).reshape(-1, features),
        np.asarray(labels, dtype="datetime64[ns]"),
        np.asarray(baselines, dtype=np.float32).reshape(-1, features),
    )


def predict(result: TrainResult, values: np.ndarray) -> np.ndarray:
    scaled = result.x_scaler.transform(values).astype(np.float32)
    with torch.no_grad():
        output = result.model(torch.from_numpy(scaled)).numpy()
    return result.y_scaler.inverse(output)


def validation_mae(result: TrainResult, validation: Dataset) -> tuple[float, float | None]:
    predicted = predict(result, validation.x)
    temp_mae = float(np.mean(np.abs(predicted[:, 0] - validation.y[:, 0])))
    humidity_mae = None
    if validation.y.shape[1] > 1:
        humidity_mae = float(np.mean(np.abs(predicted[:, 1] - validation.y[:, 1])))
    return temp_mae, humidity_mae


def train_model(
    train: Dataset, validation: Dataset | None, config: RunConfig, epochs: int | None = None
) -> TrainResult:
    if not len(train.x):
        raise ValueError("训练集为空")
    torch.manual_seed(config.seed)
    torch.set_num_threads(1)
    x_scaler = fit_scaler(train.x)
    y_scaler = fit_scaler(train.y)
    train_x = torch.from_numpy(x_scaler.transform(train.x).astype(np.float32))
    train_y = torch.from_numpy(y_scaler.transform(train.y).astype(np.float32))
    model = TinyMLP(config.window, train.x.shape[2], config.hidden, train.y.shape[1])
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    loss_function = nn.MSELoss()
    total_epochs = epochs or config.max_epochs
    records = []
    best_score = float("inf")
    best_epoch = total_epochs
    best_state = None
    stale_epochs = 0
    for epoch in range(1, total_epochs + 1):
        model.train()
        optimizer.zero_grad()
        loss = loss_function(model(train_x), train_y)
        loss.backward()
        optimizer.step()
        record = {"epoch": epoch, "train_mse": float(loss.detach())}
        if validation is not None and len(validation.x):
            model.eval()
            temp_mae, humidity_mae = validation_mae(
                TrainResult(model, x_scaler, y_scaler, pd.DataFrame(), epoch, 0.0), validation
            )
            record.update({"validation_temp_mae": temp_mae, "validation_humidity_mae": humidity_mae})
            if temp_mae < best_score - 1e-6:
                best_score = temp_mae
                best_epoch = epoch
                best_state = copy.deepcopy(model.state_dict())
                stale_epochs = 0
            else:
                stale_epochs += 1
        records.append(record)
        if validation is not None and stale_epochs >= config.patience:
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return TrainResult(model, x_scaler, y_scaler, pd.DataFrame(records), best_epoch, best_score)


def target_input(daily: pd.DataFrame, target: pd.Timestamp, window: int) -> tuple[np.ndarray, np.ndarray]:
    expected = pd.date_range(target - pd.Timedelta(days=window), periods=window, freq="D")
    history = daily.reindex(expected)
    if history.isna().any().any():
        raise ValueError(f"目标日前连续 {window} 天存在缺测，无法构造盲测输入")
    return (
        history.to_numpy(dtype=np.float32)[None, :, :],
        daily.loc[target - pd.Timedelta(days=1)].to_numpy(dtype=np.float32),
    )


def validation_frame(result: TrainResult, validation: Dataset) -> pd.DataFrame:
    predicted = predict(result, validation.x)
    frame = pd.DataFrame({"date": validation.dates})
    names = ["temp_c"] + (["humidity_pct"] if validation.y.shape[1] > 1 else [])
    for index, name in enumerate(names):
        frame[f"actual_{name}"] = validation.y[:, index]
        frame[f"predicted_{name}"] = predicted[:, index]
        frame[f"persistence_{name}"] = validation.baseline[:, index]
    return frame


def evaluate_actual(actual_path: Path, output_path: Path) -> None:
    forecast = pd.read_csv(output_path)
    if len(forecast) != 1:
        raise ValueError("forecast.csv 必须且只能包含一个目标日预测")
    row = forecast.iloc[0]
    hours = tuple(int(value) for value in str(row["sample_hours"]).split(","))
    humidity = pd.notna(row.get("predicted_humidity_pct"))
    actual = summarize_daily(pd.read_csv(actual_path), hours, humidity)
    date = pd.Timestamp(row["timestamp"]).normalize()
    if date not in actual.frame.index:
        raise ValueError(f"目标日 {date.date()} 缺少固定时刻观测，不能核验")
    observed = actual.frame.loc[date]
    evaluation = {
        "timestamp": row["timestamp"],
        "predicted_temp_c": row["predicted_temp_c"],
        "actual_temp_c": observed["temp_c"],
        "model_abs_error_c": abs(row["predicted_temp_c"] - observed["temp_c"]),
        "persistence_temp_c": row["persistence_temp_c"],
        "persistence_abs_error_c": abs(row["persistence_temp_c"] - observed["temp_c"]),
        "predicted_humidity_pct": row.get("predicted_humidity_pct"),
        "actual_humidity_pct": observed.get("humidity_pct"),
    }
    if humidity:
        evaluation["model_abs_error_humidity_pct"] = abs(
            row["predicted_humidity_pct"] - observed["humidity_pct"]
        )
        evaluation["persistence_abs_error_humidity_pct"] = abs(
            row["persistence_humidity_pct"] - observed["humidity_pct"]
        )
    evaluation_path = output_path.parent / "evaluation.csv"
    pd.DataFrame([evaluation]).to_csv(evaluation_path, index=False, float_format="%.6f")
    print("目标日盲测核验（此时才读取 actual）：")
    print(pd.DataFrame([evaluation]).to_string(index=False))
    print(f"核验文件: {evaluation_path}")


def run_experiment(args: argparse.Namespace) -> None:
    hours = tuple(int(value) for value in args.hours.split(","))
    history = pd.read_csv(args.history)
    daily_data = summarize_daily(history, hours, args.humidity)
    output = args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    windows = (args.window,) if args.window else (7, 14)
    candidates = []
    trained = {}
    for window in windows:
        config = RunConfig(window=window, hidden=args.hidden, max_epochs=args.epochs)
        samples = make_samples(daily_data.frame, window)
        train_mask = samples.dates < TRAIN_END
        validation_mask = (samples.dates >= TRAIN_END) & (samples.dates <= VALIDATION_END)
        train = Dataset(
            samples.x[train_mask], samples.y[train_mask],
            samples.dates[train_mask], samples.baseline[train_mask]
        )
        validation = Dataset(
            samples.x[validation_mask], samples.y[validation_mask],
            samples.dates[validation_mask], samples.baseline[validation_mask]
        )
        result = train_model(train, validation, config)
        temp_mae, humidity_mae = validation_mae(result, validation)
        persistence = np.abs(validation.baseline - validation.y).mean(axis=0)
        candidates.append(
            {
                "window": window,
                "train_samples": len(train.x),
                "validation_samples": len(validation.x),
                "best_epoch": result.best_epoch,
                "validation_temp_mae": temp_mae,
                "validation_persistence_temp_mae": float(persistence[0]),
                "validation_humidity_mae": humidity_mae,
                "validation_persistence_humidity_mae": float(persistence[1]) if len(persistence) > 1 else None,
            }
        )
        trained[window] = (result, validation, samples)
        print(f"窗口 {window} 天: {candidates[-1]}")

    selected_window = min(candidates, key=lambda item: (item["validation_temp_mae"], item["window"]))["window"]
    selected_result, selected_validation, all_samples = trained[selected_window]
    config = replace(RunConfig(), window=selected_window, hidden=args.hidden, max_epochs=args.epochs)
    final_result = train_model(all_samples, None, config, epochs=selected_result.best_epoch)
    features, baseline = target_input(daily_data.frame, TARGET_DATE, selected_window)
    prediction = predict(final_result, features)[0]
    forecast = {
        "timestamp": TARGET_DATE.strftime("%Y-%m-%d %H:%M:%S"),
        "predicted_temp_c": float(prediction[0]),
        "persistence_temp_c": float(baseline[0]),
        "predicted_humidity_pct": float(prediction[1]) if len(prediction) > 1 else None,
        "persistence_humidity_pct": float(baseline[1]) if len(baseline) > 1 else None,
        "window_days": selected_window,
        "sample_hours": args.hours,
        "model": "Flatten-Linear-ReLU-Linear",
        "history_through": "2026-01-14 23:59:59",
    }
    pd.DataFrame([forecast]).to_csv(output, index=False, float_format="%.6f")
    validation_path = args.validation_output or output.parent / "validation.csv"
    validation_frame(selected_result, selected_validation).to_csv(validation_path, index=False, float_format="%.6f")
    pd.DataFrame(candidates).to_csv(output.parent / "experiment_metrics.csv", index=False, float_format="%.6f")
    histories = []
    for window, (result, _, _) in trained.items():
        part = result.history.copy()
        part["window"] = window
        histories.append(part)
    pd.concat(histories, ignore_index=True).to_csv(output.parent / "training_history.csv", index=False)
    metadata = {
        "station": "58457", "timezone": "UTC+8", "sample_hours": hours,
        "daily_rule": "三个固定本地时刻分别求气温/湿度算术平均；缺任一时刻或数值则整日跳过",
        "train_labels": "label_date < 2025-11-01", "validation_labels": "2025-11-01..2026-01-14",
        "selected_window": selected_window, "hidden": args.hidden, "seed": 42,
        "eligible_days": len(daily_data.frame), "skipped_days": daily_data.skipped_days,
        "final_refit": "选定窗口后，用截至 2026-01-14 的全部标签及选定最佳轮数重训；未读取目标日",
        "torch_version": torch.__version__, "forecast_created_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    (output.parent / "run_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"选定窗口: {selected_window} 天；目标日预测已保存: {output}")
    print(pd.DataFrame([forecast]).to_string(index=False))
    print("预测已落盘；此后才允许转换并读取 rp5-target.csv.gz。")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("history", nargs="?", type=Path)
    parser.add_argument("--hours", default="8,14,20")
    parser.add_argument("--output", type=Path, default=Path("forecast.csv"))
    parser.add_argument("--validation-output", type=Path)
    parser.add_argument("--actual", type=Path)
    parser.add_argument("--humidity", action="store_true")
    parser.add_argument("--window", type=int, choices=(7, 14))
    parser.add_argument("--hidden", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=300)
    args = parser.parse_args()
    if args.actual:
        evaluate_actual(args.actual, args.output)
    elif args.history:
        run_experiment(args)
    else:
        parser.error("训练模式需要 history；核验模式需要 --actual 和 --output")


if __name__ == "__main__":
    main()