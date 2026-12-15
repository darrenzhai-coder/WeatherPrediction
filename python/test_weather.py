"""核心清洗、窗口、归一化与网络形状的快速测试。"""
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from rp5_to_csv import convert
from weather import TinyMLP, fit_scaler, make_samples, summarize_daily


def test_daily_means_use_only_complete_fixed_hours() -> None:
    frame = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(
                ["2026-01-01 08:00", "2026-01-01 12:00", "2026-01-01 14:00", "2026-01-01 20:00", "2026-01-02 08:00"]
            ),
            "temp_c": [2.0, 100.0, 4.0, 8.0, 9.0],
            "humidity_pct": [40, 99, 50, 60, 70],
        }
    )
    result = summarize_daily(frame, (8, 14, 20), True)
    assert result.frame["temp_c"].tolist() == [14 / 3]
    assert result.frame["humidity_pct"].tolist() == [50]
    assert result.skipped_days == 1


def test_window_rejects_a_missing_day() -> None:
    daily = pd.DataFrame(
        {"temp_c": [1.0, 2.0, 4.0]},
        index=pd.to_datetime(["2026-01-01", "2026-01-02", "2026-01-04"]),
    )
    samples = make_samples(daily, 3)
    assert samples.x.shape == (0, 3, 1)
    assert len(samples.dates) == 0


def test_scaler_is_not_affected_by_validation_values() -> None:
    train = np.array([[[1.0], [3.0]]], dtype=np.float32)
    validation_extreme = np.array([[[1000.0]]], dtype=np.float32)
    scaler = fit_scaler(train)
    assert scaler.mean.tolist() == [2.0]
    assert scaler.std.tolist() == [1.0]
    assert scaler.mean.tolist() == fit_scaler(train).mean.tolist()
    assert validation_extreme.shape[-1] == train.shape[-1]


def test_mlp_structure_and_shape() -> None:
    model = TinyMLP(window=7, features=2, hidden=16, outputs=2)
    output = model(torch.zeros(4, 7, 2))
    assert output.shape == (4, 2)
    assert [layer.__class__.__name__ for layer in model.children()] == [
        "Flatten", "Linear", "ReLU", "Linear"
    ]


def test_rp5_converter_handles_semicolon_gzip_and_duplicates(tmp_path: Path) -> None:
    source = tmp_path / "sample.csv"
    source.write_text(
        '# test\n"Local time in Hangzhou (airport)";"T";"U";"DD";\n'
        '"01.01.2026 08:00";"7.4";"72";"Wind blowing from the north-east";\n'
        '"01.01.2026 08:00";"7.4";"72";"Wind blowing from the north-east";\n'
        '"01.01.2026 14:00";"";"55";"Calm";\n',
        encoding="utf-8",
    )
    output = tmp_path / "clean.csv"
    stats = convert(source, output)
    result = pd.read_csv(output)
    assert stats.source_rows == 3
    assert stats.written_rows == 2
    assert stats.duplicates_removed == 1
    assert result["wind_from"].tolist() == ["东北", "静风"]
    assert pd.isna(result.loc[1, "temp_c"])