"""NWP 特征、提前期与残差网络测试。"""
import numpy as np
import pandas as pd
import torch

from weather_nwp import ResidualMLP, arrays, build_feature_frame, build_feature_row


def feature_inputs() -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    for role, day, leads in (("run_day", "2026-01-14", [0, 6, 12]),
                             ("target_day", "2026-01-15", [24, 30, 36])):
        for hour, lead in zip([8, 14, 20], leads):
            rows.append({
                "target_date": "2026-01-15", "role": role, "hour_local": hour,
                "lead_hours": lead, "temp_c": float(hour) if role == "target_day" else 10.0,
                "humidity_pct": 50.0, "pressure_hpa": 1000.0,
                "cloud_pct": 20.0, "wind_kmh": 5.0,
            })
    daily = pd.DataFrame({
        "temp_c": [10.0, 14.0], "humidity_pct": [45.0, 50.0],
    }, index=pd.to_datetime(["2026-01-14", "2026-01-15"]))
    return pd.DataFrame(rows), daily


def test_feature_row_uses_previous_observation_and_fixed_leads() -> None:
    nwp, daily = feature_inputs()
    row = build_feature_row(pd.Timestamp("2026-01-15"), nwp, daily)
    assert row is not None
    assert row.nwp_temp == 14.0
    assert row.previous_obs_temp == 10.0
    assert row.previous_obs_minus_run == 0.0
    assert row.actual_temp == 14.0
    assert row.values().shape == (13,)
    assert np.isfinite(row.values()).all()


def test_feature_frame_converts_to_finite_training_arrays() -> None:
    nwp, daily = feature_inputs()
    frame = build_feature_frame(nwp, daily)
    x, y = arrays(frame)
    assert x.shape == (1, 13)
    assert y.shape == (1, 1)
    assert y.item() == 0.0
    assert np.isfinite(x).all()


def test_residual_mlp_is_small_and_has_one_output() -> None:
    model = ResidualMLP()
    assert model(torch.zeros(5, 13)).shape == (5, 1)
    assert sum(parameter.numel() for parameter in model.parameters()) == 121