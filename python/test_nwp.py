"""单次运行预报提取与提前期计算测试。"""
from datetime import date

from download_nwp_single_runs import extract_rows


def sample_payload() -> dict:
    times = []
    values = {name: [] for name in (
        "temperature_2m", "relative_humidity_2m", "pressure_msl", "cloud_cover", "wind_speed_10m"
    )}
    for day in ("2026-01-14", "2026-01-15"):
        for hour in range(24):
            times.append(f"{day}T{hour:02d}:00")
            for name in values:
                values[name].append(float(hour))
    return {"hourly": {"time": times, **values}}


def test_extracts_run_day_and_next_day_at_fixed_hours() -> None:
    rows = extract_rows(date(2026, 1, 15), sample_payload())
    assert len(rows) == 6
    target = [row for row in rows if row.role == "target_day"]
    assert [row.hour_local for row in target] == [8, 14, 20]
    assert [row.lead_hours for row in target] == [24, 30, 36]
    assert [row.temp_c for row in target] == [8.0, 14.0, 20.0]
    run_day = [row for row in rows if row.role == "run_day"]
    assert [row.lead_hours for row in run_day] == [0, 6, 12]
    assert all(row.run_utc == "2026-01-14T00:00" for row in rows)