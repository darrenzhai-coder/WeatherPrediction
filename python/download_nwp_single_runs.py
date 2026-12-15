"""下载 ECMWF IFS 每天 00 UTC 单次运行的历史预报，供无泄漏回测使用。"""
from __future__ import annotations

import argparse
import hashlib
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import requests
import urllib3

API_URL = "https://single-runs-api.open-meteo.com/v1/forecast"
DOC_URL = "https://open-meteo.com/en/docs/single-runs-api"
ROOT = Path(__file__).resolve().parents[1]
THREAD_LOCAL = threading.local()


@dataclass(frozen=True)
class NwpRow:
    target_date: str
    valid_time: str
    role: str
    run_utc: str
    lead_hours: int
    hour_local: int
    temp_c: float
    humidity_pct: float
    pressure_hpa: float
    cloud_pct: float
    wind_kmh: float


@dataclass(frozen=True)
class FetchResult:
    target_date: str
    rows: list[NwpRow]
    response: dict


@dataclass(frozen=True)
class Failure:
    target_date: str
    error: str


def session() -> requests.Session:
    current = getattr(THREAD_LOCAL, "session", None)
    if current is None:
        current = requests.Session()
        current.headers["User-Agent"] = "hangzhou-weather-coursework/1.0"
        current.verify = False
        urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
        THREAD_LOCAL.session = current
    return current


def request_run(run_date: date) -> dict:
    params = {
        "latitude": 30.233333,
        "longitude": 120.433333,
        "run": f"{run_date.isoformat()}T00:00",
        "hourly": "temperature_2m,relative_humidity_2m,pressure_msl,cloud_cover,wind_speed_10m",
        "models": "ecmwf_ifs",
        "timezone": "Asia/Shanghai",
        "forecast_days": 2,
    }
    last_error = ""
    for attempt in range(3):
        try:
            response = session().get(API_URL, params=params, timeout=90)
            if response.status_code == 429 or response.status_code >= 500:
                last_error = f"HTTP {response.status_code}: {response.text[:200]}"
            else:
                response.raise_for_status()
                payload = response.json()
                if "hourly" not in payload:
                    raise ValueError(f"响应缺少 hourly: {str(payload)[:300]}")
                return payload
        except (requests.RequestException, ValueError) as exc:
            last_error = str(exc)
        if attempt < 2:
            time.sleep(2 ** attempt)
    raise RuntimeError(last_error)


def extract_rows(target_date: date, payload: dict) -> list[NwpRow]:
    hourly = payload["hourly"]
    times = hourly["time"]
    index_by_time = {value: index for index, value in enumerate(times)}
    run_date = target_date - timedelta(days=1)
    rows = []
    for role, valid_date in (("run_day", run_date), ("target_day", target_date)):
        for hour in (8, 14, 20):
            valid_time = f"{valid_date.isoformat()}T{hour:02d}:00"
            if valid_time not in index_by_time:
                raise ValueError(f"{target_date} 的运行缺少 {valid_time}")
            index = index_by_time[valid_time]
            values = [
                hourly[name][index]
                for name in ("temperature_2m", "relative_humidity_2m", "pressure_msl", "cloud_cover", "wind_speed_10m")
            ]
            if any(value is None for value in values):
                raise ValueError(f"{target_date} 的 {valid_time} 存在预报缺测")
            lead_hours = (valid_date - run_date).days * 24 + hour - 8
            rows.append(NwpRow(
                target_date=target_date.isoformat(),
                valid_time=valid_time.replace("T", " ") + ":00",
                role=role,
                run_utc=f"{run_date.isoformat()}T00:00",
                lead_hours=lead_hours,
                hour_local=hour,
                temp_c=float(values[0]),
                humidity_pct=float(values[1]),
                pressure_hpa=float(values[2]),
                cloud_pct=float(values[3]),
                wind_kmh=float(values[4]),
            ))
    return rows


def fetch_one(target_date: date) -> FetchResult:
    payload = request_run(target_date - timedelta(days=1))
    return FetchResult(target_date.isoformat(), extract_rows(target_date, payload), payload)


def load_existing(path: Path) -> tuple[pd.DataFrame, set[str]]:
    if not path.exists():
        return pd.DataFrame(), set()
    frame = pd.read_csv(path)
    complete = set(frame.groupby("target_date").size().loc[lambda values: values == 6].index)
    return frame, complete


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start-date", default="2025-01-01", help="首个预报有效日期")
    parser.add_argument("--end-date", default="2026-01-15", help="最后预报有效日期")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=Path, default=ROOT / "data/nwp_ecmwf_single_run00.csv")
    args = parser.parse_args()
    start = date.fromisoformat(args.start_date)
    end = date.fromisoformat(args.end_date)
    dates = [start + timedelta(days=offset) for offset in range((end - start).days + 1)]
    existing, complete = load_existing(args.output)
    pending = [value for value in dates if value.isoformat() not in complete]
    rows = [] if existing.empty else existing.to_dict("records")
    failures = []
    target_payload = None
    print(f"请求范围: {start} 至 {end}；已有完整运行 {len(complete)}，本次待请求 {len(pending)}")
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        future_dates = {executor.submit(fetch_one, value): value for value in pending}
        for number, future in enumerate(as_completed(future_dates), start=1):
            target = future_dates[future]
            try:
                result = future.result()
                rows.extend(asdict(row) for row in result.rows)
                if target == end:
                    target_payload = result.response
            except Exception as exc:  # 记录单日失败，其他日期仍完成
                failures.append(Failure(target.isoformat(), str(exc)))
            if number % 25 == 0 or number == len(pending):
                print(f"已处理 {number}/{len(pending)}，失败 {len(failures)}", flush=True)

    if not rows:
        raise RuntimeError("没有取得任何预报")
    frame = pd.DataFrame(rows).drop_duplicates(["target_date", "valid_time", "role"], keep="last")
    frame = frame.sort_values(["target_date", "valid_time", "role"]).reset_index(drop=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.output, index=False, float_format="%.6f")
    complete_now = set(frame.groupby("target_date").size().loc[lambda values: values == 6].index)
    if end.isoformat() not in complete_now:
        raise RuntimeError("目标日预报下载失败；不进入建模")
    if failures:
        pd.DataFrame(asdict(item) for item in failures).to_csv(
            args.output.with_suffix(".failures.csv"), index=False
        )
    if target_payload is None and end.isoformat() in complete:
        target_payload = request_run(end - timedelta(days=1))
    if target_payload is not None:
        (args.output.parent / "nwp_ecmwf_target_run_raw.json").write_text(
            json.dumps(target_payload, ensure_ascii=False), encoding="utf-8"
        )
    metadata = {
        "source": "Open-Meteo Single Runs API",
        "documentation": DOC_URL,
        "model": "ECMWF IFS HRES 9 km (ecmwf_ifs)",
        "run_utc": "每日 00 UTC（杭州 08:00）；通常 04–06 UTC 后可获取",
        "target_leads_hours": [24, 30, 36],
        "valid_local_hours": [8, 14, 20],
        "requested_target_start": args.start_date,
        "requested_target_end": args.end_date,
        "complete_runs": len(complete_now),
        "failed_runs": len(failures),
        "grid_latitude": target_payload.get("latitude") if target_payload else None,
        "grid_longitude": target_payload.get("longitude") if target_payload else None,
        "timezone": "Asia/Shanghai (UTC+8)",
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
        "csv_sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
    }
    args.output.with_suffix(".source.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"保存: {args.output}；完整运行 {len(complete_now)}/{len(dates)}；失败 {len(failures)}")
    print(frame[(frame["target_date"] == end.isoformat()) & (frame["role"] == "target_day")].to_string(index=False))


if __name__ == "__main__":
    main()