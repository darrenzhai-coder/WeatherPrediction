"""把 RP5 分号 CSV/CSV.GZ 转为建模所需的 UTF-8 CSV。"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import TextIO


@dataclass(frozen=True)
class Observation:
    timestamp: datetime
    temp_c: float | None
    humidity_pct: float | None
    wind_from: str


@dataclass(frozen=True)
class ConversionStats:
    source_rows: int
    written_rows: int
    duplicates_removed: int
    missing_temp: int
    missing_humidity: int
    first_timestamp: str
    last_timestamp: str


DIRECTIONS = (
    ("north-northeast", "北东北"),
    ("east-northeast", "东东北"),
    ("south-southeast", "南东南"),
    ("east-southeast", "东东南"),
    ("south-southwest", "南西南"),
    ("west-southwest", "西西南"),
    ("west-northwest", "西西北"),
    ("north-northwest", "北西北"),
    ("north-east", "东北"),
    ("south-east", "东南"),
    ("south-west", "西南"),
    ("north-west", "西北"),
    ("north", "北"),
    ("east", "东"),
    ("south", "南"),
    ("west", "西"),
)


def open_text(path: Path) -> TextIO:
    if path.suffix.lower() == ".gz":
        return gzip.open(path, "rt", encoding="utf-8-sig", newline="")
    return path.open("r", encoding="utf-8-sig", newline="")


def parse_number(value: str) -> float | None:
    value = value.strip()
    return float(value) if value else None


def localize_direction(value: str) -> str:
    text = value.strip().lower()
    if not text:
        return ""
    if "calm" in text:
        return "静风"
    if "variable" in text:
        return "风向可变"
    for english, chinese in DIRECTIONS:
        if english in text:
            return chinese
    return value.strip()


def convert(source: Path, output: Path) -> ConversionStats:
    with open_text(source) as handle:
        rows = list(csv.reader(handle, delimiter=";"))
    header_index = next(
        (i for i, row in enumerate(rows) if row and row[0].startswith("Local time")), None
    )
    if header_index is None:
        raise ValueError("未找到 RP5 的 Local time 表头")
    header = rows[header_index]
    try:
        time_col = header.index(next(name for name in header if name.startswith("Local time")))
        temp_col = header.index("T")
        humidity_col = header.index("U")
        wind_col = header.index("DD")
    except (ValueError, StopIteration) as exc:
        raise ValueError("RP5 文件缺少 Local time、T、U 或 DD 列") from exc

    observations: dict[datetime, Observation] = {}
    source_rows = 0
    duplicates = 0
    for row in rows[header_index + 1 :]:
        if len(row) <= max(time_col, temp_col, humidity_col, wind_col) or not row[time_col]:
            continue
        source_rows += 1
        timestamp = datetime.strptime(row[time_col].strip(), "%d.%m.%Y %H:%M")
        observation = Observation(
            timestamp=timestamp,
            temp_c=parse_number(row[temp_col]),
            humidity_pct=parse_number(row[humidity_col]),
            wind_from=localize_direction(row[wind_col]),
        )
        if timestamp in observations:
            duplicates += 1
            if observations[timestamp] != observation:
                raise ValueError(f"重复时间戳存在冲突值：{timestamp}")
        else:
            observations[timestamp] = observation

    ordered = [observations[key] for key in sorted(observations)]
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("timestamp", "temp_c", "humidity_pct", "wind_from"))
        for item in ordered:
            writer.writerow(
                (item.timestamp.strftime("%Y-%m-%d %H:%M:%S"), item.temp_c, item.humidity_pct, item.wind_from)
            )
    if not ordered:
        raise ValueError("转换后没有有效观测")
    stats = ConversionStats(
        source_rows=source_rows,
        written_rows=len(ordered),
        duplicates_removed=duplicates,
        missing_temp=sum(item.temp_c is None for item in ordered),
        missing_humidity=sum(item.humidity_pct is None for item in ordered),
        first_timestamp=ordered[0].timestamp.isoformat(sep=" "),
        last_timestamp=ordered[-1].timestamp.isoformat(sep=" "),
    )
    stats_path = output.with_suffix(".cleaning.json")
    stats_path.write_text(json.dumps(asdict(stats), ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(asdict(stats), ensure_ascii=False, indent=2))
    print(f"清洗记录: {stats_path}")
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    convert(args.source, args.output)


if __name__ == "__main__":
    main()