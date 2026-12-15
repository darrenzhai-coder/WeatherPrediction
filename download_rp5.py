"""下载 RP5 杭州机场站历史输入与封存的目标日观测。"""
from __future__ import annotations

import gzip
import hashlib
import json
import re
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

import requests
import urllib3

PAGE_URL = "https://rp5.ru/Weather_archive_in_Hangzhou_(airport)"
POST_URL = "https://rp5.ru/responses/reFileSynop.php"
DATA_DIR = Path(__file__).resolve().parent / "data"


@dataclass(frozen=True)
class ArchiveSpec:
    label: str
    start: str
    end: str
    output_name: str
    inspect: bool


@dataclass(frozen=True)
class ArchiveForm:
    a_date1: str
    a_date2: str
    wmo_id: str = "58457"
    f_ed3: str = "1"
    f_ed4: str = "1"
    f_ed5: str = "15"
    f_pe: str = "1"
    f_pe1: str = "2"
    lng_id: str = "1"


@dataclass(frozen=True)
class SourceMetadata:
    label: str
    station: str
    wmo_id: str
    timezone: str
    requested_start: str
    requested_end: str
    source_page: str
    download_url: str
    file_name: str
    sha256: str
    data_rows: int | None
    downloaded_at_utc: str


def create_session() -> requests.Session:
    session = requests.Session()
    session.headers.update({"User-Agent": "Mozilla/5.0 (weather-coursework; public-data-download)"})
    # 当前网络的代理证书链无法被 Python 默认 CA 验证；此处仅下载公开数据并记录哈希。
    session.verify = False
    urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
    return session


def request_download_url(session: requests.Session, form: ArchiveForm) -> str:
    response = session.get(PAGE_URL, timeout=60)
    response.raise_for_status()
    result = session.post(
        POST_URL, data=asdict(form), headers={"Referer": PAGE_URL}, timeout=120
    )
    result.raise_for_status()
    match = re.search(r"href=(https://[^ >]+\.csv\.gz)", result.text)
    if not match:
        raise RuntimeError(f"RP5 未返回下载链接：{result.text[:500]}")
    url = match.group(1)
    host = urlparse(url).hostname or ""
    if not host.endswith(".rp5.ru"):
        raise ValueError(f"拒绝非 RP5 下载地址：{url}")
    return url


def download_one(session: requests.Session, spec: ArchiveSpec) -> SourceMetadata:
    form = ArchiveForm(a_date1=spec.start, a_date2=spec.end)
    url = request_download_url(session, form)
    response = session.get(url, headers={"Referer": PAGE_URL}, timeout=180)
    response.raise_for_status()
    payload = response.content
    if not payload.startswith(b"\x1f\x8b"):
        raise ValueError(f"{spec.label} 不是有效的 GZIP 文件")

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    output_path = DATA_DIR / spec.output_name
    output_path.write_bytes(payload)
    data_rows = None
    if spec.inspect:
        text = gzip.decompress(payload).decode("utf-8-sig")
        data_rows = max(0, len(text.splitlines()) - 7)
        print(f"历史文件: {output_path}，观测行数: {data_rows}")
        print("历史文件前八行（仅历史输入，不含目标日）：")
        print("\n".join(text.splitlines()[:8]))
    else:
        print(f"目标日文件已封存: {output_path}；未解压、未读取观测值")

    metadata = SourceMetadata(
        label=spec.label,
        station="杭州机场（萧山）",
        wmo_id=form.wmo_id,
        timezone="UTC+8（杭州本地时间）",
        requested_start=spec.start,
        requested_end=spec.end,
        source_page=PAGE_URL,
        download_url=url,
        file_name=spec.output_name,
        sha256=hashlib.sha256(payload).hexdigest(),
        data_rows=data_rows,
        downloaded_at_utc=datetime.now(timezone.utc).isoformat(),
    )
    metadata_path = DATA_DIR / f"{spec.label}_source.json"
    metadata_path.write_text(
        json.dumps(asdict(metadata), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"来源元数据: {metadata_path}")
    return metadata


def main() -> None:
    specs = (
        ArchiveSpec("history", "01.01.2019", "14.01.2026", "rp5-history.csv.gz", True),
        ArchiveSpec("target", "15.01.2026", "15.01.2026", "rp5-target.csv.gz", False),
    )
    session = create_session()
    for spec in specs:
        download_one(session, spec)


if __name__ == "__main__":
    main()