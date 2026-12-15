# WeatherPrediction

杭州机场站（WMO 58457）2026-01-15 日均天气预测与回测项目。项目包含 RP5 历史观测、轻量 PyTorch MLP、ECMWF 历史数值预报残差校正、完整实验结果和 Word 实验报告。

## 核心结果

| 方法 | 气温预测 | 气温绝对误差 | 湿度预测 | 湿度绝对误差 |
|---|---:|---:|---:|---:|
| 原 RP5-only 严格盲测 | 13.117°C | 1.416°C | 52.753% | 7.420 |
| ECMWF 残差校正改进回测 | 15.281°C | 0.748°C | 47.037% | 1.703 |
| 目标日实测 | 14.533°C | — | 45.333% | — |

- 原 7 天窗口 MLP 验证气温 MAE：1.591°C。
- ECMWF 残差 MLP 验证气温 MAE：0.803°C。
- 380 次 ECMWF 00 UTC 历史运行全部下载成功，目标日提前量为 24/30/36 小时。
- 9 项自动测试通过；原实验和追加实验均完成独立复跑。

原 RP5-only 实验严格隔离目标日实测。ECMWF 实验发生在原目标日揭示之后，因此作为外部预报改进回测单独呈现，不冒充新的严格盲测。

## 主要文件

- `download_rp5.py`：下载 RP5 历史输入与目标日观测。
- `python/rp5_to_csv.py`：RP5 分号 CSV.GZ 转换与清洗。
- `python/weather.py`：7/14 天窗口 MLP、持续性基线和目标日核验。
- `python/download_nwp_single_runs.py`：ECMWF 每日 00 UTC 单次运行下载。
- `python/weather_nwp.py`：ECMWF 原始预报、平均偏差与残差 MLP 比较。
- `results/`：原 RP5-only 实验预测、验证和核验结果。
- `results/nwp/`：ECMWF 追加实验结果。
- `output/figures/`：流程图、模型结构、验证曲线和运行截图。
- `output/杭州天气预测与回测实验报告.docx`：最终 Word 实验报告。
- `output/Solution-HangzhouWeatherBacktest-202612151900.md`：同一报告的 Markdown 源文件。

## 快速复现

在 Windows 项目根目录执行：

    python -m venv --system-site-packages .venv
    .venv/Scripts/python -m pip install -r requirements.txt
    .venv/Scripts/python python/weather_nwp.py
    .venv/Scripts/python python/weather.py --actual data/actual.csv --output results/nwp/forecast.csv
    .venv/Scripts/python -m pytest python/test_weather.py python/test_nwp.py python/test_weather_nwp.py -q
    .venv/Scripts/python python/check_results.py

项目已包含建模所需 CSV，无需重复请求 380 次历史预报。如需重新下载：

    .venv/Scripts/python python/download_nwp_single_runs.py --start-date 2025-01-01 --end-date 2026-01-15 --workers 2

重新生成图件和 Word 报告：

    .venv/Scripts/python python/make_report_assets.py
    .venv/Scripts/python python/make_nwp_assets.py
    .venv/Scripts/python python/make_final_screenshot.py
    .venv/Scripts/python python/build_docx_report.py --repo-url https://github.com/darrenzhai-coder/WeatherPrediction

## 数据来源

- RP5：杭州机场站历史天气，WMO 58457。报告中保留原始下载地址、时间、单位和 SHA-256。
- Open-Meteo Single Runs API：ECMWF IFS HRES 9 km 指定初始化时刻历史预报。
- 详细来源、字段含义、采样时刻和实验协议见最终报告。

## 实验口径

气温和相对湿度均使用杭州本地时间（UTC+8）08、14、20 时的算术平均。训练标签早于 2025-11-01，验证标签为 2025-11-01 至 2026-01-14，2026-01-15 单独核验。