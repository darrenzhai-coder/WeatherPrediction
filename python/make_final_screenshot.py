"""把真实训练、核验和测试日志渲染为项目运行截图。"""
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "output/figures/12_project_run_screenshot.png"


def wrap(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.FreeTypeFont, width: int) -> list[str]:
    lines, current = [], ""
    for character in text:
        candidate = current + character
        if current and draw.textlength(candidate, font=font) > width:
            lines.append(current)
            current = character
        else:
            current = candidate
    lines.append(current)
    return lines


def main() -> None:
    font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 20)
    title_font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 24)
    scratch = Image.new("RGB", (1800, 100), "#0D1117")
    draw = ImageDraw.Draw(scratch)
    blocks = [
        ("$ .venv/Scripts/python python/weather_nwp.py", "command"),
        ((ROOT / "results/nwp/training.log").read_text(encoding="utf-8"), "log"),
        ("$ .venv/Scripts/python python/weather.py --actual data/actual.csv "
         "--output results/nwp/forecast.csv", "command"),
        ((ROOT / "results/nwp/evaluation.log").read_text(encoding="utf-8"), "log"),
        ("$ pytest + python/check_results.py", "command"),
        ((ROOT / "results/final_checks.log").read_text(encoding="utf-8"), "log"),
    ]
    rendered = []
    for text, kind in blocks:
        for raw in text.splitlines() or [""]:
            for line in wrap(draw, raw, font, 1690):
                rendered.append((line, kind))
        rendered.append(("", "space"))
    height = max(1050, 105 + len(rendered) * 30)
    image = Image.new("RGB", (1800, height), "#0D1117")
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, 1800, 58), fill="#20242C")
    for x, color in ((24, "#FF5F57"), (58, "#FEBC2E"), (92, "#28C840")):
        draw.ellipse((x, 19, x + 16, 35), fill=color)
    draw.text((140, 13), "项目最终运行记录 · 实际日志渲染", font=title_font, fill="#E6EDF3")
    y = 84
    for line, kind in rendered:
        color = "#79C0FF" if kind == "command" else "#DDE3EA"
        draw.text((48, y), line, font=font, fill=color)
        y += 30
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    image.save(OUTPUT)
    print(f"已生成: {OUTPUT} ({OUTPUT.stat().st_size / 1024:.1f} KiB)")


if __name__ == "__main__":
    main()