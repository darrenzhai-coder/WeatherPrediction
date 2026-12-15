"""把整合 Markdown 报告排版为含封面、目录、图表和超链接的 DOCX。"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

from docx import Document
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.opc.constants import RELATIONSHIP_TYPE as RT
from docx.shared import Cm, Pt, RGBColor
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MD = ROOT / "output/Solution-HangzhouWeatherBacktest-202612151900.md"


def set_font(style, latin: str, chinese: str, size: float) -> None:
    style.font.name = latin
    style.font.size = Pt(size)
    style._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), chinese)


def add_hyperlink(paragraph, text: str, url: str) -> None:
    relationship = paragraph.part.relate_to(url, RT.HYPERLINK, is_external=True)
    hyperlink = OxmlElement("w:hyperlink")
    hyperlink.set(qn("r:id"), relationship)
    run = OxmlElement("w:r")
    properties = OxmlElement("w:rPr")
    color = OxmlElement("w:color")
    color.set(qn("w:val"), "0563C1")
    underline = OxmlElement("w:u")
    underline.set(qn("w:val"), "single")
    properties.extend((color, underline))
    run.append(properties)
    node = OxmlElement("w:t")
    node.text = text
    run.append(node)
    hyperlink.append(run)
    paragraph._p.append(hyperlink)


def add_inline(paragraph, text: str) -> None:
    position = 0
    while position < len(text):
        if text.startswith("**", position):
            end = text.find("**", position + 2)
            if end != -1:
                paragraph.add_run(text[position + 2:end]).bold = True
                position = end + 2
                continue
        if text[position] == "`":
            end = text.find("`", position + 1)
            if end != -1:
                run = paragraph.add_run(text[position + 1:end])
                run.font.name = "Consolas"
                run.font.size = Pt(9)
                position = end + 1
                continue
        if text[position] == "[":
            label_end = text.find("](", position + 1)
            if label_end != -1:
                url_start = label_end + 2
                depth, cursor = 1, url_start
                while cursor < len(text) and depth:
                    if text[cursor] == "(":
                        depth += 1
                    elif text[cursor] == ")":
                        depth -= 1
                    cursor += 1
                if depth == 0:
                    add_hyperlink(paragraph, text[position + 1:label_end], text[url_start:cursor - 1])
                    position = cursor
                    continue
        candidates = [value for value in (
            text.find("**", position + 1), text.find("`", position + 1), text.find("[", position + 1)
        ) if value != -1]
        end = min(candidates) if candidates else len(text)
        paragraph.add_run(text[position:end])
        position = end


def shade(element, fill: str) -> None:
    properties = element.get_or_add_tcPr() if hasattr(element, "get_or_add_tcPr") else element
    shading = OxmlElement("w:shd")
    shading.set(qn("w:fill"), fill)
    properties.append(shading)


def add_code(document: Document, text: str) -> None:
    paragraph = document.add_paragraph(style="Code Block")
    paragraph.add_run(text.strip().strip("`"))
    shade(paragraph._p.get_or_add_pPr(), "F3F4F6")


def add_table(document: Document, lines: list[str]) -> None:
    parsed = [[cell.strip() for cell in line.strip().strip("|").split("|")] for line in lines]
    rows = [parsed[0]] + [row for row in parsed[1:] if not all(
        re.fullmatch(r":?-{3,}:?", cell.replace(" ", "")) for cell in row
    )]
    columns = len(rows[0])
    table = document.add_table(rows=1, cols=columns)
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = True
    for row_index, values in enumerate(rows):
        row = table.rows[0] if row_index == 0 else table.add_row()
        for column, value in enumerate(values):
            cell = row.cells[column]
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            paragraph = cell.paragraphs[0]
            add_inline(paragraph, value)
            for run in paragraph.runs:
                run.font.size = Pt(8.5)
                if row_index == 0:
                    run.bold = True
                    run.font.color.rgb = RGBColor(255, 255, 255)
            if row_index == 0:
                shade(cell._tc, "1677FF")
            elif row_index % 2 == 0:
                shade(cell._tc, "F5F8FC")
        row._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
    header = OxmlElement("w:tblHeader")
    header.set(qn("w:val"), "true")
    table.rows[0]._tr.get_or_add_trPr().append(header)
    document.add_paragraph().paragraph_format.space_after = Pt(0)


def add_picture(document: Document, md_path: Path, alt: str, relative: str) -> None:
    path = (md_path.parent / relative).resolve()
    with Image.open(path) as image:
        width_px, height_px = image.size
    width_cm = 16.5
    height_cm = width_cm * height_px / width_px
    if height_cm > 20:
        height_cm = 20
        width_cm = height_cm * width_px / height_px
    shape = document.add_picture(str(path), width=Cm(width_cm), height=Cm(height_cm))
    shape._inline.docPr.set("descr", alt)
    paragraph = document.paragraphs[-1]
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.paragraph_format.keep_with_next = True
    caption = document.add_paragraph(style="Caption")
    caption.alignment = WD_ALIGN_PARAGRAPH.CENTER
    caption.add_run(alt)


def add_field(paragraph, instruction: str, placeholder: str) -> None:
    run = paragraph.add_run()
    begin = OxmlElement("w:fldChar")
    begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = instruction
    separate = OxmlElement("w:fldChar")
    separate.set(qn("w:fldCharType"), "separate")
    text = OxmlElement("w:t")
    text.text = placeholder
    end = OxmlElement("w:fldChar")
    end.set(qn("w:fldCharType"), "end")
    run._r.extend((begin, instr, separate, text, end))


def setup_document(document: Document, repo_url: str) -> None:
    section = document.sections[0]
    section.page_width, section.page_height = Cm(21), Cm(29.7)
    section.top_margin, section.bottom_margin = Cm(2), Cm(2)
    section.left_margin, section.right_margin = Cm(2.2), Cm(2.2)
    section.different_first_page_header_footer = True
    styles = document.styles
    set_font(styles["Normal"], "Times New Roman", "宋体", 10.5)
    styles["Normal"].paragraph_format.line_spacing = 1.25
    styles["Normal"].paragraph_format.space_after = Pt(6)
    for name, size, color in (("Title", 25, "172B4D"), ("Heading 1", 16, "1677FF"),
                              ("Heading 2", 13, "172B4D"), ("Heading 3", 11, "172B4D")):
        set_font(styles[name], "Arial", "微软雅黑", size)
        styles[name].font.color.rgb = RGBColor.from_string(color)
        styles[name].font.bold = True
    set_font(styles["Caption"], "Arial", "微软雅黑", 9)
    styles["Caption"].font.color.rgb = RGBColor(102, 112, 133)
    if "Code Block" not in styles:
        code = styles.add_style("Code Block", WD_STYLE_TYPE.PARAGRAPH)
        set_font(code, "Consolas", "微软雅黑", 9)
        code.paragraph_format.left_indent = Cm(0.4)
        code.paragraph_format.space_after = Pt(3)
    header = section.header.paragraphs[0]
    header.text = "杭州机场站天气预测与回测实验报告"
    header.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    footer.add_run("第 ")
    add_field(footer, "PAGE", "1")
    footer.add_run(" 页")
    settings = document.settings._element
    update = OxmlElement("w:updateFields")
    update.set(qn("w:val"), "true")
    settings.append(update)
    document.core_properties.title = "杭州机场站2026年1月15日天气预测与回测实验报告"
    document.core_properties.subject = "RP5、PyTorch、ECMWF历史数值预报"
    document.core_properties.author = "实验项目组"
    document.core_properties.keywords = "杭州天气,RP5,PyTorch,ECMWF,回测"


def add_cover(document: Document, repo_url: str) -> None:
    for _ in range(3):
        document.add_paragraph()
    label = document.add_paragraph()
    label.alignment = WD_ALIGN_PARAGRAPH.CENTER
    label.add_run("综合实践 · 天气预测与数值预报校正").bold = True
    title = document.add_paragraph(style="Title")
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    title.add_run("杭州机场站天气预测与回测\n实验报告")
    subtitle = document.add_paragraph()
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    subtitle.add_run("RP5 历史观测 · PyTorch MLP · ECMWF 历史数值预报")
    repository = document.add_paragraph()
    repository.alignment = WD_ALIGN_PARAGRAPH.CENTER
    repository.add_run("GitHub 项目仓库：").bold = True
    if repo_url:
        add_hyperlink(repository, repo_url, repo_url)
    else:
        repository.add_run("待确认仓库后补充")
    document.add_paragraph()
    table = document.add_table(rows=1, cols=5)
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    values = [
        ["实验版本", "气温预测", "气温误差", "湿度预测", "湿度误差"],
        ["原 RP5-only MLP", "13.117°C", "1.416°C", "52.753%", "7.420"],
        ["ECMWF 改进回测", "15.281°C", "0.748°C", "47.037%", "1.703"],
        ["目标日实测", "14.533°C", "—", "45.333%", "—"],
    ]
    for row_index, row_values in enumerate(values):
        row = table.rows[0] if row_index == 0 else table.add_row()
        for column, value in enumerate(row_values):
            cell = row.cells[column]
            cell.text = value
            cell.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
            for run in cell.paragraphs[0].runs:
                run.font.size = Pt(9)
                if row_index == 0:
                    run.bold = True
                    run.font.color.rgb = RGBColor(255, 255, 255)
            if row_index == 0:
                shade(cell._tc, "1677FF")
    note = document.add_paragraph()
    note.alignment = WD_ALIGN_PARAGRAPH.CENTER
    note.add_run("\n实验日期：2026年12月15日\n原严格盲测与外部数值预报改进回测分别呈现")
    document.add_page_break()
    document.add_heading("目录", level=1)
    toc = document.add_paragraph()
    add_field(toc, 'TOC \\o "1-3" \\h \\z \\u', "打开 Word 后可更新目录")
    document.add_page_break()


def build(md_path: Path, output: Path, repo_url: str) -> None:
    text = md_path.read_text(encoding="utf-8")
    replacement = f"[GitHub 项目仓库]({repo_url})" if repo_url else "待确认仓库后补充"
    text = text.replace("{{GITHUB_REPO_URL}}", replacement)
    lines = text.splitlines()
    document = Document()
    setup_document(document, repo_url)
    add_cover(document, repo_url)
    index = 0
    skipped_title = False
    while index < len(lines):
        line = lines[index]
        stripped = line.strip()
        if not stripped:
            index += 1
            continue
        if stripped.startswith("# ") and not skipped_title:
            skipped_title = True
            index += 1
            continue
        if stripped.startswith("|"):
            end = index
            while end < len(lines) and lines[end].strip().startswith("|"):
                end += 1
            add_table(document, lines[index:end])
            index = end
            continue
        image = re.fullmatch(r"!\[(.*?)\]\((.*?)\)", stripped)
        if image:
            add_picture(document, md_path, image.group(1), image.group(2))
        elif re.match(r"^#{2,4} ", stripped):
            hashes, title = stripped.split(" ", 1)
            document.add_heading(title, level=min(3, len(hashes) - 1))
        elif stripped == "---":
            document.add_paragraph("—" * 28).alignment = WD_ALIGN_PARAGRAPH.CENTER
        elif line.startswith("    "):
            add_code(document, line)
        elif stripped.startswith("- "):
            add_inline(document.add_paragraph(style="List Bullet"), stripped[2:])
        elif re.match(r"^\d+\. ", stripped):
            add_inline(document.add_paragraph(style="List Number"), re.sub(r"^\d+\. ", "", stripped))
        else:
            add_inline(document.add_paragraph(), stripped)
        index += 1
    output.parent.mkdir(parents=True, exist_ok=True)
    document.save(output)
    print(f"Word 报告已生成: {output} ({output.stat().st_size / 1024 / 1024:.2f} MiB)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_MD)
    parser.add_argument("--output", type=Path, default=ROOT / "output/杭州天气预测与回测实验报告.docx")
    parser.add_argument("--repo-url", default="")
    args = parser.parse_args()
    if args.repo_url and not re.fullmatch(r"https://github\.com/[^/]+/[^/]+", args.repo_url.rstrip("/")):
        raise ValueError("--repo-url 必须是 https://github.com/<owner>/<repo> 形式")
    build(args.input, args.output, args.repo_url.rstrip("/"))


if __name__ == "__main__":
    main()