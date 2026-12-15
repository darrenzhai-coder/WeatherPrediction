"""校验最终 DOCX 的结构、图片、章节和 GitHub 超链接。"""
import argparse
import zipfile
from pathlib import Path

from docx import Document


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--require-repo", action="store_true")
    parser.add_argument("--expected-images", type=int, default=12)
    args = parser.parse_args()
    with zipfile.ZipFile(args.path) as archive:
        assert archive.testzip() is None
        relationships = archive.read("word/_rels/document.xml.rels").decode("utf-8")
    document = Document(args.path)
    text = "".join(document.element.body.itertext())
    assert "项目总结与心得" in text
    assert "ECMWF" in text
    assert "13.117" in text and "0.748" in text
    assert "{{GITHUB_REPO_URL}}" not in text
    assert len(document.inline_shapes) == args.expected_images
    assert len(document.tables) >= 10
    assert len(document.paragraphs) >= 200
    assert args.path.stat().st_size > 500_000
    if args.require_repo:
        assert "github.com/" in relationships
        assert "待确认仓库后补充" not in text
    print(f"DOCX 校验通过: {args.path}")
    print(f"段落 {len(document.paragraphs)}；表格 {len(document.tables)}；图片 {len(document.inline_shapes)}")
    print(f"文件大小 {args.path.stat().st_size / 1024 / 1024:.2f} MiB；GitHub 链接要求: {args.require_repo}")


if __name__ == "__main__":
    main()