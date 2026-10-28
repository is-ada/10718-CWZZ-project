"""Render a docs/*.md report (default docs/baselines_report.md) to PDF (python-markdown + headless Chrome)."""
import subprocess
import tempfile
import sys
from pathlib import Path

import markdown

ROOT = Path(__file__).resolve().parents[1]
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
CSS = """
@page { size: Letter; margin: 0.7in 0.75in; }
body { font-family: -apple-system, "Helvetica Neue", Arial, sans-serif; font-size: 10.5pt; line-height: 1.4; color: #111; }
h1 { font-size: 17pt; margin: 0 0 4pt; } h2 { font-size: 13.5pt; margin: 16pt 0 5pt; border-bottom: 1px solid #bbb; }
h3 { font-size: 11.5pt; margin: 11pt 0 3pt; } p { margin: 4pt 0 6pt; }
table { border-collapse: collapse; margin: 6pt 0 8pt; font-size: 9.2pt; width: 100%; }
th, td { border: 1px solid #bbb; padding: 3pt 5pt; vertical-align: top; } th { background: #eee; }
td:not(:first-child) { font-variant-numeric: tabular-nums; }
code { font-size: 9pt; } pre { font-size: 8pt; white-space: pre-wrap; background: #f5f5f5; padding: 6pt; }
img { max-width: 100%; }
"""


def main(source=ROOT / "docs/baselines_report.md"):
    source = Path(source).resolve()
    body = markdown.markdown(source.read_text(), extensions=["tables", "fenced_code", "sane_lists"])
    html = source.with_suffix(".html")
    html.write_text(f"<!doctype html><html><head><meta charset='utf-8'><style>{CSS}</style></head><body>{body}</body></html>")
    pdf = source.with_suffix(".pdf")
    pdf.unlink(missing_ok=True)
    command = [CHROME, "--headless", "--disable-gpu", "--no-pdf-header-footer", "--no-first-run",
               f"--user-data-dir={tempfile.mkdtemp()}", f"--print-to-pdf={pdf}", html.as_uri()]
    try:  # Chrome sometimes lingers after writing the PDF
        subprocess.run(command, capture_output=True, timeout=60)
    except subprocess.TimeoutExpired:
        pass
    if not pdf.exists():
        raise RuntimeError("Chrome did not produce the PDF")
    html.unlink()
    print(pdf)


if __name__ == "__main__":
    main(*sys.argv[1:])
