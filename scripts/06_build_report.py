"""Render report/REPORT.md to report/report.pdf (Markdown -> HTML -> headless Chrome/Edge).

    python scripts/06_build_report.py

Needs the `markdown` package and a Chromium-based browser (Edge ships with Windows).
"""
import shutil
import subprocess
import sys
from pathlib import Path

import markdown

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "report" / "REPORT.md"
HTML = ROOT / "report" / "report.html"
PDF = ROOT / "report" / "report.pdf"

CSS = """
@page { size: A4; margin: 17mm 16mm 18mm 16mm; }
* { box-sizing: border-box; }
body { font-family: "Segoe UI", system-ui, -apple-system, sans-serif; font-size: 10pt; line-height: 1.42;
       color: #0b0b0b; max-width: 100%; margin: 0; }
h1 { font-size: 19pt; line-height: 1.2; margin: 0 0 4pt; }
h2 { font-size: 13pt; margin: 16pt 0 5pt; padding-bottom: 2pt; border-bottom: 1px solid #c3c2b7; break-after: avoid; }
h3 { font-size: 10.5pt; margin: 11pt 0 3pt; break-after: avoid; }
p { margin: 0 0 6pt; } ul, ol { margin: 0 0 6pt; padding-left: 16pt; } li { margin-bottom: 2pt; }
table { border-collapse: collapse; width: 100%; margin: 6pt 0 9pt; font-size: 8.2pt; }
tr { break-inside: avoid; } thead { display: table-header-group; }
th, td { border-bottom: 1px solid #e1e0d9; padding: 2.5pt 5pt; text-align: left; vertical-align: top; }
th { border-bottom: 1px solid #898781; color: #52514e; font-weight: 600; }
td:not(:first-child), th:not(:first-child) { font-variant-numeric: tabular-nums; }
code { font-family: Consolas, "Cascadia Mono", monospace; font-size: 8.6pt; background: #f1f0ec; padding: 0 2pt; border-radius: 2pt; }
pre { background: #f1f0ec; padding: 6pt 8pt; border-radius: 3pt; font-size: 8.2pt; overflow-wrap: anywhere; white-space: pre-wrap; }
pre code { background: none; padding: 0; }
img { max-width: 100%; display: block; margin: 6pt auto; break-inside: avoid; }
blockquote { margin: 6pt 0; padding: 4pt 10pt; border-left: 3px solid #2a78d6; background: #f4f7fb; color: #0b0b0b; }
blockquote p { margin: 0 0 3pt; }
.meta { color: #52514e; font-size: 9pt; margin-bottom: 10pt; }
a { color: #1c5cab; text-decoration: none; }
"""


def main():
    body = markdown.markdown(SRC.read_text(encoding="utf-8"), extensions=["tables", "fenced_code", "attr_list", "sane_lists"])
    HTML.write_text(f"<!doctype html><html lang='en'><head><meta charset='utf-8'><title>Weight-space programming "
                    f"for Swedish: research report</title><style>{CSS}</style></head><body>{body}</body></html>",
                    encoding="utf-8")
    cands = [shutil.which("msedge"), shutil.which("chrome"), shutil.which("chromium"), shutil.which("google-chrome"),
             r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
             r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
             r"C:\Program Files\Google\Chrome\Application\chrome.exe"]
    exe = next((c for c in cands if c and Path(c).exists()), None)
    if exe is None:
        sys.exit("No Chromium-based browser found; open report/report.html and print to PDF manually.")
    subprocess.run([exe, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={PDF}", HTML.as_uri()], check=True, timeout=120)
    print("wrote", PDF, PDF.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
