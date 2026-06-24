"""Generate all project documentation PDFs from markdown sources."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.evaluate import _sanitize_text, _write_pdf_report  # noqa: E402
from src.utils import DOCS_DIR, REPORTS_DIR, ensure_directories  # noqa: E402


def main() -> None:
    ensure_directories()
    report_md = DOCS_DIR / "FINAL_PROJECT_REPORT.md"
    if report_md.exists():
        content = report_md.read_text(encoding="utf-8")
        sections = []
        current_title = "Section"
        current_body: list[str] = []
        for line in content.split("\n"):
            if line.startswith("## "):
                if current_body:
                    sections.append((current_title, "\n".join(current_body)))
                current_title = line[3:].strip()
                current_body = []
            else:
                current_body.append(line)
        if current_body:
            sections.append((current_title, "\n".join(current_body)))

        _write_pdf_report("final_project_documentation.pdf", "Talk2Mind - Final Project Documentation", sections[:12])
        print(f"Generated reports/final_project_documentation.pdf ({len(sections)} sections)")

    eda = REPORTS_DIR / "eda_report.md"
    if eda.exists():
        _write_pdf_report("eda_report.pdf", "Dataset EDA Report", [("Content", eda.read_text(encoding="utf-8")[:4000])])
        print("Generated reports/eda_report.pdf")

    print("Documentation generation complete.")


if __name__ == "__main__":
    main()
