"""Render the measured results into a PDF. Numbers come from the result files, not from constants."""

from __future__ import annotations

import json
from pathlib import Path

from fpdf import FPDF

ROOT = Path(__file__).resolve().parents[1]


def load(name: str):
    path = ROOT / name
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def pct(value) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float) and value <= 1:
        return f"{100 * value:.1f}%"
    return str(value)


class Report(FPDF):
    def footer(self):
        self.set_y(-12)
        self.set_font("Arial", "", 8)
        self.cell(0, 8, f"{self.page_no()}", align="C")


def write_line(pdf: Report, text: str, size: int = 11, style: str = "", gap: float = 6) -> None:
    pdf.set_font("Arial", style, size)
    pdf.multi_cell(0, gap, text)
    pdf.ln(1)


def headline(metrics: dict) -> str:
    if not metrics or "baseline" not in metrics:
        return "Metrics have not been measured yet."
    base_f1 = metrics["baseline"]["caption"]["macro_f1"]
    base_qa = metrics["baseline"]["qa"]["accuracy"]
    stage1 = metrics["stage1"]["caption"]["macro_f1"]
    stage2_qa = metrics["stage2"]["qa"]["accuracy"]
    stage2_cap = metrics["stage2"]["caption"]["macro_f1"]
    return (
        f"Baseline caption F1 {base_f1:.3f}, baseline QA {base_qa:.3f}. "
        f"Stage 1 caption F1 {stage1:.3f}. "
        f"Stage 2 QA {stage2_qa:.3f}, Stage 2 caption F1 {stage2_cap:.3f}. "
        "Direct SFT was not run."
    )


def main() -> None:
    metrics = load("results/validation_metrics.json") or {}
    report = ROOT / "report.md"
    body = report.read_text(encoding="utf-8") if report.exists() else "Report has not been written yet."
    pdf = Report()
    pdf.set_auto_page_break(auto=True, margin=16)
    pdf.add_font("Arial", "", r"C:\Windows\Fonts\arial.ttf")
    pdf.add_font("Arial", "B", r"C:\Windows\Fonts\arialbd.ttf")
    pdf.add_page()
    write_line(pdf, "IKIM multimodal Qwen training challenge", 16, "B", 8)
    write_line(pdf, "Results for Qwen/Qwen3.5-0.8B-Base", 12, "", 6)
    write_line(pdf, headline(metrics), 11)
    write_line(pdf, "Hardware: Intel i7-8650U, 32 GB RAM, float32 CPU. GeForce MX130 2 GB was not used.", 11)
    for paragraph in body.split("\n\n"):
        paragraph = paragraph.strip()
        if not paragraph:
            continue
        if paragraph.startswith("#"):
            write_line(pdf, paragraph.lstrip("# ").strip(), 13, "B", 7)
        else:
            write_line(pdf, paragraph.replace("**", ""), 10, "", 5)
    errors = load("results/error_dump.json") or {}
    misses = errors.get("stage2_qa") or []
    if misses:
        write_line(pdf, "Validation mistakes", 13, "B", 7)
        for row in misses[:8]:
            write_line(
                pdf,
                f"{row.get('family')} {row.get('layout')} {row.get('task_type')}: gold {row.get('gold')!s} prediction {row.get('prediction')!s}",
                10,
                "",
                5,
            )
    out = ROOT / "results" / "IKIM_Qwen35_results.pdf"
    out.parent.mkdir(parents=True, exist_ok=True)
    pdf.output(str(out))
    print(out)


if __name__ == "__main__":
    main()
