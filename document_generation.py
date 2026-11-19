"""Phase 6 Word document assembly and screenshot caption generation."""

from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt


def fmt(sec):
    sec = int(sec)
    return f"{sec // 60:02d}:{sec % 60:02d}"


def screenshot_caption(step, timestamp):
    title = str(step.get("title", "")).strip()
    if title:
        return f"Illustration for {title} - at {fmt(timestamp)}"
    return f"Screenshot at {fmt(timestamp)}"


def _configure_styles(doc):
    normal = doc.styles["Normal"]
    normal.font.name = "Aptos"
    normal.font.size = Pt(10)

    title = doc.styles["Title"]
    title.font.name = "Aptos Display"
    title.font.size = Pt(24)

    for name, size in (("Heading 1", 16), ("Heading 2", 13)):
        style = doc.styles[name]
        style.font.name = "Aptos Display"
        style.font.size = Pt(size)


def _add_metadata(doc, guide):
    doc.core_properties.title = str(guide.get("title", "Process Guide"))
    doc.core_properties.subject = "Generated screen-recording how-to guide"


def build_section_document(guide, shots, out_path):
    doc = Document()
    _configure_styles(doc)
    _add_metadata(doc, guide)

    title = doc.add_heading(str(guide.get("title", "Process Guide")), 0)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER

    overview = str(guide.get("overview", "")).strip()
    if overview:
        overview_paragraph = doc.add_paragraph()
        overview_paragraph.paragraph_format.space_after = Pt(12)
        overview_paragraph.add_run(overview)

    prerequisites = [
        str(item).strip()
        for item in guide.get("prerequisites", [])
        if str(item).strip()
    ]
    if prerequisites:
        doc.add_heading("Before you start", 1)
        for prerequisite in prerequisites:
            doc.add_paragraph(prerequisite, style="List Bullet")

    doc.add_heading("Steps", 1)
    inserted_images = set()
    screenshot_count = 0

    for section_index, step in enumerate(guide["steps"], 1):
        doc.add_heading(
            f"Step {section_index}: {step['title']}",
            2,
        )
        doc.add_paragraph(step["description"])

        shot = shots.get(section_index)
        if not shot:
            continue

        shot_path = Path(shot)
        resolved = str(shot_path.resolve()).lower()
        if resolved in inserted_images:
            continue
        if not shot_path.exists():
            continue

        run = doc.add_paragraph().add_run()
        run.add_picture(str(shot_path), width=Inches(6))
        picture_paragraph = run._parent
        picture_paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER

        timestamp = float(
            step.get(
                "screenshot_sec",
                step.get("end_sec", 0),
            )
        )
        caption = doc.add_paragraph(screenshot_caption(step, timestamp))
        caption.alignment = WD_ALIGN_PARAGRAPH.CENTER
        for run in caption.runs:
            run.italic = True
            run.font.size = Pt(9)

        inserted_images.add(resolved)
        screenshot_count += 1

    doc.save(out_path)
    return {
        "sections": len(guide["steps"]),
        "screenshots": screenshot_count,
        "path": str(Path(out_path).resolve()),
    }
