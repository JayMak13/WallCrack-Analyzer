"""Build the reader-facing PDF from a completed wall inspection."""

from io import BytesIO
from xml.sax.saxutils import escape

from reportlab.lib.colors import HexColor
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import (
    Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle,
)


INK = HexColor("#251E18")
MUTED = HexColor("#5E5349")
RUST = HexColor("#A6310E")
PAPER = HexColor("#F3ECE3")
LINE = HexColor("#E1D4C8")


def build_inspection_pdf(photo, wall_material, result, crack) -> bytes:
    classification = result["classification"]
    confidence = classification["primary_confidence"]
    severity = crack["severity"].value
    needs_review = crack["is_structural"] or crack["professional_needed"] or classification.get(
        "requires_professional_review", False
    )

    output = BytesIO()
    document = SimpleDocTemplate(
        output, pagesize=A4, leftMargin=42, rightMargin=42,
        topMargin=42, bottomMargin=52, title="Wall crack inspection report",
        author="Wall Crack Analyzer",
    )
    styles = {
        "eyebrow": ParagraphStyle("Eyebrow", fontName="Helvetica-Bold", fontSize=9, leading=12, textColor=RUST, spaceAfter=7),
        "title": ParagraphStyle("Title", fontName="Helvetica-Bold", fontSize=28, leading=32, textColor=INK, spaceAfter=8),
        "heading": ParagraphStyle("Heading", fontName="Helvetica-Bold", fontSize=14, leading=18, textColor=INK, spaceBefore=12, spaceAfter=5, keepWithNext=True),
        "body": ParagraphStyle("Body", fontName="Helvetica", fontSize=10.5, leading=15, textColor=INK, spaceAfter=5, alignment=TA_LEFT),
        "meta": ParagraphStyle("Meta", fontName="Helvetica", fontSize=9, leading=13, textColor=MUTED, spaceAfter=5),
    }

    def text(value, style="body"):
        return Paragraph(escape(str(value)), styles[style])

    def step(number, title, detail):
        label = Paragraph(f"<b>{number}. {escape(title)}</b>", styles["body"])
        return KeepTogether([label, text(detail), Spacer(1, 4)])

    photo_data = BytesIO()
    photo.save(photo_data, format="JPEG", quality=82)
    photo_data.seek(0)
    photo_scale = min(166 / photo.width, 144 / photo.height, 1)
    photo_block = Image(photo_data, width=photo.width * photo_scale, height=photo.height * photo_scale)
    photo_block.hAlign = "LEFT"
    urgency = crack["urgency"]
    if needs_review and not (crack["professional_needed"] or crack["is_structural"]):
        urgency = "Arrange a professional assessment before attempting repairs."
    summary = [
        text("SUGGESTED CRACK TYPE", "eyebrow"),
        text(crack["name"], "heading"),
        text(f"Severity: {severity}"),
        text(f"Classification confidence: {confidence:.0%}"),
    ]
    card = Table(
        [[[photo_block, Spacer(1, 5), text("Submitted wall photo", "meta")], summary]],
        colWidths=[190, document.width - 190],
    )
    card.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), PAPER),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("BOX", (0, 0), (-1, -1), 0.6, LINE),
        ("LINEBEFORE", (1, 0), (1, 0), 0.6, LINE),
        ("LEFTPADDING", (0, 0), (-1, -1), 12),
        ("RIGHTPADDING", (0, 0), (-1, -1), 12),
        ("TOPPADDING", (0, 0), (-1, -1), 10),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 10),
    ]))

    story = [
        text("WALL CRACK ANALYZER", "eyebrow"),
        text("Wall crack inspection report", "title"),
        text(f"{result['generated_at']:%d %B %Y, %H:%M}  |  Wall material: {wall_material}", "meta"),
        Spacer(1, 10),
        card,
        Spacer(1, 8),
        text("Classification confidence describes how closely the photo matches the suggested crack type. An on-site assessment is needed to determine structural safety.", "meta"),
        text("Recommended action", "heading"),
        text(urgency),
        text("Possible causes", "heading"),
    ]
    story.extend(text(f"• {cause}") for cause in crack["causes"][:3])
    story.extend([
        text("What to watch for", "heading"),
        text(crack["monitoring"]),
        PageBreak(),
        text("WALL CRACK ANALYZER", "eyebrow"),
        text("Your next steps", "title"),
        text("Use this checklist alongside the findings on page 1."),
    ])

    if needs_review:
        story.extend([
            step(1, "Keep a record", "Keep this report and the original photo. Record where the crack is and when you first noticed it."),
            step(2, "Arrange a professional assessment", "Share the photo and report with a qualified structural engineer. Follow the urgency guidance on page 1."),
            step(3, "Describe any changes", "Tell the engineer whether the crack has grown or whether you have noticed other changes nearby. Use the monitoring guidance on page 1."),
            step(4, "Discuss repairs after the assessment", "Ask the engineer to identify the cause and advise on the repair before you attempt any work."),
        ])
    else:
        story.extend([
            step(1, "Record the crack", "Keep the original photo and note the location and date so you can compare changes later."),
            step(2, "Check and monitor", crack["monitoring"]),
        ])
        method = next((option for option in crack["repair_methods"] if option["diy_possible"]), None)
        if method:
            story.extend([
                step(3, "Check whether a repair option fits", method["when_to_use"]),
                text(method["name"], "heading"),
                text(f"Materials: {', '.join(method['materials'])}"),
            ])
            story.extend(text(f"{index}. {instruction}") for index, instruction in enumerate(method["steps"], 1))
        else:
            story.append(step(3, "Discuss repair options", "Share the findings with a qualified professional if you need help choosing a repair."))

    def draw_footer(canvas, doc):
        canvas.setStrokeColor(LINE)
        canvas.line(doc.leftMargin, 42, A4[0] - doc.rightMargin, 42)
        canvas.setFillColor(MUTED)
        canvas.setFont("Helvetica", 8)
        canvas.drawString(doc.leftMargin, 28, "Photo-based screening  |  A qualified engineer can provide an on-site assessment.")
        canvas.drawRightString(A4[0] - doc.rightMargin, 28, str(doc.page))

    document.build(story, onFirstPage=draw_footer, onLaterPages=draw_footer)
    return output.getvalue()
