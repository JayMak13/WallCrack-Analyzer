"""Build the reader-facing PDF for a photo-only observation, not an inspection."""
from io import BytesIO
from xml.sax.saxutils import escape

from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

OBSERVATION_LIMIT = (
    "A photo cannot establish the cause, severity, or structural safety of a wall. "
    "No clear pattern does not rule out damage."
)
MEASUREMENT_LIMIT = (
    "No physical dimensions are reported. A reliable physical measurement needs "
    "a known scale in the same plane as the wall and an appropriate photo."
)

INK = HexColor("#251E18")
MUTED = HexColor("#5E5349")
RUST = HexColor("#A6310E")
PAPER = HexColor("#F3ECE3")
LINE = HexColor("#E1D4C8")


def build_inspection_pdf(photo, wall_material, result) -> bytes:
    output = BytesIO()
    document = SimpleDocTemplate(output, pagesize=A4, leftMargin=42, rightMargin=42,
                                 topMargin=42, bottomMargin=52, title="Wall photo observation report",
                                 author="Wall Crack Analyzer")
    styles = {
        "eyebrow": ParagraphStyle("Eyebrow", fontName="Helvetica-Bold", fontSize=9, leading=12, textColor=RUST, spaceAfter=7),
        "title": ParagraphStyle("Title", fontName="Helvetica-Bold", fontSize=28, leading=32, textColor=INK, spaceAfter=8),
        "heading": ParagraphStyle("Heading", fontName="Helvetica-Bold", fontSize=14, leading=18, textColor=INK, spaceBefore=12, spaceAfter=5, keepWithNext=True),
        "body": ParagraphStyle("Body", fontName="Helvetica", fontSize=10.5, leading=15, textColor=INK, spaceAfter=5),
        "meta": ParagraphStyle("Meta", fontName="Helvetica", fontSize=9, leading=13, textColor=MUTED, spaceAfter=5),
    }

    def text(value, style="body"):
        return Paragraph(escape(str(value)), styles[style])

    preview = photo.convert("RGB")
    preview.thumbnail((1600, 1600))
    preview.info.clear()
    photo_data = BytesIO()
    preview.save(photo_data, format="JPEG", quality=82)
    photo_data.seek(0)
    scale = min(166 / preview.width, 144 / preview.height, 1)
    photo_block = Image(photo_data, width=preview.width * scale, height=preview.height * scale)
    photo_block.hAlign = "LEFT"
    summary = [text("VISIBLE PATTERN", "eyebrow"), text(result["observation"], "heading"),
               text(result["method"], "meta")]
    card = Table([[[photo_block, Spacer(1, 5), text("Submitted wall photo", "meta")], summary]],
                 colWidths=[190, document.width - 190])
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
        text("Wall photo observation report", "title"),
        text(f"{result['generated_at']:%d %B %Y, %H:%M}  |  Wall material selected by you: {wall_material}", "meta"),
        Spacer(1, 10), card, Spacer(1, 8),
        text("What this report can and cannot show", "heading"),
        text(OBSERVATION_LIMIT),
        text("Shadows, wall texture, stains, joints, and perspective may resemble cracks or change a pattern."),
        text(MEASUREMENT_LIMIT),
        text("Keep a record", "heading"),
        text("Note the location and date. Keep the original photo and share it with a qualified structural engineer if you need an on-site assessment."),
        text("This report is not an inspection, safety clearance, or repair recommendation.", "meta"),
    ]

    def footer(canvas, doc):
        canvas.setStrokeColor(LINE)
        canvas.line(doc.leftMargin, 42, A4[0] - doc.rightMargin, 42)
        canvas.setFillColor(MUTED)
        canvas.setFont("Helvetica", 8)
        canvas.drawString(doc.leftMargin, 28, "Photo observations only  |  Not a structural assessment.")
        canvas.drawRightString(A4[0] - doc.rightMargin, 28, str(doc.page))

    document.build(story, onFirstPage=footer, onLaterPages=footer)
    return output.getvalue()
