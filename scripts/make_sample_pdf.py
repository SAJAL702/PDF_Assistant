"""Rebuild the included fictional PDF (optional: pip install reportlab).

The app does not require ReportLab: the completed PDF is included in the ZIP.
"""

from pathlib import Path

import reportlab
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, PageBreak
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

FONT_DIR = Path(reportlab.__file__).parent / "fonts"
pdfmetrics.registerFont(TTFont("SampleSans", str(FONT_DIR / "Vera.ttf")))
pdfmetrics.registerFont(TTFont("SampleSans-Bold", str(FONT_DIR / "VeraBd.ttf")))

ROOT = Path(__file__).resolve().parent.parent
TARGET = ROOT / "samples" / "fictional-service-agreement.pdf"

PAGES = [
    ("Services and payment", [
        ("1. Parties and term", "This fictional Service Agreement is between Cedar Analytics Studio (Provider) and Harbor Retail Labs (Client). The agreement starts on 1 January 2027 and ends on 31 December 2027 unless ended earlier under Section 4. All names, dates and commercial terms in this sample are invented for software testing."),
        ("2. Services", "The Provider will prepare one monthly sales dashboard and one written performance summary using data supplied by the Client. The Client will provide its monthly sales export by the fifth business day of the next month. The Provider will deliver the dashboard and summary within ten business days after receiving the complete export."),
        ("3. Fees and invoices", "The monthly service fee is INR 35,000. The Provider will issue an invoice at the end of each calendar month. The Client must pay each undisputed invoice within 30 calendar days after receiving it. The Client must notify the Provider in writing of a disputed invoice item within 10 calendar days of receipt. Undisputed amounts remain payable by their original due date."),
    ]),
    ("Ending the agreement", [
        ("4. Termination without cause", "Either party may terminate this agreement without cause by giving the other party at least 60 calendar days of written notice. Services and payment obligations continue during the notice window unless both parties agree otherwise in writing."),
        ("5. Material breach", "A party may terminate for material breach if the other party fails to remedy the breach within 14 calendar days after receiving a written notice that describes the breach. If the breach is remedied within those 14 calendar days, that notice does not by itself end the agreement."),
        ("6. Handover and final payment", "Within five business days after termination takes effect, the Provider will deliver completed dashboard files and the latest available performance summary to the Client. The Client must pay for services actually performed before the termination date. Prepaid fees for services not performed after the termination date will be refunded within 15 calendar days."),
    ]),
    ("Information and work product", [
        ("7. Confidential information", "Each party must keep the other party's nonpublic business information confidential and use it only to perform this agreement. This duty continues for two years after the agreement ends. Within 10 business days after the other party requests it following termination, each party must return or delete the other party's confidential information, except one archival copy required for legal recordkeeping. Any retained copy remains subject to the confidentiality duty."),
        ("8. Work product", "After the Client pays all amounts due for a completed dashboard and performance summary, the Client owns those final deliverables. The Provider retains ownership of tools, templates and code created before this agreement. The Client receives a nonexclusive right to use such preexisting materials only as incorporated in the delivered work."),
        ("9. Written changes", "Any change to the services, fees or other terms must be recorded in writing and accepted by both parties. Email acceptance from each party's designated contact is sufficient for this fictional sample."),
    ]),
]


def footer(canvas, doc):
    width, height = A4
    canvas.saveState()
    canvas.setFillColor(colors.HexColor("#0B6D66"))
    canvas.rect(0, height - 11, width, 11, fill=1, stroke=0)
    canvas.setStrokeColor(colors.HexColor("#D7E1DE"))
    canvas.line(52, 47, width - 52, 47)
    canvas.setFont("SampleSans", 8)
    canvas.setFillColor(colors.HexColor("#5C6F72"))
    canvas.drawString(52, 31, "FICTIONAL SAMPLE  |  Created for retrieval testing")
    canvas.drawRightString(width - 52, 31, f"PDF page {doc.page} / 3")
    canvas.restoreState()


def main():
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    styles = {
        "eyebrow": ParagraphStyle("eyebrow", fontName="SampleSans-Bold", fontSize=8, leading=12, textColor=colors.HexColor("#0B6D66"), spaceAfter=14),
        "title": ParagraphStyle("title", fontName="SampleSans-Bold", fontSize=28, leading=32, textColor=colors.HexColor("#142F3A"), spaceAfter=12),
        "subtitle": ParagraphStyle("subtitle", fontName="SampleSans", fontSize=12, leading=17, textColor=colors.HexColor("#5C6F72"), spaceAfter=27),
        "heading": ParagraphStyle("heading", fontName="SampleSans-Bold", fontSize=12, leading=17, textColor=colors.HexColor("#142F3A"), spaceAfter=7, keepWithNext=True),
        "body": ParagraphStyle("body", fontName="SampleSans", fontSize=10.5, leading=16, textColor=colors.HexColor("#33464C"), spaceAfter=23, alignment=TA_LEFT),
    }
    flow = []
    for index, (subtitle, sections) in enumerate(PAGES):
        if index:
            flow.append(PageBreak())
        flow.append(Paragraph("CONTRACT RAG ASSISTANT / SAMPLE DOCUMENT", styles["eyebrow"]))
        flow.append(Paragraph("Service Agreement", styles["title"]))
        flow.append(Paragraph(subtitle, styles["subtitle"]))
        for title, text in sections:
            flow.append(Paragraph(title, styles["heading"]))
            flow.append(Paragraph(text, styles["body"]))
    doc = SimpleDocTemplate(str(TARGET), pagesize=A4, leftMargin=52, rightMargin=52,
                            topMargin=51, bottomMargin=66, title="Fictional Service Agreement",
                            author="Contract RAG Assistant sample")
    doc.build(flow, onFirstPage=footer, onLaterPages=footer)
    print(TARGET)


if __name__ == "__main__":
    main()
