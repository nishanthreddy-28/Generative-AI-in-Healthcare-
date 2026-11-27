"""Build a fictional upload and presenter guide; contains no patient records."""
from pathlib import Path
from xml.sax.saxutils import escape
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, PageBreak, Table, TableStyle

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output" / "pdf"
OUT.mkdir(parents=True, exist_ok=True)
TEAL = colors.HexColor("#176f73")
INK = colors.HexColor("#183b40")
PALE = colors.HexColor("#eaf3f3")
GRAY = colors.HexColor("#50626a")
styles = getSampleStyleSheet()
styles.add(ParagraphStyle(name="Hero", fontName="Helvetica-Bold", fontSize=28, leading=33, textColor=INK, spaceAfter=15))
styles.add(ParagraphStyle(name="Deck", fontName="Helvetica", fontSize=12, leading=18, textColor=GRAY, spaceAfter=16))
styles.add(ParagraphStyle(name="Section", fontName="Helvetica-Bold", fontSize=15, leading=20, textColor=TEAL, spaceBefore=15, spaceAfter=9))
styles.add(ParagraphStyle(name="Copy", fontName="Helvetica", fontSize=10.5, leading=15.5, textColor=INK, spaceAfter=9))
styles.add(ParagraphStyle(name="SmallCopy", fontName="Helvetica", fontSize=9, leading=13, textColor=GRAY, spaceAfter=7))
styles.add(ParagraphStyle(name="Lab", fontName="Courier", fontSize=11, leading=18, textColor=INK))

def p(text, style="Copy"):
    return Paragraph(text, styles[style])

def footer(canvas, doc):
    canvas.saveState()
    canvas.setStrokeColor(colors.HexColor("#cbdcde"))
    canvas.line(48, 44, doc.pagesize[0] - 48, 44)
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(GRAY)
    canvas.drawString(48, 30, "CLINICAGEN | PROJECT DEMONSTRATION | FICTIONAL DATA")
    canvas.drawRightString(doc.pagesize[0] - 48, 30, str(doc.page))
    canvas.restoreState()

def write_pdf(name, story, title):
    doc = SimpleDocTemplate(str(OUT / name), pagesize=(595.28, 841.89), rightMargin=48, leftMargin=48,
                            topMargin=48, bottomMargin=62, title=title, author="ClinicaGen project demonstration")
    doc.build(story, onFirstPage=footer, onLaterPages=footer)

reports = [
    ("2026-07-01", ["HbA1c 8.2 % 4.0-5.6", "Fasting glucose 146 mg/dL 70-99", "Hemoglobin 13.5 g/dL 12.0-16.0", "Creatinine 0.9 mg/dL 0.6-1.2", "TSH 2.1 mIU/L 0.4-4.0"]),
    ("2026-10-01", ["HbA1c 7.4 % 4.0-5.6", "Fasting glucose 128 mg/dL 70-99", "Hemoglobin 13.8 g/dL 12.0-16.0", "Creatinine 1.0 mg/dL 0.6-1.2", "TSH 2.3 mIU/L 0.4-4.0"]),
]
story = []
for index, (date, labs) in enumerate(reports):
    if index:
        story.append(PageBreak())
    story += [p("FICTIONAL DEMO REPORT", "SmallCopy"), p("ClinicaGen sample<br/>laboratory report", "Hero"),
              p("Software demonstration only. All values and clinical mentions below are invented. This is not an issued medical report.", "Deck"),
              p("Same fictional person across both pages. Demo record: DEMO-001."),
              p(f"Report date: {date}", "Section"), p("Laboratory findings", "Section"),
              p("Each row lists test, result, unit and a fictional printed reference range. These ranges are demo inputs, not personal treatment targets.", "SmallCopy")]
    rows = [[p(escape(line), "Lab")] for line in labs]
    table = Table(rows, colWidths=[499], hAlign="LEFT")
    table.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), PALE), ("BOX", (0, 0), (-1, -1), 0.6, colors.HexColor("#cbdcde")),
                               ("LINEBELOW", (0, 0), (-1, -2), 0.3, colors.white), ("LEFTPADDING", (0, 0), (-1, -1), 12),
                               ("TOPPADDING", (0, 0), (-1, -1), 9), ("BOTTOMPADDING", (0, 0), (-1, -1), 9)]))
    story += [table, p("Recorded clinical mentions", "Section"), p("Diagnosis: Type 1 diabetes; no nephropathy"),
              p("Medication: Insulin glargine 12 units nightly"),
              p("The medication line is a fictional documented mention, not a prescription or dose recommendation. The report date does not establish diagnosis onset or current medication use.", "SmallCopy"),
              Spacer(1, 14), p("DEMONSTRATION USE ONLY - NO REAL PATIENT DATA", "SmallCopy")]
write_pdf("ClinicaGen_Fictional_Demo_Reports.pdf", story, "ClinicaGen fictional demonstration reports")
for i, (date, labs) in enumerate(reports, 1):
    (OUT / f"demo_report_{i}.txt").write_text("\n".join([f"Report date: {date}", *labs, "Diagnosis: Type 1 diabetes; no nephropathy", "Medication: Insulin glargine 12 units nightly", "Fictional software demonstration only."]) + "\n", encoding="utf-8")

story = [p("PRESENTER WALKTHROUGH | 15 OCTOBER 2026", "SmallCopy"), p("ClinicaGen<br/>project demonstration", "Hero"),
         p("Medical report explanation, traceable evidence and experimental diabetes research in one local application.", "Deck"),
         p('Open the app: <link href="http://127.0.0.1:8501" color="#176f73">http://127.0.0.1:8501</link>', "Section"),
         p("This address works on the computer running the local server. Keep the server running during your presentation."),
         p("Suggested opening", "Section"),
         p('"ClinicaGen helps a user read a medical report, review extracted facts and see explanations linked to sources. It keeps reported measurements separate from experimental glucose simulations. The user must check the extraction before generating an explanation."'),
         p("A 7-minute demonstration", "Section"),
         p("<b>Minute 1:</b> Introduce the five phases and the review-first workflow.<br/><b>Minutes 2-4:</b> Upload the fictional PDF, review the extraction and generate the cited explanation.<br/><b>Minute 5:</b> Show the timeline, ask a supported question and download the findings.<br/><b>Minute 6:</b> Explain the glucose input contract and the experimental model comparator.<br/><b>Minute 7:</b> State the evaluation results and the remaining production work."),
         p("Demo materials", "Section"),
         p("<b>ClinicaGen_Fictional_Demo_Reports.pdf:</b> two dated pages for the same invented person; upload this file to show comparisons.<br/><b>demo_report_1.txt / demo_report_2.txt:</b> plain-text fallback files. Upload both together, or paste one for a single-report snapshot."),
         p("Use the provided invented data for the presentation. No API key or paid LLM call is required for the core walkthrough.", "SmallCopy"),
         PageBreak(), p("01 / LIVE WALKTHROUGH", "SmallCopy"), p("From report to evidence", "Hero"),
         p("1. Upload and read", "Section"),
         p('Select <b>My medical reports</b>. Upload <b>ClinicaGen_Fictional_Demo_Reports.pdf</b> and click <b>Read report</b>. Leave the paste field empty when uploading. Alternatively, click <b>Try a fictional example</b> for the built-in single-report example.'),
         p("2. Verify the extraction", "Section"),
         p("Expand both pages. Compare dates, values, units, ranges, diagnosis assertions and dose text with the original. The supplied PDF contains five numeric results per page, ten in total. Confirm that <b>no nephropathy</b> retains its negated assertion."),
         p('Check <b>I checked the values...</b>. If the app asks, confirm that all reports belong to the same fictional patient. Click <b>Explain reviewed findings</b>.'),
         p("3. Explain the result", "Section"),
         p("Show the patient summary and one expanded laboratory result with its report location and linked source. The app should flag four results outside their printed ranges: HbA1c and fasting glucose on each page. These flags compare report values with report ranges; they do not establish a new diagnosis."),
         p("4. Show time and questions", "Section"),
         p('Open <b>Timeline</b>. HbA1c changes from 8.2% to 7.4%, and fasting glucose from 146 to 128 mg/dL between the supplied dates. Describe these as numeric comparisons; the app does not prove that a treatment caused the change. Open <b>Questions</b> and try <b>Explain HbA1c</b>.'),
         p("5. Download and demonstrate review control", "Section"),
         p('Open <b>Sources &amp; downloads</b> and download the explanation and structured findings. Edit a value in the transcription to demonstrate that previous results disappear until the changed report is checked again. Use <b>Clear reports and API key</b> to reset.'),
         PageBreak(), p("02 / ARCHITECTURE AND RESEARCH", "SmallCopy"), p("Explain the five phases", "Hero")]
phase_rows = [
    ("Phase 1", "Prepare data", "Raw records, data quality and daily sensor features. The historical multimodal dataset retains documented preprocessing limitations."),
    ("Phase 2", "Encode patterns", "A variational autoencoder maps observed windows into a latent representation. A latent vector is not a validated clinical risk score."),
    ("Phase 3", "Generate / forecast", "Historical conditional generators and forecasters; a separate corrected CGM release uses its own training, validation, calibration and test groups."),
    ("Phase 4", "Retrieve evidence", "Retrieve from a small curated source corpus and preserve citations. Current serving does not provide similar-patient retrieval."),
    ("Phase 5", "Integrate and review", "Upload, local extraction/OCR, mandatory review, explanation, timeline, questions, exports and separate research workspaces."),
]
for phase, title, body in phase_rows:
    story += [p(f"{phase} - {title}", "Section"), p(body)]
story += [p("How to demonstrate glucose simulation honestly", "Section"),
          p('Open <b>My glucose simulation</b> and leave <b>Measured CGM (corrected release)</b> selected. Show the CSV template: <b>timestamp,glucose_mg_dl</b>. This route requires at least 30 consecutive days with 64 occupied 15-minute bins per day, reviewed measured mg/dL values and one person with type 1 diabetes.'),
          p("The fictional laboratory PDF does not supply this sensor history. Do not invent readings or confirm synthetic values as measured data. If you have an authorized, reviewed measured history, validate it and run the corrected simulation. Show the observed history, neural central path and historical-mean comparator together. Otherwise, use this screen to explain the required inputs."),
          PageBreak(), p("03 / EVALUATION AND DISCUSSION", "SmallCopy"), p("What you can claim", "Hero"),
          p("Demonstrated capability", "Section"),
          p("A working local research prototype that extracts supported English report facts, requires review and presents source-linked explanations. It runs an experimental CGM model only when a separate sensor history satisfies its input contract. Optional LLM organization requires explicit consent and an API credential."),
          p("Model results to present", "Section"),
          p("The corrected release used patient-disjoint groups: 187 training, 47 validation, 39 calibration and 39 test patients. The neural model narrowly won validation, but on the held-out test set its daily mean-glucose MAE was <b>23.97 mg/dL</b>, compared with <b>23.33 mg/dL</b> for the past-30-day mean. The neural model has not established superiority over that simple comparator."),
          p("Nominal 80% marginal intervals achieved approximately <b>77.44% glucose coverage</b> on the test set. This is not a guarantee for an individual or an entire future trajectory. Sensitivity paths are experimental and do not model causal responses to insulin, food or illness."),
          p("Likely viva questions", "Section"),
          p("<b>Why require review?</b> PDF extraction, OCR and bounded clinical parsing can make mistakes; source text and provenance let the user check them.<br/><b>Why a VAE?</b> It provides a compact pattern representation. Whether that representation improves forecasting requires ablation studies and stronger validation.<br/><b>Does retrieval prevent all errors?</b> No. The corpus is limited, and citations do not establish that every relevant clinical issue was found.<br/><b>Is this production ready?</b> It is suitable for a controlled research demonstration. Clinical validation, external evaluation, identity and access controls, operational hardening and data-rights review remain."),
          p("Where to find the supporting detail", "Section"),
          p("Model evaluation: docs/CGM_MODEL_CARD.md<br/>Full code review: docs/CURRENT_CODEBASE_REVIEW_20261012.md<br/>Run instructions: docs/RUN_AND_DEPLOY.md", "SmallCopy"),
          p("Restart command", "Section"), p("python -m streamlit run app.py", "Lab"),
          p("Run from the BTP project folder. Then open the local browser address on page 1.", "SmallCopy")]
write_pdf("ClinicaGen_Project_Demonstration_Guide.pdf", story, "ClinicaGen project demonstration guide")
print("Created two PDFs and two fictional text fallback files in", OUT)

