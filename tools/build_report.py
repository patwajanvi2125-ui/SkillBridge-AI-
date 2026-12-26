"""
Builds Project_Report.pdf from the real project: the numbers come from
analyzer.py and jobs_dataset.csv, the test table comes from a fresh pytest run,
and the images come from the screenshots folder.

Run from the project folder:  python tools/build_report.py

Your details: either type them into the boxes on the finished cover page, or
fill in STUDENT below and run this script again.
"""
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

from reportlab.graphics.shapes import Drawing, Line, Polygon, Rect, String
from reportlab.lib.colors import HexColor, white
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase.pdfmetrics import stringWidth
from reportlab.platypus import (BaseDocTemplate, Flowable, Frame, Image, KeepTogether, NextPageTemplate, PageBreak,
                                PageTemplate, Paragraph, Spacer, Table, TableStyle)

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import analyzer as az  # noqa: E402

STUDENT = {"Student name": "", "Roll number": "", "Department and college": "", "AI coding tool used": "",
           "GitHub repository link": ""}

NAVY, INDIGO, GREEN = HexColor("#0F172A"), HexColor("#4F46E5"), HexColor("#059669")
MUTED, LINE, SOFT, PALE = HexColor("#475569"), HexColor("#CBD5E1"), HexColor("#F1F5F9"), HexColor("#E0E7FF")
MARGIN = 18 * mm
WIDTH = A4[0] - 2 * MARGIN

body = ParagraphStyle("body", fontName="Helvetica", fontSize=10.5, leading=15.2, textColor=NAVY, spaceAfter=7)
h1 = ParagraphStyle("h1", fontName="Helvetica-Bold", fontSize=18, leading=23, textColor=NAVY, spaceBefore=16, spaceAfter=9, keepWithNext=1)
h2 = ParagraphStyle("h2", fontName="Helvetica-Bold", fontSize=12.5, leading=16, textColor=INDIGO, spaceBefore=8, spaceAfter=5, keepWithNext=1)
bullet = ParagraphStyle("bullet", parent=body, leftIndent=13, bulletIndent=2, spaceAfter=4)
cell = ParagraphStyle("cell", parent=body, fontSize=9.5, leading=12.6, spaceAfter=0)
head = ParagraphStyle("head", parent=cell, fontName="Helvetica-Bold", textColor=white)
caption = ParagraphStyle("caption", parent=body, fontSize=9.5, leading=12.5, textColor=MUTED, spaceBefore=4, spaceAfter=11)
formula = ParagraphStyle("formula", parent=body, fontName="Courier-Bold", fontSize=10, leading=14.5, alignment=TA_CENTER,
                         backColor=SOFT, borderPadding=8, spaceBefore=9, spaceAfter=15)
code = ParagraphStyle("code", parent=body, fontName="Courier", fontSize=9.5, leading=14, backColor=SOFT, borderPadding=8,
                      spaceBefore=9, spaceAfter=15)
story: list = []


# ------------------------------------------------------------ helpers ---
def P(text, style=body):
    story.append(Paragraph(text, style))


def B(*items):
    story.extend(Paragraph(i, bullet, bulletText="\u2022") for i in items)


def table(rows, widths, repeat=1):
    data = [[Paragraph(str(c), head if r == 0 else cell) for c in row] for r, row in enumerate(rows)]
    t = Table(data, colWidths=[w * WIDTH for w in widths], repeatRows=repeat)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), NAVY), ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [white, SOFT]), ("LINEBELOW", (0, 0), (-1, -1), 0.4, LINE),
        ("LEFTPADDING", (0, 0), (-1, -1), 7), ("RIGHTPADDING", (0, 0), (-1, -1), 7),
        ("TOPPADDING", (0, 0), (-1, -1), 5), ("BOTTOMPADDING", (0, 0), (-1, -1), 5.5)]))
    story.extend([t, Spacer(1, 10)])


def bars(labels, values, width, label_width, row=15.5):
    """A small horizontal bar chart with the value at the end of each bar."""
    d = Drawing(width, row * len(labels) + 4)
    scale = (width - label_width - 26) / max(values)
    for i, (label, value) in enumerate(zip(labels, values)):
        y = row * (len(labels) - 1 - i) + 4
        d.add(String(label_width - 6, y + 2.2, label, fontName="Helvetica", fontSize=9, fillColor=NAVY, textAnchor="end"))
        d.add(Rect(label_width, y, value * scale, 9.5, fillColor=INDIGO, strokeColor=None))
        d.add(String(label_width + value * scale + 5, y + 2, str(value), fontName="Helvetica", fontSize=9, fillColor=NAVY))
    return d


def box(d, x, y, w, h, title, lines, fill=white, ink=NAVY, stroke=LINE):
    d.add(Rect(x, y, w, h, rx=5, ry=5, fillColor=fill, strokeColor=stroke, strokeWidth=0.9))
    top = y + h / 2 + (len(lines) * 11.5) / 2 - 3
    d.add(String(x + w / 2, top, title, fontName="Helvetica-Bold", fontSize=9.8, fillColor=ink, textAnchor="middle"))
    for i, text in enumerate(lines):
        d.add(String(x + w / 2, top - 12 * (i + 1), text, fontName="Helvetica", fontSize=8.8, fillColor=ink, textAnchor="middle"))


def arrow(d, x1, y1, x2, y2, dashed=False):
    d.add(Line(x1, y1, x2, y2, strokeColor=MUTED, strokeWidth=1.1, strokeDashArray=[4, 3] if dashed else None))
    if x1 == x2:
        s = 4 if y2 < y1 else -4
        d.add(Polygon([x2, y2, x2 - 3.5, y2 + s * 1.5, x2 + 3.5, y2 + s * 1.5], fillColor=MUTED, strokeColor=None))
    else:
        s = 4 if x2 < x1 else -4
        d.add(Polygon([x2, y2, x2 + s * 1.5, y2 - 3.5, x2 + s * 1.5, y2 + 3.5], fillColor=MUTED, strokeColor=None))


def architecture():
    d = Drawing(WIDTH, 296)
    w, gap = 150, (WIDTH - 450) / 2
    c1, c2, c3 = 0, 150 + gap, 300 + 2 * gap
    box(d, c1, 246, w, 46, "Resume", ["PDF, TXT or pasted text"], PALE)
    box(d, c2, 246, w, 46, "Job description", ["Pasted, sample or dataset role"], PALE)
    box(d, c3, 246, w, 46, "jobs_dataset.csv", [f"{STATS['roles']} fresher role profiles"], PALE)
    box(d, c1, 176, w, 46, "Text extraction", ["pypdf, with file checks"])
    box(d, c2, 176, w, 46, "Skill normalization", [f"{len(az.SKILLS)} skills and their aliases"])
    box(d, c3, 176, w, 46, "TF-IDF vectorizer", ["1-2 word phrases, all roles"])
    box(d, c1, 100, w, 52, "ATS audit", ["10 structure checks", "20% of the score"])
    box(d, c2, 100, w, 52, "Skill overlap", ["Core 80%, bonus 20%", "50% of the score"])
    box(d, c3, 100, w, 52, "Cosine similarity", ["Raw and scaled value", "30% of the score"])
    box(d, c1, 8, w * 2 + gap, 62, "Streamlit dashboard", ["Match score, skill gaps, ATS checklist, role ranking,", "4-week roadmap, insights and report download"], NAVY, white, NAVY)
    box(d, c3, 8, w, 62, "Optional GenAI", ["Gemini or Groq, user's key", "Offline version on failure"], white, NAVY, INDIGO)
    m = w / 2
    arrow(d, c1 + m, 246, c1 + m, 222); arrow(d, c2 + m, 246, c2 + m, 222); arrow(d, c3 + m, 246, c3 + m, 222)
    arrow(d, c1 + w, 199, c2, 199); arrow(d, c2 + w, 199, c3, 199)
    arrow(d, c1 + m, 176, c1 + m, 152); arrow(d, c2 + m, 176, c2 + m, 152); arrow(d, c3 + m, 176, c3 + m, 152)
    arrow(d, c1 + m, 100, c1 + m, 70); arrow(d, c2 + m, 100, c2 + m, 70)
    d.add(Line(c3 + m, 100, c3 + m, 85, strokeColor=MUTED, strokeWidth=1.1))
    d.add(Line(c3 + m, 85, c2 + w - 14, 85, strokeColor=MUTED, strokeWidth=1.1)); arrow(d, c2 + w - 14, 85, c2 + w - 14, 70)
    arrow(d, c3, 39, c2 + w, 39, dashed=True)
    return d


class CoverFields(Flowable):
    """Boxes on the cover that can be typed into with any PDF reader."""

    def wrap(self, *_):
        return WIDTH, 32 * len(STUDENT)

    def draw(self):
        c = self.canv
        for i, (label, value) in enumerate(STUDENT.items()):
            y = 32 * (len(STUDENT) - 1 - i) + 6
            c.setFont("Helvetica-Bold", 10.5); c.setFillColor(NAVY)
            c.drawString(0, y + 6, label)
            if value:
                c.setFont("Helvetica", 10.5); c.drawString(150, y + 6, value)
            else:
                c.acroForm.textfield(name=label.lower().replace(" ", "_"), tooltip=label, x=150, y=y, width=WIDTH - 150,
                                     height=21, fontName="Helvetica", fontSize=10.5, borderColor=LINE, fillColor=white,
                                     textColor=NAVY, borderWidth=0.8, forceBorder=True, relative=True)


def screenshot(name, text):
    w = WIDTH
    img = Image(str(ROOT / "screenshots" / f"{name}.png"), width=w, height=w * 900 / 1440)
    img = Table([[img]], colWidths=[w], style=[("BOX", (0, 0), (-1, -1), 0.6, LINE), ("LEFTPADDING", (0, 0), (-1, -1), 0),
                ("RIGHTPADDING", (0, 0), (-1, -1), 0), ("TOPPADDING", (0, 0), (-1, -1), 0), ("BOTTOMPADDING", (0, 0), (-1, -1), 0)])
    return KeepTogether([img, Paragraph(text, caption)])


def run_tests():
    """Run the test suite and count the results of each test class."""
    with tempfile.TemporaryDirectory() as folder:
        xml = Path(folder) / "result.xml"
        subprocess.run([sys.executable, "-m", "pytest", "test_app.py", "-q", f"--junitxml={xml}"], cwd=ROOT,
                       capture_output=True, check=False)
        cases = ET.parse(xml).getroot().iter("testcase")
        total, failed = Counter(), Counter()
        for case in cases:
            group = case.get("classname").split(".")[-1]
            total[group] += 1
            failed[group] += case.find("failure") is not None or case.find("error") is not None
    return total, failed


# ------------------------------------------------- facts from the project ---
jobs = az.load_jobs()
STATS = az.dataset_stats(jobs)
resume = az.extract_text("sample.pdf", (ROOT / "sample_resumes" / "sample_fresher_resume.pdf").read_bytes())
jd = (ROOT / "sample_resumes" / "sample_jd.txt").read_text(encoding="utf-8")
R = az.analyze(resume, jd, jobs)
top_roles = az.recommend_roles(resume, jobs, 5)
total, failed = run_tests()
n_tests, n_failed = sum(total.values()), sum(failed.values())

# ------------------------------------------------------------------ cover ---
P("This project compares a resume with a job description, scores the match, lists the missing skills and turns them into a "
  "4-week learning plan. It also recommends suitable entry-level roles. It works offline. A free Gemini or Groq key adds "
  "AI-written bullet points, interview questions and a cover letter.",
  ParagraphStyle("lead", parent=body, fontSize=11.5, leading=17, spaceAfter=20))
story.append(CoverFields())
story += [Spacer(1, 10), Paragraph("Click a box to type your details, then save the file.", caption)]
story += [NextPageTemplate("page"), PageBreak()]

# --------------------------------------------------------------- overview ---
P("1. Project overview", h1)
P("Problem", h2)
P("Freshers often send the same resume to every job. They rarely know which skills a job expects, how well their resume matches, "
  "or what to learn first. A single score without an explanation does not help them to improve.")
P("Solution", h2)
P("SkillBridge AI explains every point of its score. It shows which skills matched, which are missing and which parts of the resume "
  "need work, and then it suggests what to learn, in what order and where.")
P("Main features", h2)
B("<b>Resume analyzer:</b> a 0-100% match score built from three visible parts, with a list of fixes.",
  "<b>Job recommender:</b> the 5-10 best-fitting roles out of " + str(STATS["roles"]) + " profiles.",
  "<b>Skill-gap roadmap:</b> a 4-week plan with free resources and a projected score that updates as skills are ticked.",
  "<b>Market insights:</b> the most requested skills, the role categories and a searchable dataset.",
  "<b>GenAI Studio (optional):</b> bullet rewrites, interview questions and a cover letter, with an offline version of each.",
  "<b>Viva guide:</b> a page inside the app that explains each step in simple words.")
P("How the project meets the submission guidelines", h2)
table([["Requirement", "Where it is met"],
       ["Topic", "Topic 9, GenAI: AI Resume Analyzer and Job Recommendation System"],
       ["1. Code file", "app.py, analyzer.py and llm_helper.py"],
       ["2. Dataset", f"jobs_dataset.csv, {STATS['roles']} rows and {len(jobs.columns)} columns"],
       ["3. Requirements file", "requirements.txt"],
       ["4. Project report", "This document, with an overview and real screenshots of the interface and output"],
       ["Recommended technologies", "Python, Pandas, NumPy, Scikit-learn, Plotly and Streamlit"],
       ["Working and tested", f"{n_tests - n_failed} of {n_tests} automated tests passed (section 6)"]], [0.32, 0.68])
story.append(PageBreak())

# ----------------------------------------------------------- architecture ---
P("2. Architecture", h1)
P("The interface, the analysis and the AI calls are kept in separate files. The analysis can therefore be tested without opening "
  "the app, and the app keeps working when the AI service does not.")
story += [Spacer(1, 4), architecture()]
P("Figure 1. Data flow. The dashed line shows the only step that needs the internet, and it is optional.", caption)
table([["File", "Purpose"],
       ["app.py", "Streamlit interface: five tabs, the sidebar and the charts"],
       ["analyzer.py", "File reading, skill matching, scoring, ATS audit, role ranking and roadmap"],
       ["llm_helper.py", "Optional Gemini and Groq calls, prompts, error handling and the number check"],
       ["jobs_dataset.csv", "Curated fresher and entry-level role profiles"],
       ["sample_resumes/", "A fictional sample resume (PDF) and a sample job description (TXT)"],
       ["test_app.py", "Automated tests"],
       ["tools/", "Scripts that create the sample PDF, the screenshots and this report"]], [0.26, 0.74])
story.append(PageBreak())

# ---------------------------------------------------------------- dataset ---
P("3. Dataset and exploration", h1)
P(f"The dataset has <b>{STATS['roles']} role profiles</b> in <b>{STATS['categories']} categories</b>. They name <b>{STATS['skills']} "
  f"different skills</b>, with an average of <b>{STATS['avg_skills']} skills per role</b>. The profiles were written by hand for this "
  "project to describe typical entry-level roles. They were not copied from job sites, so the counts below describe this dataset "
  "and are not a survey of the job market.")
demand, cats = STATS["demand"].head(12), STATS["by_category"]
half = WIDTH / 2 - 6
story.append(Table([[Paragraph("Most requested skills (number of roles)", h2), Paragraph("Roles by category", h2)],
                    [bars(list(demand.index), [int(v) for v in demand], half, 98), bars(list(cats.index), [int(v) for v in cats], half, 118)]],
                   colWidths=[WIDTH / 2] * 2, style=[("LEFTPADDING", (0, 0), (-1, -1), 0), ("VALIGN", (0, 0), (-1, -1), "TOP")]))
P("Figure 2. Skill demand and role distribution, calculated from jobs_dataset.csv.", caption)
P(f"Python appears in {demand['Python']} of {STATS['roles']} roles, Git in {demand['Git']} and SQL in {demand['SQL']}. In this dataset, "
  "these three skills are the safest starting point for a fresher.")
table([["Column", "Meaning"],
       ["role_id, job_title, category", "Identifier, name and track of the role"],
       ["experience_level", "Internship, Fresher (0-1 yr) or Entry level (0-2 yrs)"],
       ["core_skills", "Must-have skills, separated by semicolons"],
       ["bonus_skills, tools_and_frameworks", "Good-to-have skills and tools. Both count as bonus."],
       ["job_summary", "One sentence about the daily work"],
       ["learning_resources", "Free pages, stored as 'Title | URL'"]], [0.38, 0.62])
story.append(PageBreak())

# ------------------------------------------------------------ methodology ---
P("4. Method", h1)
P("4.1 Skill normalization", h2)
P(f"A dictionary of {len(az.SKILLS)} skills maps different spellings to one name: JS to JavaScript, ML to Machine Learning, Postgres to "
  "PostgreSQL and Sklearn to Scikit-learn. Only whole words match, so Java is not found inside JavaScript. Short forms such as ML "
  "count only in capitals. In a job description, skills under a heading such as 'Good to have' are treated as bonus skills.")
P("4.2 TF-IDF and cosine similarity", h2)
P("TF-IDF turns a text into numbers. A term gets a high value when it is frequent in this text and rare in the others. The model uses "
  "single words and two-word phrases, removes English stop words, and learns from all role profiles. Cosine similarity then "
  "compares the directions of the two vectors:")
P("cosine(A, B) = (A \u00b7 B) / (|A| \u00d7 |B|)", formula)
P(f"Two different documents stay far below 1. In our measurements an unrelated profile scored 0.00, the sample resume {R['cosine']:.2f} "
  f"and the same resume tailored to the job 0.22. A cosine of {az.COSINE_FULL_MARKS} or more therefore earns full marks. This limit was "
  "chosen by hand, and the app always shows the raw value next to the scaled one.")
P("4.3 Score", h2)
P("Overall = 0.50 \u00d7 Skills + 0.30 \u00d7 Similarity + 0.20 \u00d7 ATS", formula)
P("Worked example with the sample resume and the sample job description:")
s, m, a = R["skill_score"], R["similarity_score"], R["ats_score"]
table([["Part", "Calculation", "Score", "Points"],
       ["Skills", f"80 \u00d7 {len(R['matched_core'])}/{len(R['core'])} core + 20 \u00d7 {len(R['matched_bonus'])}/{len(R['bonus'])} bonus", f"{s:.1f}", f"{0.5 * s:.1f}"],
       ["Similarity", f"{R['cosine']:.3f} / {az.COSINE_FULL_MARKS} \u00d7 100", f"{m:.1f}", f"{0.3 * m:.1f}"],
       ["ATS structure", "Ten checks", f"{a:.1f}", f"{0.2 * a:.1f}"],
       ["<b>Overall</b>", "", "", f"<b>{R['overall']:.1f}</b>"]], [0.2, 0.5, 0.15, 0.15])
P("4.4 ATS structure audit", h2)
P("Ten checks look at the parts that automated resume readers and recruiters usually expect. They add up to 100 points.")
checks = R["ats"]["checks"]
table([["Check", "Points", "Check", "Points"]] + [[checks[i]["name"], checks[i]["points"], checks[i + 5]["name"], checks[i + 5]["points"]]
                                                 for i in range(5)], [0.36, 0.14, 0.36, 0.14])
P("4.5 Role recommender", h2)
P("Each role gets a match value of 60% skill overlap and 40% scaled text similarity. For the sample resume the top five are:")
table([["Role", "Category", "Match"]] + [[r["job_title"], r["category"], f"{r['match']:.0f}%"] for _, r in top_roles.iterrows()], [0.46, 0.38, 0.16])
P("4.6 Roadmap", h2)
P(f"Missing core skills come first, then bonus skills. The plan teaches up to {az.SKILLS_PER_WEEK} skills a week for three weeks, "
  "foundations before advanced topics. Week 4 is for a small project and interview practice. The projected score assumes that every "
  "planned skill is learned and shown on the resume, while similarity and ATS stay the same.")

# ------------------------------------------------------------------ genai ---
P("4.7 Optional GenAI", h2)
P("The app calls the Gemini or Groq REST API with the user's own free-tier key. It uses the main idea of retrieval augmented "
  "generation (RAG) in a simple form: the offline matcher finds the matched and missing skills first, and the prompt then gives them "
  "to the model together with the resume and the job. A vector database is not needed, because everything fits into one prompt.")
table([["Risk", "Protection"],
       ["Invented experience or numbers", "The prompt forbids it and asks for placeholders such as [X%]. Afterwards, Python lists every number that is not in the resume."],
       ["Commands hidden in a resume or job text", "Both texts are marked as data, and the model is told to ignore commands inside them."],
       ["Leaked API key", "The key stays in the session and travels in a request header. It is never saved, logged or put in the web address."],
       ["Private contact details", "Email, phone and profile links are removed before sending. The name is not removed."],
       ["Wrong key, limit reached or no network", "A clear message appears together with the offline version."]], [0.34, 0.66])
P("Every result carries a label, either 'Offline NLP/ML' or 'GenAI LLM', so the user always knows where it came from.")
P("4.8 Use of AI assistance", h2)
P("The guidelines allow AI coding tools. The code and this report were written with the help of an AI coding assistant. The tool is "
  "named on the cover page.")
story.append(PageBreak())

# ------------------------------------------------------------ screenshots ---
P("5. Screenshots of the working app", h1)
P("All images were captured from the running Streamlit app with headless Chrome, using the fictional sample resume.")
SHOTS = [
    ("01_home", "Figure 3. Start screen. The resume and the job can be uploaded, pasted or loaded as samples."),
    ("02_match_score", "Figure 4. Match score with its three parts, the matched and missing skills, and a comparison of both."),
    ("03_ats_checklist", "Figure 5. ATS checklist. Items that need work come first, each with a specific fix."),
    ("04_genai_studio", "Figure 6. GenAI Studio without a key: rule-based tips that use placeholders and invent nothing."),
    ("05_job_recommender", "Figure 7. Job recommender. Each role has a match value, its skills and a button that sets it as the target."),
    ("07_roadmap", "Figure 8. Skill-gap roadmap. Ticking a known skill updates the projected score and the plan."),
    ("08_roadmap_weeks", "Figure 9. Weekly plan with a practice task and a free resource for each skill."),
    ("09_market_insights", "Figure 10. Market insights with key figures, skill demand and role categories."),
    ("10_dataset_table", "Figure 11. Dataset explorer with text search and a category filter."),
    ("11_how_it_works", "Figure 12. Viva guide inside the app."),
]
story += [screenshot(*shot) for shot in SHOTS]
story.append(PageBreak())

# ---------------------------------------------------------------- testing ---
P("6. Testing", h1)
P(f"The file test_app.py contains <b>{n_tests} automated tests</b>. In the run made for this report, <b>{n_tests - n_failed} passed</b> "
  f"and {n_failed} failed. The tests need no internet and no API key.")
WHAT = {
    "TestDataset": ("Dataset", "Columns, size, known skills, checked links, missing or broken CSV"),
    "TestFileReading": ("File reading", "Sample PDF, text encodings, wrong type, empty, damaged, locked, scanned and oversized files"),
    "TestSkills": ("Skill matching", "Aliases, false matches, lists, core and bonus split"),
    "TestScoring": ("Scoring", "Similarity range and order, both formulas, empty inputs"),
    "TestATS": ("ATS audit", "Points add up to 100, missing sections, numbers, phone formats"),
    "TestRecommenderAndRoadmap": ("Recommender and roadmap", "Ranking, filters, plan order, projected score"),
    "TestOfflineHelp": ("Offline help and export", "Tips, questions, letter, private data left out of reports"),
    "TestGenAI": ("GenAI helper", "Key handling, error messages, backup model, privacy, invented numbers"),
    "TestApp": ("Complete app", "Full click-through, offline fallback, missing dataset"),
}
table([["Area", "What is checked", "Tests", "Result"]] + [
    [WHAT[g][0], WHAT[g][1], total[g], "All passed" if not failed[g] else f"{failed[g]} failed"] for g in WHAT if g in total],
    [0.23, 0.47, 0.11, 0.19])
P("The GenAI tests use simulated answers. The live Gemini and Groq services were not called while this report was made, so the "
  "student should try the feature once with a real key before demonstrating it.")
P("In addition, damaged, locked, scanned and valid PDF files were uploaded in a real browser, and the layout was checked at desktop "
  "and phone width.")

# ------------------------------------------------------------- limitations ---
P("7. Limitations and privacy", h1)
P("Limitations", h2)
B("The score is a learning guide. Real ATS products use different rules that are not public.",
  "TF-IDF compares words and not meanings. Different words for the same idea match only when the skill dictionary knows both.",
  "The matcher sees that a skill is mentioned. It cannot judge how well the person knows it, and it does not understand 'I have not used Docker'.",
  "The weights and the similarity limit were chosen by hand. They were not tested against real hiring results.",
  "Scanned resumes cannot be read, because the project does not include OCR. PDFs with several columns may be read in the wrong order.",
  "The dataset is small, written by hand and in English only.")
P("Privacy and accuracy notice", h2)
P(f"<i>{az.DISCLAIMER}</i>")
P("If a user adds an API key, the resume text is sent to the chosen provider without email, phone and profile links. Free tiers may use "
  "submitted text to improve their products, so users should read the provider's terms first. When the app is hosted online, the text "
  "is processed on the hosting server.")
P("Future improvements", h2)
B("Sentence embeddings, so that similar meanings match even when the words differ.",
  "OCR for scanned resumes and support for Word files.",
  "A larger dataset from real job postings, collected with permission.",
  "Weights that are learned from recruiter feedback.")

# ---------------------------------------------------------------- run guide ---
P("8. How to run the project", h1)
P("Python 3.11 or newer is recommended. Open a terminal in the project folder.")
P("Windows", h2)
P("python -m venv .venv<br/>.venv\\Scripts\\activate<br/>pip install -r requirements.txt<br/>python -m streamlit run app.py", code)
P("macOS or Linux", h2)
P("python3 -m venv .venv<br/>source .venv/bin/activate<br/>pip install -r requirements.txt<br/>python -m streamlit run app.py", code)
P("The app opens at http://localhost:8501. Click <b>Try the full sample</b> to see a complete result.")
P("Run the tests", h2)
P("pip install -r requirements-dev.txt<br/>python -m pytest test_app.py -v", code)
P("9. Conclusion", h1)
P("SkillBridge AI turns a resume and a job description into a score that can be explained, a list of missing skills and a plan to learn "
  "them. The core works offline with text processing and machine learning tools, and generative AI is an optional extra with clear "
  "limits. Every number shown in the app can be traced back to a formula in this report.")


# ------------------------------------------------------------ page design ---
def cover_page(c, doc):
    c.setFillColor(NAVY); c.rect(0, A4[1] - 88 * mm, A4[0], 88 * mm, stroke=0, fill=1)
    c.setFillColor(HexColor("#A5B4FC")); c.setFont("Helvetica-Bold", 11)
    c.drawString(MARGIN, A4[1] - 30 * mm, "AI PROJECT REPORT  |  TOPIC 9: GENAI")
    c.setFillColor(white); c.setFont("Helvetica-Bold", 32); c.drawString(MARGIN, A4[1] - 47 * mm, "SkillBridge AI")
    c.setFillColor(HexColor("#CBD5E1")); c.setFont("Helvetica", 15)
    c.drawString(MARGIN, A4[1] - 59 * mm, "AI Resume Analyzer, Skill-Gap Roadmap")
    c.drawString(MARGIN, A4[1] - 66.5 * mm, "and Job Recommendation System")


def normal_page(c, doc):
    c.setStrokeColor(LINE); c.setLineWidth(0.5); c.line(MARGIN, 14 * mm, A4[0] - MARGIN, 14 * mm)
    c.setFillColor(MUTED); c.setFont("Helvetica", 9)
    c.drawString(MARGIN, 9.5 * mm, "SkillBridge AI - Project Report")
    text = str(doc.page)
    c.drawString(A4[0] - MARGIN - stringWidth(text, "Helvetica", 9), 9.5 * mm, text)


doc = BaseDocTemplate(str(ROOT / "Project_Report.pdf"), pagesize=A4, title="SkillBridge AI - Project Report", author="",
                      subject="AI Resume Analyzer and Job Recommendation System")
frame = Frame(MARGIN, 17 * mm, WIDTH, A4[1] - 33 * mm, leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
cover_frame = Frame(MARGIN, 17 * mm, WIDTH, A4[1] - 117 * mm, leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
doc.addPageTemplates([PageTemplate("cover", [cover_frame], onPage=cover_page), PageTemplate("page", [frame], onPage=normal_page)])
doc.build(story)
print(f"Created Project_Report.pdf ({doc.page} pages, {n_tests - n_failed}/{n_tests} tests passed)")
sys.exit(1 if n_failed else 0)
