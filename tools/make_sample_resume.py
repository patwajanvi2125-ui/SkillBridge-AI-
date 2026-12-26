"""
Creates sample_resumes/sample_fresher_resume.pdf with ReportLab.

The person, college and company in this resume are fictional. The bullets are
uneven on purpose: some are strong and some are weak, so the app has something
useful to say about them.

Run from the project folder:  python tools/make_sample_resume.py
"""
from pathlib import Path

from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import HRFlowable, Paragraph, SimpleDocTemplate, Spacer

OUT = Path(__file__).resolve().parent.parent / "sample_resumes" / "sample_fresher_resume.pdf"
NAVY, INDIGO, GREY = HexColor("#0F172A"), HexColor("#4F46E5"), HexColor("#475569")

name = ParagraphStyle("name", fontName="Helvetica-Bold", fontSize=20, leading=24, textColor=NAVY)
contact = ParagraphStyle("contact", fontName="Helvetica", fontSize=9.5, leading=13, textColor=GREY)
heading = ParagraphStyle("heading", fontName="Helvetica-Bold", fontSize=11.5, leading=14, textColor=INDIGO, spaceBefore=9)
body = ParagraphStyle("body", fontName="Helvetica", fontSize=10, leading=13.6, textColor=NAVY)
bold = ParagraphStyle("bold", parent=body, fontName="Helvetica-Bold", spaceBefore=4)
bullet = ParagraphStyle("bullet", parent=body, leftIndent=11, bulletIndent=1)

story = [
    Paragraph("Aarav Sharma", name),
    Paragraph("Pune, India | +91 90000 00000 | aarav.sharma@example.com", contact),
    Paragraph("linkedin.com/in/aarav-sharma-example | github.com/aarav-sharma-example", contact),
]


def section(title):
    story.extend([Paragraph(title, heading), HRFlowable(width="100%", thickness=0.6, color=HexColor("#CBD5E1"), spaceBefore=2, spaceAfter=4)])


def bullets(*items):
    story.extend(Paragraph(item, bullet, bulletText="-") for item in items)


section("SUMMARY")
story.append(Paragraph(
    "Final-year B.Tech student in Computer Science with hands-on projects in Python, data analysis and machine "
    "learning. Looking for a fresher role as a machine learning engineer or data analyst.", body))

section("EDUCATION")
story.append(Paragraph("B.Tech in Computer Science and Engineering, Example Institute of Technology", bold))
story.append(Paragraph("2023 - 2027 | CGPA: 8.2 / 10", body))
story.append(Paragraph("Class XII (Science), Example Public School, 2023 | 86%", body))

section("SKILLS")
story.append(Paragraph("<b>Programming:</b> Python, SQL, Java, HTML, CSS", body))
story.append(Paragraph("<b>Data and ML:</b> Pandas, NumPy, Sklearn, Matplotlib, Seaborn, Statistics, EDA", body))
story.append(Paragraph("<b>Tools:</b> Git, GitHub, Jupyter Notebook, Streamlit, MySQL, MS Excel", body))
story.append(Paragraph("<b>Soft skills:</b> Communication, teamwork, problem-solving", body))

section("PROJECTS")
story.append(Paragraph("Customer Churn Prediction | Python, Sklearn, Pandas", bold))
bullets(
    "Built a churn classifier on 7,000+ customer records and reached 84% accuracy with a random forest.",
    "Cleaned missing values and created 6 features, which improved recall by 9% over the first baseline.",
    "Developed a Streamlit app that lets a user enter customer details and see the predicted risk.",
)
story.append(Paragraph("Movie Review Sentiment Analysis | Python, NLP, TF-IDF", bold))
bullets(
    "Trained a logistic regression model on 25,000 reviews using TF-IDF features.",
    "Worked on text cleaning and stop-word removal.",
    "Used a confusion matrix to study wrong predictions.",
)
story.append(Paragraph("College Library Database | MySQL, Java", bold))
bullets(
    "Designed a normalized database with 8 tables for books, members and loans.",
    "Responsible for writing the SQL queries for reports.",
)

section("INTERNSHIP")
story.append(Paragraph("Data Analyst Intern, Example Retail Solutions (May 2026 - July 2026)", bold))
bullets(
    "Analyzed weekly sales data in Excel and SQL and prepared 10 reports for the store team.",
    "Automated a daily report in Python, which reduced manual work by about 3 hours per week.",
    "Helped the team with dashboard updates.",
)

section("ACHIEVEMENTS")
bullets(
    "Finished in the top 10 of a college hackathon with 60 teams.",
    "Volunteer mentor for first-year students in the college coding club.",
)

OUT.parent.mkdir(exist_ok=True)
SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=14 * mm,
                  bottomMargin=12 * mm, title="Sample fresher resume", author="SkillBridge AI (fictional sample)").build(story)
print(f"Created {OUT}")
