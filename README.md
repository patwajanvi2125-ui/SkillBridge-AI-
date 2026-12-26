# SkillBridge AI

**AI Resume Analyzer, Skill-Gap Roadmap and Job Recommender for freshers**

![Python](https://img.shields.io/badge/Python-3.11%2B-4F46E5) ![Streamlit](https://img.shields.io/badge/UI-Streamlit-4F46E5) ![scikit-learn](https://img.shields.io/badge/ML-scikit--learn-4F46E5) ![Tests](https://img.shields.io/badge/tests-114%20passed-059669)

SkillBridge AI compares a resume with a job description, explains the match score, lists the missing skills and builds a 4-week plan to learn them. It also recommends the best-fitting roles from a dataset of 40 entry-level profiles.

It works **fully offline with no API key**. A free Gemini or Groq key adds AI-written bullet points, interview questions and a cover letter.

![Match score](screenshots/02_match_score.png)

## Features

| Tab | What it does |
|---|---|
| **Resume analyzer** | Reads a PDF, TXT or pasted resume, scores it against a job, and lists matched skills, missing skills and ATS fixes. Exports a Markdown or JSON report. |
| **Job recommender** | Ranks the top 5-10 roles with match %, matched skills and missing skills. One click sets a role as the target. |
| **Skill-gap roadmap** | Builds a 4-week plan with practice tasks and free resources. Tick known skills and the projected score updates. |
| **Market insights** | Shows skill demand, role categories and a searchable dataset. |
| **How it works** | Explains each step in simple words, with short answers for a viva. |

**GenAI Studio** (inside the analyzer) has two modes. Every result is labelled **Offline NLP/ML** or **GenAI LLM**.

## How the score works

```
Overall = 0.50 x Skill match + 0.30 x TF-IDF similarity + 0.20 x ATS structure
```

- **Skill match:** 109 skills with aliases (JS = JavaScript, Sklearn = Scikit-learn). Core skills weigh 80% and bonus skills 20%.
- **TF-IDF similarity:** `TfidfVectorizer(ngram_range=(1, 2), stop_words="english")` with cosine similarity. A raw cosine of 0.25 or more earns full marks. The app shows both values.
- **ATS structure:** ten checks worth 100 points, such as contact details, sections, action verbs, numbers and length.

## Architecture

```mermaid
flowchart TD
    A[Resume: PDF, TXT or text] --> B[Text extraction: pypdf]
    J[Job description] --> C[Skill normalization: 109 skills]
    B --> C
    B --> F[ATS audit: 20%]
    C --> D[Skill overlap: 50%]
    C --> E[TF-IDF + cosine similarity: 30%]
    K[(jobs_dataset.csv)] --> E
    D --> G[Overall match score]
    E --> G
    F --> G
    G --> H[Streamlit dashboard]
    D --> R[4-week roadmap] --> H
    K --> Q[Role recommender] --> H
    G -.optional key.-> L[Gemini or Groq] -.-> H
    L -.on failure.-> O[Offline version] -.-> H
```

## Run it on your computer

You need Python 3.11 or newer.

```bash
# Windows
python -m venv .venv
.venv\Scripts\activate

# macOS or Linux
python3 -m venv .venv
source .venv/bin/activate

# Both
pip install -r requirements.txt
python -m streamlit run app.py
```

Open http://localhost:8501 and click **Try the full sample**.

**Tests:** `pip install -r requirements-dev.txt`, then `python -m pytest test_app.py -v`

## Deploy it for free on Streamlit Community Cloud

1. Put the project in a public GitHub repository, with `app.py` and `requirements.txt` at the top level.
2. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
3. Click **Create app**, then **Yup, I have an app**.
4. Choose the repository and branch, and enter `app.py` as the file path. You can also choose a web address.
5. Click **Deploy**.

Do not add an API key to the repository. Each user enters their own key in the sidebar.

## Optional GenAI key

Create a free key at [Google AI Studio](https://ai.google.dev/gemini-api/docs/api-key) or [Groq](https://console.groq.com/keys) and paste it into the sidebar. If a provider retires a model, enter the new name under **Model** in the sidebar.

| Provider | Default model | Backup model |
|---|---|---|
| Gemini | `gemini-3.8-flash` | `gemini-3.5-flash-lite` |
| Groq | `openai/gpt-oss-120b` | `openai/gpt-oss-20b` |

## Project files

```
app.py                     Streamlit interface
analyzer.py                Text extraction, matching, scoring, ATS audit, roadmap
llm_helper.py              Optional Gemini and Groq calls
jobs_dataset.csv           40 entry-level role profiles in 12 categories
requirements.txt           Packages for running the app
requirements-dev.txt       Extra packages for tests and the report
test_app.py                114 automated tests
Project_Report.pdf         Project report with screenshots
sample_resumes/            Fictional sample resume and job description
screenshots/               Images used in this file and in the report
tools/                     Scripts that create the sample PDF, screenshots and report
.streamlit/config.toml     Theme
```

## Screenshots

| | |
|---|---|
| ![Start screen](screenshots/01_home.png) | ![ATS checklist](screenshots/03_ats_checklist.png) |
| ![Job recommender](screenshots/05_job_recommender.png) | ![Roadmap](screenshots/07_roadmap.png) |
| ![Market insights](screenshots/09_market_insights.png) | ![GenAI Studio](screenshots/04_genai_studio.png) |

## Privacy and accuracy

> Resumes are processed strictly in memory during your session and are not saved to any database. ATS and similarity scores are educational guidance estimates — not guarantees of hiring outcomes.

With an API key, the resume text goes to the chosen provider without email, phone and profile links. The name is not removed. Free tiers may use submitted text to improve their products, so read the provider's terms first.

## Limitations

- TF-IDF compares words, not meanings.
- The weights and the similarity limit were chosen by hand and not tested against hiring results.
- The matcher sees that a skill is mentioned, not how well you know it.
- There is no OCR, so scanned resumes cannot be read.
- The dataset was written by hand for this project. It does not contain live job postings.

## Resume bullet points for this project

Use these only for the parts that you can explain in an interview.

- Built a resume analyzer and job recommender in Python and Streamlit that scores a resume against a job using TF-IDF, cosine similarity and a 109-skill alias matcher, and ranks 40 entry-level roles.
- Designed a transparent scoring model (50% skills, 30% text similarity, 20% ATS structure) that turns missing skills into a 4-week learning plan with a live projected score.
- Integrated the Gemini and Groq REST APIs with offline fallback, removal of contact details and a check for invented numbers, and covered the project with 114 automated tests.
