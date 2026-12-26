"""
analyzer.py - the offline "brain" of SkillBridge AI.

Everything in this file runs locally, without any API key:

    1. Text extraction      PDF / TXT bytes  ->  plain text
    2. Skill taxonomy       "JS", "Sklearn"  ->  "JavaScript", "Scikit-learn"
    3. Matching             TF-IDF + cosine similarity, and skill overlap
    4. ATS audit            ten structure checks worth 100 points
    5. Recommender          ranks every role in jobs_dataset.csv
    6. Roadmap builder      missing skills  ->  a 4-week learning plan
    7. Offline writing help rule-based tips, questions and a letter template

There is no Streamlit code here, so every function can be tested on its own.
"""

from __future__ import annotations

import io
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from pypdf import PdfReader
from pypdf.errors import PyPdfError
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# --------------------------------------------------------------------------
# Settings - every "magic number" lives here so it is easy to find and explain
# --------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "jobs_dataset.csv"

MAX_FILE_MB = 5            # bigger uploads are rejected
MAX_PDF_PAGES = 20         # a resume is never this long
MIN_TEXT_CHARS = 50        # less text than this means "probably a scanned PDF"
MAX_TEXT_CHARS = 40_000    # guards the app against a pasted novel

# Overall Match Score = 50% skills + 30% text similarity + 20% ATS structure
WEIGHTS = {"skills": 0.50, "similarity": 0.30, "ats": 0.20}

# Inside the skill score, core skills matter much more than nice-to-haves.
CORE_WEIGHT, BONUS_WEIGHT = 0.80, 0.20

# Two different documents never get close to a cosine of 1.0, so the raw value
# would look unfairly low as a percentage. We measured some real pairs:
#     nurse profile  vs  the sample ML job ........ 0.00
#     sample resume  vs  the sample ML job ........ 0.12
#     same resume, tailored to that job ........... 0.22
#     two job profiles of the same category ....... 0.25 or less for 9 pairs in 10
# So a cosine of 0.25 or more earns the full 100 similarity points. This is a
# hand-picked calibration, not a trained one. The app always shows both numbers.
COSINE_FULL_MARKS = 0.25

# Role recommender = 60% skill overlap + 40% text similarity
RECOMMENDER_WEIGHTS = {"skills": 0.60, "similarity": 0.40}

REQUIRED_COLUMNS = [
    "role_id", "job_title", "category", "experience_level", "core_skills",
    "bonus_skills", "tools_and_frameworks", "job_summary", "learning_resources",
]


class ResumeError(Exception):
    """A problem with the user's file. The message is safe to show in the UI."""


class DatasetError(Exception):
    """jobs_dataset.csv is missing or malformed."""


# ==========================================================================
# 1. TEXT EXTRACTION
# ==========================================================================
def clean_text(text: str) -> str:
    """Tidy whitespace and odd PDF characters, but keep the line breaks.

    Line breaks matter: the ATS audit uses them to find section headings.
    """
    replacements = {
        "\u00a0": " ", "\u200b": "", "\ufeff": "", "\x00": "",
        "\u2022": "-", "\u25cf": "-", "\u25aa": "-", "\uf0b7": "-",
        "\u2013": "-", "\u2014": "-", "\u2019": "'", "\u2018": "'",
        "\u201c": '"', "\u201d": '"',
        "\ufb01": "fi", "\ufb02": "fl", "\ufb00": "ff",   # PDF ligatures
    }
    for old, new in replacements.items():
        text = text.replace(old, new)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()[:MAX_TEXT_CHARS]


def extract_text_from_pdf(data: bytes) -> str:
    """Read the text layer of a PDF held in memory (nothing touches the disk)."""
    try:
        reader = PdfReader(io.BytesIO(data))
        # Some PDFs are "encrypted" with an empty password; those we can open.
        if reader.is_encrypted and not reader.decrypt(""):
            raise ResumeError(
                "This PDF is password-protected. Save a copy without the password "
                "and upload it again, or paste your resume text instead."
            )
        if len(reader.pages) > MAX_PDF_PAGES:
            raise ResumeError(
                f"This PDF has {len(reader.pages)} pages. Please upload a resume of "
                f"{MAX_PDF_PAGES} pages or fewer."
            )
        text = "\n".join(page.extract_text() or "" for page in reader.pages)
    except ResumeError:
        raise
    except (PyPdfError, ValueError, KeyError, TypeError, AttributeError,
            IndexError, OSError, RecursionError, NotImplementedError) as exc:
        # A damaged PDF can fail in many ways; the user needs one clear message.
        raise ResumeError(
            "This PDF could not be read. It may be damaged. Try exporting it again, "
            "or paste your resume text instead."
        ) from exc

    text = clean_text(text)
    if len(text) < MIN_TEXT_CHARS:
        raise ResumeError(
            "Almost no text was found in this PDF, so it is probably a scanned image. "
            "SkillBridge reads text, not pictures (that would need OCR). Export the resume "
            "from Word, Google Docs or LaTeX as a PDF, or paste the text instead."
        )
    return text


def extract_text(filename: str, data: bytes) -> str:
    """Check an uploaded file and return its text, or raise ResumeError."""
    suffix = Path(filename or "").suffix.lower()
    if suffix not in {".pdf", ".txt"}:
        raise ResumeError(
            f"'{suffix or 'This file type'}' is not supported. Upload a .pdf or .txt file."
        )
    if not data:
        raise ResumeError("This file is empty. Please choose another one.")
    if len(data) > MAX_FILE_MB * 1024 * 1024:
        raise ResumeError(f"This file is larger than {MAX_FILE_MB} MB. Please upload a smaller one.")

    if suffix == ".pdf":
        return extract_text_from_pdf(data)

    # TXT: try the common encodings in turn.
    if data[:2] in (b"\xff\xfe", b"\xfe\xff"):
        text = data.decode("utf-16", errors="replace")
    else:
        try:
            text = data.decode("utf-8-sig")
        except UnicodeDecodeError:
            text = data.decode("cp1252", errors="replace")
    text = clean_text(text)
    if len(text) < MIN_TEXT_CHARS:
        raise ResumeError(
            f"This file has fewer than {MIN_TEXT_CHARS} characters, which is too short to analyze."
        )
    return text


# ==========================================================================
# 2. LEARNING RESOURCES + SKILL TAXONOMY
# ==========================================================================
# Free, official or well-known pages. Each address was looked up during
# development (December 2026). Links can move, so re-check them once a year.
RESOURCES: dict[str, tuple[str, str]] = {
    "airflow": ("Apache Airflow: Tutorials", "https://airflow.apache.org/docs/apache-airflow/stable/tutorial.html"),
    "atlassian": ("Atlassian: Agile and Jira tutorials", "https://www.atlassian.com/agile/tutorials"),
    "aws": ("AWS Skill Builder: free digital training", "https://aws.amazon.com/training/digital/"),
    "azure": ("Microsoft Learn: Azure data analytics", "https://learn.microsoft.com/en-us/training/paths/azure-data-fundamentals-explore-data-warehouse-analytics/"),
    "django": ("Django: official documentation and tutorial", "https://docs.djangoproject.com/en/dev/"),
    "docker": ("Docker: Get started", "https://docs.docker.com/get-started/"),
    "excel": ("Microsoft Support: PivotTables in Excel", "https://support.microsoft.com/en-us/office/video-create-a-pivottable-manually-9b49f876-8abb-4e9a-bb2e-ac4e781df657"),
    "fastapi": ("FastAPI: Tutorial and user guide", "https://fastapi.tiangolo.com/tutorial/"),
    "flask": ("Flask: Quickstart", "https://flask.palletsprojects.com/en/stable/quickstart/"),
    "freecodecamp": ("freeCodeCamp: free curriculum", "https://www.freecodecamp.org/"),
    "git": ("Pro Git: free online book", "https://git-scm.com/book/en/v2"),
    "github_actions": ("GitHub Docs: Actions quickstart", "https://docs.github.com/en/actions/get-started/quickstart"),
    "google_ml": ("Google: Machine Learning Crash Course", "https://developers.google.com/machine-learning/crash-course"),
    "hf_llm": ("Hugging Face: LLM Course", "https://huggingface.co/learn/llm-course/chapter1/1"),
    "java": ("Dev.java: Learn Java", "https://dev.java/learn/"),
    "kaggle": ("Kaggle Learn: free micro-courses", "https://www.kaggle.com/learn"),
    "kaggle_ml": ("Kaggle Learn: Intro to Machine Learning", "https://www.kaggle.com/learn/intro-to-machine-learning"),
    "kaggle_pandas": ("Kaggle Learn: Pandas", "https://www.kaggle.com/learn/pandas"),
    "kaggle_python": ("Kaggle Learn: Python", "https://www.kaggle.com/learn/python"),
    "kaggle_sql": ("Kaggle Learn: Intro to SQL", "https://www.kaggle.com/learn/intro-to-sql"),
    "kaggle_viz": ("Kaggle Learn: Data Visualization", "https://www.kaggle.com/learn/data-visualization"),
    "khan_stats": ("Khan Academy: Introduction to probability", "https://www.khanacademy.org/math/probability/introduction-to-probability"),
    "kubernetes": ("Kubernetes: Learn the basics", "https://kubernetes.io/docs/tutorials/kubernetes-basics/"),
    "lc_rag": ("LangChain Docs: Retrieval augmented generation", "https://docs.langchain.com/oss/python/langchain/rag"),
    "lc_search": ("LangChain Docs: Build a semantic search engine", "https://docs.langchain.com/oss/python/langchain/knowledge-base"),
    "linux": ("Ubuntu: Linux command line for beginners", "https://ubuntu.com/tutorials/command-line-for-beginners"),
    "mdn": ("MDN: Learn web development", "https://developer.mozilla.org/en-US/docs/Learn_web_development"),
    "mongodb": ("MongoDB: Get started", "https://www.mongodb.com/resources/products/fundamentals/get-started"),
    "node": ("Node.js: Learn", "https://nodejs.org/learn"),
    "numpy": ("NumPy: Absolute basics for beginners", "https://numpy.org/doc/stable/user/absolute_beginners.html"),
    "playwright": ("Playwright for Python: Installation and first test", "https://playwright.dev/python/docs/intro"),
    "postgres": ("PostgreSQL: Tutorials and other resources", "https://www.postgresql.org/docs/online-resources/"),
    "postman": ("Postman Learning Center: Quick start", "https://learning.postman.com/docs/getting-started/quick-start"),
    "powerbi": ("Microsoft Learn: Data analytics with Power BI", "https://learn.microsoft.com/en-us/training/paths/data-analytics-microsoft/"),
    "prompting": ("Google AI: Prompt design strategies", "https://ai.google.dev/gemini-api/docs/prompting-strategies"),
    "pytest": ("pytest: official documentation", "https://docs.pytest.org/"),
    "pytorch": ("PyTorch: Learn the basics", "https://docs.pytorch.org/tutorials/beginner/basics/intro.html"),
    "react": ("React: Quick start", "https://react.dev/learn"),
    "seaborn": ("seaborn: User guide and tutorial", "https://seaborn.pydata.org/tutorial.html"),
    "selenium": ("Selenium: WebDriver getting started", "https://www.selenium.dev/documentation/webdriver/getting_started/"),
    "sklearn": ("scikit-learn: official documentation", "https://scikit-learn.org/stable/index.html"),
    "spark": ("Apache Spark: Quick start", "https://spark.apache.org/docs/latest/quick-start.html"),
    "spring": ("Spring Boot: Your first application", "https://docs.spring.io/spring-boot/tutorial/first-application/index.html"),
    "streamlit": ("Streamlit: Create an app", "https://docs.streamlit.io/get-started/tutorials/create-an-app"),
    "tableau": ("Tableau: free training videos", "https://www.tableau.com/learn/training"),
    "tensorflow": ("TensorFlow: Quickstart for beginners", "https://www.tensorflow.org/tutorials/quickstart/beginner"),
    "terraform": ("HashiCorp: Terraform tutorials", "https://developer.hashicorp.com/terraform/tutorials"),
    "typescript": ("TypeScript: Documentation and handbook", "https://www.typescriptlang.org/docs/"),
}


@dataclass(frozen=True)
class Skill:
    """One entry of the skill taxonomy."""
    name: str                     # the canonical (normalized) name
    group: str                    # used for ordering and display
    level: int                    # 1 = foundation, 2 = applied, 3 = advanced
    hours: int                    # rough study estimate for a beginner
    resource: str                 # a key of RESOURCES
    practice: str                 # one small, concrete task
    aliases: tuple[str, ...] = ()       # matched in any letter case
    exact: tuple[str, ...] = ()         # matched only in this letter case
    match_name: bool = True             # False when the name itself is a common word


def _s(name, group, level, hours, resource, practice, aliases="", exact="", match_name=True):
    """Small helper: aliases are written as 'a | b | c' to keep the table readable."""
    split = lambda value: tuple(a.strip() for a in value.split("|") if a.strip())
    return Skill(name, group, level, hours, resource, practice, split(aliases), split(exact), match_name)


# Why "exact"? Short forms such as ML, TS or REST are ordinary words or units in
# lower case ("5 ml", "the rest"). They only count when written in capitals.
_SKILLS = [
    # ---- Programming languages ----
    _s("Python", "Programming", 1, 12, "kaggle_python", "Write a script that cleans a messy CSV and prints a summary.", "python3 | python 3 | core python"),
    _s("Java", "Programming", 1, 14, "java", "Build a console library-management app using classes and collections.", "core java | java 8 | java 17 | j2se"),
    _s("JavaScript", "Programming", 1, 12, "mdn", "Build a to-do list that saves items in the browser.", "js | java script | ecmascript | es6"),
    _s("TypeScript", "Programming", 2, 8, "typescript", "Convert a small JavaScript project to TypeScript with typed functions.", "type script", "TS"),
    _s("SQL", "Data", 1, 10, "kaggle_sql", "Answer 10 business questions on a sample database using JOIN and GROUP BY.", "structured query language | t-sql | pl/sql | plsql"),
    _s("R", "Programming", 2, 10, "kaggle", "Recreate one of your pandas analyses in R.", "r programming | r language | rstudio | r studio", "", False),
    _s("Bash", "Cloud & DevOps", 1, 5, "linux", "Write a shell script that backs up a folder with today's date.", "shell scripting | shell script | bash scripting"),
    _s("HTML", "Web", 1, 5, "mdn", "Write a semantic one-page portfolio.", "html5"),
    _s("CSS", "Web", 1, 7, "mdn", "Make your portfolio page responsive with Flexbox or Grid.", "css3"),
    # ---- Core computer science ----
    _s("Data Structures & Algorithms", "CS Fundamentals", 1, 20, "freecodecamp", "Solve 15 easy problems on arrays, strings and hash maps.", "data structures and algorithms | data structures | algorithms", "DSA"),
    _s("Object-Oriented Programming", "CS Fundamentals", 1, 6, "freecodecamp", "Model a small banking system with classes and inheritance.", "object oriented programming | object-oriented design | object oriented", "OOP | OOPs | OOPS"),
    _s("DBMS", "CS Fundamentals", 1, 6, "freecodecamp", "Draw an ER diagram and normalize it to third normal form.", "database management system | database management systems | relational database | relational databases | rdbms | database design"),
    _s("Operating Systems", "CS Fundamentals", 1, 8, "linux", "Write one-page notes on processes, threads and deadlock.", "operating system"),
    _s("Networking", "CS Fundamentals", 1, 8, "mdn", "Trace what happens when you open a web page, from DNS to HTTP.", "computer networks | computer networking | tcp/ip | networking fundamentals"),
    # ---- Data analysis ----
    _s("Pandas", "Data", 1, 8, "kaggle_pandas", "Clean and group a Kaggle dataset, then write down three findings."),
    _s("NumPy", "Data", 1, 4, "numpy", "Re-implement mean, variance and matrix multiplication with arrays."),
    _s("Excel", "Data", 1, 6, "excel", "Build a sales dashboard with PivotTables and lookups.", "ms excel | microsoft excel | ms-excel | advanced excel | pivot tables | pivot table | vlookup | xlookup", "Excel | EXCEL", False),
    _s("Data Visualization", "Data", 1, 5, "kaggle_viz", "Turn one dataset into three charts, each with a one-line takeaway.", "data visualisation | data viz | data storytelling | dashboards | dashboarding"),
    _s("Matplotlib", "Data", 1, 3, "kaggle_viz", "Plot a distribution and a trend with labelled axes."),
    _s("Seaborn", "Data", 1, 3, "seaborn", "Draw a correlation heatmap and explain the strongest pair."),
    _s("Plotly", "Data", 2, 4, "streamlit", "Turn a static chart into an interactive one with hover details."),
    _s("Statistics", "Data", 1, 10, "khan_stats", "Explain mean, variance and p-value using one real dataset.", "statistical analysis | descriptive statistics | inferential statistics | probability"),
    _s("Hypothesis Testing", "Data", 2, 5, "khan_stats", "Run an A/B test on sample data and write the conclusion in plain English.", "a/b testing | ab testing | a/b tests | statistical testing"),
    _s("Exploratory Data Analysis", "Data", 1, 6, "kaggle_pandas", "Publish an EDA notebook with five charts and five findings.", "data exploration | exploratory analysis", "EDA"),
    _s("Data Cleaning", "Data", 1, 5, "kaggle_pandas", "Fix missing values, duplicates and wrong types in a raw dataset.", "data cleansing | data wrangling | data preprocessing | data preparation"),
    _s("Data Analysis", "Data", 1, 6, "kaggle_pandas", "Answer one clear question with a dataset, start to finish.", "data analytics | analyzing data | analysing data"),
    _s("Data Modeling", "Data", 2, 6, "powerbi", "Design a star schema for a small online store.", "data modelling | star schema | dimensional modeling | dimensional modelling"),
    _s("Data Warehousing", "Data", 2, 6, "azure", "Load a small star schema and compare a query before and after.", "data warehouse | data warehouses"),
    _s("ETL", "Data", 2, 8, "airflow", "Write an extract, clean and load script that runs with one command.", "etl pipelines | data pipelines | data pipeline | elt"),
    # ---- BI ----
    _s("Power BI", "BI Tools", 1, 8, "powerbi", "Publish a two-page report with slicers and at least one DAX measure.", "powerbi | power-bi | microsoft power bi"),
    _s("Tableau", "BI Tools", 1, 8, "tableau", "Publish one interactive dashboard on Tableau Public."),
    _s("DAX", "BI Tools", 2, 6, "powerbi", "Write measures for year-to-date and month-on-month change."),
    _s("Power Query", "BI Tools", 2, 4, "powerbi", "Combine and clean three files with recorded Power Query steps.", "m language"),
    _s("Looker Studio", "BI Tools", 1, 4, "kaggle_viz", "Connect a Google Sheet and build a one-page report.", "google data studio | looker"),
    # ---- Machine learning ----
    _s("Machine Learning", "AI & ML", 2, 15, "google_ml", "Train, tune and compare three models on one dataset.", "machine-learning | supervised learning | unsupervised learning", "ML"),
    _s("Scikit-learn", "AI & ML", 2, 8, "sklearn", "Build a Pipeline with preprocessing, a model and cross-validation.", "sklearn | scikit learn | sk-learn | scikitlearn"),
    _s("Deep Learning", "AI & ML", 3, 15, "pytorch", "Train a small neural network and plot its loss curve.", "neural networks | neural network | deep-learning | cnn | cnns | rnn | lstm"),
    _s("TensorFlow", "AI & ML", 3, 10, "tensorflow", "Classify images with a small Keras model.", "tensor flow | keras | tensorflow/keras"),
    _s("PyTorch", "AI & ML", 3, 10, "pytorch", "Write a training loop yourself for a simple classifier.", "torch"),
    _s("Natural Language Processing", "AI & ML", 2, 10, "hf_llm", "Build a text classifier using TF-IDF, then compare it with a transformer.", "natural-language processing | text classification | text mining | spacy | nltk", "NLP"),
    _s("Computer Vision", "AI & ML", 3, 10, "pytorch", "Train an image classifier using transfer learning.", "image processing | image classification | object detection"),
    _s("OpenCV", "AI & ML", 2, 5, "kaggle", "Detect edges and faces in a set of photos.", "open cv | cv2"),
    _s("Feature Engineering", "AI & ML", 2, 6, "kaggle", "Create five new features and measure what each one adds.", "feature selection | feature extraction"),
    _s("Model Evaluation", "AI & ML", 2, 4, "google_ml", "Explain precision, recall and F1 on an imbalanced dataset.", "model validation | cross-validation | cross validation | confusion matrix | f1 score | f1-score"),
    _s("MLOps", "AI & ML", 3, 10, "docker", "Track two model runs, then package the better one in Docker.", "ml ops | mlflow | model monitoring | model registry"),
    _s("Model Deployment", "AI & ML", 2, 6, "fastapi", "Serve a trained model behind a /predict endpoint.", "deploying models | model serving | deploy machine learning models | deploy ml models"),
    _s("Time Series", "AI & ML", 2, 6, "kaggle", "Forecast 30 days of a public series and compare with a naive baseline.", "time-series | time series forecasting | forecasting | arima"),
    _s("Recommendation Systems", "AI & ML", 3, 8, "google_ml", "Build a content-based recommender using cosine similarity.", "recommender systems | recommender system | recommendation system | recommendation engine"),
    _s("Streamlit", "AI & ML", 1, 4, "streamlit", "Wrap an existing notebook in a small Streamlit app."),
    # ---- GenAI ----
    _s("Generative AI", "GenAI", 2, 8, "hf_llm", "Build a small app around one well-tested LLM prompt.", "genai | gen ai | gen-ai | generative-ai"),
    _s("Large Language Models", "GenAI", 2, 8, "hf_llm", "Compare two open models on the same ten questions.", "large language model | llms | llm"),
    _s("Prompt Engineering", "GenAI", 1, 4, "prompting", "Write three versions of a prompt and score them on ten test inputs.", "prompt design | prompting"),
    _s("RAG", "GenAI", 3, 8, "lc_rag", "Build a question-answering app over your own lecture notes.", "retrieval augmented generation | retrieval-augmented generation", "RAG", False),
    _s("LangChain", "GenAI", 2, 6, "lc_search", "Build a semantic search engine over one PDF.", "lang chain | langgraph"),
    _s("Vector Databases", "GenAI", 2, 5, "lc_search", "Index 100 documents and query them by meaning.", "vector database | vector db | vector store | vector stores | faiss | chromadb | chroma | pinecone"),
    _s("Hugging Face", "GenAI", 2, 6, "hf_llm", "Load a pretrained model and run it on your own text.", "huggingface | transformers library | hugging face transformers"),
    _s("Embeddings", "GenAI", 2, 4, "lc_search", "Compare TF-IDF search with embedding search on the same queries.", "word embeddings | sentence embeddings | text embeddings"),
    _s("Fine-tuning", "GenAI", 3, 8, "hf_llm", "Fine-tune a small text classifier on a public dataset.", "fine tuning | finetuning | lora | qlora"),
    # ---- Backend ----
    _s("FastAPI", "Backend", 2, 6, "fastapi", "Build a CRUD API with validation and automatic docs.", "fast api"),
    _s("Flask", "Backend", 2, 6, "flask", "Build a small notes API with three routes."),
    _s("Django", "Backend", 2, 12, "django", "Build a blog with login using the Django admin.", "django rest framework | drf"),
    _s("Node.js", "Backend", 2, 8, "node", "Build a JSON API that reads and writes to a file.", "nodejs | node js"),
    _s("Express.js", "Backend", 2, 5, "node", "Add routing and error-handling middleware to a Node API.", "expressjs | express js"),
    _s("Spring Boot", "Backend", 2, 12, "spring", "Build a REST service with one entity and a database.", "springboot | spring-boot | spring framework"),
    _s("REST APIs", "Backend", 1, 5, "postman", "Call a public API and handle its error codes properly.", "rest api | restful api | restful apis | restful services | restful | api development | api integration", "REST"),
    _s("Microservices", "Backend", 3, 8, "docker", "Split one small app into two services that talk over HTTP.", "micro-services | microservice | microservice architecture"),
    _s("Authentication", "Backend", 2, 5, "fastapi", "Add login with hashed passwords and tokens to an API.", "jwt | oauth | oauth2 | authorization"),
    # ---- Databases ----
    _s("PostgreSQL", "Databases", 2, 6, "postgres", "Create three related tables and speed up one query with an index.", "postgres | postgre sql | psql"),
    _s("MySQL", "Databases", 1, 5, "freecodecamp", "Design and query a small college database.", "my sql"),
    _s("MongoDB", "Databases", 2, 5, "mongodb", "Store and query nested documents for a product catalogue.", "mongo db | mongo"),
    _s("Redis", "Databases", 2, 4, "docker", "Cache one slow API response and measure the difference."),
    # ---- Frontend ----
    _s("React", "Web", 2, 12, "react", "Build a searchable list with components and state.", "reactjs | react.js | react js"),
    _s("Next.js", "Web", 3, 8, "react", "Build a three-page site with server-rendered data.", "nextjs | next js"),
    _s("Tailwind CSS", "Web", 1, 4, "mdn", "Restyle one existing page using utility classes.", "tailwind | tailwindcss"),
    _s("Responsive Design", "Web", 1, 4, "mdn", "Make one page work at phone, tablet and laptop widths.", "responsive web design | mobile-first | mobile first"),
    # ---- Cloud & DevOps ----
    _s("Git", "Tools", 1, 5, "git", "Create a branch, open a pull request and resolve a merge conflict.", "version control | git/github", "GitHub | GitLab | Github"),
    _s("Linux", "Cloud & DevOps", 1, 6, "linux", "Do one day's file work using only the terminal.", "unix | ubuntu"),
    _s("Docker", "Cloud & DevOps", 2, 6, "docker", "Containerize one of your projects and run it with one command.", "dockerfile | docker compose | docker-compose | containerization | containerisation"),
    _s("Kubernetes", "Cloud & DevOps", 3, 10, "kubernetes", "Deploy and scale a container on a local cluster.", "k8s"),
    _s("AWS", "Cloud & DevOps", 2, 12, "aws", "Host a static site and set a budget alert.", "amazon web services | ec2 | aws lambda"),
    _s("Azure", "Cloud & DevOps", 2, 10, "azure", "Finish one free Azure learning path and note the key services.", "microsoft azure"),
    _s("Google Cloud", "Cloud & DevOps", 2, 10, "kubernetes", "Deploy one small container to the cloud and then delete it.", "google cloud platform | bigquery", "GCP"),
    _s("Terraform", "Cloud & DevOps", 3, 8, "terraform", "Create and destroy a Docker container from Terraform code.", "infrastructure as code"),
    _s("CI/CD", "Cloud & DevOps", 2, 5, "github_actions", "Run your tests automatically on every push.", "ci cd | ci-cd | continuous integration | continuous delivery | continuous deployment | jenkins"),
    _s("GitHub Actions", "Cloud & DevOps", 2, 4, "github_actions", "Add a workflow badge to one repository."),
    _s("Monitoring", "Cloud & DevOps", 3, 5, "kubernetes", "Track uptime and response time for one small service.", "prometheus | grafana | observability"),
    # ---- Big data ----
    _s("Apache Spark", "Data", 3, 10, "spark", "Run a word count, then a group-by, on a large CSV.", "pyspark | spark sql", "Spark"),
    _s("Apache Airflow", "Data", 3, 8, "airflow", "Schedule a three-step daily pipeline.", "airflow"),
    _s("Apache Kafka", "Data", 3, 8, "spark", "Stream messages between two small Python scripts.", "kafka"),
    # ---- Testing ----
    _s("Manual Testing", "Testing", 1, 5, "atlassian", "Write 20 test cases for a login page.", "functional testing | regression testing | test cases | test case design | test plans"),
    _s("Test Automation", "Testing", 2, 8, "playwright", "Automate a login and a search flow.", "automation testing | automated testing | automated tests"),
    _s("Selenium", "Testing", 2, 8, "selenium", "Automate a form submission with proper waits.", "selenium webdriver"),
    _s("Playwright", "Testing", 2, 6, "playwright", "Test one user journey in two browsers."),
    _s("Pytest", "Testing", 1, 4, "pytest", "Add ten unit tests to an existing project.", "py.test"),
    _s("Postman", "Testing", 1, 3, "postman", "Create a collection with tests for five endpoints.", "api testing"),
    # ---- Business and process ----
    _s("Agile", "Business", 1, 3, "atlassian", "Run your next college project in two one-week sprints.", "scrum | kanban | sprint planning | agile methodology"),
    _s("Jira", "Business", 1, 2, "atlassian", "Plan a project as epics, stories and tasks."),
    _s("Requirements Gathering", "Business", 1, 5, "atlassian", "Interview two users and write five user stories.", "requirement gathering | requirements analysis | requirement analysis | user stories | brd"),
    _s("Business Analysis", "Business", 2, 6, "atlassian", "Map a real process, before and after your improvement.", "process mapping | gap analysis | process improvement"),
    _s("Stakeholder Management", "Business", 2, 4, "atlassian", "Write a one-page status update for a non-technical reader.", "stakeholder communication | stakeholders"),
    _s("Google Analytics", "Business", 1, 4, "kaggle", "Track visits on your portfolio site and explain one trend.", "ga4 | web analytics"),
    # ---- Security ----
    _s("Cybersecurity", "Security", 2, 12, "linux", "Write a security checklist for one of your own apps.", "cyber security | information security | network security | infosec"),
    _s("Vulnerability Assessment", "Security", 3, 8, "linux", "Scan your own virtual machine and document the fixes.", "vulnerability scanning | vulnerability management | penetration testing"),
    _s("SIEM", "Security", 3, 8, "linux", "Read a sample log file and list the suspicious events.", "splunk | log analysis | security monitoring"),
    # ---- Soft skills ----
    _s("Communication", "Soft Skills", 1, 3, "atlassian", "Explain one project in two minutes to a friend outside tech.", "communication skills | verbal communication | written communication | presentation skills"),
    _s("Teamwork", "Soft Skills", 1, 2, "atlassian", "Write down one example of a team conflict you helped to resolve.", "team work | collaboration | collaborative | team player | cross-functional"),
    _s("Problem Solving", "Soft Skills", 1, 4, "freecodecamp", "Write up one bug: what broke, how you found it, how you fixed it.", "problem-solving | analytical skills | analytical thinking | critical thinking"),
    _s("Leadership", "Soft Skills", 2, 3, "atlassian", "Take the lead on one deliverable and write down the result.", "team lead | team leadership"),
    _s("Time Management", "Soft Skills", 1, 2, "atlassian", "Plan one week in advance and compare it with what happened.", "prioritization | prioritisation"),
]
SKILLS: dict[str, Skill] = {skill.name: skill for skill in _SKILLS}
SOFT_SKILLS = {s.name for s in _SKILLS if s.group == "Soft Skills"}

# "If the resume shows the left skill, the right skills are safe to assume."
# Applied to the RESUME only, never to a job description.
IMPLIED_SKILLS: dict[str, tuple[str, ...]] = {
    "PostgreSQL": ("SQL", "DBMS"), "MySQL": ("SQL", "DBMS"),
    "Pandas": ("Python",), "Scikit-learn": ("Machine Learning", "Python"),
    "FastAPI": ("Python", "REST APIs"), "Flask": ("Python",), "Django": ("Python",),
    "TensorFlow": ("Deep Learning",), "PyTorch": ("Deep Learning",),
    "Matplotlib": ("Data Visualization",), "Seaborn": ("Data Visualization",),
    "Plotly": ("Data Visualization",), "Power BI": ("Data Visualization",),
    "Tableau": ("Data Visualization",), "Exploratory Data Analysis": ("Data Analysis",),
    "React": ("JavaScript",), "TypeScript": ("JavaScript",), "Next.js": ("React", "JavaScript"),
    "Express.js": ("Node.js", "JavaScript"), "Node.js": ("JavaScript",),
    "Spring Boot": ("Java",), "GitHub Actions": ("CI/CD", "Git"),
    "RAG": ("Large Language Models", "Generative AI"),
    "LangChain": ("Large Language Models", "Generative AI"),
    "Large Language Models": ("Generative AI",), "Selenium": ("Test Automation",),
    "Playwright": ("Test Automation",), "Kubernetes": ("Docker",),
}

# A skill name must not be glued to other letters, so that "Java" is not found
# inside "JavaScript" and "js" is not found inside "Node.js".
# Slashes are fine, because lists such as "TensorFlow/PyTorch" are common.
_LEFT = r"(?<![A-Za-z0-9+#_.])(?<![A-Za-z0-9]-)"
_RIGHT = r"(?![A-Za-z0-9+#_]|\.[A-Za-z])"


def _pattern(term: str, ignore_case: bool) -> re.Pattern:
    body = re.escape(term).replace(r"\ ", r"\s+")
    return re.compile(_LEFT + body + _RIGHT, re.IGNORECASE if ignore_case else 0)


@lru_cache(maxsize=1)
def _compiled_patterns() -> list[tuple[re.Pattern, str]]:
    """Build every (regex, canonical name) pair once, longest term first."""
    pairs = []
    for skill in _SKILLS:
        terms = list(skill.aliases) + ([skill.name] if skill.match_name else [])
        pairs += [(t, True, skill.name) for t in terms]
        pairs += [(t, False, skill.name) for t in skill.exact]
    pairs.sort(key=lambda p: len(p[0]), reverse=True)
    compiled = [(_pattern(term, ignore), name) for term, ignore, name in pairs]
    # The language "R" is a single letter: accept it only as an item in a list.
    compiled.append((re.compile(r"(?:(?<=[,;:|(/] )|(?<=[,;:|(/]))R(?=\s*(?:[,;|)/]|$))", re.MULTILINE), "R"))
    return compiled


_URL_OR_EMAIL = re.compile(
    r"(?:https?://|www\.)\S+|\S+@\S+\.\S+|\b(?:github|gitlab|linkedin|kaggle|leetcode)\.(?:com|in|io)\S*",
    re.IGNORECASE,
)


def normalize_skills(text: str) -> str:
    """Rewrite every alias as its canonical name ("Sklearn" -> "Scikit-learn").

    Doing this BEFORE TF-IDF means that a resume saying "ML" and a job saying
    "Machine Learning" share the same words.
    """
    text = _URL_OR_EMAIL.sub(" ", text or "")
    found: list[str] = []

    # Replace each match by a numbered marker first. Without the marker, a second
    # rule could match inside text that an earlier rule has just inserted.
    for pattern, name in _compiled_patterns():
        def mark(_match, name=name):
            found.append(name)
            return f" \x01{len(found) - 1}\x02 "
        text = pattern.sub(mark, text)
    return re.sub(r"\x01(\d+)\x02", lambda m: found[int(m.group(1))], text)


def extract_skills(text: str, include_implied: bool = False) -> list[str]:
    """Return the canonical skills mentioned in the text, in taxonomy order."""
    text = _URL_OR_EMAIL.sub(" ", text or "")
    found = set()
    for pattern, name in _compiled_patterns():
        # Blank out what matched so "JavaScript" is not also read as "Java".
        text, hits = pattern.subn(" \x01 ", text)
        if hits:
            found.add(name)
    if include_implied:
        for name in list(found):
            found.update(IMPLIED_SKILLS.get(name, ()))
    return [name for name in SKILLS if name in found]


# ==========================================================================
# 3. JOB DATASET + JOB DESCRIPTION PARSING
# ==========================================================================
def split_list(cell: str) -> list[str]:
    """'Python; SQL' -> ['Python', 'SQL']"""
    return [item.strip() for item in str(cell).split(";") if item.strip()]


def load_jobs(path: str | Path = DATASET_PATH) -> pd.DataFrame:
    """Load and validate jobs_dataset.csv."""
    path = Path(path)
    if not path.exists():
        raise DatasetError(f"{path.name} was not found. Keep it in the same folder as app.py.")
    try:
        jobs = pd.read_csv(path, dtype=str, keep_default_na=False)
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as exc:
        raise DatasetError(f"{path.name} could not be read as a CSV file.") from exc
    missing = [c for c in REQUIRED_COLUMNS if c not in jobs.columns]
    if missing:
        raise DatasetError(f"{path.name} is missing these columns: {', '.join(missing)}")
    if jobs.empty:
        raise DatasetError(f"{path.name} has no rows.")
    return jobs


def role_skills(role: pd.Series) -> tuple[list[str], list[str]]:
    """Return (core, bonus) skills of a dataset row. Tools count as bonus."""
    core = split_list(role["core_skills"])
    bonus = split_list(role["bonus_skills"]) + split_list(role["tools_and_frameworks"])
    bonus = [s for s in dict.fromkeys(bonus) if s not in core]
    return core, bonus


def role_to_jd(role: pd.Series) -> str:
    """Turn a dataset row into a readable job description."""
    core, bonus = role_skills(role)
    return (
        f"{role['job_title']}\n"
        f"Experience level: {role['experience_level']}\n\n"
        f"About the role:\n{role['job_summary']}\n\n"
        f"Required skills:\n- " + "\n- ".join(core) + "\n\n"
        "Good to have:\n- " + "\n- ".join(bonus)
    )


_BONUS_WORDS = re.compile(
    r"nice[- ]to[- ]have|good[- ]to[- ]have|preferred|bonus|desirable|optional|added advantage|brownie", re.I)
_REQUIRED_WORDS = re.compile(
    r"require|must[- ]have|responsib|qualification|what you|you will|about|skills|eligib|education|experience", re.I)
_PLUS_LINE = re.compile(r"\b(?:is|are|would be|will be)?\s*(?:an?\s+)(?:big\s+|strong\s+)?(?:plus|advantage)\b", re.I)


def parse_job_description(jd_text: str) -> tuple[list[str], list[str]]:
    """Split the skills of a job description into (core, bonus).

    Rule: skills under a heading like "Good to have" are bonus, and so is any
    line ending in "... is a plus". Everything else counts as core.
    """
    core_lines, bonus_lines, in_bonus = [], [], False
    for line in (jd_text or "").splitlines():
        stripped = line.strip(" -*#\t")
        # A heading is a short line, or any line written as "Heading: ..."
        head = stripped.split(":", 1)[0] if ":" in stripped else stripped
        is_heading = bool(head) and len(head) <= 45 and (":" in stripped or len(stripped.split()) <= 6)
        if ":" not in stripped:
            # "Experience with Docker" is a list item, not a heading.
            is_heading = is_heading and not line.lstrip().startswith(("-", "*")) and not extract_skills(stripped)
        if is_heading:
            if _BONUS_WORDS.search(head):
                in_bonus = True
            elif _REQUIRED_WORDS.search(head):
                in_bonus = False
        one_off = _PLUS_LINE.search(stripped) or (len(stripped.split()) <= 12 and _BONUS_WORDS.search(stripped))
        (bonus_lines if in_bonus or one_off else core_lines).append(line)

    core = extract_skills("\n".join(core_lines))
    bonus = [s for s in extract_skills("\n".join(bonus_lines)) if s not in core]
    if not core:                       # only "preferred" skills were listed
        core, bonus = bonus, []
    return core, bonus


def guess_job_title(jd_text: str) -> str:
    """Use the first short line of the job description as its title."""
    for line in (jd_text or "").splitlines():
        line = re.sub(r"^(job title|title|role|position)\s*[:\-]\s*", "", line.strip(" #*-\t"), flags=re.I)
        if 3 <= len(line) <= 80:
            return line
    return "Target role"


# ==========================================================================
# 4. SCORING
# ==========================================================================
def _vectorizer() -> TfidfVectorizer:
    """One shared TF-IDF configuration (single words and two-word phrases)."""
    return TfidfVectorizer(
        ngram_range=(1, 2), stop_words="english", sublinear_tf=True,
        token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z+#.\-]*[a-zA-Z+#]\b",   # keeps "c++", "node.js"
    )


def tfidf_similarity(text_a: str, text_b: str, background: list[str] | None = None) -> float:
    """Cosine similarity (0-1) of two texts in TF-IDF space.

    `background` is a list of other documents (our 40 job profiles). IDF needs
    several documents to learn which words are common and which are special.
    """
    if not (text_a or "").strip() or not (text_b or "").strip():
        return 0.0
    documents = [normalize_skills(text_a), normalize_skills(text_b)] + list(background or [])
    try:
        matrix = _vectorizer().fit_transform(documents)
    except ValueError:                 # nothing left after removing stop words
        return 0.0
    return float(np.clip(cosine_similarity(matrix[0], matrix[1])[0, 0], 0.0, 1.0))


def scale_similarity(cosine: float) -> float:
    """Convert a raw cosine into 0-100 points (see COSINE_FULL_MARKS above)."""
    return float(min(100.0, max(0.0, cosine / COSINE_FULL_MARKS * 100)))


def skill_score(have: set[str], core: list[str], bonus: list[str]) -> float | None:
    """Coverage of core and bonus skills, 0-100. None if the JD lists no skill."""
    if not core and not bonus:
        return None
    core_part = sum(s in have for s in core) / len(core) if core else 0.0
    if not bonus:
        return 100 * core_part
    bonus_part = sum(s in have for s in bonus) / len(bonus)
    return 100 * (CORE_WEIGHT * core_part + BONUS_WEIGHT * bonus_part)


def overall_score(skills: float | None, similarity: float, ats: float) -> float:
    """Weighted average. If the JD has no known skill, the other weights grow."""
    parts = {"similarity": similarity, "ats": ats}
    if skills is not None:
        parts["skills"] = skills
    total_weight = sum(WEIGHTS[name] for name in parts)
    return sum(WEIGHTS[name] * value for name, value in parts.items()) / total_weight


def score_band(score: float) -> tuple[str, str]:
    """Return (label, tone) for a 0-100 score. The bands are guidance only."""
    if score >= 75:
        return "Strong match", "good"
    if score >= 55:
        return "Promising match", "info"
    if score >= 35:
        return "Partial match", "warn"
    return "Early match", "warn"


# ==========================================================================
# 5. ATS STRUCTURE AUDIT
# ==========================================================================
SECTION_HEADINGS = {
    "summary": r"(?:professional |career |profile )?(?:summary|objective|profile)|about(?: me)?",
    "education": r"education(?:al)?(?: background| qualifications?| details)?|academics?(?: background| details)?|qualifications?",
    "skills": r"(?:technical |key |core |professional )?(?:skills|competenc(?:y|ies))(?: summary| set)?|technologies|tech stack|skills (?:&|and) tools",
    "projects": r"(?:academic |personal |key |major |selected )?projects?(?: work| experience)?",
    "experience": r"(?:work |professional |industry |internship )?(?:experience|internships?)|internships? (?:&|and) (?:training|experience)|employment(?: history)?|training",
}
OTHER_HEADINGS = r"certifications?|achievements?|awards?|languages|interests|hobbies|activities|extracurricular.*|references|declaration|publications?|positions? of responsibility|contact.*"

ACTION_VERBS = {
    "achieved", "analyzed", "analysed", "automated", "benchmarked", "built", "cleaned", "collaborated",
    "conducted", "configured", "containerized", "coordinated", "created", "debugged", "delivered",
    "deployed", "designed", "developed", "documented", "engineered", "evaluated", "extracted",
    "fine-tuned", "generated", "implemented", "improved", "increased", "integrated", "launched", "led",
    "managed", "mentored", "migrated", "modeled", "modelled", "optimized", "optimised", "organized",
    "organised", "performed", "planned", "predicted", "presented", "processed", "published", "reduced",
    "refactored", "researched", "resolved", "scraped", "shipped", "solved", "streamlined", "tested",
    "trained", "tuned", "validated", "visualized", "visualised", "wrote",
}

_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
_PHONE = re.compile(r"(?<![\w.])(?:\+?\d{1,3}[\s-]?)?(?:\(?\d{3,5}\)?[\s-]?)\d{3,5}[\s-]?\d{0,5}(?!\w)")
_METRIC = re.compile(
    r"\d+(?:\.\d+)?\s?%"                                       # 25%, 91.5 %
    r"|(?<![\w.])\d+(?:\.\d+)?\s?x\b"                          # 3x
    r"|(?<![\w.])\d{1,3}(?:,\d{2,3})+\+?"                      # 12,000 or 1,20,000
    r"|(?<![\w.])\d+(?:\.\d+)?\s?[kK]\+?(?!\w)"                # 10k+
    r"|(?<![\w.])\d+\+"                                        # 200+
    r"|(?<![\w.])\d+\s(?:\w+\s){0,2}?(?:users?|students?|records?|rows?|images?|features?|models?|hours?|"
    r"minutes?|seconds?|reports?|dashboards?|members?|people|customers?|tests?|pages?|datasets?|apis?|endpoints?)\b",
    re.IGNORECASE,
)
_MARKS_LINE = re.compile(r"cgpa|gpa|percentage|class\s*(?:x|10|12)|10th|12th|ssc|hsc|cbse|icse|b\.?\s?tech|b\.?e\b|b\.?sc|bca|mca", re.I)


def split_sections(text: str) -> dict[str, str]:
    """Split a resume into sections by recognising heading lines."""
    sections: dict[str, list[str]] = {"header": []}
    current = "header"
    for line in text.splitlines():
        bare = re.sub(r"[^a-z&/ ]", "", line.lower()).strip()
        heading = None
        if 0 < len(bare) <= 45:
            for name, pattern in SECTION_HEADINGS.items():
                if re.fullmatch(pattern, bare):
                    heading = name
                    break
            else:
                if re.fullmatch(OTHER_HEADINGS, bare):
                    heading = "other"
        if heading:
            current = heading
            sections.setdefault(current, [])
        else:
            sections[current].append(line)
    return {name: "\n".join(lines).strip() for name, lines in sections.items()}


def find_metrics(text: str) -> list[str]:
    """Numbers that show impact. Exam marks and degrees are ignored."""
    lines = [line for line in text.splitlines() if not _MARKS_LINE.search(line)]
    return [m.group(0).strip() for m in _METRIC.finditer("\n".join(lines))]


def has_phone(text: str) -> bool:
    """True if some number in the text has 10-13 digits and is not a year range."""
    return any(10 <= len(re.sub(r"\D", "", m.group(0))) <= 13 for m in _PHONE.finditer(text))


def count_words(text: str) -> int:
    """Count words. Symbols that stand alone, such as "|" or "-", are ignored."""
    return len(re.findall(r"\b[\w+#.%-]+\b", text))


def audit_ats(text: str) -> dict:
    """Run the ten structure checks. The points add up to exactly 100."""
    sections = split_sections(text)
    low = text.lower()
    words = count_words(text)
    verbs = sorted({w for w in re.findall(r"[a-z]+(?:-[a-z]+)?", low) if w in ACTION_VERBS})
    metrics = find_metrics(text)
    checks: list[dict] = []

    def add(name, points, earned, found, fix):
        status = "pass" if earned >= points else ("partial" if earned > 0 else "fail")
        checks.append({"name": name, "points": points, "earned": round(earned, 1),
                       "status": status, "detail": found, "fix": "" if status == "pass" else fix})

    def has(section):
        return bool(sections.get(section, "").strip())

    # --- Contact details (20 points) ---
    contact = {"email": bool(_EMAIL.search(text)), "phone": has_phone(text)}
    links = {"LinkedIn": "linkedin" in low, "GitHub": "github.com" in low or "github:" in low or "github.io" in low}
    missing = [k for k, ok in contact.items() if not ok]
    add("Email and phone", 12, 6 * sum(contact.values()),
        "Both found" if not missing else f"Missing: {' and '.join(missing)}",
        f"Add your {' and '.join(missing)} on the first lines, as plain text and not inside an image.")
    missing = [k for k, ok in links.items() if not ok]
    add("LinkedIn and GitHub", 8, 4 * sum(links.values()),
        "Both found" if not missing else f"Missing: {' and '.join(missing)}",
        f"Add your {' and '.join(missing)} link. Write out the address, for example github.com/your-name.")

    # --- Sections (50 points) ---
    add("Summary", 8, 8 * has("summary"), "Section found" if has("summary") else "No summary heading found",
        "Add a 'Summary' of 2-3 lines: your degree, your strongest skills and the role you want.")
    add("Education", 10, 10 * has("education"), "Section found" if has("education") else "No education heading found",
        "Add an 'Education' section with your degree, college, year and CGPA.")
    listed = len(extract_skills(sections.get("skills", "")))
    add("Skills", 12, 12 if listed >= 8 else (8 if listed >= 4 else (5 if has("skills") else 0)),
        f"{listed} known skills listed" if has("skills") else "No skills heading found",
        "Use a 'Skills' section with at least 8 relevant skills, written as plain text and separated by commas.")
    add("Projects", 10, 10 * has("projects"), "Section found" if has("projects") else "No projects heading found",
        "Add a 'Projects' section with 2-3 projects. For each: the problem, your tools and the result.")
    add("Experience or internship", 10, 10 * has("experience"),
        "Section found" if has("experience") else "No experience or internship heading found",
        "Add an 'Experience' or 'Internships' section. Volunteering and freelance work also count.")

    # --- Writing quality (30 points) ---
    add("Action verbs", 12, min(12, 2 * len(verbs)),
        f"{len(verbs)} different verbs" + (f" ({', '.join(verbs[:4])}...)" if verbs else ""),
        "Start each bullet with a strong verb that is true for you, such as Built, Analyzed or Automated. Aim for 6 different ones.")
    add("Quantified results", 10, min(10, 2.5 * len(metrics)),
        f"{len(metrics)} found" + (f" ({', '.join(dict.fromkeys(metrics[:4]))})" if metrics else ""),
        "Add real numbers to at least 4 bullets: accuracy, time saved, rows processed or number of users.")
    in_range = 300 <= words <= 800
    near = 200 <= words <= 1100
    add("Length", 8, 8 if in_range else (4 if near else 0), f"{words} words",
        "Aim for 300-800 words, which is about one page. " +
        ("Add detail to your projects." if words < 300 else "Cut older or unrelated points."))

    return {"score": round(sum(c["earned"] for c in checks), 1), "checks": checks,
            "word_count": words, "action_verbs": verbs, "metrics": metrics}


# ==========================================================================
# 6. FULL ANALYSIS + ROLE RECOMMENDER
# ==========================================================================
def analyze(resume_text: str, jd_text: str, jobs: pd.DataFrame | None = None) -> dict:
    """Compare one resume with one job description. Returns a plain dict."""
    if len((resume_text or "").strip()) < MIN_TEXT_CHARS:
        raise ValueError(f"The resume needs at least {MIN_TEXT_CHARS} characters of text.")
    if len((jd_text or "").strip()) < MIN_TEXT_CHARS:
        raise ValueError(f"The job description needs at least {MIN_TEXT_CHARS} characters of text.")

    direct = set(extract_skills(resume_text))
    have = set(extract_skills(resume_text, include_implied=True))
    core, bonus = parse_job_description(jd_text)

    background = [normalize_skills(role_to_jd(r)) for _, r in jobs.iterrows()] if jobs is not None else None
    cosine = tfidf_similarity(resume_text, jd_text, background)
    similarity = scale_similarity(cosine)
    ats = audit_ats(resume_text)
    skills = skill_score(have, core, bonus)

    return {
        "job_title": guess_job_title(jd_text),
        "overall": round(overall_score(skills, similarity, ats["score"]), 1),
        "skill_score": None if skills is None else round(skills, 1),
        "similarity_score": round(similarity, 1),
        "cosine": round(cosine, 3),
        "ats_score": ats["score"],
        "ats": ats,
        "core": core,
        "bonus": bonus,
        "matched_core": [s for s in core if s in have],
        "matched_bonus": [s for s in bonus if s in have],
        "missing_core": [s for s in core if s not in have],
        "missing_bonus": [s for s in bonus if s not in have],
        "implied": sorted(have - direct),
        "resume_skills": [s for s in SKILLS if s in have],
    }


def recommend_roles(resume_text: str, jobs: pd.DataFrame, top_n: int = 5,
                    categories: list[str] | None = None) -> pd.DataFrame:
    """Rank dataset roles for a resume: 60% skill overlap + 40% TF-IDF similarity."""
    if not (resume_text or "").strip():
        raise ValueError("Add a resume first.")
    have = set(extract_skills(resume_text, include_implied=True))

    # Fit on ALL roles, then filter. That way a role keeps the same score
    # whichever category filter is active.
    documents = [normalize_skills(role_to_jd(row)) for _, row in jobs.iterrows()]
    matrix = _vectorizer().fit_transform(documents + [normalize_skills(resume_text)])
    cosines = cosine_similarity(matrix[-1], matrix[:-1]).ravel()

    rows = []
    for (_, role), cosine in zip(jobs.iterrows(), cosines):
        core, bonus = role_skills(role)
        overlap = skill_score(have, core, bonus) or 0.0
        similarity = scale_similarity(cosine)
        rows.append({
            "role_id": role["role_id"], "job_title": role["job_title"], "category": role["category"],
            "match": round(RECOMMENDER_WEIGHTS["skills"] * overlap
                           + RECOMMENDER_WEIGHTS["similarity"] * similarity, 1),
            "skill_overlap": round(overlap, 1), "similarity": round(similarity, 1),
            "cosine": round(float(cosine), 3),
            "matched": [s for s in core + bonus if s in have],
            "missing": [s for s in core + bonus if s not in have],
        })
    ranked = pd.DataFrame(rows).sort_values(["match", "skill_overlap"], ascending=False, kind="stable")
    if categories:
        ranked = ranked[ranked["category"].isin(categories)]
    return ranked.head(top_n).reset_index(drop=True)


# ==========================================================================
# 7. ROADMAP
# ==========================================================================
SKILLS_PER_WEEK = 2        # about 10-20 hours a week, next to college work


def build_roadmap(missing_core: list[str], missing_bonus: list[str], job_title: str = "your target role") -> dict:
    """Turn missing skills into a 4-week plan.

    Core gaps come before bonus gaps, and foundations before advanced topics.
    Weeks 1-3 teach skills; week 4 turns them into a project and a new resume.
    """
    known = [s for s in missing_core if s in SKILLS]
    extra = [s for s in missing_bonus if s in SKILLS and s not in known]
    ordered = (sorted(known, key=lambda s: SKILLS[s].level)
               + sorted(extra, key=lambda s: SKILLS[s].level))
    focus = ordered[: 3 * SKILLS_PER_WEEK]
    later = ordered[3 * SKILLS_PER_WEEK:]
    focus.sort(key=lambda s: SKILLS[s].level)      # foundations first inside the plan

    # Share the skills over three weeks as evenly as possible.
    size, rest = divmod(len(focus), 3)
    themes = ["Foundations", "Applied skills", "Deeper practice"]
    weeks, start = [], 0
    for i in range(3):
        count = size + (1 if i < rest else 0)
        chunk = focus[start:start + count]
        start += count
        items = [{
            "skill": s, "priority": "Core" if s in known else "Bonus", "group": SKILLS[s].group,
            "hours": SKILLS[s].hours, "practice": SKILLS[s].practice,
            "resource_title": RESOURCES[SKILLS[s].resource][0], "resource_url": RESOURCES[SKILLS[s].resource][1],
        } for s in chunk]
        weeks.append({"week": i + 1, "theme": themes[i], "items": items,
                      "hours": sum(item["hours"] for item in items)})

    names = focus[:3]
    combo = (", ".join(names[:-1]) + " and " + names[-1]) if len(names) > 1 else (names[0] if names else "your strongest skills")
    weeks.append({"week": 4, "theme": "Project and interview preparation", "items": [], "hours": 12, "tasks": [
        f"Build one small project for {job_title} that uses {combo}.",
        "Put it on GitHub with a README, a screenshot and clear steps to run it.",
        "Add the project to your resume with one honest, measured result.",
        "Practise explaining the project aloud in two minutes, then answer five likely questions.",
    ]})
    return {"weeks": weeks, "focus": focus, "later": later}


def projected_scores(result: dict, learned: set[str]) -> dict:
    """Score after learning some skills. Similarity and ATS are held constant."""
    have = set(result["matched_core"]) | set(result["matched_bonus"]) | set(learned)
    skills = skill_score(have, result["core"], result["bonus"])
    return {"skills": None if skills is None else round(skills, 1),
            "overall": round(overall_score(skills, result["similarity_score"], result["ats_score"]), 1)}


def readiness_by_week(result: dict, roadmap: dict, already_known: set[str]) -> list[tuple[str, float]]:
    """Projected overall score now and at the end of each learning week."""
    learned = set(already_known)
    points = [("Now", projected_scores(result, learned)["overall"])]
    for week in roadmap["weeks"][:3]:
        learned |= {item["skill"] for item in week["items"]}
        points.append((f"Week {week['week']}", projected_scores(result, learned)["overall"]))
    return points


# ==========================================================================
# 8. OFFLINE WRITING HELP (rules, not AI)
# ==========================================================================
WEAK_OPENERS = {
    "worked on": "Built / Developed / Contributed to",
    "responsible for": "Managed / Delivered / Maintained",
    "helped": "Supported / Contributed to",
    "helped in": "Supported / Contributed to",
    "involved in": "Contributed to / Implemented",
    "did": "Completed / Performed",
    "made": "Built / Created",
    "used": "Applied / Built ... with",
    "participated in": "Contributed to / Presented at",
    "assisted": "Supported / Contributed to",
    "learned": "Applied / Practised",
    "studied": "Researched / Applied",
}


def resume_bullets(resume_text: str) -> list[str]:
    """Collect bullet points from the projects and experience sections."""
    sections = split_sections(resume_text)
    bullets: list[str] = []
    for name in ("experience", "projects"):
        for line in sections.get(name, "").splitlines():
            stripped = line.strip()
            if re.match(r"^[-*•]\s*\S", stripped):
                bullets.append(re.sub(r"^[-*•]\s*", "", stripped))
            elif bullets and stripped and stripped[0].islower():
                bullets[-1] += " " + stripped      # a wrapped line of the same bullet
    return [b for b in bullets if len(b.split()) >= 4]


def rewrite_tips(resume_text: str, limit: int = 4) -> list[dict]:
    """Point at the weakest bullets and say what to change. Invents nothing."""
    tips = []
    for bullet in resume_bullets(resume_text):
        low = bullet.lower()
        weak = next((w for w in sorted(WEAK_OPENERS, key=len, reverse=True) if low.startswith(w + " ")), None)
        problems, template = [], bullet.rstrip(". ")
        if weak:
            problems.append(f"'{bullet[:len(weak)]}' is a weak start. If it is accurate, use {WEAK_OPENERS[weak]}.")
            template = "[Strong verb] " + template[len(weak):].strip()
        if not find_metrics(bullet):
            problems.append("There is no measurable result.")
            template += ", which [improved / reduced / saved] [what] by [X%]"
        if problems and not extract_skills(bullet):   # a bullet with a good verb and a number is fine
            problems.append("It does not name a tool or skill.")
            template += " using [tool]"
        if problems:
            tips.append({"original": bullet, "problems": problems, "template": template + ".",
                         "severity": len(problems) + bool(weak)})
    return sorted(tips, key=lambda t: -t["severity"])[:limit]


def offline_questions(result: dict) -> list[str]:
    """Five question starters filled in from the matched and missing skills."""
    matched = [s for s in result["matched_core"] + result["matched_bonus"] if s not in SOFT_SKILLS]
    missing = [s for s in result["missing_core"] + result["missing_bonus"] if s not in SOFT_SKILLS]
    strong = matched[0] if matched else "your strongest skill"
    second = matched[1] if len(matched) > 1 else strong
    gap = missing[0] if missing else "a tool you have not used before"
    gap2 = missing[1] if len(missing) > 1 else gap
    return [
        f"Walk me through a project where you used {strong}. What was your own contribution?",
        f"What went wrong when you worked with {second}, and how did you find the cause?",
        f"This role uses {gap}. What do you already know about it, and how would you learn the rest?",
        f"When would you choose {gap2}, and when would a simpler option be enough?",
        f"How would you measure success in your first 90 days as {_article(result['job_title'])}?",
    ]


def _article(title: str) -> str:
    return ("an " if title[:1].lower() in "aeiou" else "a ") + title


def offline_cover_letter(result: dict) -> str:
    """A fill-in-the-blanks letter that uses only skills found in the resume."""
    matched = [s for s in result["matched_core"] + result["matched_bonus"] if s not in SOFT_SKILLS][:3]
    gap = next((s for s in result["missing_core"] if s not in SOFT_SKILLS), None)
    skills = " and ".join([", ".join(matched[:-1]), matched[-1]] if len(matched) > 1 else matched) or "[your top skills]"
    learning = f"\n\nI am currently learning {gap} so that I can contribute sooner. [Delete this line if it is not true.]" if gap else ""
    return (
        f"Subject: Application for {result['job_title']}\n\n"
        "Dear [Hiring manager's name],\n\n"
        f"I am applying for the {result['job_title']} role at [Company]. "
        f"My projects have given me hands-on practice with {skills}, which your job description asks for.\n\n"
        "In [project name], I [what you built] for [who it helped]. The result was [X%] [what improved]."
        f"{learning}\n\n"
        "I would welcome the chance to show you the project and hear about your team's priorities.\n\n"
        "Regards,\n[Your name]\n[Phone] | [GitHub link]"
    )


# ==========================================================================
# 9. REPORT EXPORT
# ==========================================================================
DISCLAIMER = (
    "Resumes are processed strictly in memory during your session and are not saved to any database. "
    "ATS and similarity scores are educational guidance estimates — not guarantees of hiring outcomes."
)


def report_dict(result: dict, roadmap: dict) -> dict:
    """The JSON export. The resume text itself is deliberately left out."""
    keep = ["job_title", "overall", "skill_score", "similarity_score", "cosine", "ats_score",
            "matched_core", "matched_bonus", "missing_core", "missing_bonus", "implied"]
    return {
        "tool": "SkillBridge AI", "method": "Offline NLP/ML", "weights": WEIGHTS,
        **{k: result[k] for k in keep},
        "ats_checks": result["ats"]["checks"], "roadmap": roadmap["weeks"],
        "learn_later": roadmap["later"], "notice": DISCLAIMER,
    }


def report_markdown(result: dict, roadmap: dict) -> str:
    """The same report as readable Markdown."""
    show = lambda items: ", ".join(items) if items else "None"
    skills = "n/a (no known skill in this JD)" if result["skill_score"] is None else f"{result['skill_score']:.0f}/100"
    lines = [
        "# SkillBridge AI - Analysis Report", "",
        f"**Target role:** {result['job_title']}  ",
        f"**Overall match:** {result['overall']:.0f}%  ",
        "**Method:** Offline NLP/ML (TF-IDF, cosine similarity, skill taxonomy)", "",
        "| Component | Weight | Score |", "|---|---|---|",
        f"| Hard skill match | 50% | {skills} |",
        f"| Text similarity | 30% | {result['similarity_score']:.0f}/100 (raw cosine {result['cosine']:.2f}) |",
        f"| ATS structure | 20% | {result['ats_score']:.0f}/100 |", "",
        "## Skills", "",
        f"- **Matched core:** {show(result['matched_core'])}",
        f"- **Matched bonus:** {show(result['matched_bonus'])}",
        f"- **Missing core:** {show(result['missing_core'])}",
        f"- **Missing bonus:** {show(result['missing_bonus'])}", "",
        "## ATS checklist", "",
    ]
    for c in result["ats"]["checks"]:
        mark = "x" if c["status"] == "pass" else " "
        lines.append(f"- [{mark}] **{c['name']}** ({c['earned']:g}/{c['points']}): {c['detail']}"
                     + (f". Fix: {c['fix']}" if c["fix"] else ""))
    lines += ["", "## 4-week roadmap", ""]
    for week in roadmap["weeks"]:
        lines.append(f"### Week {week['week']}: {week['theme']}")
        lines += [f"- **{i['skill']}** ({i['priority']}, about {i['hours']} h): {i['practice']} "
                  f"[{i['resource_title']}]({i['resource_url']})" for i in week["items"]]
        lines += [f"- {task}" for task in week.get("tasks", [])]
        if not week["items"] and not week.get("tasks"):
            lines.append("- No gap left for this week. Use it to deepen a skill you already have.")
        lines.append("")
    if roadmap["later"]:
        lines += [f"**After this month:** {', '.join(roadmap['later'])}", ""]
    lines += ["---", DISCLAIMER]
    return "\n".join(lines)


# ==========================================================================
# 10. DATASET STATISTICS
# ==========================================================================
def dataset_stats(jobs: pd.DataFrame) -> dict:
    """Numbers behind the KPI cards and charts of the Market Insights tab."""
    per_role = [sum(role_skills(row), []) for _, row in jobs.iterrows()]
    demand = pd.Series([s for skills in per_role for s in skills]).value_counts()
    return {
        "roles": len(jobs), "categories": jobs["category"].nunique(), "skills": len(demand),
        "avg_skills": round(sum(map(len, per_role)) / len(per_role), 1),
        "demand": demand, "by_category": jobs["category"].value_counts(),
    }
