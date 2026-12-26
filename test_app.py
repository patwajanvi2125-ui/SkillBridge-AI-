"""
test_app.py - automated checks for SkillBridge AI.

Run from the project folder with:   python -m pytest test_app.py -v
No internet connection and no API key are needed. The LLM calls are replaced by
fake answers, so these tests never contact Gemini or Groq.
"""

import io
from pathlib import Path
from types import SimpleNamespace

import pytest
import requests
from pypdf import PdfReader, PdfWriter

import analyzer as az
import llm_helper as llm

ROOT = Path(__file__).resolve().parent
SAMPLE_PDF = ROOT / "sample_resumes" / "sample_fresher_resume.pdf"
SAMPLE_JD = ROOT / "sample_resumes" / "sample_jd.txt"


@pytest.fixture(scope="module")
def jobs():
    return az.load_jobs()


@pytest.fixture(scope="module")
def resume():
    return az.extract_text(SAMPLE_PDF.name, SAMPLE_PDF.read_bytes())


@pytest.fixture(scope="module")
def jd():
    return SAMPLE_JD.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def result(resume, jd, jobs):
    return az.analyze(resume, jd, jobs)


# --------------------------------------------------------------- Dataset ---
class TestDataset:
    def test_schema_and_size(self, jobs):
        assert list(jobs.columns) == az.REQUIRED_COLUMNS
        assert len(jobs) >= 35
        assert jobs["role_id"].is_unique and jobs["job_title"].is_unique
        assert (jobs.map(lambda cell: cell.strip()) != "").all().all()

    def test_every_skill_is_in_the_taxonomy(self, jobs):
        for _, role in jobs.iterrows():
            core, bonus = az.role_skills(role)
            assert set(core + bonus) <= set(az.SKILLS), role["job_title"]
            assert len(core) >= 4

    def test_learning_links_come_from_the_checked_list(self, jobs):
        checked = set(az.RESOURCES.values())
        for _, role in jobs.iterrows():
            for item in az.split_list(role["learning_resources"]):
                title, url = [part.strip() for part in item.split("|")]
                assert (title, url) in checked and url.startswith("https://")
        assert all(skill.resource in az.RESOURCES for skill in az.SKILLS.values())

    def test_role_survives_conversion_to_jd_and_back(self, jobs):
        for _, role in jobs.iterrows():
            core, bonus = az.role_skills(role)
            parsed_core, parsed_bonus = az.parse_job_description(az.role_to_jd(role))
            assert set(parsed_core) == set(core), role["job_title"]
            assert set(parsed_bonus) == set(bonus), role["job_title"]

    def test_missing_or_broken_csv(self, tmp_path):
        with pytest.raises(az.DatasetError, match="not found"):
            az.load_jobs(tmp_path / "jobs_dataset.csv")
        bad = tmp_path / "bad.csv"
        bad.write_text("role_id,job_title\nR01,Tester\n", encoding="utf-8")
        with pytest.raises(az.DatasetError, match="missing these columns"):
            az.load_jobs(bad)
        bad.write_text("", encoding="utf-8")
        with pytest.raises(az.DatasetError):
            az.load_jobs(bad)


# ---------------------------------------------------------- File reading ---
def make_pdf(pages: int = 1, password: str | None = None, algorithm: str = "AES-256") -> bytes:
    writer = PdfWriter()
    for _ in range(pages):
        writer.add_blank_page(width=300, height=300)
    if password is not None:
        writer.encrypt(password, "owner-password", algorithm=algorithm)
    buffer = io.BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


class TestFileReading:
    def test_sample_pdf(self, resume):
        assert len(PdfReader(SAMPLE_PDF).pages) == 1
        assert "Aarav Sharma" in resume and "PROJECTS" in resume

    @pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "utf-16", "cp1252"])
    def test_txt_encodings(self, encoding):
        text = "Résumé of a student who knows Python, SQL and Machine Learning very well."
        assert "Python" in az.extract_text("cv.TXT", text.encode(encoding))

    @pytest.mark.parametrize("name, data, message", [
        ("resume.docx", b"abc", "not supported"),
        ("resume", b"abc", "not supported"),
        ("resume.pdf", b"", "empty"),
        ("resume.pdf", b"this is not a pdf at all", "could not be read"),
        ("resume.pdf", b"%PDF-1.7\n1 0 obj\n<<garbage", "could not be read"),
        ("resume.txt", b"too short", "too short"),
        ("resume.pdf", b"x" * (az.MAX_FILE_MB * 1024 * 1024 + 1), "larger than"),
    ])
    def test_bad_files(self, name, data, message):
        with pytest.raises(az.ResumeError, match=message):
            az.extract_text(name, data)

    def test_truncated_pdf(self):
        with pytest.raises(az.ResumeError):
            az.extract_text("cut.pdf", SAMPLE_PDF.read_bytes()[:700])

    def test_scanned_pdf_explains_ocr(self):
        with pytest.raises(az.ResumeError, match="OCR"):
            az.extract_text("scan.pdf", make_pdf())

    @pytest.mark.parametrize("algorithm", ["RC4-128", "AES-256"])
    def test_password_protected_pdf(self, algorithm):
        with pytest.raises(az.ResumeError, match="password"):
            az.extract_text("locked.pdf", make_pdf(password="secret", algorithm=algorithm))

    def test_too_many_pages(self):
        with pytest.raises(az.ResumeError, match="pages"):
            az.extract_text("book.pdf", make_pdf(pages=az.MAX_PDF_PAGES + 1))


# ---------------------------------------------------------------- Skills ---
class TestSkills:
    @pytest.mark.parametrize("alias, name", [
        ("JS", "JavaScript"), ("js", "JavaScript"), ("ML", "Machine Learning"), ("Postgres", "PostgreSQL"),
        ("Sklearn", "Scikit-learn"), ("scikit learn", "Scikit-learn"), ("k8s", "Kubernetes"),
        ("ReactJS", "React"), ("React.js", "React"), ("NodeJS", "Node.js"), ("PowerBI", "Power BI"),
        ("Amazon Web Services", "AWS"), ("NLP", "Natural Language Processing"), ("GenAI", "Generative AI"),
        ("Retrieval-Augmented Generation", "RAG"), ("MS Excel", "Excel"), ("DSA", "Data Structures & Algorithms"),
        ("CI/CD", "CI/CD"), ("RESTful APIs", "REST APIs"), ("OOPs", "Object-Oriented Programming"),
    ])
    def test_aliases(self, alias, name):
        assert az.extract_skills(f"I have used {alias}, and I liked it.") == [name]
        assert name in az.normalize_skills(f"I have used {alias}.")

    @pytest.mark.parametrize("text, wrong", [
        ("I write JavaScript", "Java"), ("Built with Node.js", "JavaScript"), ("Add 5 ml of water", "Machine Learning"),
        ("I excel at sports", "Excel"), ("the rest of the team", "REST APIs"), ("R&D department", "R"),
        ("See github.com/student and me@python.org", "Git"), ("me@python.org", "Python"), ("MySQL", "SQL"),
        ("rage and storage", "RAG"),
    ])
    def test_no_false_matches(self, text, wrong):
        assert wrong not in az.extract_skills(text)

    @pytest.mark.parametrize("text, expected", [
        ("Python, R, SQL", {"Python", "R", "SQL"}), ("TensorFlow/PyTorch", {"TensorFlow", "PyTorch"}),
        ("-Python\n-Docker", {"Python", "Docker"}), ("Python-based tools", {"Python"}), ("", set()),
    ])
    def test_lists_and_punctuation(self, text, expected):
        assert set(az.extract_skills(text)) == expected

    def test_every_canonical_name_finds_itself(self):
        for name in az.SKILLS:
            text = f"Python, {name}, SQL"
            assert name in az.extract_skills(text), name

    def test_implied_skills_are_opt_in(self):
        assert az.extract_skills("Pandas") == ["Pandas"]
        assert set(az.extract_skills("Pandas", include_implied=True)) == {"Pandas", "Python"}

    def test_jd_core_and_bonus_split(self):
        jd = ("Data role\nRequired skills:\n- Python\n- SQL\nExperience with Tableau\n"
              "AWS is a plus\nNice to have:\nExperience with Docker\n- Airflow\nResponsibilities:\n- Build reports in Excel")
        core, bonus = az.parse_job_description(jd)
        assert set(core) == {"Python", "SQL", "Tableau", "Excel"}
        assert set(bonus) == {"AWS", "Docker", "Apache Airflow"}


# --------------------------------------------------------------- Scoring ---
class TestScoring:
    def test_similarity_range_and_order(self, resume, jd):
        same = az.tfidf_similarity(jd, jd)
        close = az.tfidf_similarity(resume, jd)
        far = az.tfidf_similarity("Registered nurse for hospital ward patient care and medication.", jd)
        assert same == pytest.approx(1.0)
        assert 0 <= far < close < same

    def test_aliases_improve_similarity(self):
        assert az.tfidf_similarity("sklearn postgres", "Scikit-learn PostgreSQL") == pytest.approx(1.0)

    @pytest.mark.parametrize("a, b", [("", "Python"), ("the and of", "is a the"), ("123 456", "789")])
    def test_similarity_with_nothing_to_compare(self, a, b):
        assert az.tfidf_similarity(a, b) == 0.0

    def test_skill_score_formula(self):
        assert az.skill_score({"Python"}, ["Python", "SQL"], []) == 50
        assert az.skill_score({"Python", "SQL"}, ["Python", "SQL"], ["Docker"]) == pytest.approx(80)
        assert az.skill_score(set(), [], []) is None

    def test_overall_formula(self, result):
        assert sum(az.WEIGHTS.values()) == pytest.approx(1)
        expected = 0.5 * result["skill_score"] + 0.3 * result["similarity_score"] + 0.2 * result["ats_score"]
        assert result["overall"] == pytest.approx(expected, abs=0.1)
        assert az.overall_score(None, 50, 100) == pytest.approx(70)     # (0.3*50 + 0.2*100) / 0.5

    def test_sample_result(self, result):
        assert {"Python", "SQL", "Scikit-learn"} <= set(result["matched_core"])
        assert {"FastAPI", "Docker", "PostgreSQL"} <= set(result["missing_core"])
        assert not set(result["matched_core"]) & set(result["missing_core"])
        assert result["job_title"] == "Junior Machine Learning Engineer"

    def test_jd_without_known_skills(self, resume, jobs):
        result = az.analyze(resume, "We need a cheerful person to water the plants in our garden every single day.", jobs)
        assert result["skill_score"] is None and 0 <= result["overall"] <= 100

    @pytest.mark.parametrize("a, b", [("", "x" * 100), ("x" * 100, ""), ("   ", "   ")])
    def test_empty_inputs(self, a, b):
        with pytest.raises(ValueError):
            az.analyze(a, b)


# ------------------------------------------------------------- ATS audit ---
class TestATS:
    def test_points_add_up_to_100(self):
        checks = az.audit_ats("anything")["checks"]
        assert sum(c["points"] for c in checks) == 100 and len(checks) == 10

    def test_good_resume_beats_bad_text(self, resume):
        good, bad = az.audit_ats(resume), az.audit_ats("I am a student looking for a job. Please hire me.")
        assert good["score"] > 85 and bad["score"] < 15
        assert all(c["fix"] for c in bad["checks"] if c["status"] != "pass")

    def test_missing_section_gets_a_fix(self, resume):
        audit = az.audit_ats(resume.replace("PROJECTS", ""))
        check = next(c for c in audit["checks"] if c["name"] == "Projects")
        assert check["status"] == "fail" and "Projects" in check["fix"]

    def test_metrics_ignore_exam_marks(self):
        assert az.find_metrics("CGPA 8.2, Class XII 86%") == []
        assert az.find_metrics("Cut load time by 40% for 1,200 users") == ["40%", "1,200"]

    @pytest.mark.parametrize("text, expected", [
        ("+91 90000 00000", True), ("9000000000", True), ("(022) 2345-6789", True), ("2023 - 2027", False), ("CGPA 8.2", False)])
    def test_phone(self, text, expected):
        assert az.has_phone(text) is expected


# ------------------------------------------- Recommender and roadmap ---
class TestRecommenderAndRoadmap:
    def test_ranking(self, resume, jobs):
        ranked = az.recommend_roles(resume, jobs, 10)
        assert len(ranked) == 10
        assert ranked["match"].is_monotonic_decreasing
        assert ranked["match"].between(0, 100).all()
        assert ranked.iloc[0]["category"] in {"AI & Machine Learning", "Data Science", "Data Analytics"}

    def test_category_filter_keeps_scores(self, resume, jobs):
        everything = az.recommend_roles(resume, jobs, len(jobs)).set_index("role_id")["match"]
        filtered = az.recommend_roles(resume, jobs, 5, ["Backend Development"])
        assert set(filtered["category"]) == {"Backend Development"}
        assert all(everything[r["role_id"]] == r["match"] for _, r in filtered.iterrows())

    def test_a_different_resume_gets_different_roles(self, jobs):
        web = "Frontend student. Skills: HTML, CSS, JS, ReactJS, Tailwind, Git, responsive web design. Built 3 websites."
        assert az.recommend_roles(web, jobs, 1).iloc[0]["category"] == "Web & Full-Stack"

    def test_roadmap(self, result):
        plan = az.build_roadmap(result["missing_core"], result["missing_bonus"], result["job_title"])
        assert [w["week"] for w in plan["weeks"]] == [1, 2, 3, 4]
        planned = [i["skill"] for w in plan["weeks"] for i in w["items"]]
        assert planned == plan["focus"] and len(planned) == len(set(planned))
        assert set(planned) | set(plan["later"]) == set(result["missing_core"] + result["missing_bonus"])
        assert set(result["missing_core"]) <= set(planned)               # core gaps come first
        assert all(i["resource_url"].startswith("https://") for w in plan["weeks"] for i in w["items"])

    def test_roadmap_without_gaps(self):
        plan = az.build_roadmap([], [])
        assert plan["focus"] == [] and len(plan["weeks"]) == 4 and plan["weeks"][3]["tasks"]

    def test_projection(self, result):
        plan = az.build_roadmap(result["missing_core"], result["missing_bonus"])
        values = [v for _, v in az.readiness_by_week(result, plan, set())]
        assert values[0] == pytest.approx(result["overall"], abs=0.1)
        assert values == sorted(values) and values[-1] > values[0]
        assert az.projected_scores(result, {"Docker"})["overall"] > values[0]


# ---------------------------------------------- Offline help and export ---
class TestOfflineHelp:
    def test_tips_flag_weak_bullets_only(self, resume):
        originals = " ".join(t["original"] for t in az.rewrite_tips(resume, limit=20))
        assert "Responsible for writing" in originals and "Built a churn classifier" not in originals

    def test_questions_and_letter(self, result):
        assert len(az.offline_questions(result)) == 5
        letter = az.offline_cover_letter(result)
        assert "[Company]" in letter and "[Your name]" in letter and "[X%]" in letter

    def test_exports_leave_out_the_resume_text(self, result):
        import json
        plan = az.build_roadmap(result["missing_core"], result["missing_bonus"], result["job_title"])
        markdown, data = az.report_markdown(result, plan), json.dumps(az.report_dict(result, plan))
        for text in (markdown, data):
            assert "aarav.sharma@example.com" not in text and "Docker" in text
        assert "## 4-week roadmap" in markdown and "not guarantees" in markdown


# ------------------------------------------- GenAI helper (no network) ---
def fake_response(status: int, payload: dict | None = None, text: str = ""):
    return SimpleNamespace(status_code=status, text=text or str(payload), json=lambda: payload)


GEMINI_OK = {"candidates": [{"content": {"parts": [{"text": "secret plan", "thought": True}, {"text": "Hello"}]}}]}
GROQ_OK = {"choices": [{"message": {"content": "Hello"}}]}


class TestGenAI:
    @pytest.mark.parametrize("provider, payload", [("Gemini", GEMINI_OK), ("Groq", GROQ_OK)])
    def test_success_and_key_handling(self, monkeypatch, provider, payload):
        sent = {}

        def post(url, headers, json, timeout):
            sent.update(url=url, headers=headers, json=json)
            return fake_response(200, payload)

        monkeypatch.setattr(requests, "post", post)
        answer = llm.generate(provider, "  my-key ", "bullets", "resume", "jd", ["Python"], ["Docker"])
        assert answer.ok and answer.text == "Hello"
        assert "my-key" not in sent["url"] and "my-key" not in str(sent["json"])
        assert any("my-key" in value for value in sent["headers"].values())

    @pytest.mark.parametrize("status, body, words", [
        (400, "API key not valid", "did not accept"), (401, "invalid", "did not accept"), (403, "denied", "did not accept"),
        (429, "quota", "limit"), (404, "no model", "no longer available"), (413, "too large", "too long"),
        (503, "busy", "temporary problem"), (418, "teapot", "error 418")])
    def test_http_errors(self, monkeypatch, status, body, words):
        monkeypatch.setattr(requests, "post", lambda *a, **k: fake_response(status, {}, body))
        answer = llm.generate("Gemini", "my-key", "letter", "resume", "jd", [], [])
        assert not answer.ok and words in answer.error and "my-key" not in answer.error

    @pytest.mark.parametrize("error, words", [(requests.Timeout(), "longer than"), (requests.ConnectionError(), "could not be reached")])
    def test_network_errors(self, monkeypatch, error, words):
        def post(*args, **kwargs):
            raise error
        monkeypatch.setattr(requests, "post", post)
        assert words in llm.generate("Groq", "my-key", "letter", "resume", "jd", [], []).error

    @pytest.mark.parametrize("payload", [{}, {"candidates": []}, {"candidates": [{"finishReason": "SAFETY"}]}])
    def test_empty_answers(self, monkeypatch, payload):
        monkeypatch.setattr(requests, "post", lambda *a, **k: fake_response(200, payload))
        assert "empty answer" in llm.generate("Gemini", "my-key", "letter", "resume", "jd", [], []).error

    def test_backup_model(self, monkeypatch):
        used = []

        def post(url, headers, json, timeout):
            used.append(json["model"])
            return fake_response(404, {}, "gone") if len(used) == 1 else fake_response(200, GROQ_OK)

        monkeypatch.setattr(requests, "post", post)
        answer = llm.generate("Groq", "my-key", "questions", "resume", "jd", [], [])
        assert answer.ok and used == llm.PROVIDERS["Groq"]["models"]

    def test_no_key_means_no_request(self, monkeypatch):
        monkeypatch.setattr(requests, "post", lambda *a, **k: pytest.fail("A request was sent without a key"))
        assert not llm.generate("Gemini", " ", "bullets", "resume", "jd", [], []).ok

    def test_prompt_removes_contact_details(self, resume, jd):
        prompt = llm.build_prompt("bullets", resume, jd, ["Python"], ["Docker"])
        for private in ("aarav.sharma@example.com", "90000 00000", "linkedin.com/in", "github.com/aarav"):
            assert private not in prompt
        assert "2023 - 2027" in prompt and "7,000+" in prompt
        assert "[X%]" in llm.SYSTEM_PROMPT and "Never invent" in llm.SYSTEM_PROMPT

    def test_invented_numbers_are_caught(self):
        resume = "Built a model on 7,000 records with 84% accuracy."
        text = "**Original:** x\n**Rewrite:** Built a model on 7000 records with 84% accuracy, saving 35% of cost by [X%]."
        assert llm.unsupported_numbers(text, resume) == ["35%"]


# --------------------------------------------------------- The real app ---
class TestApp:
    """Runs app.py with Streamlit's own test tool (no browser needed)."""

    @staticmethod
    def start():
        from streamlit.testing.v1 import AppTest
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
        assert not app.exception
        return app

    @staticmethod
    def click(app, label):
        next(b for b in app.button if b.label == label).click()
        app.run()
        assert not app.exception
        return app

    def test_empty_start_and_warnings(self):
        app = self.click(self.start(), "Analyze match")
        assert len(app.warning) == 2

    def test_sample_flow_works_offline(self, monkeypatch):
        monkeypatch.setattr(requests, "post", lambda *a, **k: pytest.fail("The offline mode used the network"))
        app = self.click(self.start(), "Try the full sample")
        assert "Aarav Sharma" in app.session_state["resume_text"]
        assert len([b for b in app.button if b.label == "Load as target JD"]) == 5
        assert len(app.checkbox) == 10
        app.checkbox[0].check().run()
        assert not app.exception
        app.slider[0].set_value(10).run()
        assert len([b for b in app.button if b.label == "Load as target JD"]) == 10
        self.click(app, "Load as target JD")
        assert "Required skills" in app.session_state["jd_text"]
        self.click(app, "Clear all")
        assert app.session_state["resume_text"] == ""

    def test_bad_key_falls_back_to_offline(self, monkeypatch):
        monkeypatch.setattr(requests, "post", lambda *a, **k: fake_response(401, {}, "invalid"))
        app = self.click(self.start(), "Try the full sample")
        app.text_input(key="api_key").set_value("wrong-key").run()
        self.click(app, "Rewrite my bullets")
        assert any("did not accept" in w.value and "offline version" in w.value for w in app.warning)

    def test_genai_answer_and_invented_number_warning(self, monkeypatch):
        reply = {"candidates": [{"content": {"parts": [{"text": "**Rewrite:** Built a model that saved 77% of time."}]}}]}
        monkeypatch.setattr(requests, "post", lambda *a, **k: fake_response(200, reply))
        app = self.click(self.start(), "Try the full sample")
        app.text_input(key="api_key").set_value("some-key").run()
        self.click(app, "Rewrite my bullets")
        assert any("77%" in w.value for w in app.warning)

    def test_missing_dataset_does_not_crash(self, monkeypatch, tmp_path):
        import streamlit as st
        st.cache_data.clear()
        monkeypatch.setattr(az, "DATASET_PATH", tmp_path / "jobs_dataset.csv")
        monkeypatch.setattr(az.load_jobs, "__defaults__", (tmp_path / "jobs_dataset.csv",))
        app = self.start()
        assert any("was not found" in e.value for e in app.error)
        self.click(app, "Try the full sample")
        st.cache_data.clear()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
