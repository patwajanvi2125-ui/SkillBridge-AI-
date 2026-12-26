"""
app.py - the Streamlit user interface of SkillBridge AI.

Run it from the project folder with:   python -m streamlit run app.py

This file only deals with what the user sees. All calculations live in
analyzer.py, and the optional AI calls live in llm_helper.py.

How Streamlit works, in one line: after every click the whole script runs again
from top to bottom, and `st.session_state` remembers values between the runs.
"""

from __future__ import annotations

import hashlib
import json
from html import escape

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import analyzer as az
import llm_helper as llm

# --------------------------------------------------------------------------
# Page setup, colors and CSS
# --------------------------------------------------------------------------
st.set_page_config(page_title="SkillBridge AI", page_icon=":material/conversion_path:", layout="wide")

NAVY, INDIGO, GREEN, AMBER, RED = "#0F172A", "#4F46E5", "#059669", "#D97706", "#DC2626"
MUTED, GRID, TRACK = "#475569", "#E2E8F0", "#E0E7FF"
SAMPLE_DIR = az.BASE_DIR / "sample_resumes"

st.html("""
<style>
.block-container {padding-top: 3.9rem; padding-bottom: 3rem; max-width: 1240px;}

/* Sidebar: less empty space, and small text that stays readable on navy */
section[data-testid="stSidebar"] [data-testid="stSidebarHeader"] {padding-bottom:0; margin-bottom:0; height:2.6rem;}
section[data-testid="stSidebar"] [data-testid="stVerticalBlock"] {gap:.65rem;}
section[data-testid="stSidebar"] hr {margin:.5rem 0;}
section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] {opacity:1; color:#CBD5E1;}
section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] * {opacity:1;}
section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {color:#CBD5E1;}
section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] a {color:#A5B4FC;}

/* Header band */
.sb-hero {background:#0F172A; color:#F8FAFC; border-radius:14px; padding:22px 28px; margin-bottom:4px;}
.sb-hero h1 {color:#F8FAFC; font-size:1.75rem; font-weight:700; margin:0; padding:0; letter-spacing:-.01em;}
.sb-hero p {color:#CBD5E1; margin:6px 0 0; font-size:1rem;}

/* Labels that say where a result came from */
.sb-tag {display:inline-block; font-size:.78rem; font-weight:600; border-radius:6px; padding:2px 9px;}
.sb-offline {background:#D1FAE5; color:#065F46;}
.sb-genai {background:#E0E7FF; color:#3730A3;}

/* Skill pills */
.sb-pill {display:inline-block; border-radius:999px; padding:4px 12px; margin:0 6px 7px 0;
          font-size:.88rem; font-weight:500; border:1px solid transparent;}
.sb-good {background:#D1FAE5; color:#065F46; border-color:#6EE7B7;}
.sb-crit {background:#FEE2E2; color:#991B1B; border-color:#FCA5A5;}
.sb-warn {background:#FEF3C7; color:#92400E; border-color:#FCD34D;}
.sb-none {color:#475569; font-size:.92rem;}

/* Score rows */
.sb-row {margin:0 0 18px;}
.sb-row-top {display:flex; justify-content:space-between; gap:12px; font-weight:600; color:#0F172A;}
.sb-row-note {color:#475569; font-size:.88rem; margin-top:5px;}
.sb-track {background:#E0E7FF; height:9px; border-radius:6px; margin-top:7px;}
.sb-fill {background:#4F46E5; height:9px; border-radius:6px;}

/* ATS checklist */
.sb-check {display:grid; grid-template-columns:86px 1fr auto; gap:14px; padding:11px 2px; border-bottom:1px solid #E2E8F0;}
.sb-check:last-child {border-bottom:none;}
.sb-check b {color:#0F172A;} .sb-check span.d {color:#475569;}
.sb-check .fix {color:#0F172A; margin-top:3px;}
.sb-check .pts {color:#475569; white-space:nowrap;}
.sb-status {font-size:.8rem; font-weight:600; border-radius:6px; padding:2px 0; text-align:center; height:fit-content;}

/* Numbers */
.sb-kpi {background:#FFFFFF; border:1px solid #D8DFE9; border-radius:12px; padding:15px 18px;}
.sb-kpi .l {color:#475569; font-size:.92rem;} .sb-kpi .v {color:#0F172A; font-size:1.9rem; font-weight:700; line-height:1.25;}
.sb-match {font-size:2rem; font-weight:700; color:#0F172A; line-height:1.1;}
.sb-small {color:#475569; font-size:.9rem;}
.sb-title {font-size:1.12rem; font-weight:650; color:#0F172A;}
.sb-notice {border-left:3px solid #818CF8; padding:2px 0 2px 12px; font-size:.86rem; color:#CBD5E1; line-height:1.5;}
@media (max-width:640px) {.sb-check {grid-template-columns:66px 1fr auto; gap:10px;} .sb-hero {padding:18px;}}
[data-testid="stCheckbox"] label:has(input:not(:checked)) > span:first-child + div {border-color:#64748B;}
</style>
""")


# --------------------------------------------------------------------------
# Small display helpers
# --------------------------------------------------------------------------
def tag(kind: str) -> str:
    """A label that tells the user whether a result is offline or AI-made."""
    return ('<span class="sb-tag sb-genai">GenAI LLM</span>' if kind == "genai"
            else '<span class="sb-tag sb-offline">Offline NLP/ML</span>')


def pills(skills: list[str], style: str, empty: str = "None") -> str:
    if not skills:
        return f'<span class="sb-none">{escape(empty)}</span>'
    return "".join(f'<span class="sb-pill sb-{style}">{escape(s)}</span>' for s in skills)


def score_row(label: str, weight: str, score: float | None, note: str) -> str:
    shown, width = ("n/a", 0) if score is None else (f"{score:.0f} / 100", max(0, min(100, score)))
    return (f'<div class="sb-row"><div class="sb-row-top"><span>{label} '
            f'<span class="sb-small">({weight} of total)</span></span><span>{shown}</span></div>'
            f'<div class="sb-track"><div class="sb-fill" style="width:{width:.0f}%"></div></div>'
            f'<div class="sb-row-note">{note}</div></div>')


def show_chart(fig: go.Figure, key: str, height: int, left: int = 8, bottom: int = 8) -> None:
    """Apply one shared look to every chart, then draw it."""
    fig.update_layout(
        height=height, margin=dict(l=left, r=8, t=8, b=bottom), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Source Sans, Source Sans Pro, sans-serif", size=14, color=NAVY),
        hoverlabel=dict(bgcolor=NAVY, font_color="#F8FAFC"), bargap=0.42,
        legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0, title=None, traceorder="normal"),
    )
    st.plotly_chart(fig, width="stretch", theme=None, key=key, config={"displayModeBar": False})


def bar_chart(labels: list[str], values: list[float], hover: str, suffix: str = "", color: str = INDIGO) -> go.Figure:
    """Horizontal bars, largest on top, with the value at the end of each bar."""
    fig = go.Figure(go.Bar(
        x=values[::-1], y=labels[::-1], orientation="h", marker=dict(color=color, cornerradius=4),
        text=[f"{v:.0f}{suffix}" for v in values[::-1]], textposition="outside", cliponaxis=False,
        hovertemplate="%{y}<br>" + hover + ": %{x:.0f}" + suffix + "<extra></extra>",
    ))
    fig.update_xaxes(visible=False, range=[0, max(values or [1]) * 1.12])
    fig.update_yaxes(automargin=True, ticksuffix="  ")
    return fig


# --------------------------------------------------------------------------
# Data and session state
# --------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def get_jobs(modified: float) -> pd.DataFrame:
    """Only the public job dataset is cached. Resumes never go in this cache,
    because Streamlit shares it between all visitors of the app."""
    return az.load_jobs()


try:
    jobs = get_jobs(az.DATASET_PATH.stat().st_mtime if az.DATASET_PATH.exists() else 0.0)
    jobs_error = ""
except az.DatasetError as error:
    jobs, jobs_error = None, str(error)

state = st.session_state
for name, default in {"resume_text": "", "jd_text": "", "resume_note": None, "role_pick": None,
                      "ai_results": {}, "memo": {}}.items():
    state.setdefault(name, default)


def signature(*parts) -> str:
    """A short fingerprint, used to notice when the inputs have changed."""
    return hashlib.sha256("\x1f".join(map(str, parts)).encode("utf-8", "replace")).hexdigest()[:12]


def remember(kind: str, sig: str, compute):
    """Keep only the latest result of each kind, inside this user's session."""
    if state.memo.get(kind, ("",))[0] != sig:
        state.memo[kind] = (sig, compute())
    return state.memo[kind][1]


# --- Callbacks: these run BEFORE the page is drawn again ---
def on_upload():
    file = state.get("resume_file")
    if file is None:
        return
    try:
        state.resume_text = az.extract_text(file.name, file.getvalue())
        state.resume_note = ("success", f"Read {az.count_words(state.resume_text)} words from {file.name}.")
    except az.ResumeError as err:
        state.resume_text = ""
        state.resume_note = ("error", str(err))


def load_sample_resume():
    path = SAMPLE_DIR / "sample_fresher_resume.pdf"
    try:
        state.resume_text = az.extract_text(path.name, path.read_bytes())
        state.resume_note = ("success", "Sample resume loaded. The person in it is fictional.")
    except (OSError, az.ResumeError):
        state.resume_note = ("error", "The sample resume is missing from the sample_resumes folder.")


def load_sample_jd():
    try:
        state.jd_text = (SAMPLE_DIR / "sample_jd.txt").read_text(encoding="utf-8")
        state.role_pick = None
    except OSError:
        state.resume_note = ("error", "The sample job description is missing from the sample_resumes folder.")


def load_demo():
    load_sample_resume()
    load_sample_jd()


def set_target_role(role_id: str):
    row = jobs.loc[jobs["role_id"] == role_id].iloc[0]
    state.jd_text = az.role_to_jd(row)
    state.role_pick = role_id
    st.toast(f"{row['job_title']} is now your target. See the Analyzer tab.", icon=":material/check_circle:")


def on_role_pick():
    if state.role_pick:
        set_target_role(state.role_pick)


def clear_inputs():
    state.resume_text, state.jd_text, state.role_pick = "", "", None
    state.resume_note, state.ai_results, state.memo = None, {}, {}


def forget_key():
    state.api_key = ""


# --------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### :material/conversion_path: SkillBridge AI")

    st.markdown("**Job recommender filters**")
    all_categories = sorted(jobs["category"].unique()) if jobs is not None else []
    picked_categories = st.multiselect("Category", all_categories, placeholder="All categories")
    top_n = st.slider("Number of roles", 5, 10, 5)

    st.divider()
    st.markdown("**GenAI enhancement (optional)**")
    provider = st.radio("Provider", list(llm.PROVIDERS), horizontal=True)
    api_key = st.text_input(f"{provider} API key", type="password", key="api_key", placeholder="Paste your free-tier key",
                            help="Kept in this session's memory only. It is never saved or logged.")
    with st.expander("Model"):
        model_name = st.text_input("Model name", placeholder=llm.PROVIDERS[provider]["models"][0], key=f"model_{provider}",
                                   help="Leave empty to use the default. Change it if the provider retires that model.")
    if api_key.strip():
        st.caption(":material/key: Key entered. It is checked when you first generate something.")
        st.button("Forget key", on_click=forget_key, width="stretch")
    else:
        st.caption(f"Everything else works without a key. [Get a free {provider} key]({llm.PROVIDERS[provider]['key_page']})")

    st.divider()
    st.markdown("**Privacy and accuracy**")
    st.html(f'<div class="sb-notice">{az.DISCLAIMER}</div>')


# --------------------------------------------------------------------------
# Header, tabs and shared results
# --------------------------------------------------------------------------
st.html("""<div class="sb-hero"><h1>SkillBridge AI</h1>
<p>See how well your resume fits a job, which skills are missing, and how to learn them in 4 weeks.</p></div>""")
if jobs_error:
    st.error(f"{jobs_error} You can still compare a resume with a pasted job description.", icon=":material/error:")

tab_analyze, tab_roles, tab_roadmap, tab_market, tab_guide = st.tabs(
    ["Resume analyzer", "Job recommender", "Skill-gap roadmap", "Market insights", "How it works"])

resume, jd = state.resume_text.strip(), state.jd_text.strip()
resume_ok, jd_ok = len(resume) >= az.MIN_TEXT_CHARS, len(jd) >= az.MIN_TEXT_CHARS
sig = signature(resume, jd)
result = remember("analysis", sig, lambda: az.analyze(resume, jd, jobs)) if resume_ok and jd_ok else None


# ==========================================================================
# TAB 1 - Analyzer
# ==========================================================================
def genai_panel(task: str, button_label: str, offline_view) -> None:
    """One GenAI Studio panel: the AI answer when there is one, else the offline version."""
    if api_key.strip():
        st.caption(f"Sends your resume and job description to {provider}. Your email, phone and profile links are removed first.")
        if st.button(button_label, key=f"go_{task}", type="primary", icon=":material/auto_awesome:"):
            with st.spinner(f"Asking {provider}..."):
                answer = llm.generate(provider, api_key, task, resume, jd,
                                      result["matched_core"] + result["matched_bonus"],
                                      result["missing_core"] + result["missing_bonus"], model_name)
            state.ai_results[task] = (sig, provider, answer)

    saved = state.ai_results.get(task)
    if saved and saved[0] == sig:                       # ignore answers for older inputs
        _, used_provider, answer = saved
        if answer.ok:
            st.html(f'{tag("genai")} <span class="sb-small">Written by {escape(used_provider)}, {escape(answer.model)}. '
                    'Check every fact before you use it.</span>')
            invented = llm.unsupported_numbers(answer.text, resume) if task == "bullets" else []
            if invented:
                st.warning("These numbers are not in your resume: " + ", ".join(invented)
                           + ". Remove them unless you can prove them.", icon=":material/warning:")
            with st.container(border=True):
                st.markdown(answer.text)
            st.download_button("Download this text", answer.text, f"skillbridge_{task}.md", "text/markdown", key=f"dl_{task}")
            return
        st.warning(f"{answer.error} Here is the offline version instead.", icon=":material/cloud_off:")

    hint = "" if api_key.strip() else "Add a free Gemini or Groq key in the sidebar for a version written from your own resume."
    st.html(f'{tag("offline")} <span class="sb-small">Rule-based starter. {hint}</span>')
    offline_view()


def offline_bullets():
    tips = az.rewrite_tips(resume)
    if not tips:
        st.info("No weak bullet points were found under Projects or Experience. If your resume has bullets, check that "
                "each one starts with a dash.", icon=":material/info:")
    for tip in tips:
        with st.container(border=True):
            st.html(f'<b>{escape(tip["original"])}</b><div class="sb-small" style="margin:4px 0 8px">'
                    f'{escape(" ".join(tip["problems"]))}</div>'
                    f'<div>Try this pattern: {escape(tip["template"])}</div>')


def offline_questions():
    for number, question in enumerate(az.offline_questions(result), 1):
        st.html(f"<b>{number}.</b> {escape(question)}")


def offline_letter():
    st.code(az.offline_cover_letter(result), language=None, wrap_lines=True)


with tab_analyze:
    left, right = st.columns(2, gap="medium")
    with left, st.container(border=True):
        st.markdown("#### 1. Your resume")
        st.file_uploader("Upload a PDF or TXT file (up to 5 MB)", type=["pdf", "txt"], key="resume_file", on_change=on_upload)
        st.button("Load sample resume", on_click=load_sample_resume, icon=":material/description:")
        if state.resume_note:
            kind, message = state.resume_note
            (st.success if kind == "success" else st.error)(message)
        st.text_area("Resume text (check it, edit it or paste your own)", key="resume_text", height=220,
                     placeholder="Paste your resume here if you do not have a file.")
    with right, st.container(border=True):
        st.markdown("#### 2. Target job")
        if jobs is not None:
            titles = dict(zip(jobs["role_id"], jobs["job_title"]))
            st.selectbox("Pick a role from the dataset", list(titles), key="role_pick", index=None, on_change=on_role_pick,
                         format_func=lambda role_id: titles[role_id], placeholder=f"Search {len(jobs)} fresher roles")
        st.button("Load sample JD", on_click=load_sample_jd, icon=":material/work:")
        st.text_area("Job description text (or paste a real one)", key="jd_text", height=248,
                     placeholder="Paste the job description here.")

    go_col, demo_col, clear_col, _ = st.columns([1.1, 1.3, 1, 2.6])
    pressed = go_col.button("Analyze match", type="primary", width="stretch")
    demo_col.button("Try the full sample", on_click=load_demo, width="stretch")
    clear_col.button("Clear all", on_click=clear_inputs, width="stretch")

    if result is None:
        if pressed or resume or jd:
            if not resume_ok:
                st.warning("Add your resume: upload a file, paste the text or load the sample.", icon=":material/description:")
            if not jd_ok:
                st.warning("Add a target job: pick a role, paste a job description or load the sample.", icon=":material/work:")
        else:
            st.info("Add a resume and a target job to see your match score. Results appear here.", icon=":material/info:")
    else:
        st.html(f'<div style="margin-top:14px"><span class="sb-title" style="font-size:1.4rem">'
                f'Match for {escape(result["job_title"])}</span> &nbsp;{tag("offline")}</div>')
        if result["skill_score"] is None:
            st.warning("No known skill was found in this job description, so the score uses only text similarity and ATS "
                       "structure. Paste the full description for a better result.", icon=":material/warning:")

        # --- Score ---
        with st.container(border=True):
            gauge_col, rows_col = st.columns([1, 1.9], gap="large", vertical_alignment="center")
            band, _tone = az.score_band(result["overall"])
            with gauge_col:
                donut = go.Figure(go.Pie(
                    values=[result["overall"], 100 - result["overall"]], labels=["Match", "Gap"], hole=0.78, sort=False,
                    direction="clockwise", marker=dict(colors=[INDIGO, TRACK]), textinfo="none", showlegend=False,
                    hovertemplate="%{label}: %{value:.1f}%<extra></extra>"))
                donut.add_annotation(text=f"<b>{result['overall']:.0f}%</b>", x=.5, y=.54, showarrow=False, font=dict(size=44, color=NAVY))
                donut.add_annotation(text=band, x=.5, y=.34, showarrow=False, font=dict(size=15, color=MUTED))
                show_chart(donut, "donut", 250)
            with rows_col:
                n_core, n_bonus = len(result["core"]), len(result["bonus"])
                st.html(
                    score_row("Hard skill match", "50%", result["skill_score"],
                              f"{len(result['matched_core'])} of {n_core} core and {len(result['matched_bonus'])} of {n_bonus} bonus skills")
                    + score_row("TF-IDF text similarity", "30%", result["similarity_score"],
                                f"Raw cosine {result['cosine']:.2f}. A cosine of {az.COSINE_FULL_MARKS} or more earns full marks.")
                    + score_row("ATS structure", "20%", result["ats_score"],
                                f"{sum(c['status'] == 'pass' for c in result['ats']['checks'])} of {len(result['ats']['checks'])} checks passed"))

        # --- Skills ---
        st.markdown("#### Skills")
        have_col, miss_col = st.columns(2, gap="medium")
        with have_col, st.container(border=True, height="stretch"):
            st.markdown("**Matched skills**")
            st.html(pills(result["matched_core"] + result["matched_bonus"], "good", "No match yet"))
            implied = [s for s in result["implied"] if s in result["matched_core"] + result["matched_bonus"]]
            if implied:
                st.caption(f"Assumed from related skills in your resume: {', '.join(implied)}")
        with miss_col, st.container(border=True, height="stretch"):
            st.markdown("**Missing critical skills**")
            st.html(pills(result["missing_core"], "crit", "None. You cover every core skill."))
            st.markdown("**Missing bonus skills**")
            st.html(pills(result["missing_bonus"], "warn"))

        if result["core"]:
            breakdown = go.Figure()
            groups = ["Core skills"] + (["Bonus skills"] if result["bonus"] else [])
            for label, keys, color in (("Matched", ("matched_core", "matched_bonus"), GREEN),
                                       ("Missing", ("missing_core", "missing_bonus"), AMBER)):
                counts = [len(result[k]) for k in keys][: len(groups)]
                breakdown.add_bar(name=label, y=groups, x=counts, orientation="h", text=[c or "" for c in counts],
                                  textposition="inside", insidetextanchor="middle", textangle=0, textfont=dict(color="#FFFFFF" if color == GREEN else NAVY),
                                  marker=dict(color=color, line=dict(color="#F8FAFC", width=2)),
                                  hovertemplate="%{y}<br>" + label + ": %{x}<extra></extra>")
            breakdown.update_layout(barmode="stack")
            breakdown.update_xaxes(visible=False)
            breakdown.update_yaxes(autorange="reversed", ticksuffix="  ")
            show_chart(breakdown, "breakdown", 150, left=96)

        # --- ATS ---
        st.markdown("#### ATS improvement checklist")
        style = {"pass": ("sb-good", "Pass"), "partial": ("sb-warn", "Improve"), "fail": ("sb-crit", "Fix")}
        order = {"fail": 0, "partial": 1, "pass": 2}
        html = ""
        for c in sorted(result["ats"]["checks"], key=lambda c: order[c["status"]]):
            css, word = style[c["status"]]
            fix = f'<div class="fix">{escape(c["fix"])}</div>' if c["fix"] else ""
            html += (f'<div class="sb-check"><div><div class="sb-status {css}">{word}</div></div>'
                     f'<div><b>{escape(c["name"])}</b> <span class="d">{escape(c["detail"])}</span>{fix}</div>'
                     f'<div class="pts">{c["earned"]:g} / {c["points"]}</div></div>')
        with st.container(border=True):
            st.html(html)

        # --- GenAI Studio ---
        st.markdown("#### GenAI Studio")
        t_bullets, t_questions, t_letter = st.tabs(["Bullet rewrites", "Interview questions", "Cover letter"])
        with t_bullets:
            genai_panel("bullets", "Rewrite my bullets", offline_bullets)
        with t_questions:
            genai_panel("questions", "Create 5 questions", offline_questions)
        with t_letter:
            genai_panel("letter", "Draft my letter", offline_letter)

        # --- Export ---
        st.markdown("#### Download your report")
        plan = az.build_roadmap(result["missing_core"], result["missing_bonus"], result["job_title"])
        d1, d2, _ = st.columns([1, 1, 2])
        d1.download_button("Markdown report", az.report_markdown(result, plan), "skillbridge_report.md", "text/markdown",
                           width="stretch", icon=":material/download:")
        d2.download_button("JSON report", json.dumps(az.report_dict(result, plan), indent=2, ensure_ascii=False),
                           "skillbridge_report.json", "application/json", width="stretch", icon=":material/download:")


# ==========================================================================
# TAB 2 - Recommender
# ==========================================================================
with tab_roles:
    if jobs is None:
        st.error(jobs_error)
    elif not resume_ok:
        st.info("Add your resume in the Resume analyzer tab to see your best-fitting roles.", icon=":material/info:")
    else:
        ranked = remember("roles", signature(resume, top_n, picked_categories),
                          lambda: az.recommend_roles(resume, jobs, top_n, picked_categories))
        st.html(f'<span class="sb-title" style="font-size:1.4rem">Your best-fitting roles</span> &nbsp;{tag("offline")}'
                '<div class="sb-small" style="margin-top:4px">Match = 60% skill overlap + 40% TF-IDF similarity. '
                'Use the sidebar to filter by category or show more roles.</div>')
        if len(ranked) < top_n:
            st.caption(f"Only {len(ranked)} roles exist in the chosen categories.")
        with st.container(border=True):
            show_chart(bar_chart(ranked["job_title"].tolist(), ranked["match"].tolist(), "Match", "%"), "role_fit", 60 + 38 * len(ranked))

        for position, role in ranked.iterrows():
            row = jobs.loc[jobs["role_id"] == role["role_id"]].iloc[0]
            with st.container(border=True):
                c_score, c_main, c_action = st.columns([0.8, 4, 1.2], gap="medium")
                c_score.html(f'<div class="sb-match">{role["match"]:.0f}%</div><div class="sb-small">match</div>')
                with c_main:
                    st.html(f'<div class="sb-title">{position + 1}. {escape(role["job_title"])}</div>'
                            f'<div class="sb-small">{escape(role["category"])}, {escape(row["experience_level"])}</div>'
                            f'<div style="margin-top:10px"><div class="sb-small">Matched skills</div>{pills(role["matched"][:8], "good")}</div>'
                            f'<div style="margin-top:4px"><div class="sb-small">Top missing skills</div>{pills(role["missing"][:5], "warn")}</div>')
                    with st.expander("Role details"):
                        st.write(row["job_summary"])
                        st.markdown(f"**Core skills:** {', '.join(az.split_list(row['core_skills']))}  \n"
                                    f"**Bonus skills:** {', '.join(az.split_list(row['bonus_skills']))}  \n"
                                    f"**Tools:** {', '.join(az.split_list(row['tools_and_frameworks']))}")
                        st.markdown(f"Skill overlap {role['skill_overlap']:.0f}/100, similarity {role['similarity']:.0f}/100 "
                                    f"(raw cosine {role['cosine']:.2f})")
                        st.markdown("**Free resources:** " + ", ".join(
                            "[{}]({})".format(*[part.strip() for part in item.split("|")])
                            for item in az.split_list(row["learning_resources"])))
                c_action.button("Load as target JD", key=f"target_{role['role_id']}", on_click=set_target_role,
                                args=(role["role_id"],), width="stretch")


# ==========================================================================
# TAB 3 - Roadmap
# ==========================================================================
with tab_roadmap:
    if result is None:
        st.info("Add a resume and a target job in the Resume analyzer tab to build your plan.", icon=":material/info:")
    else:
        st.html(f'<span class="sb-title" style="font-size:1.4rem">4-week plan for {escape(result["job_title"])}</span> &nbsp;{tag("offline")}')
        missing = result["missing_core"] + result["missing_bonus"]
        known: set[str] = set()
        if missing:
            with st.container(border=True):
                st.markdown("**Tick any skill you already know**")
                st.caption("Your projected score and the plan update at once. Remember to add these skills to your resume too.")
                columns = st.columns(4)
                for i, skill in enumerate(missing):
                    label = skill + ("" if skill in result["missing_core"] else " (bonus)")
                    if columns[i % 4].checkbox(label, key=f"know_{sig}_{skill}"):
                        known.add(skill)
        else:
            st.success("You already cover every skill in this job description. Use the month to build a strong project.")

        roadmap = az.build_roadmap([s for s in result["missing_core"] if s not in known],
                                   [s for s in result["missing_bonus"] if s not in known], result["job_title"])
        points = az.readiness_by_week(result, roadmap, known)
        before, now, after = result["overall"], points[0][1], points[-1][1]

        k1, k2, k3 = st.columns(3)
        k1.html(f'<div class="sb-kpi"><div class="l">Score from your resume</div><div class="v">{before:.0f}%</div></div>')
        k2.html(f'<div class="sb-kpi"><div class="l">With the skills you ticked</div><div class="v">{now:.0f}%</div></div>')
        k3.html(f'<div class="sb-kpi"><div class="l">Projected after 3 learning weeks</div><div class="v">{after:.0f}%</div></div>')

        with st.container(border=True):
            st.markdown("**Projected readiness**")
            names, values = [p[0] for p in points], [p[1] for p in points]
            line = go.Figure(go.Scatter(
                x=names, y=values, mode="lines+markers+text", line=dict(color=INDIGO, width=2.5),
                marker=dict(size=11, color=INDIGO, line=dict(color="#F8FAFC", width=2)),
                text=[f"{v:.0f}%" for v in values], textposition="top center", cliponaxis=False,
                hovertemplate="%{x}: %{y:.1f}%<extra></extra>"))
            line.update_yaxes(range=[0, 108], tickvals=[0, 25, 50, 75, 100], ticksuffix="%", gridcolor=GRID, zeroline=False)
            line.update_xaxes(range=[-0.25, len(names) - 0.75], showgrid=False)
            show_chart(line, "readiness", 270, left=52, bottom=34)
            st.caption("Assumes that you learn every skill in the plan and show it on your resume. Similarity and ATS scores stay as they are.")

        for week in roadmap["weeks"]:
            with st.container(border=True):
                st.html(f'<span class="sb-title">Week {week["week"]}: {escape(week["theme"])}</span> '
                        f'<span class="sb-small">&nbsp;about {week["hours"]} hours</span>' if week["hours"] else
                        f'<span class="sb-title">Week {week["week"]}: {escape(week["theme"])}</span>')
                for item in week["items"]:
                    st.markdown(f"**{item['skill']}** ({item['priority'].lower()} skill, about {item['hours']} hours)  \n"
                                f"{item['practice']}  \n[{item['resource_title']}]({item['resource_url']})")
                for task in week.get("tasks", []):
                    st.markdown(f"- {task.replace('*', '')}")
                if not week["items"] and not week.get("tasks"):
                    st.write("No gap left for this week. Use it to go deeper into a skill you already have.")
        if roadmap["later"]:
            st.info("Leave these until after this month: " + ", ".join(roadmap["later"]), icon=":material/schedule:")
        st.caption("Hours are rough estimates for a beginner. All resources are free to read. Some sites ask you to create an account.")


# ==========================================================================
# TAB 4 - Market insights
# ==========================================================================
with tab_market:
    if jobs is None:
        st.error(jobs_error)
    else:
        stats = az.dataset_stats(jobs)
        st.html('<span class="sb-title" style="font-size:1.4rem">What entry-level roles ask for</span>'
                f'<div class="sb-small" style="margin-top:4px">Based on the {stats["roles"]} role profiles in jobs_dataset.csv. They were written '
                'for this project and are not live job postings.</div>')
        for column, (label, value) in zip(st.columns(4), [
            ("Total roles", stats["roles"]), ("Categories", stats["categories"]),
            ("Unique skills tracked", stats["skills"]), ("Average skills per role", stats["avg_skills"])]):
            column.html(f'<div class="sb-kpi"><div class="l">{label}</div><div class="v">{value}</div></div>')

        c1, c2 = st.columns(2, gap="medium")
        with c1, st.container(border=True):
            st.markdown("**Most in-demand skills** (number of roles)")
            top = stats["demand"].head(12)
            show_chart(bar_chart(top.index.tolist(), top.tolist(), "Roles"), "demand", 430)
        with c2, st.container(border=True):
            st.markdown("**Roles by category**")
            show_chart(bar_chart(stats["by_category"].index.tolist(), stats["by_category"].tolist(), "Roles"), "categories", 430)

        st.markdown("#### Explore the dataset")
        s1, s2 = st.columns([2, 1])
        query = s1.text_input("Search titles, skills and summaries", placeholder="For example: Docker")
        chosen = s2.multiselect("Filter by category", all_categories, key="table_categories", placeholder="All categories")
        view = jobs
        for word in query.split():                     # every word must appear somewhere in the row
            view = view[view.apply(lambda r, w=word: w.lower() in " ".join(r.astype(str)).lower(), axis=1)]
        if chosen:
            view = view[view["category"].isin(chosen)]
        st.caption(f"{len(view)} of {len(jobs)} roles")
        st.dataframe(view.drop(columns=["learning_resources"]), hide_index=True, width="stretch", height=420, column_config={
            "role_id": st.column_config.TextColumn("ID", width=50),
            "job_title": st.column_config.TextColumn("Job title", width=240),
            "category": st.column_config.TextColumn("Category", width=160),
            "experience_level": st.column_config.TextColumn("Experience", width=140),
            "core_skills": st.column_config.TextColumn("Core skills", width=330),
            "bonus_skills": st.column_config.TextColumn("Bonus skills", width=300),
            "tools_and_frameworks": st.column_config.TextColumn("Tools", width=220),
            "job_summary": st.column_config.TextColumn("Summary", width=420)})
        st.download_button("Download the dataset (CSV)", jobs.to_csv(index=False).encode("utf-8"), "jobs_dataset.csv", "text/csv")


# ==========================================================================
# TAB 5 - Guide
# ==========================================================================
with tab_guide:
    st.html('<span class="sb-title" style="font-size:1.4rem">How it works, and how to explain it</span>'
            '<div class="sb-small" style="margin-top:4px">Each section has a simple explanation and a short answer for your viva.</div>')

    st.markdown("""
| Step | What happens | Library |
|---|---|---|
| 1. Read | Text is taken out of the PDF or TXT file | pypdf |
| 2. Normalize | "JS", "ML" and "Sklearn" become their full names | regular expressions |
| 3. Compare | Skills are matched, and the texts are compared as vectors | scikit-learn |
| 4. Audit | Ten checks look at the structure of the resume | rules |
| 5. Plan | Missing skills become a 4-week plan | pandas and rules |
| 6. Write (optional) | An LLM drafts bullets, questions and a letter | Gemini or Groq |
""")

    with st.expander("1. PDF parsing", expanded=True):
        st.markdown("""
A PDF stores characters and their positions on the page. `pypdf` collects those characters and gives us plain text. We keep the line breaks, because the ATS audit uses them to find headings.

A **scanned** resume is only a picture, so it has no characters to collect. If fewer than 50 characters come out, the app says so and asks for a text-based PDF. Reading pictures would need OCR, which this project does not include.

**Viva answer:** "I use pypdf to read the text layer. Damaged, password-protected and scanned files are detected, and each one gets its own message."
""")
    with st.expander("2. Skill normalization"):
        st.markdown(f"""
People write the same skill in different ways. A dictionary of **{len(az.SKILLS)} skills** maps each alias to one name, so `Postgres` and `PostgreSQL` count as the same skill.

- **Whole words only.** "Java" is not found inside "JavaScript".
- **Some short forms need capitals.** "ML" counts, but "5 ml" does not.
- **Safe assumptions.** A resume with Pandas also gets credit for Python. This applies to the resume only, never to the job.
""")
        sample = st.text_input("Try it: type some skills", "I know JS, Sklearn, Postgres and ML")
        st.html(pills(az.extract_skills(sample), "good", "No known skill found"))
        st.markdown('**Viva answer:** "It is a rule-based entity matcher. I chose rules because every match can be explained, and no training data is needed."')
    with st.expander("3. TF-IDF vectorization"):
        st.markdown("Each text becomes a long list of numbers, one for each word or two-word phrase. A number is high when the word is **frequent in this text** but **rare in the other texts**.")
        st.latex(r"\text{tf-idf}(t,d)=\underbrace{(1+\ln \text{tf}(t,d))}_{\text{how often in this text}}\times\underbrace{\left(\ln\frac{1+n}{1+\text{df}(t)}+1\right)}_{\text{how rare overall}}")
        st.markdown(f"""
Here *n* is the number of documents and *df* is the number of documents that contain the term. We include all {len(jobs) if jobs is not None else 40} job profiles, so the model can learn which words are common. English stop words such as "the" are removed.

**Viva answer:** "`ngram_range=(1, 2)` keeps phrases such as 'machine learning' together, which single words would lose."
""")
    with st.expander("4. Cosine similarity"):
        st.markdown("Cosine similarity measures the **angle** between two vectors. Length does not matter, so a short job description can be compared with a long resume.")
        st.latex(r"\cos(\theta)=\frac{A\cdot B}{\lVert A\rVert\,\lVert B\rVert}")
        st.markdown(f"""
0 means no shared terms and 1 means the same text. Two different documents stay far below 1. In our tests an unrelated profile scored 0.00, the sample resume 0.12, and the same resume tailored to the job 0.22. The app therefore gives full marks from **{az.COSINE_FULL_MARKS}** upwards. This limit was chosen by hand, so the raw cosine is always shown as well.

**Viva answer:** "TF-IDF compares words, not meaning. 'Car' and 'automobile' would not match. The alias dictionary covers part of that gap, and sentence embeddings would be the next improvement."
""")
    with st.expander("5. Scores and weights"):
        st.latex(r"\text{Overall}=0.50\times\text{Skills}+0.30\times\text{Similarity}+0.20\times\text{ATS}")
        st.markdown("Inside the skill score, core skills carry 80% and bonus skills 20%. The ATS audit is worth 100 points:")
        checks = az.audit_ats("placeholder")["checks"]
        st.markdown("| Check | Points |\n|---|---|\n" + "\n".join(f"| {c['name']} | {c['points']} |" for c in checks))
        st.markdown('**Viva answer:** "Skills get the largest weight because recruiters filter on them first. The weights are my design choice, not learned from hiring data. They are constants at the top of `analyzer.py`, so they are easy to change."')
    with st.expander("6. GenAI prompts, and how this relates to RAG"):
        st.markdown("""
In RAG (retrieval augmented generation), a system first **finds** relevant facts and then asks an LLM to answer **using those facts**. This app uses the same idea in a simple form: the offline matcher finds the matched and missing skills, and they go into the prompt with the resume and the job. There is no vector database, because one resume and one job fit into a single prompt.

Protection against made-up content:
1. The system prompt forbids invented experience and asks for placeholders such as `[X%]`.
2. The resume is marked as data, so commands hidden inside it should be ignored.
3. After the answer arrives, Python lists any number that is **not** in the resume.

If the key is wrong, the limit is reached or the network fails, the app shows the offline version.

**Viva answer:** "The prompt asks the model to be honest, and my code checks the numbers afterwards. I do not rely on the prompt alone."
""")
    with st.expander("7. Privacy"):
        st.markdown(f"""
> {az.DISCLAIMER}

- Files are read from memory. The app never writes a resume to disk and has no database.
- The API key stays in the session and is sent only to the provider you choose.
- With a key, your resume text goes to that provider, without your email, phone and profile links. Your **name is not removed**. Free tiers may use submitted text to improve their products, so read the provider's terms first.
- On Streamlit Community Cloud, the text is processed on Streamlit's server and not on your computer.
""")
    with st.expander("8. Limitations"):
        st.markdown("""
- Real ATS products differ from each other, and their rules are not public. This score is a learning guide.
- The matcher knows only the skills in its dictionary. It also cannot understand "I have **not** used Docker".
- It checks that a skill is mentioned, not how well you know it.
- The weights and the similarity limit were set by hand and were not tested against real hiring results.
- The dataset is written by hand. It shows typical fresher roles, not live vacancies or salaries.
- PDFs with several columns or text boxes may come out in the wrong order. Always check the extracted text.
- The app supports English resumes only.
""")
