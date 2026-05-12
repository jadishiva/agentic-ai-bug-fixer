"""
app.py
------
Upgraded Streamlit UI for the Self-Healing Bot v2.

New UI features:
  - Step-by-step reasoning display (THINK → PLAN → ACT → OBSERVE → REFLECT → CORRECT)
  - Retrieved files with relevance scores
  - Fix confidence meter
  - Session metrics dashboard
  - Evaluation CSV export
  - Semantic vs keyword retrieval indicator
  - Correct Groq API key (not Anthropic)
"""

import streamlit as st
import os
from dotenv import load_dotenv

load_dotenv()

from agent.core import SelfHealingAgent
from config.settings import AppConfig, LLMConfig, RetrievalConfig, GithubConfig, EvaluationConfig
from llm.client import LLMError
from retrieval.embedder import SEMANTIC_AVAILABLE
from utils import is_valid_github_url, format_issue_header

# ── Page config ────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Self-Healing Bot",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .main-title  { font-size: 2.2rem; font-weight: 800; color: #0f172a; }
    .sub-title   { font-size: 0.95rem; color: #64748b; margin-bottom: 1.5rem; }
    .step-box    { background: #f8fafc; border-left: 4px solid #3b82f6;
                   padding: 12px 16px; border-radius: 4px; margin-bottom: 8px; }
    .step-label  { font-weight: 700; color: #1d4ed8; font-size: 0.8rem;
                   text-transform: uppercase; letter-spacing: 0.06em; }
    .status-log  { background: #0f172a; color: #4ade80; font-family: monospace;
                   font-size: 0.78rem; padding: 14px; border-radius: 6px;
                   max-height: 220px; overflow-y: auto; white-space: pre-wrap; }
    .metric-card { background: #f1f5f9; padding: 16px; border-radius: 8px;
                   text-align: center; }
    .score-high  { color: #16a34a; font-weight: 700; }
    .score-mid   { color: #d97706; font-weight: 700; }
    .score-low   { color: #dc2626; font-weight: 700; }
    .file-chip   { background: #e0f2fe; color: #0369a1; padding: 2px 8px;
                   border-radius: 12px; font-size: 0.8rem; margin: 2px; display: inline-block; }
</style>
""", unsafe_allow_html=True)

# ── Session state ──────────────────────────────────────────────────────────────

DEFAULTS = {
    "issues": [], "agent": None, "analysis_result": None,
    "scan_results": [], "status_logs": [], "repo_url": "",
    "session_metrics": None,
}
for k, v in DEFAULTS.items():
    if k not in st.session_state:
        st.session_state[k] = v

# ── Sidebar ────────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("## Configuration")
    st.markdown("---")

    github_token = st.text_input(
        "GitHub Token",
        value=os.getenv("GITHUB_TOKEN", ""),
        type="password",
        help="Classic token with 'repo' scope. Get at github.com/settings/tokens",
        placeholder="ghp_xxxxxxxxxxxxxxxxxxxx",
    )
    groq_key = st.text_input(
        "Groq API Key",
        value=os.getenv("GROQ_API_KEY", ""),
        type="password",
        help="Free key from console.groq.com — no credit card needed.",
        placeholder="gsk_xxxxxxxxxxxxxxxxxxxx",
    )

    st.markdown("---")
    st.markdown("###  Model Settings")

    temperature = st.slider("Temperature", 0.0, 1.0, 0.2, 0.05,
                            help="Lower = more focused. Higher = more creative.")
    max_tokens  = st.slider("Max Tokens (Fix)", 500, 4000, 3000, 500)

    st.markdown("---")
    st.markdown("### Retrieval Settings")

    max_files  = st.slider("Max Files to Scan", 10, 100, 50, 10)
    max_issues = st.slider("Max Issues to Fetch", 1, 20, 10)
    top_k      = st.slider("Top-K Files Retrieved", 1, 10, 5)
    include_pr = st.checkbox("Generate PR Description", value=False)
    enable_reflection = st.checkbox("Enable Reflection Step", value=True,
                                    help="Adds a fix-validation step. Slower but higher quality.")

    st.markdown("---")
    retrieval_mode = " Semantic (FAISS)" if SEMANTIC_AVAILABLE else "Keyword (fallback)"
    st.info(f"Retrieval: **{retrieval_mode}**")
    if not SEMANTIC_AVAILABLE:
        st.caption("Install `sentence-transformers faiss-cpu` for semantic search.")

    st.markdown("""
**Get keys:**
- [GitHub Token](https://github.com/settings/tokens) → Classic → repo
- [Groq Key](https://console.groq.com) → API Keys (free)
    """)

# ── Header ─────────────────────────────────────────────────────────────────────

st.markdown('<div class="main-title"> Self-Healing Bot </div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-title">Multi-step Agentic AI · Groq + LLaMA 3.3 · '
    'THINK → PLAN → ACT → OBSERVE → REFLECT → CORRECT</div>',
    unsafe_allow_html=True,
)
st.markdown("---")

# ── Build config from sidebar ──────────────────────────────────────────────────

def build_config() -> AppConfig:
    return AppConfig(
        groq_api_key=groq_key,
        github_token=github_token,
        llm=LLMConfig(
            temperature=temperature,
            max_tokens_fix=max_tokens,
            max_tokens_analysis=max_tokens,
        ),
        retrieval=RetrievalConfig(top_k_files=top_k),
        github=GithubConfig(max_files=max_files, max_issues=max_issues),
        evaluation=EvaluationConfig(enable_fix_validation=enable_reflection),
    )

# ── Mode + URL input ───────────────────────────────────────────────────────────

st.markdown("### Step 1 — Connect to Repository")

mode = st.radio(
    "Mode:",
    [" Issues Mode — Analyze GitHub Issues",
     " Auto Scan — Find Bugs Automatically"],
    horizontal=True,
)

col1, col2 = st.columns([4, 1])
with col1:
    repo_url = st.text_input(
        "GitHub Repository URL",
        value=st.session_state.repo_url,
        placeholder="https://github.com/owner/repository-name",
        label_visibility="collapsed",
    )
with col2:
    go_clicked = st.button(" Start", use_container_width=True, type="primary")

# ── Run button logic ───────────────────────────────────────────────────────────

if go_clicked:
    if not repo_url:
        st.error("Please enter a GitHub repository URL.")
    elif not is_valid_github_url(repo_url):
        st.error("URL must be: https://github.com/owner/repo-name")
    elif not github_token:
        st.error("Please enter your GitHub Token in the sidebar.")
    elif not groq_key:
        st.error("Please enter your Groq API Key in the sidebar.")
    else:
        for k in ["issues", "analysis_result", "scan_results", "status_logs", "session_metrics"]:
            st.session_state[k] = [] if k in ["issues", "scan_results", "status_logs"] else None
        st.session_state.repo_url = repo_url

        log_box = st.empty()

        def update_log(msg: str):
            st.session_state.status_logs.append(msg)
            log_text = "\n".join(st.session_state.status_logs[-15:])
            log_box.markdown(f'<div class="status-log">{log_text}</div>', unsafe_allow_html=True)

        with st.spinner("Connecting..."):
            try:
                cfg = build_config()
                agent = SelfHealingAgent(cfg)
                agent.set_status_callback(update_log)
                st.session_state.agent = agent

                if "Auto Scan" in mode:
                    update_log(" Auto Scan mode — scanning all files for bugs...")
                    st.session_state.scan_results = agent.auto_scan_repo(repo_url, max_files)
                    bug_files = sum(1 for r in st.session_state.scan_results if r.get("has_bugs"))
                    update_log(f"Done — bugs found in {bug_files} file(s).")
                else:
                    st.session_state.issues = agent.fetch_issues(repo_url, max_issues)
                    n = len(st.session_state.issues)
                    update_log(f"Done — {n} issue(s) found." if n else "No open issues found.")

                st.session_state.session_metrics = agent.get_session_summary()

            except LLMError as e:
                st.error(f" LLM Error: {e}")
                st.info("Check your Groq API key.")
            except Exception as e:
                st.error(f" Error: {e}")
                st.info("Check your GitHub token has 'repo' scope.")

# ── Auto scan results ──────────────────────────────────────────────────────────

if st.session_state.scan_results:
    bug_files   = [r for r in st.session_state.scan_results if r.get("has_bugs")]
    error_files = [r for r in st.session_state.scan_results if r.get("parse_error") and not r.get("has_bugs")]

    st.markdown("---")
    st.markdown(f"Auto Scan — Bugs Found in {len(bug_files)} File(s)")

    for fr in bug_files:
        bugs = fr.get("bugs", [])
        with st.expander(f" `{fr['file_path']}` — {len(bugs)} bug(s)", expanded=True):
            for i, bug in enumerate(bugs):
                sev  = bug.get("severity", "medium").lower()
                conf = bug.get("confidence", "medium").lower()
                icon = {"high": "🔴", "medium": "🟡", "low": "🟢"}.get(sev, "🟡")
                st.markdown(f"**{icon} Bug #{i+1} — {sev.upper()} | Confidence: {conf.upper()}**")
                st.markdown(f" **Location:** `{bug.get('line', 'unknown')}`")
                st.markdown(f" **Problem:** {bug.get('description', '')}")
                st.markdown(" **Fix:**")
                st.code(bug.get("fix", ""), language="python")
                if i < len(bugs) - 1:
                    st.markdown("---")

    if error_files:
        st.markdown("####  Files with scan errors")
        for r in error_files:
            st.warning(f"`{r['file_path']}`: {r.get('parse_error')}")

# ── Issues mode ────────────────────────────────────────────────────────────────

if st.session_state.issues:
    st.markdown("---")
    st.markdown(f"###  Step 2 — Open Issues ({len(st.session_state.issues)} found)")

    opts = {format_issue_header(i): i for i in st.session_state.issues}
    selected_label = st.selectbox("Select issue:", list(opts.keys()))
    selected_issue = opts[selected_label]

    with st.expander(" Full Issue", expanded=False):
        st.markdown(f"**#{selected_issue['number']}: {selected_issue['title']}**")
        st.markdown(f" [View on GitHub]({selected_issue['url']})")
        st.markdown(f" {selected_issue['created_at'][:10]}")
        if selected_issue["labels"]:
            st.markdown(f" {', '.join(selected_issue['labels'])}")
        st.markdown("---")
        st.markdown(selected_issue["body"] or "*No description.*")

    analyze_clicked = st.button(" Run 6-Step Analysis", type="primary")

    if analyze_clicked:
        st.session_state.analysis_result = None
        agent = st.session_state.agent
        if not agent:
            st.error("Please run Step 1 first.")
        else:
            step_log = st.empty()
            step_logs = []

            def step_update(msg):
                step_logs.append(msg)
                step_log.markdown(
                    f'<div class="status-log">{chr(10).join(step_logs[-15:])}</div>',
                    unsafe_allow_html=True,
                )

            agent.set_status_callback(step_update)
            with st.spinner(" Running 6-step reasoning pipeline..."):
                result = agent.analyze_issue(
                    selected_issue,
                    include_pr=include_pr,
                    max_files=max_files,
                )
                st.session_state.analysis_result = result
                st.session_state.session_metrics = agent.get_session_summary()

    # ── Display analysis result ────────────────────────────────────────────────

    result = st.session_state.analysis_result
    if result:
        st.markdown("---")
        st.markdown("###  Analysis Results")

        if result.error:
            st.error(f" {result.error}")
        else:
            m = result.metrics

            # ── Metrics row ────────────────────────────────────────────────────
            c1, c2, c3, c4, c5 = st.columns(5)

            def score_color(v):
                if v >= 0.7: return "score-high"
                if v >= 0.4: return "score-mid"
                return "score-low"

            with c1:
                st.markdown(f"""<div class="metric-card">
                    <div style="font-size:0.75rem;color:#64748b">Overall Score</div>
                    <div class="{score_color(m.overall_score())}" style="font-size:1.6rem">
                    {m.overall_score():.0%}</div></div>""", unsafe_allow_html=True)
            with c2:
                st.markdown(f"""<div class="metric-card">
                    <div style="font-size:0.75rem;color:#64748b">Fix Confidence</div>
                    <div class="{score_color(m.fix_confidence)}" style="font-size:1.6rem">
                    {m.fix_confidence:.0%}</div></div>""", unsafe_allow_html=True)
            with c3:
                st.markdown(f"""<div class="metric-card">
                    <div style="font-size:0.75rem;color:#64748b">File Relevance</div>
                    <div class="{score_color(m.avg_relevance)}" style="font-size:1.6rem">
                    {m.avg_relevance:.0%}</div></div>""", unsafe_allow_html=True)
            with c4:
                st.markdown(f"""<div class="metric-card">
                    <div style="font-size:0.75rem;color:#64748b">Steps Done</div>
                    <div style="font-size:1.6rem;font-weight:700">
                    {len(m.steps_completed)}/6</div></div>""", unsafe_allow_html=True)
            with c5:
                st.markdown(f"""<div class="metric-card">
                    <div style="font-size:0.75rem;color:#64748b">Time</div>
                    <div style="font-size:1.6rem;font-weight:700">
                    {m.total_time_seconds}s</div></div>""", unsafe_allow_html=True)

            st.markdown("")

            # ── Retrieved files with scores ────────────────────────────────────
            if result.relevant_files:
                st.markdown("**Retrieved Files (with relevance scores):**")
                for r in result.relevant_files:
                    path  = r.file_path if hasattr(r, "file_path") else r.get("path", "")
                    score = r.relevance_score if hasattr(r, "relevance_score") else r.get("score", 0)
                    chunks = r.matched_chunks if hasattr(r, "matched_chunks") else []
                    bar   = "█" * int(score * 10) + "░" * (10 - int(score * 10))
                    css   = score_color(score)
                    chunk_hint = f" · {', '.join(chunks[:3])}" if chunks else ""
                    retrieval_type = "semantic" if SEMANTIC_AVAILABLE else "keyword"
                    st.markdown(
                        f"`{path}` &nbsp;"
                        f"<span class=\"{css}\">{score:.2f}</span> "
                        f"`{bar}`"
                        f"<span style=\"color:#94a3b8;font-size:0.8rem\">"
                        f" {retrieval_type}{chunk_hint}</span>",
                        unsafe_allow_html=True,
                    )

            # ── Step-by-step reasoning tabs ────────────────────────────────────
            tabs = st.tabs([
                " THINK", " PLAN", " ACT", " OBSERVE", " REFLECT", " CORRECT"
            ])
            step_names = ["THINK", "PLAN", "ACT", "OBSERVE", "REFLECT", "CORRECT"]
            step_outputs = {
                "THINK":   result.issue_explanation,
                "PLAN":    result.investigation_plan,
                "ACT": "\n".join(
                    f"• `{r.file_path if hasattr(r, 'file_path') else r.get('path','')}` "
                    f"— score: {r.relevance_score if hasattr(r, 'relevance_score') else r.get('score',0):.2f}"
                    for r in result.relevant_files
                ),
                "OBSERVE": result.fix_suggestion,
                "REFLECT": result.reflection,
                "CORRECT": result.final_fix,
            }

            for tab, name in zip(tabs, step_names):
                with tab:
                    step_obj = result.get_step(name)
                    if step_obj and step_obj.status == "success":
                        st.markdown(f'<p class="step-label"> {name} — {step_obj.duration_s}s</p>',
                                    unsafe_allow_html=True)
                        content = step_outputs.get(name, "")
                        if content:
                            st.markdown(content)
                        else:
                            st.info("No output for this step.")
                    elif step_obj and step_obj.status == "failed":
                        st.error(f" Step failed: {step_obj.error}")
                    else:
                        st.info("This step was not run.")

            # ── Download buttons ───────────────────────────────────────────────
            st.markdown("---")
            col_a, col_b, col_c = st.columns(3)
            with col_a:
                st.download_button(
                    "⬇ Download Fix",
                    data=result.final_fix or result.fix_suggestion,
                    file_name=f"fix_issue_{selected_issue['number']}.md",
                    mime="text/markdown",
                )
            with col_b:
                if result.pr_description:
                    st.download_button(
                        "⬇ Download PR Description",
                        data=result.pr_description,
                        file_name=f"pr_issue_{selected_issue['number']}.md",
                        mime="text/markdown",
                    )
            with col_c:
                if result.metrics:
                    import json
                    st.download_button(
                        "⬇ Download Metrics (JSON)",
                        data=json.dumps(result.metrics.to_dict(), indent=2),
                        file_name=f"metrics_issue_{selected_issue['number']}.json",
                        mime="application/json",
                    )

            st.success(
                f" Analysis complete — "
                f"Score: {m.overall_score():.0%} | "
                f"Confidence: {m.fix_confidence:.0%} | "
                f"Retrieval: {'semantic' if SEMANTIC_AVAILABLE else 'keyword'} | "
                f"Validation: {'passed' if m.validation_passed else 'pending'}"
            )

# ── Session metrics dashboard ──────────────────────────────────────────────────

if st.session_state.session_metrics and st.session_state.session_metrics.get("total_analyses", 0) > 0:
    sm = st.session_state.session_metrics
    st.markdown("---")
    with st.expander(" Session Metrics Dashboard", expanded=False):
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Total Analyses", sm.get("total_analyses", 0))
        with col2:
            st.metric("Success Rate", f"{sm.get('success_rate', 0):.0%}")
        with col3:
            st.metric("Avg Score", f"{sm.get('avg_overall_score', 0):.0%}")
        with col4:
            st.metric("Tokens Used", sm.get("total_tokens_used", 0))

        col5, col6, col7 = st.columns(3)
        with col5:
            st.metric("High Confidence Fixes", sm.get("high_confidence_fixes", 0))
        with col6:
            st.metric("Low Confidence Fixes", sm.get("low_confidence_fixes", 0))
        with col7:
            st.metric("Session Duration", f"{sm.get('session_duration_s', 0)}s")

        # CSV export
        if st.session_state.agent:
            csv_data = st.session_state.agent.export_metrics_csv()
            st.download_button(
                " Export All Metrics (CSV)",
                data=csv_data,
                file_name="selfheal_metrics.csv",
                mime="text/csv",
            )

# ── Footer ─────────────────────────────────────────────────────────────────────

st.markdown("---")
st.markdown(
    "<small> Self-Healing Bot v2 · Groq + LLaMA 3.3 70B · GitHub API · "
    "Pipeline: THINK → PLAN → ACT → OBSERVE → REFLECT → CORRECT · "
    f"Retrieval: {'Semantic (FAISS)' if SEMANTIC_AVAILABLE else 'Keyword (fallback)'}</small>",
    unsafe_allow_html=True,
)
