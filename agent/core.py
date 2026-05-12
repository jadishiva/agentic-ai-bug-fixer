"""
agent/core.py
-------------
Multi-step agentic reasoning pipeline.

Upgrades from single-step to 6-step pipeline:
  THINK   → Understand the issue
  PLAN    → Create investigation strategy before touching code
  ACT     → Retrieve semantically relevant files
  OBSERVE → Analyze code and generate precise fix
  REFLECT → Critically validate the fix quality
  CORRECT → Apply improvements if reflection found issues

Each step feeds into the next. The agent maintains a running trace
of all steps for UI display and evaluation.
"""

import time
from dataclasses import dataclass, field

from config.settings import AppConfig, DEFAULT_CONFIG
from llm.client import LLMClient, LLMError
from llm.prompts import Prompts
from llm.parser import parse_bug_response
from retrieval.embedder import get_retriever, SEMANTIC_AVAILABLE
from retrieval.context_builder import build_smart_context
from gh_client.client import (
    get_github_client, get_repo,
    fetch_open_issues, fetch_code_files,
)
from evaluation.metrics import AnalysisMetrics, EvaluationLogger
from utils import log_step


@dataclass
class StepResult:
    """Result of a single pipeline step."""
    step_name:   str
    status:      str        # "success", "failed", "skipped"
    output:      str = ""   # Text output of this step
    duration_s:  float = 0.0
    error:       str = None


@dataclass
class AgentResult:
    """Complete result of a full issue analysis."""
    issue:              dict
    steps:              list = field(default_factory=list)   # List[StepResult]
    issue_explanation:  str = ""
    investigation_plan: str = ""
    fix_suggestion:     str = ""
    reflection:         str = ""
    final_fix:          str = ""
    relevant_files:     list = field(default_factory=list)  # [{path, score}]
    pr_description:     str = ""
    metrics:            AnalysisMetrics = None
    error:              str = None

    def get_step(self, name: str) -> StepResult:
        for s in self.steps:
            if s.step_name == name:
                return s
        return None


class SelfHealingAgent:
    """
    Multi-step self-healing agent.

    Pipeline: THINK → PLAN → ACT → OBSERVE → REFLECT → CORRECT

    Usage:
        agent = SelfHealingAgent(config)
        issues = agent.fetch_issues("https://github.com/owner/repo")
        result = agent.analyze_issue(issues[0])
    """

    def __init__(self, config: AppConfig = None):
        self.config     = config or DEFAULT_CONFIG
        self.llm        = LLMClient(self.config.groq_api_key, self.config.llm)
        self.gh_client  = get_github_client(self.config.github_token)
        self.retriever  = get_retriever(self.config.retrieval)
        self.logger     = EvaluationLogger(self.config.evaluation.log_dir)
        self.repo       = None
        self.code_files = []
        self.status_cb  = None   # UI callback function(str)

    def set_status_callback(self, cb):
        """Set a function(str) to receive live status updates."""
        self.status_cb = cb

    def _log(self, msg: str):
        log_step(msg)
        if self.status_cb:
            self.status_cb(msg)

    def _timed_step(self, name: str, fn) -> StepResult:
        """
        Run a step function, time it, catch errors, return StepResult.
        Ensures no step failure crashes the entire pipeline.
        """
        self._log(f"[{name}] Starting...")
        start = time.time()
        try:
            output = fn()
            duration = round(time.time() - start, 2)
            self._log(f"[{name}] Done in {duration}s")
            return StepResult(name, "success", output or "", duration)
        except LLMError as e:
            duration = round(time.time() - start, 2)
            self._log(f"[{name}] LLM error: {e}")
            return StepResult(name, "failed", "", duration, str(e))
        except Exception as e:
            duration = round(time.time() - start, 2)
            self._log(f"[{name}] Error: {e}")
            return StepResult(name, "failed", "", duration, str(e))

    # ── Repository operations ──────────────────────────────────────────────────

    def connect_to_repo(self, repo_url: str) -> bool:
        self._log(f"Connecting to: {repo_url}")
        self.repo = get_repo(self.gh_client, repo_url)
        if not self.repo:
            self._log("Could not connect.")
            return False
        self._log(f"Connected: {self.repo.full_name}")
        return True

    def fetch_issues(self, repo_url: str, max_issues: int = None) -> list:
        max_issues = max_issues or self.config.github.max_issues
        if not self.connect_to_repo(repo_url):
            return []
        self._log(f"Fetching up to {max_issues} open issues...")
        issues = fetch_open_issues(self.repo, max_issues)
        self._log(f"Found {len(issues)} issue(s).")
        return issues

    def load_code_files(self, max_files: int = None) -> int:
        """Load and cache repo files. Rebuilds retrieval index."""
        if self.code_files:
            return len(self.code_files)
        max_files = max_files or self.config.github.max_files
        self._log(f"Loading up to {max_files} source files...")
        self.code_files = fetch_code_files(
            self.repo,
            extensions=self.config.github.supported_extensions,
            max_files=max_files,
        )
        self._log(f"Loaded {len(self.code_files)} file(s).")
        return len(self.code_files)

    # ── Multi-step analysis ────────────────────────────────────────────────────

    def analyze_issue(self, issue: dict, include_pr: bool = False,
                      max_files: int = None) -> AgentResult:
        """
        Run the full 6-step reasoning pipeline on a single issue.

        Steps:
          THINK   → Explain the issue
          PLAN    → Create investigation strategy
          ACT     → Semantic file retrieval
          OBSERVE → Code analysis + fix generation
          REFLECT → Fix quality validation
          CORRECT → Apply reflection improvements

        Args:
            issue: Issue dict from fetch_issues()
            include_pr: Generate PR description after fix
            max_files: Override max files to load

        Returns:
            AgentResult with all step outputs, metrics, and final fix
        """
        start_time = time.time()
        result = AgentResult(issue=issue)
        metrics = AnalysisMetrics(
            issue_number=issue["number"],
            issue_title=issue["title"],
        )

        # ── Load code files ────────────────────────────────────────────────────
        self.load_code_files(max_files)

        # ── STEP 1: THINK ─────────────────────────────────────────────────────
        def think():
            return self.llm.call(
                Prompts.UNDERSTAND_SYSTEM,
                Prompts.UNDERSTAND_USER.format(
                    number=issue["number"],
                    title=issue["title"],
                    body=issue["body"],
                    labels=", ".join(issue["labels"]) or "None",
                ),
                max_tokens=self.config.llm.max_tokens_short,
            )

        step = self._timed_step("THINK", think)
        result.steps.append(step)
        result.issue_explanation = step.output
        if step.status == "success":
            metrics.steps_completed.append("THINK")

        # ── STEP 2: PLAN ──────────────────────────────────────────────────────
        def plan():
            return self.llm.call(
                Prompts.PLAN_SYSTEM,
                Prompts.PLAN_USER.format(
                    number=issue["number"],
                    title=issue["title"],
                    body=issue["body"],
                    labels=", ".join(issue["labels"]) or "None",
                ),
                max_tokens=self.config.llm.max_tokens_short,
            )

        step = self._timed_step("PLAN", plan)
        result.steps.append(step)
        result.investigation_plan = step.output
        if step.status == "success":
            metrics.steps_completed.append("PLAN")
            metrics.plan_generated = True

        # ── STEP 3: ACT — Semantic Retrieval ──────────────────────────────────
        def act():
            query = f"{issue['title']} {issue['body']}"
            retrieval_results = self.retriever.index_and_search(
                self.code_files, query,
                top_k=self.config.retrieval.top_k_files,
            ) if hasattr(self.retriever, "index_and_search") else \
                self.retriever.search(self.code_files, issue,
                                      top_k=self.config.retrieval.top_k_files)

            # Store for result
            # FIX 2 — Store full RetrievalResult objects, not stripped dicts.
            # Preserves matched_chunks and chunk_previews for context builder.
            result.relevant_files = retrieval_results
            metrics.files_retrieved   = len(retrieval_results)
            metrics.retrieval_scores  = [r.relevance_score for r in retrieval_results]
            metrics.retrieval_method  = "semantic" if SEMANTIC_AVAILABLE else "keyword"

            paths = [r.file_path for r in retrieval_results]
            self._log(f"Retrieved {len(paths)} file(s): {', '.join(paths)}")
            return f"Retrieved {len(retrieval_results)} files: {', '.join(paths)}"

        step = self._timed_step("ACT", act)
        result.steps.append(step)
        if step.status == "success":
            metrics.steps_completed.append("ACT")

        # ── STEP 4: OBSERVE — Code Analysis + Fix ─────────────────────────────
        def observe():
            # FIX 2b — Pass real RetrievalResult objects directly.
            # No reconstruction needed — result.relevant_files now holds the
            # full objects from ACT, including matched_chunks and chunk_previews.
            code_context = build_smart_context(result.relevant_files, issue)
            plan_text = result.investigation_plan or "No plan generated."

            return self.llm.call(
                Prompts.ANALYZE_SYSTEM,
                Prompts.ANALYZE_USER.format(
                    plan=plan_text,
                    number=issue["number"],
                    title=issue["title"],
                    body=issue["body"],
                    code_context=code_context,
                ),
                max_tokens=self.config.llm.max_tokens_fix,
            )

        step = self._timed_step("OBSERVE", observe)
        result.steps.append(step)
        result.fix_suggestion = step.output
        if step.status == "success":
            metrics.steps_completed.append("OBSERVE")
            metrics.fix_confidence = self.llm.score_confidence(step.output)
            self._log(f"Fix confidence: {metrics.fix_confidence:.0%}")

        # ── STEP 5: REFLECT — Validate the fix ────────────────────────────────
        def reflect():
            return self.llm.call(
                Prompts.REFLECT_SYSTEM,
                Prompts.REFLECT_USER.format(
                    issue_title=issue["title"],
                    issue_body=issue["body"],
                    fix_text=result.fix_suggestion[:2000],
                ),
                max_tokens=self.config.llm.max_tokens_short,
            )

        if self.config.evaluation.enable_fix_validation and result.fix_suggestion:
            step = self._timed_step("REFLECT", reflect)
            result.steps.append(step)
            result.reflection = step.output
            if step.status == "success":
                metrics.steps_completed.append("REFLECT")
                metrics.reflection_done = True
                metrics.reflect_confidence = self.llm.score_confidence(step.output)
                metrics.validation_passed = (
                    "CORRECT" in step.output.upper()
                    or "fix is correct" in step.output.lower()
                )

        # ── STEP 6: CORRECT — Apply reflection improvements ───────────────────
        def correct():
            """If reflection found issues, generate improved fix."""
            reflection_text = result.reflection or ""
            if ("INCORRECT" in reflection_text.upper()
                    or "PARTIALLY_CORRECT" in reflection_text.upper()):
                self._log("Reflection found issues — generating improved fix...")
                metrics.retries_used += 1
                improved = self.llm.call(
                    Prompts.ANALYZE_SYSTEM,
                    f"The previous fix had issues. Reflection feedback:\n"
                    f"{reflection_text}\n\n"
                    f"Original issue: {issue['title']}\n{issue['body']}\n\n"
                    f"Previous fix:\n{result.fix_suggestion[:1500]}\n\n"
                    f"Please provide an improved fix addressing the reflection feedback.",
                    max_tokens=self.config.llm.max_tokens_fix,
                )
                return improved
            return result.fix_suggestion  # Fix passed reflection — use as-is

        if result.reflection:
            step = self._timed_step("CORRECT", correct)
            result.steps.append(step)
            result.final_fix = step.output
            if step.status == "success":
                metrics.steps_completed.append("CORRECT")
        else:
            result.final_fix = result.fix_suggestion

        # ── PR Description (optional) ──────────────────────────────────────────
        if include_pr and result.final_fix:
            try:
                result.pr_description = self.llm.call(
                    Prompts.PR_SYSTEM,
                    Prompts.PR_USER.format(
                        number=issue["number"],
                        title=issue["title"],
                        body=issue["body"],
                        fix_summary=result.final_fix[:1500],
                    ),
                    max_tokens=self.config.llm.max_tokens_short,
                )
            except LLMError:
                pass  # PR description is optional — don't fail the whole analysis

        # ── Finalize metrics ───────────────────────────────────────────────────
        metrics.total_time_seconds = round(time.time() - start_time, 2)
        stats = self.llm.get_usage_stats()
        metrics.tokens_used = stats["total_tokens_used"]
        result.metrics = metrics
        self.logger.log_analysis(metrics)

        self._log(
            f"\nAnalysis complete — "
            f"Score: {metrics.overall_score():.0%} | "
            f"Confidence: {metrics.fix_confidence:.0%} | "
            f"Steps: {len(metrics.steps_completed)}/6 | "
            f"Time: {metrics.total_time_seconds}s"
        )

        return result

    # ── Auto scan mode ─────────────────────────────────────────────────────────

    def auto_scan_repo(self, repo_url: str, max_files: int = None) -> list:
        """
        Scan all files for bugs without requiring GitHub issues.

        Args:
            repo_url: GitHub repository URL
            max_files: Max files to load

        Returns:
            List of file scan result dicts
        """
        if not self.connect_to_repo(repo_url):
            return []

        self.load_code_files(max_files)
        if not self.code_files:
            self._log("No source files found.")
            return []

        total = len(self.code_files)
        self._log(f"Scanning {total} file(s)...")
        results = []

        for i, file in enumerate(self.code_files):
            self._log(f"[{i+1}/{total}] {file['path']}")
            try:
                raw = self.llm.call(
                    Prompts.SCAN_SYSTEM,
                    Prompts.SCAN_USER.format(
                        path=file["path"],
                        content=file["content"][:4000],
                    ),
                    max_tokens=2000,
                )
                parsed = parse_bug_response(raw, file["path"], file["content"])
                if parsed.get("has_bugs") or parsed.get("parse_error"):
                    if parsed.get("has_bugs"):
                        self._log(f"{len(parsed['bugs'])} bug(s) in {file['path']}")
                    results.append(parsed)
                else:
                    self._log(f"Clean: {file['path']}")
            except LLMError as e:
                results.append({
                    "file_path": file["path"], "file_content": file["content"],
                    "has_bugs": False, "bugs": [],
                    "parse_error": f"LLM error: {e}",
                })

        bug_files = sum(1 for r in results if r.get("has_bugs"))
        self._log(f"Scan done — bugs in {bug_files}/{total} file(s).")
        return results

    def get_session_summary(self) -> dict:
        """Return aggregate metrics for this session."""
        return self.logger.session_summary()

    def export_metrics_csv(self) -> str:
        """Export all session metrics as CSV."""
        return self.logger.export_csv()
