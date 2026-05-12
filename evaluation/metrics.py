"""
evaluation/metrics.py
---------------------
Evaluation system for the Self-Healing Bot.

Tracks:
  - Fix confidence scores
  - File relevance scores
  - LLM token usage
  - Success/failure rates
  - Per-session and aggregate metrics

Critical for FYP: Provides measurable, reportable metrics.
"""

import json
import os
from datetime import datetime
from dataclasses import dataclass, field, asdict


@dataclass
class AnalysisMetrics:
    """Metrics for a single issue analysis."""
    issue_number:       int
    issue_title:        str
    timestamp:          str = field(default_factory=lambda: datetime.now().isoformat())

    # Retrieval quality
    files_retrieved:    int = 0
    retrieval_scores:   list = field(default_factory=list)  # [0.82, 0.71, ...]
    avg_relevance:      float = 0.0
    retrieval_method:   str = "keyword"  # "semantic" or "keyword"

    # LLM quality
    fix_confidence:     float = 0.0     # 0.0 – 1.0
    reflect_confidence: float = 0.0     # from reflection step
    plan_generated:     bool = False
    reflection_done:    bool = False
    validation_passed:  bool = False
    retries_used:       int = 0

    # Pipeline
    steps_completed:    list = field(default_factory=list)  # ["THINK","PLAN","ACT","OBSERVE","REFLECT","CORRECT"]
    total_time_seconds: float = 0.0
    tokens_used:        int = 0
    error:              str = None

    def compute_derived(self):
        """Compute derived metrics from raw values."""
        if self.retrieval_scores:
            self.avg_relevance = round(
                sum(self.retrieval_scores) / len(self.retrieval_scores), 3
            )

    def overall_score(self) -> float:
        """
        Compute a single overall quality score for this analysis.
        Weighted combination of sub-metrics.

        Weights:
          40% fix confidence (most important — did we find the right fix?)
          30% file relevance (did we look at the right files?)
          20% reflection confidence (did the fix pass review?)
          10% step completeness (did all pipeline steps run?)
        """
        step_completeness = len(self.steps_completed) / 6.0  # 6 total steps
        reflect_score = self.reflect_confidence if self.reflection_done else self.fix_confidence * 0.8

        return round(
            0.40 * self.fix_confidence
            + 0.30 * self.avg_relevance
            + 0.20 * reflect_score
            + 0.10 * step_completeness,
            3
        )

    def to_dict(self) -> dict:
        d = asdict(self)
        d["overall_score"] = self.overall_score()
        return d


class EvaluationLogger:
    """
    Session-level metrics logger.

    Tracks all analyses in a session, writes logs to disk,
    and provides aggregate statistics.
    """

    def __init__(self, log_dir: str = "logs"):
        self.log_dir = log_dir
        os.makedirs(log_dir, exist_ok=True)
        self.session_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.analyses: list[AnalysisMetrics] = []
        self.session_start = datetime.now()

    def log_analysis(self, metrics: AnalysisMetrics):
        """Add an analysis result to the session log."""
        metrics.compute_derived()
        self.analyses.append(metrics)
        self._write_to_disk(metrics)

    def _write_to_disk(self, metrics: AnalysisMetrics):
        """Append metrics to the session log file."""
        log_path = os.path.join(self.log_dir, f"session_{self.session_id}.jsonl")
        with open(log_path, "a") as f:
            f.write(json.dumps(metrics.to_dict()) + "\n")

    def session_summary(self) -> dict:
        """
        Compute aggregate statistics for the current session.

        Returns:
            Dict with counts, averages, and quality distribution
        """
        if not self.analyses:
            return {"total_analyses": 0}

        successful = [a for a in self.analyses if not a.error]
        failed     = [a for a in self.analyses if a.error]
        scores     = [a.overall_score() for a in successful]
        confidences = [a.fix_confidence for a in successful]
        relevances  = [a.avg_relevance for a in successful]

        elapsed = (datetime.now() - self.session_start).total_seconds()

        return {
            "session_id":          self.session_id,
            "total_analyses":      len(self.analyses),
            "successful":          len(successful),
            "failed":              len(failed),
            "success_rate":        round(len(successful) / len(self.analyses), 2),
            "avg_overall_score":   round(sum(scores) / len(scores), 3) if scores else 0,
            "avg_fix_confidence":  round(sum(confidences) / len(confidences), 3) if confidences else 0,
            "avg_file_relevance":  round(sum(relevances) / len(relevances), 3) if relevances else 0,
            "high_confidence_fixes": sum(1 for c in confidences if c >= 0.7),
            "low_confidence_fixes":  sum(1 for c in confidences if c < 0.4),
            "session_duration_s":  round(elapsed, 1),
            "total_tokens_used":   sum(a.tokens_used for a in self.analyses),
        }

    def export_csv(self) -> str:
        """Export all analyses to CSV format string."""
        if not self.analyses:
            return "No data"

        headers = [
            "issue_number", "issue_title", "timestamp",
            "files_retrieved", "avg_relevance", "retrieval_method",
            "fix_confidence", "reflect_confidence", "validation_passed",
            "steps_completed", "total_time_seconds", "tokens_used",
            "overall_score", "error"
        ]
        rows = [",".join(headers)]
        for a in self.analyses:
            d = a.to_dict()
            row = [
                str(d.get("issue_number", "")),
                f'"{d.get("issue_title", "")}"',
                d.get("timestamp", ""),
                str(d.get("files_retrieved", 0)),
                str(d.get("avg_relevance", 0)),
                d.get("retrieval_method", ""),
                str(d.get("fix_confidence", 0)),
                str(d.get("reflect_confidence", 0)),
                str(d.get("validation_passed", False)),
                f'"{"|".join(d.get("steps_completed", []))}"',
                str(d.get("total_time_seconds", 0)),
                str(d.get("tokens_used", 0)),
                str(d.get("overall_score", 0)),
                f'"{d.get("error") or ""}"',
            ]
            rows.append(",".join(row))
        return "\n".join(rows)
