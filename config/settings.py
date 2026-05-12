"""
config/settings.py
------------------
Centralized configuration for the Self-Healing Bot.
All tuneable parameters live here — no magic numbers scattered in code.
"""

import os
from dataclasses import dataclass, field
from dotenv import load_dotenv

load_dotenv()


@dataclass
class LLMConfig:
    """LLM provider settings."""
    provider: str = "groq"
    model: str = "llama-3.3-70b-versatile"
    temperature: float = 0.2
    max_tokens_analysis: int = 3000
    max_tokens_fix: int = 3000
    max_tokens_short: int = 1000
    max_retries: int = 3
    retry_delay_seconds: float = 2.0


@dataclass
class RetrievalConfig:
    """Semantic retrieval settings."""
    embedding_model: str = "all-MiniLM-L6-v2"   # sentence-transformers model
    top_k_files: int = 5                          # files returned per query
    chunk_size_chars: int = 1500                  # chars per code chunk
    chunk_overlap_chars: int = 200                # overlap between chunks
    min_relevance_score: float = 0.20             # discard files below this


@dataclass
class GithubConfig:
    """GitHub API settings."""
    max_issues: int = 10
    max_files: int = 50
    supported_extensions: list = field(default_factory=lambda: [
        ".py", ".js", ".ts", ".java", ".cpp", ".c", ".go", ".rb", ".cs", ".php"
    ])


@dataclass
class EvaluationConfig:
    """Evaluation and logging settings."""
    log_dir: str = "logs"
    enable_confidence_scoring: bool = True
    enable_fix_validation: bool = True
    max_validation_retries: int = 2


@dataclass
class AppConfig:
    """Top-level application config."""
    llm: LLMConfig = field(default_factory=LLMConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    github: GithubConfig = field(default_factory=GithubConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)

    # API keys — read from environment
    groq_api_key: str = field(default_factory=lambda: os.getenv("GROQ_API_KEY", ""))
    github_token: str = field(default_factory=lambda: os.getenv("GITHUB_TOKEN", ""))


# Singleton config instance
DEFAULT_CONFIG = AppConfig()
