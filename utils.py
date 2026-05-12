"""utils.py — shared helpers"""
from datetime import datetime


def log_step(message: str):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {message}")


def is_valid_github_url(url: str) -> bool:
    url = url.strip()
    return url.startswith("https://github.com/") and len(url.split("/")) >= 5


def format_issue_header(issue: dict) -> str:
    labels = ", ".join(issue.get("labels", [])) or "no labels"
    return f"#{issue['number']} | {issue['title']} | [{labels}]"
