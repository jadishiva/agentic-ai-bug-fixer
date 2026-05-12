"""
github/client.py
----------------
GitHub API integration.
Clean, typed, no hardcoded limits.
"""

from github import Github, GithubException, Auth


def get_github_client(token: str) -> Github:
    """Create authenticated GitHub client."""
    return Github(auth=Auth.Token(token))


def get_repo(client: Github, repo_url: str):
    """Parse repo URL and return repository object."""
    try:
        repo_url = repo_url.strip().rstrip("/")
        repo_path = repo_url.split("github.com/")[-1]
        return client.get_repo(repo_path)
    except GithubException as e:
        print(f"[GitHub] Could not fetch repo: {e}")
        return None


def fetch_open_issues(repo, max_issues: int = 10) -> list:
    """
    Fetch open issues. Skips pull requests.

    Args:
        repo: Repository object
        max_issues: Max issues to return

    Returns:
        List of issue dicts
    """
    issues = []
    try:
        for issue in repo.get_issues(state="open"):
            if issue.pull_request:
                continue
            issues.append({
                "number":     issue.number,
                "title":      issue.title,
                "body":       issue.body or "No description provided.",
                "labels":     [label.name for label in issue.labels],
                "url":        issue.html_url,
                "created_at": str(issue.created_at),
            })
            if len(issues) >= max_issues:
                break
    except GithubException as e:
        print(f"[GitHub] Could not fetch issues: {e}")
    return issues


def fetch_code_files(repo, extensions: list = None, max_files: int = 50) -> list:
    """
    Recursively fetch source code files.

    Args:
        repo: Repository object
        extensions: Allowed file extensions
        max_files: Configurable limit (not hardcoded)

    Returns:
        List of file dicts with path, content, size
    """
    if extensions is None:
        extensions = [".py", ".js", ".ts", ".java", ".cpp", ".c", ".go", ".rb", ".cs", ".php"]

    files = []

    def traverse(contents):
        for item in contents:
            if len(files) >= max_files:
                return
            if item.type == "dir":
                try:
                    traverse(repo.get_contents(item.path))
                except GithubException:
                    continue
            elif any(item.name.endswith(ext) for ext in extensions):
                try:
                    content = item.decoded_content.decode("utf-8", errors="replace")
                    files.append({
                        "path":    item.path,
                        "content": content,
                        "size":    item.size,
                    })
                except Exception:
                    continue

    try:
        traverse(repo.get_contents(""))
    except GithubException as e:
        print(f"[GitHub] Could not fetch files: {e}")

    return files
