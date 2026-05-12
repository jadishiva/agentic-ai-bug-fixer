"""
retrieval/context_builder.py
-----------------------------
Smart code context builder.

Replaces blind truncation (file[:3000]) with:
  1. Function-level extraction for Python files (via AST)
  2. Budget-aware allocation across multiple files
  3. Relevance-weighted allocation (high-score files get more budget)
  4. Clear truncation markers so the LLM knows context is partial
"""

import ast
import re


def extract_relevant_functions(source: str, keywords: list[str]) -> str:
    """
    Extract only the functions/classes from a Python file that
    are likely relevant to the given keywords.

    Strategy:
      1. Parse AST to find all top-level functions and classes
      2. Score each by how many keywords appear in its source
      3. Return top-scoring functions up to a character budget

    Args:
        source: Full file source code
        keywords: Keywords extracted from the issue

    Returns:
        Concatenated source of relevant functions
    """
    if not keywords:
        return source[:2000]

    try:
        tree = ast.parse(source)
    except SyntaxError:
        return source[:2000]

    lines = source.split("\n")
    functions = []

    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            start = node.lineno - 1
            end = getattr(node, "end_lineno", min(start + 50, len(lines)))
            func_source = "\n".join(lines[start:end])
            func_lower = func_source.lower()

            # Score: count keyword occurrences
            score = sum(func_lower.count(kw.lower()) for kw in keywords)
            # Bonus: keyword in function name
            if any(kw.lower() in node.name.lower() for kw in keywords):
                score += 5

            functions.append((score, node.name, func_source))

    if not functions:
        return source[:2000]

    # Sort by score descending, include top functions within 3000 char budget
    functions.sort(key=lambda x: x[0], reverse=True)
    result_parts = []
    budget = 3000

    for score, name, func_src in functions:
        if budget <= 0:
            break
        if score == 0 and result_parts:
            continue  # Skip irrelevant functions if we have some relevant ones
        chunk = func_src[:budget]
        result_parts.append(f"# Function: {name}\n{chunk}")
        budget -= len(chunk)

    return "\n\n".join(result_parts) if result_parts else source[:2000]


def build_smart_context(retrieval_results: list, issue: dict,
                        total_char_budget: int = 12000) -> str:
    """
    Build a code context string optimized for LLM consumption.

    Improvements over blind truncation:
      1. Relevance-weighted budget: high-score files get more characters
      2. Function extraction for Python files (show relevant functions, not file head)
      3. Clear section headers with file path and relevance score
      4. Explicit truncation markers

    Args:
        retrieval_results: List of RetrievalResult from the retriever
        issue: Issue dict (for keyword extraction)
        total_char_budget: Total chars across all files (~3000 tokens)

    Returns:
        Formatted context string ready to insert into LLM prompt
    """
    if not retrieval_results:
        return "No relevant code files found."

    # Extract keywords from issue for function-level extraction
    combined_text = f"{issue.get('title', '')} {issue.get('body', '')}"
    keywords = re.findall(r"[a-zA-Z_][a-zA-Z0-9_]*", combined_text)
    keywords = [w for w in keywords if len(w) >= 4][:20]

    # Compute weighted budget per file based on relevance score
    total_score = sum(r.relevance_score for r in retrieval_results) or 1.0
    parts = []

    for result in retrieval_results:
        # Proportional budget: higher-relevance files get more context
        weight = result.relevance_score / total_score
        file_budget = max(500, int(total_char_budget * weight))

        # Use function extraction for Python, line-based for others
        if result.file_path.endswith(".py") and result.content:
            extracted = extract_relevant_functions(result.content, keywords)
            preview = extracted[:file_budget]
            extraction_type = "function-level extraction"
        else:
            preview = result.content[:file_budget]
            extraction_type = "file head"

        truncated = len(result.content) > file_budget
        header = (
            f"--- {result.file_path} "
            f"[relevance: {result.relevance_score:.2f}, {extraction_type}"
        )
        if truncated:
            header += f", showing {len(preview)}/{len(result.content)} chars"
        header += "] ---"

        if result.matched_chunks:
            header += f"\n# Matched functions: {', '.join(result.matched_chunks[:5])}"

        parts.append(f"{header}\n{preview}")

    return "\n\n".join(parts)
