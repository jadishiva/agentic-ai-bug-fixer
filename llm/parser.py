"""
llm/parser.py
-------------
Robust JSON extraction and parsing for LLM responses.

Fixes fragile string-slicing approach with:
  1. JSONDecoder.raw_decode (finds first valid JSON, ignores trailing text)
  2. Regex fallback for largest {...} block
  3. Schema validation with normalization
  4. Structured safe fallback — never crashes
"""

import json
import re


class ParseError(Exception):
    """Raised when JSON extraction fails completely."""
    pass


def extract_json(raw: str) -> dict:
    """
    Extract the first valid JSON object from an LLM response string.

    Strategy:
      1. Strip markdown fences (```json ... ```)
      2. Use JSONDecoder.raw_decode — finds FIRST valid JSON object,
         correctly ignores any trailing commentary or text
      3. Regex fallback — finds largest {...} block and tries to parse it
      4. Raises ParseError if all strategies fail

    Args:
        raw: Raw LLM output string

    Returns:
        Parsed dict

    Raises:
        ParseError: If no valid JSON could be extracted
    """
    if not raw or not raw.strip():
        raise ParseError("Empty response from LLM")

    # Step 1: Strip markdown fences
    cleaned = re.sub(r"```(?:json)?\s*", "", raw).replace("```", "").strip()

    # Step 2: JSONDecoder.raw_decode — most reliable approach
    decoder = json.JSONDecoder()
    start = cleaned.find("{")
    if start != -1:
        try:
            obj, _ = decoder.raw_decode(cleaned, start)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass

    # Step 3: Regex fallback — try all {...} blocks, largest first.
    #
    # FIX 4 — Fragile Regex Warning:
    # This regex does not handle arbitrary nesting depth. Python's re module
    # has no support for recursive patterns, so deeply nested JSON (3+ levels)
    # may not be captured correctly. raw_decode (Step 2) is the robust primary
    # strategy — if we reach here, log a warning so it's visible in debugging.
    import warnings
    warnings.warn(
        "JSON extraction fell back to regex. raw_decode failed, possibly due to "
        "deeply nested JSON or non-standard LLM output. Result may be incomplete.",
        RuntimeWarning,
        stacklevel=3,
    )
    matches = re.findall(r"\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}", cleaned, re.DOTALL)
    for match in sorted(matches, key=len, reverse=True):
        try:
            obj = json.loads(match)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            continue

    raise ParseError(
        f"No valid JSON found in LLM output. "
        f"Preview: {raw[:300]!r}"
    )


def parse_bug_response(raw: str, file_path: str, file_content: str) -> dict:
    """
    Parse and validate the bug scan JSON response.

    Always returns a valid dict — parse errors go into parse_error field,
    not raised as exceptions. This ensures the agent never crashes
    due to a single file's parsing failure.

    Args:
        raw: Raw LLM output
        file_path: File being scanned (for error context)
        file_content: Original file content (preserved in result)

    Returns:
        Dict with: file_path, has_bugs, bugs (list), parse_error, file_content
    """
    try:
        parsed = extract_json(raw)

        # Validate required structure
        if not isinstance(parsed, dict):
            raise ParseError("Response is not a JSON object")
        if "has_bugs" not in parsed:
            raise ParseError("Missing 'has_bugs' field")
        if "bugs" not in parsed:
            raise ParseError("Missing 'bugs' field")
        if not isinstance(parsed["bugs"], list):
            raise ParseError("'bugs' must be a list")

        # Normalize each bug entry — handle missing fields gracefully
        normalized_bugs = []
        for bug in parsed["bugs"]:
            if not isinstance(bug, dict):
                continue
            normalized_bugs.append({
                "line":        str(bug.get("line", "unknown")),
                "severity":    str(bug.get("severity", "medium")).lower(),
                "description": str(bug.get("description", "No description")),
                "fix":         str(bug.get("fix", "No fix provided")),
                "confidence":  str(bug.get("confidence", "medium")).lower(),
            })

        return {
            "file_path":    file_path,
            "file_content": file_content,
            "has_bugs":     bool(parsed["has_bugs"]),
            "bugs":         normalized_bugs,
            "parse_error":  None,
        }

    except (ParseError, ValueError, KeyError, TypeError) as e:
        return {
            "file_path":    file_path,
            "file_content": file_content,
            "has_bugs":     False,
            "bugs":         [],
            "parse_error":  str(e),
        }
