"""
retrieval/embedder.py
---------------------
Semantic code retrieval using sentence-transformers + FAISS.

Replaces naive keyword matching with embedding-based similarity search:
  1. Chunk code files into function-level or fixed-size pieces
  2. Embed each chunk using a sentence-transformer model
  3. Embed the issue query
  4. Use FAISS to find top-K most semantically similar chunks
  5. Return deduplicated files ranked by relevance score

Why this matters:
  Keyword search for "divide" only finds files containing "divide".
  Semantic search understands that "ZeroDivisionError" and "division by zero"
  and "denominator check" all relate to the same concept.
"""

import re
import ast
from dataclasses import dataclass

try:
    import numpy as np
    from sentence_transformers import SentenceTransformer
    import faiss
    SEMANTIC_AVAILABLE = True
except ImportError:
    SEMANTIC_AVAILABLE = False

from config.settings import RetrievalConfig


@dataclass
class CodeChunk:
    """A chunk of code with metadata."""
    file_path: str
    content:   str
    chunk_type: str    # "function", "class", "module", "block"
    start_line: int
    end_line:   int
    name:       str    # function/class name if applicable


@dataclass
class RetrievalResult:
    """A retrieved file with its relevance score."""
    file_path:      str
    content:        str
    relevance_score: float   # 0.0 – 1.0 (cosine similarity)
    matched_chunks: list     # which chunks matched
    chunk_previews: list     # short previews of matched content


class SemanticRetriever:
    """
    Embedding-based semantic retrieval for code files.

    Usage:
        retriever = SemanticRetriever(config)
        retriever.index_files(code_files)
        results = retriever.search(issue_query, top_k=5)
    """

    def __init__(self, config: RetrievalConfig = None):
        self.config = config or RetrievalConfig()
        self.chunks: list[CodeChunk] = []
        self.index = None           # FAISS index
        self.embeddings = None      # numpy array of chunk embeddings
        self.model = None
        self._initialized = False

    def _load_model(self):
        """Load the embedding model (lazy — only when first needed)."""
        if self.model is None:
            self.model = SentenceTransformer(self.config.embedding_model)

    def _extract_functions(self, source: str, file_path: str) -> list[CodeChunk]:
        """
        Extract individual functions/classes from Python source using AST.
        Falls back to line-based chunking for non-Python files.
        """
        chunks = []

        if file_path.endswith(".py"):
            try:
                tree = ast.parse(source)
                lines = source.split("\n")

                for node in ast.walk(tree):
                    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                        start = node.lineno - 1
                        end = getattr(node, "end_lineno", start + 20)
                        chunk_content = "\n".join(lines[start:end])

                        chunks.append(CodeChunk(
                            file_path=file_path,
                            content=chunk_content,
                            chunk_type="function" if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) else "class",
                            start_line=start + 1,
                            end_line=end,
                            name=node.name,
                        ))

                if chunks:
                    return chunks
            except SyntaxError:
                pass  # Fall through to line-based chunking

        # Line-based chunking for non-Python or unparseable files
        return self._chunk_by_lines(source, file_path)

    def _chunk_by_lines(self, source: str, file_path: str) -> list[CodeChunk]:
        """Chunk source code into fixed-size overlapping blocks."""
        chunks = []
        chars = self.config.chunk_size_chars
        overlap = self.config.chunk_overlap_chars
        lines = source.split("\n")
        line_idx = 0

        while line_idx < len(lines):
            chunk_lines = lines[line_idx:line_idx + 40]  # ~40 lines per chunk
            chunk_text = "\n".join(chunk_lines)

            if chunk_text.strip():
                chunks.append(CodeChunk(
                    file_path=file_path,
                    content=chunk_text,
                    chunk_type="block",
                    start_line=line_idx + 1,
                    end_line=line_idx + len(chunk_lines),
                    name=f"block_{line_idx}",
                ))

            step = max(1, 40 - (overlap // 50))
            line_idx += step

        return chunks

    def index_files(self, code_files: list[dict]):
        """
        Index all code files for semantic search.

        Args:
            code_files: List of dicts with 'path' and 'content'
        """
        if not SEMANTIC_AVAILABLE:
            return

        # FIX 1 — State Loss: store here so search() always has content access
        # Previously only stored in index_and_search(), causing silent empty content
        # when callers used index_files() + search() separately.
        self._all_files = code_files

        self._load_model()
        self.chunks = []

        for file in code_files:
            file_chunks = self._extract_functions(file["content"], file["path"])
            self.chunks.extend(file_chunks)

        if not self.chunks:
            return

        # Embed all chunks
        texts = [f"{c.file_path} {c.name}\n{c.content}" for c in self.chunks]
        self.embeddings = self.model.encode(texts, show_progress_bar=False, normalize_embeddings=True)

        # Build FAISS index (inner product on normalized vectors = cosine similarity)
        dim = self.embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(self.embeddings.astype("float32"))
        self._initialized = True

    def search(self, query: str, top_k: int = None) -> list[RetrievalResult]:
        """
        Search for code chunks most relevant to the query.

        Args:
            query: Issue title + description as a search query
            top_k: Number of top files to return

        Returns:
            List of RetrievalResult sorted by relevance score descending
        """
        top_k = top_k or self.config.top_k_files

        if not SEMANTIC_AVAILABLE or not self._initialized:
            return []

        # Embed the query
        query_vec = self.model.encode([query], normalize_embeddings=True).astype("float32")

        # Search FAISS — returns (scores, indices) for top chunks
        k = min(top_k * 4, len(self.chunks))  # over-fetch, then deduplicate
        scores, indices = self.index.search(query_vec, k)

        # Group chunks by file, take max score per file
        file_scores: dict[str, float] = {}
        file_chunks: dict[str, list] = {}
        file_previews: dict[str, list] = {}

        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or score < self.config.min_relevance_score:
                continue

            chunk = self.chunks[idx]
            path = chunk.file_path

            if path not in file_scores or score > file_scores[path]:
                file_scores[path] = float(score)

            if path not in file_chunks:
                file_chunks[path] = []
                file_previews[path] = []

            file_chunks[path].append(chunk.name)
            preview = chunk.content[:120].replace("\n", " ").strip()
            file_previews[path].append(preview)

        # Sort files by score, return top_k
        sorted_files = sorted(file_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]

        # Build content map
        content_map = {}
        for file in (self._all_files if hasattr(self, "_all_files") else []):
            content_map[file["path"]] = file["content"]

        results = []
        for path, score in sorted_files:
            results.append(RetrievalResult(
                file_path=path,
                content=content_map.get(path, ""),
                relevance_score=round(score, 3),
                matched_chunks=list(set(file_chunks.get(path, []))),
                chunk_previews=file_previews.get(path, [])[:3],
            ))

        return results

    def index_and_search(self, code_files: list[dict], query: str,
                         top_k: int = None) -> list[RetrievalResult]:
        """
        Convenience method: index files then search immediately.
        Stores file content for result building.
        """
        # _all_files is now stored inside index_files() — no need to set here
        self.index_files(code_files)
        return self.search(query, top_k=top_k)


class KeywordRetriever:
    """
    Fallback keyword-based retriever used when sentence-transformers
    or FAISS are not installed.

    Improvements over old version:
      - Stopword filtering
      - Title keywords weighted 2x
      - Path match bonus
      - Frequency-based scoring (capped at 5)
    """

    STOPWORDS = {
        "the", "and", "for", "with", "this", "that", "from", "when", "have",
        "not", "are", "was", "were", "will", "does", "did", "has", "had",
        "into", "also", "make", "call", "error", "issue", "using", "used",
        "returns", "return", "value", "object", "function", "method", "class",
    }

    def search(self, code_files: list[dict], issue: dict,
               top_k: int = 5) -> list[RetrievalResult]:
        """Keyword-based fallback search."""
        import re as _re

        def keywords(text, weight):
            words = _re.findall(r"[a-zA-Z_][a-zA-Z0-9_]*", text.lower())
            return [(w, weight) for w in words
                    if len(w) >= 4 and w not in self.STOPWORDS]

        title_kws = keywords(issue["title"], 2)
        body_kws  = keywords(issue["body"], 1)
        all_kws   = title_kws + body_kws

        scored = []
        for file in code_files:
            text = file["content"].lower()
            path = file["path"].lower()
            score = 0.0
            for kw, w in all_kws:
                if kw in path:
                    score += 3 * w
                score += min(text.count(kw), 5) * w
            scored.append((score, file))

        scored.sort(key=lambda x: x[0], reverse=True)
        top = scored[:top_k]

        results = []
        for score, file in top:
            # Normalize to 0-1 range
            max_possible = max(s for s, _ in scored) if scored else 1
            norm_score = score / max_possible if max_possible > 0 else 0.0
            results.append(RetrievalResult(
                file_path=file["path"],
                content=file["content"],
                relevance_score=round(norm_score, 3),
                matched_chunks=[],
                chunk_previews=[],
            ))

        return results


def get_retriever(config: RetrievalConfig = None):
    """
    Return the best available retriever.
    Uses SemanticRetriever if dependencies are installed,
    falls back to KeywordRetriever otherwise.
    """
    if SEMANTIC_AVAILABLE:
        return SemanticRetriever(config)
    return KeywordRetriever()
