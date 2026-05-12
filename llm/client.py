"""
llm/client.py
-------------
Groq LLM client with:
  - Typed LLMError exception (never returns error strings)
  - Retry logic with exponential backoff
  - Confidence scoring on responses
  - Token usage tracking
"""

import time
import re
from groq import Groq
from config.settings import LLMConfig


class LLMError(Exception):
    """Raised when LLM call fails after all retries."""
    pass


class LLMClient:
    """
    Wrapper around Groq client with retry logic, confidence scoring,
    and token usage tracking.
    """

    def __init__(self, api_key: str, config: LLMConfig = None):
        if not api_key:
            raise ValueError(
                "GROQ_API_KEY is required. "
                "Get a free key at https://console.groq.com"
            )
        self.client = Groq(api_key=api_key)
        self.config = config or LLMConfig()
        self.total_tokens_used = 0
        self.call_count = 0

    def call(self, system_prompt: str, user_prompt: str,
             max_tokens: int = None, temperature: float = None) -> str:
        """
        Call the LLM with retry logic.

        Retries up to config.max_retries times with exponential backoff.
        Raises LLMError if all retries fail.

        Args:
            system_prompt: Role/instruction for the model
            user_prompt: The actual task
            max_tokens: Override default max tokens
            temperature: Override default temperature

        Returns:
            Response text from the model

        Raises:
            LLMError: If all retries are exhausted
        """
        max_tokens = max_tokens or self.config.max_tokens_analysis
        temperature = temperature if temperature is not None else self.config.temperature

        last_error = None
        for attempt in range(1, self.config.max_retries + 1):
            try:
                response = self.client.chat.completions.create(
                    model=self.config.model,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user",   "content": user_prompt},
                    ],
                    max_tokens=max_tokens,
                    temperature=temperature,
                )
                # Track usage
                usage = response.usage
                if usage:
                    self.total_tokens_used += usage.total_tokens
                self.call_count += 1

                return response.choices[0].message.content

            except Exception as e:
                last_error = e
                if attempt < self.config.max_retries:
                    wait = self.config.retry_delay_seconds * (2 ** (attempt - 1))
                    time.sleep(wait)

        raise LLMError(
            f"LLM call failed after {self.config.max_retries} retries. "
            f"Last error: {last_error}"
        ) from last_error

    def score_confidence(self, response_text: str) -> float:
        """
        Estimate confidence of an LLM response based on linguistic signals.

        This is a heuristic confidence scorer — not a model probability.
        It detects hedging language, uncertainty markers, and structural
        completeness to produce a 0.0–1.0 confidence score.

        FIX 3 — Heuristic Flaw:
        Previously checked the full response text including code blocks.
        This caused false negatives: valid fix code containing words like
        "might be" or "unclear" in comments/variable names would incorrectly
        penalize the confidence score.
        Fix: strip markdown code blocks before applying linguistic heuristics.
        Code quality is assessed separately (presence of ``` blocks = reward).

        Args:
            response_text: The LLM's response

        Returns:
            Float from 0.0 (very uncertain) to 1.0 (highly confident)
        """
        if not response_text or len(response_text) < 50:
            return 0.1

        import re as _re
        # Strip code blocks before linguistic analysis — hedging words inside
        # code comments/variable names must not penalize the confidence score
        prose_only = _re.sub(r"```.*?```", "", response_text, flags=_re.DOTALL).strip()
        text_lower = prose_only.lower() if prose_only else response_text.lower()

        score = 0.7  # Start at neutral-positive

        # Penalize uncertainty language
        uncertainty_phrases = [
            "i'm not sure", "i am not sure", "unclear", "cannot determine",
            "hard to say", "might be", "possibly", "perhaps", "could be",
            "not enough information", "without more context", "i don't know",
            "uncertain", "may not be", "it's difficult"
        ]
        for phrase in uncertainty_phrases:
            if phrase in text_lower:
                score -= 0.08

        # Reward confident, specific language
        confident_phrases = [
            "the bug is", "the issue is", "the problem is", "specifically",
            "the root cause", "this will fix", "the fix is", "on line",
            "in function", "def ", "return ", "```"
        ]
        for phrase in confident_phrases:
            if phrase in text_lower:
                score += 0.04

        # Reward presence of code blocks (concrete fix)
        code_blocks = len(re.findall(r"```", response_text))
        if code_blocks >= 2:
            score += 0.10

        # Reward structural completeness
        structure_markers = ["##", "root cause", "location", "fix", "why"]
        found = sum(1 for m in structure_markers if m in text_lower)
        score += found * 0.02

        # Penalize very short responses (likely incomplete)
        if len(response_text) < 200:
            score -= 0.15

        return max(0.0, min(1.0, round(score, 2)))

    def get_usage_stats(self) -> dict:
        """Return token usage statistics."""
        return {
            "total_tokens_used": self.total_tokens_used,
            "total_calls":       self.call_count,
            "avg_tokens_per_call": (
                self.total_tokens_used // self.call_count
                if self.call_count > 0 else 0
            ),
        }
