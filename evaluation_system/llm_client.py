"""
Hybrid LLM Client for Judge Agents
==================================
Supports OpenRouter and OpenAI chat-completions endpoints via standard-library
HTTP (or httpx if installed), with safe, deterministic fallback whenever an API
key is unconfigured, disabled, or unreachable.
"""

import json
import os
import re
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional


def _load_dotenv_if_present() -> None:
    """Lightweight .env loader so dotenv isn't strictly required."""
    candidates = [
        Path.cwd() / ".env",
        Path.cwd() / "AI-Powered-Algorithm-Generation-using-Reinforcement-Learning" / ".env",
    ]
    for env_path in candidates:
        if env_path.is_file():
            try:
                for raw_line in env_path.read_text(encoding="utf-8").splitlines():
                    line = raw_line.strip()
                    if not line or line.startswith("#") or "=" not in line:
                        continue
                    key, _, val = line.partition("=")
                    key = key.strip()
                    val = val.strip().strip('"').strip("'")
                    if key and key not in os.environ:
                        os.environ[key] = val
            except OSError:
                pass


class HybridLLMClient:
    """Calls an OpenAI-compatible JSON endpoint when enabled and reachable."""

    def __init__(
        self,
        enable_llm: bool = True,
        timeout_seconds: float = 12.0,
    ) -> None:
        _load_dotenv_if_present()
        self.enable_llm = enable_llm
        self.timeout_seconds = timeout_seconds

        openrouter_key = os.getenv("OPENROUTER_API_KEY", "").strip()
        openai_key = os.getenv("OPENAI_API_KEY", "").strip()
        use_openrouter = os.getenv("USE_OPENROUTER", "").lower() in ("1", "true", "yes")

        self.api_key: str = ""
        self.base_url: str = ""
        self.model: str = ""

        if openrouter_key and (use_openrouter or not openai_key) and not openrouter_key.startswith("dummy"):
            self.api_key = openrouter_key
            self.base_url = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1").rstrip("/")
            self.model = os.getenv("OPENROUTER_MODEL", "openai/gpt-4o-mini")
        elif openai_key and not openai_key.startswith("dummy"):
            self.api_key = openai_key
            self.base_url = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
            self.model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

    @property
    def is_configured(self) -> bool:
        return bool(self.enable_llm and self.api_key and self.base_url)

    def chat_json(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.0,
    ) -> Optional[Dict[str, Any]]:
        """
        Attempt an LLM completion and parse JSON output.
        Returns None cleanly if LLM mode is disabled, unconfigured, or fails.
        """
        if not self.is_configured:
            return None

        payload = {
            "model": self.model,
            "temperature": temperature,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "response_format": {"type": "json_object"},
        }
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=data,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            content = body["choices"][0]["message"]["content"]
            return self._extract_json(content)
        except (urllib.error.URLError, TimeoutError, KeyError, IndexError, ValueError, json.JSONDecodeError):
            return None

    @staticmethod
    def _extract_json(text: str) -> Optional[Dict[str, Any]]:
        if not text:
            return None
        cleaned = text.strip()
        fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.DOTALL)
        if fence_match:
            cleaned = fence_match.group(1)
        else:
            brace_match = re.search(r"\{.*\}", cleaned, re.DOTALL)
            if brace_match:
                cleaned = brace_match.group(0)
        try:
            parsed = json.loads(cleaned)
            return parsed if isinstance(parsed, dict) else None
        except json.JSONDecodeError:
            return None
