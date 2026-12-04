"""Small OpenAI-compatible client adapter for the starter's LLMClient interface."""
from __future__ import annotations

import os
from types import SimpleNamespace

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()


class LLMClient:
    def __init__(self):
        self.usage = {"tokens_in": 0, "tokens_out": 0}
        self.model = os.getenv("LLM_MODEL", "")
        base_url = os.getenv("LLM_BASE_URL")
        api_key = os.getenv("LLM_API_KEY")
        if not self.model or not base_url or not api_key:
            raise RuntimeError("Configure LLM_BASE_URL, LLM_API_KEY and LLM_MODEL in the environment.")
        self._client = OpenAI(base_url=base_url, api_key=api_key)

    def chat(self, messages, stream=False):
        if stream:
            raise ValueError("Streaming is not supported by this adapter.")
        response = self._client.chat.completions.create(model=self.model, messages=messages)
        usage = getattr(response, "usage", None)
        if usage:
            self.usage["tokens_in"] += int(getattr(usage, "prompt_tokens", 0) or 0)
            self.usage["tokens_out"] += int(getattr(usage, "completion_tokens", 0) or 0)
        return SimpleNamespace(content=response.choices[0].message.content or "")
