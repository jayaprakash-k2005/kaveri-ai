"""OpenAI-compatible chat client with retries, streaming and tool handling."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

import openai
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()


class RunLog:
    """Append conversation events as JSON Lines."""

    def __init__(self, path: str):
        self.path = Path(path)

    def write(self, event: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(event, ensure_ascii=False, default=str) + "\n")


def tool_spec(name: str, description: str, properties: dict, required: list[str]) -> dict:
    """Build an OpenAI function tool description."""
    parameters = properties if properties.get("type") == "object" else {
        "type": "object", "properties": properties, "required": list(required),
    }
    return {"type": "function", "function": {
        "name": name, "description": description, "parameters": parameters,
    }}


class LLMClient:
    def __init__(self, log: RunLog | None = None, max_retries: int = 3):
        self.usage = {"tokens_in": 0, "tokens_out": 0}
        self.model = os.getenv("LLM_MODEL", "")
        self.base_url = os.getenv("LLM_BASE_URL", "")
        api_key = os.getenv("LLM_API_KEY", "")
        if not self.model or not self.base_url or not api_key:
            raise RuntimeError("Configure LLM_BASE_URL, LLM_API_KEY and LLM_MODEL in the environment.")
        self._client = OpenAI(base_url=self.base_url, api_key=api_key, max_retries=0)
        self.log = log
        self.max_retries = min(max(int(max_retries), 0), 5)

    def create(self, **kwargs):
        return self._client.chat.completions.create(**kwargs)

    def _call(self, messages, **kwargs):
        for attempt in range(self.max_retries + 1):
            try:
                return self.create(model=self.model, messages=messages, **kwargs)
            except openai.RateLimitError as exc:
                if attempt >= self.max_retries:
                    raise
                retry_after = getattr(exc, "response", None)
                retry_after = (retry_after.headers.get("retry-after")
                               if retry_after is not None else None)
                try:
                    delay = float(retry_after) if retry_after is not None else 2 ** attempt
                except (TypeError, ValueError):
                    delay = 2 ** attempt
                time.sleep(max(0.0, min(delay, 60.0)))

    @staticmethod
    def _tool_calls(values):
        result = []
        for item in values or []:
            function = getattr(item, "function", None)
            name = getattr(function, "name", None)
            arguments = getattr(function, "arguments", "{}")
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments or "{}")
                except json.JSONDecodeError:
                    arguments = {}
            result.append({"id": getattr(item, "id", ""), "name": name,
                           "arguments": arguments})
        return result

    def chat(self, messages, stream=False, tools=None, on_token=None, **kwargs):
        params = dict(kwargs)
        if tools is not None:
            params["tools"] = tools
        started = time.perf_counter()
        if stream:
            stream_chunks = self._call(messages, stream=True, **params)
        else:
            response = self._call(messages, **params)
            if hasattr(response, "choices"):
                message = response.choices[0].message
                usage = getattr(response, "usage", None)
                if usage:
                    self.usage["tokens_in"] += int(getattr(usage, "prompt_tokens", 0) or 0)
                    self.usage["tokens_out"] += int(getattr(usage, "completion_tokens", 0) or 0)
                return SimpleNamespace(
                    content=message.content or "", tool_calls=self._tool_calls(getattr(message, "tool_calls", [])),
                    streamed=False, chunks=0, model=getattr(response, "model", self.model),
                    latency_ms=round((time.perf_counter() - started) * 1000, 3),
                )
            # A few compatible providers return a stream iterator despite a
            # non-stream request; consuming it preserves the adapter contract.
            stream_chunks = response

        chunks = 0
        content = []
        tool_fragments = {}
        for response_chunk in stream_chunks:
            choices = getattr(response_chunk, "choices", [])
            if not choices:
                continue
            delta = getattr(choices[0], "delta", None)
            token = getattr(delta, "content", None)
            if token:
                token = str(token)
                content.append(token)
                chunks += 1
                if on_token:
                    on_token(token)
            for fragment in getattr(delta, "tool_calls", []) or []:
                index = getattr(fragment, "index", 0)
                partial = tool_fragments.setdefault(index, {"id": "", "name": "", "arguments": ""})
                partial["id"] += getattr(fragment, "id", "") or ""
                function = getattr(fragment, "function", None)
                partial["name"] += getattr(function, "name", "") or ""
                partial["arguments"] += getattr(function, "arguments", "") or ""
        calls = []
        for index in sorted(tool_fragments):
            fragment = tool_fragments[index]
            try:
                arguments = json.loads(fragment["arguments"] or "{}")
            except json.JSONDecodeError:
                arguments = {}
            calls.append({"id": fragment["id"], "name": fragment["name"], "arguments": arguments})
        return SimpleNamespace(content="".join(content), tool_calls=calls, streamed=True,
                               chunks=chunks, model=self.model,
                               latency_ms=round((time.perf_counter() - started) * 1000, 3))


class Conversation:
    """Small tool-calling conversation loop used by earlier project exercises."""

    def __init__(self, client: LLMClient, system: str = "", tools=None, functions=None):
        self.client = client
        self.system = system
        self.tools = tools or []
        self.functions = functions or {}
        self.history = []

    def _log(self, event):
        if self.client.log:
            self.client.log.write(event)

    def ask(self, question: str) -> str:
        user_event = {"role": "user", "content": question}
        self.history.append(user_event)
        self._log(user_event)
        for _ in range(12):
            messages = ([{"role": "system", "content": self.system}] if self.system else []) + self.history
            reply = self.client.chat(messages, tools=self.tools or None)
            calls = reply.tool_calls or []
            if not calls:
                event = {"role": "assistant", "content": reply.content}
                self.history.append(event)
                self._log(event)
                return reply.content
            assistant_calls = [{"id": call["id"], "type": "function", "function": {
                "name": call["name"], "arguments": json.dumps(call["arguments"], ensure_ascii=False),
            }} for call in calls]
            event = {"role": "assistant", "content": reply.content or "", "tool_calls": assistant_calls}
            self.history.append(event)
            self._log(event)
            for call in calls:
                function = self.functions.get(call["name"])
                if function is None:
                    result = json.dumps({"error": "tool is unavailable"})
                else:
                    result = function(**call["arguments"])
                    if not isinstance(result, str):
                        result = json.dumps(result, ensure_ascii=False, default=str)
                tool_event = {"role": "tool", "tool_call_id": call["id"], "content": result}
                self.history.append(tool_event)
                self._log(tool_event)
        raise RuntimeError("Tool-calling conversation exceeded its 12-turn limit")
