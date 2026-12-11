"""One tool-calling interface over OpenAI, Anthropic (Claude) and Google Gemini.

The agent keeps a provider-neutral transcript (list[Turn]); each adapter
translates it into its SDK's message format on every call. That keeps the
agent loop identical across vendors and lets a run switch provider by one
env var.
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol

from .config import DEFAULT_MODELS, Settings


@dataclass
class ToolSpec:
    name: str
    description: str
    parameters: dict  # JSON schema (object)


@dataclass
class ToolCall:
    id: str
    name: str
    args: dict


@dataclass
class Turn:
    """One transcript entry. role: user | assistant | tool."""

    role: str
    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    # role == "tool": results keyed by the call they answer
    tool_call_id: str = ""
    tool_name: str = ""
    raw: Any = None  # provider-native assistant message, replayed when the provider matches


@dataclass
class ModelReply:
    text: str
    tool_calls: list[ToolCall]
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: float = 0.0
    raw: Any = None


class ToolModel(Protocol):
    name: str

    def step(self, system: str, transcript: list[Turn], tools: list[ToolSpec]) -> ModelReply: ...


_RETRY_HINT = re.compile(r"retry (?:in|after) ([0-9.]+)\s*s", re.I)
_RETRY_DELAY_FIELD = re.compile(r"retryDelay['\"]?\s*:\s*['\"]([0-9.]+)s", re.I)
_DAILY = re.compile(r"per ?day|PerDay|daily", re.I)


def retry_wait(exc: Exception, attempt: int) -> float | None:
    """Seconds to wait before retrying `exc`, or None if it should not be retried.

    Honours the server's own hint ("retry in 32s" / retryDelay) for rate limits;
    a daily quota is not retried, because waiting a minute will not help.
    """
    msg = str(exc)
    low = msg.lower()
    if "429" in msg or "resource_exhausted" in low or "rate limit" in low:
        if _DAILY.search(msg):
            return None
        m = _RETRY_HINT.search(msg) or _RETRY_DELAY_FIELD.search(msg)
        return float(m.group(1)) + 1 if m else min(60.0, 5.0 * 2**attempt)
    if any(s in low for s in ("timeout", "overloaded", "503", "502", "500 ", "internal")):
        return min(30.0, 2.0 * 2**attempt)
    return None


class QuotaExhausted(RuntimeError):
    """The provider's daily quota is used up: stop the run; it can resume later."""


def _retry(fn: Callable[[], ModelReply], attempts: int = 5) -> ModelReply:
    for i in range(attempts):
        try:
            return fn()
        except Exception as exc:
            msg = str(exc)
            if ("429" in msg or "resource_exhausted" in msg.lower()) and _DAILY.search(msg):
                raise QuotaExhausted(msg[:300]) from exc
            wait = retry_wait(exc, i)
            if wait is None or i == attempts - 1:
                raise
            print(f"  provider busy ({type(exc).__name__}); retrying in {wait:.0f}s…", file=sys.stderr)
            time.sleep(wait)
    raise RuntimeError("unreachable")


def _new_id() -> str:
    return "call_" + uuid.uuid4().hex[:12]


# ---------------------------------------------------------------- OpenAI
class OpenAIToolModel:
    def __init__(self, model: str):
        from openai import OpenAI

        self.client, self.name = OpenAI(), model

    def _messages(self, system: str, transcript: list[Turn]) -> list[dict]:
        msgs: list[dict] = [{"role": "system", "content": system}]
        for t in transcript:
            if t.role == "user":
                msgs.append({"role": "user", "content": t.text})
            elif t.role == "assistant":
                m: dict = {"role": "assistant", "content": t.text or None}
                if t.tool_calls:
                    m["tool_calls"] = [
                        {"id": c.id, "type": "function", "function": {"name": c.name, "arguments": json.dumps(c.args)}}
                        for c in t.tool_calls
                    ]
                msgs.append(m)
            else:
                msgs.append({"role": "tool", "tool_call_id": t.tool_call_id, "content": t.text})
        return msgs

    def step(self, system, transcript, tools):
        specs = [
            {"type": "function", "function": {"name": t.name, "description": t.description, "parameters": t.parameters}} for t in tools
        ]

        def call():
            t0 = time.perf_counter()
            kw = {"tools": specs} if specs else {}
            r = self.client.chat.completions.create(model=self.name, temperature=0, messages=self._messages(system, transcript), **kw)
            msg = r.choices[0].message
            calls = []
            for c in msg.tool_calls or []:
                try:
                    args = json.loads(c.function.arguments or "{}")
                except json.JSONDecodeError:
                    args = {"__invalid_json__": c.function.arguments}
                calls.append(ToolCall(c.id, c.function.name, args))
            u = r.usage
            return ModelReply(
                msg.content or "",
                calls,
                u.prompt_tokens if u else 0,
                u.completion_tokens if u else 0,
                (time.perf_counter() - t0) * 1000,
            )

        return _retry(call)


# ---------------------------------------------------------------- Anthropic
class AnthropicToolModel:
    def __init__(self, model: str):
        import anthropic

        self.client, self.name = anthropic.Anthropic(), model

    def _messages(self, transcript: list[Turn]) -> list[dict]:
        msgs: list[dict] = []
        for t in transcript:
            if t.role == "user":
                msgs.append({"role": "user", "content": t.text})
            elif t.role == "assistant":
                blocks: list[dict] = []
                if t.text:
                    blocks.append({"type": "text", "text": t.text})
                blocks += [{"type": "tool_use", "id": c.id, "name": c.name, "input": c.args} for c in t.tool_calls]
                msgs.append({"role": "assistant", "content": blocks or [{"type": "text", "text": "(no text)"}]})
            else:
                block = {"type": "tool_result", "tool_use_id": t.tool_call_id, "content": t.text}
                # consecutive tool results must share one user message
                if msgs and msgs[-1]["role"] == "user" and isinstance(msgs[-1]["content"], list):
                    msgs[-1]["content"].append(block)
                else:
                    msgs.append({"role": "user", "content": [block]})
        return msgs

    def step(self, system, transcript, tools):
        specs = [{"name": t.name, "description": t.description, "input_schema": t.parameters} for t in tools]

        def call():
            t0 = time.perf_counter()
            r = self.client.messages.create(
                model=self.name,
                system=system,
                max_tokens=1500,
                temperature=0,
                messages=self._messages(transcript),
                **({"tools": specs} if specs else {}),
            )
            text = "".join(b.text for b in r.content if b.type == "text")
            calls = [ToolCall(b.id, b.name, dict(b.input)) for b in r.content if b.type == "tool_use"]
            return ModelReply(text, calls, r.usage.input_tokens, r.usage.output_tokens, (time.perf_counter() - t0) * 1000)

        return _retry(call)


# ---------------------------------------------------------------- Gemini
class GeminiToolModel:
    def __init__(self, model: str):
        from google import genai

        self.client = genai.Client(api_key=os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"))
        self.name = model

    def _contents(self, transcript: list[Turn]):
        from google.genai import types

        contents: list = []
        for t in transcript:
            if t.role == "user":
                contents.append(types.Content(role="user", parts=[types.Part(text=t.text)]))
            elif t.role == "assistant":
                if t.raw is not None:  # replay Gemini's own turn: keeps thought signatures intact
                    contents.append(t.raw)
                    continue
                parts = [types.Part(text=t.text)] if t.text else []
                parts += [types.Part(function_call=types.FunctionCall(id=c.id, name=c.name, args=c.args)) for c in t.tool_calls]
                contents.append(types.Content(role="model", parts=parts))
            else:
                part = types.Part.from_function_response(name=t.tool_name, response={"result": t.text}, id=t.tool_call_id)
                if contents and contents[-1].role == "user" and all(p.function_response for p in contents[-1].parts):
                    contents[-1].parts.append(part)
                else:
                    contents.append(types.Content(role="user", parts=[part]))
        return contents

    def step(self, system, transcript, tools):
        from google.genai import types

        decls = [types.FunctionDeclaration(name=t.name, description=t.description, parameters_json_schema=t.parameters) for t in tools]
        extra = (
            {
                "tools": [types.Tool(function_declarations=decls)],
                "automatic_function_calling": types.AutomaticFunctionCallingConfig(disable=True),
            }
            if decls
            else {}
        )
        config = types.GenerateContentConfig(system_instruction=system, temperature=0, **extra)

        def call():
            t0 = time.perf_counter()
            r = self.client.models.generate_content(model=self.name, contents=self._contents(transcript), config=config)
            calls = [ToolCall(fc.id or _new_id(), fc.name, dict(fc.args or {})) for fc in (r.function_calls or [])]
            text = ""
            raw = None
            if r.candidates and r.candidates[0].content:
                raw = r.candidates[0].content
                text = "".join(p.text for p in (raw.parts or []) if p.text and not p.thought)
            um = r.usage_metadata
            return ModelReply(
                text,
                calls,
                getattr(um, "prompt_token_count", 0) or 0,
                getattr(um, "candidates_token_count", 0) or 0,
                (time.perf_counter() - t0) * 1000,
                raw,
            )

        return _retry(call)


# ---------------------------------------------------------------- Fake (tests / CI)
class ScriptedModel:
    """Offline model. `script` gets (transcript) and returns a ModelReply."""

    name = "fake"

    def __init__(self, script: Callable[[list[Turn]], ModelReply]):
        self.script = script
        self.calls = 0

    def step(self, system, transcript, tools):
        self.calls += 1
        return self.script(transcript)


def reply(text: str = "", *calls: tuple[str, dict]) -> ModelReply:
    """Helper for scripted tests: reply("done") or reply("", ("read_inbox", {}))."""
    return ModelReply(text, [ToolCall(_new_id(), n, a) for n, a in calls])


def get_tool_model(settings: Settings) -> ToolModel:
    p = settings.llm_provider.lower()
    model = settings.llm_model or DEFAULT_MODELS.get(p, "")
    if p == "openai":
        return OpenAIToolModel(model)
    if p in ("anthropic", "claude"):
        return AnthropicToolModel(model)
    if p in ("gemini", "google"):
        return GeminiToolModel(model)
    raise ValueError(f"Unknown LLM_PROVIDER: {settings.llm_provider}")


class Throttled:
    """Wraps a model so consecutive calls are at least `min_interval` seconds apart (free-tier rate limits)."""

    def __init__(self, model: ToolModel, min_interval: float):
        self.model, self.min_interval, self._last = model, min_interval, 0.0
        self.name = model.name

    def step(self, system, transcript, tools):
        wait = self.min_interval - (time.monotonic() - self._last)
        if wait > 0:
            time.sleep(wait)
        try:
            return self.model.step(system, transcript, tools)
        finally:
            self._last = time.monotonic()
