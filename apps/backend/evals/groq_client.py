"""Wraps the Groq client to record each call and wait out short rate limits."""

from __future__ import annotations

import asyncio
import time
from types import SimpleNamespace

from groq import RateLimitError

MAX_WAIT_SECONDS = 120  # a longer wait means a daily limit; stop and resume later


class RecordingClient:
    def __init__(self, client):
        self._client = client
        self.calls: list[dict] = []
        self.daily_limit_hit = False
        self._replay: dict | None = None
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def start_case(self, replay: dict | None = None) -> None:
        """replay: an earlier call to reuse if exactly the same one is made."""
        self.calls = []
        self._replay = replay

    async def _create(self, **kwargs):
        saved = self._replay
        if (
            saved
            and not kwargs.get("stream")
            and saved["model"] == kwargs["model"]
            and saved["messages"] == kwargs["messages"]
        ):
            self.calls.append(saved)
            message = SimpleNamespace(content=saved["output"])
            return SimpleNamespace(choices=[SimpleNamespace(message=message)])

        while True:
            started = time.perf_counter()  # restarted after a wait
            try:
                response = await self._client.chat.completions.create(**kwargs)
                break
            except RateLimitError as exc:
                wait = float(exc.response.headers.get("retry-after", 30))
                if wait > MAX_WAIT_SECONDS:
                    self.daily_limit_hit = True
                    raise
                print(f"  rate limited, waiting {wait:.0f}s", flush=True)
                await asyncio.sleep(wait + 1)

        call = {"model": kwargs["model"], "messages": kwargs["messages"]}
        self.calls.append(call)
        if kwargs.get("stream"):
            return self._record_stream(response, call, started)

        self._finish(call, response.choices[0].message.content, response.usage, started)
        return response

    async def _record_stream(self, stream, call: dict, started: float):
        output, usage = "", None
        async for chunk in stream:
            if chunk.choices:
                output += getattr(chunk.choices[0].delta, "content", None) or ""
            extra = getattr(chunk, "x_groq", None)
            usage = getattr(extra, "usage", None) or usage
            yield chunk
        self._finish(call, output, usage, started)

    @staticmethod
    def _finish(call: dict, output, usage, started: float) -> None:
        call["output"] = output
        call["seconds"] = round(time.perf_counter() - started, 3)
        call["prompt_tokens"] = getattr(usage, "prompt_tokens", None)
        call["completion_tokens"] = getattr(usage, "completion_tokens", None)
