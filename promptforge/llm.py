"""LLM providers: Anthropic, OpenAI-compatible, and an offline mock for demos/tests."""

import asyncio
import hashlib
import json
import random
import re
from dataclasses import dataclass

import httpx

from .config import Settings

RETRY_STATUS = {408, 409, 429, 500, 502, 503, 504, 529}


class LLMError(RuntimeError):
    pass


@dataclass
class Completion:
    text: str
    input_tokens: int = 0
    output_tokens: int = 0


async def _post(client: httpx.AsyncClient, url: str, headers: dict, body: dict) -> dict:
    last = "no attempts made"
    for attempt in range(4):
        wait = 2**attempt + random.random()
        try:
            response = await client.post(url, headers=headers, json=body)
        except httpx.TransportError as exc:
            last = f"network error: {type(exc).__name__}"
        else:
            if response.status_code == 200:
                return response.json()
            last = f"HTTP {response.status_code}: {response.text[:300]}"
            if response.status_code not in RETRY_STATUS:
                break
            retry_after = response.headers.get("retry-after", "")
            if retry_after.isdigit():
                wait = min(int(retry_after), 60)
        if attempt < 3:
            await asyncio.sleep(wait)
    raise LLMError(last)


class AnthropicLLM:
    def __init__(self, api_key: str, model: str, meta_model: str):
        if not api_key:
            raise LLMError("ANTHROPIC_API_KEY is not set")
        self.model = model or "claude-haiku-5-5"
        self.meta_model = meta_model or "claude-sonnet-5-6"
        self._headers = {"x-api-key": api_key, "anthropic-version": "2023-06-01"}
        self._client = httpx.AsyncClient(timeout=120)

    async def complete(self, system: str, user: str, *, meta: bool = False) -> Completion:
        body = {
            "model": self.meta_model if meta else self.model,
            "max_tokens": 8000 if meta else 2000,
            "messages": [{"role": "user", "content": user}],
        }
        if system:
            body["system"] = system
        data = await _post(self._client, "https://api.anthropic.com/v1/messages",
                           self._headers, body)
        text = "".join(b.get("text", "") for b in data.get("content", [])
                       if b.get("type") == "text")
        usage = data.get("usage", {})
        return Completion(text, usage.get("input_tokens", 0), usage.get("output_tokens", 0))

    async def close(self):
        await self._client.aclose()


class OpenAILLM:
    def __init__(self, api_key: str, base_url: str, model: str, meta_model: str):
        if not api_key or not model:
            raise LLMError("OPENAI_API_KEY and PROMPTFORGE_MODEL must be set")
        self.model = model
        self.meta_model = meta_model or model
        self._url = base_url.rstrip("/") + "/chat/completions"
        self._headers = {"Authorization": f"Bearer {api_key}"}
        self._client = httpx.AsyncClient(timeout=120)

    async def complete(self, system: str, user: str, *, meta: bool = False) -> Completion:
        messages = [{"role": "system", "content": system}] if system else []
        messages.append({"role": "user", "content": user})
        data = await _post(self._client, self._url, self._headers,
                           {"model": self.meta_model if meta else self.model,
                            "messages": messages})
        usage = data.get("usage", {})
        return Completion(data["choices"][0]["message"].get("content") or "",
                          usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0))

    async def close(self):
        await self._client.aclose()


class MockLLM:
    """Offline simulator. Its scores are synthetic and say nothing about real quality."""

    model = meta_model = "mock"
    TRAITS = [
        "You are a domain expert.",
        "Think step by step before answering.",
        "Answer concisely.",
        "Follow the requested output format exactly.",
        "If information is missing, say so.",
        "Check your answer before sending it.",
        "Use plain language.",
        "Here are the constraints: stay on topic.",
    ]

    async def complete(self, system: str, user: str, *, meta: bool = False) -> Completion:
        await asyncio.sleep(0)
        if "<generate_prompts" in system:
            count = int(re.search(r'count="(\d+)"', system).group(1))
            rng = random.Random(hashlib.sha256((system + user).encode()).digest())
            prompts = [" ".join(rng.sample(self.TRAITS, rng.randint(1, 4)))
                       + f" Task: {user[:200]}" for _ in range(count)]
            text = json.dumps(prompts)
        elif "<breed_prompt>" in system:
            parents = json.loads(user)["parents"]
            traits = [t for t in self.TRAITS if any(t in p for p in parents)]
            rng = random.Random(hashlib.sha256((user + system).encode()).digest())
            traits.append(rng.choice(self.TRAITS))
            task = parents[0].split("Task: ", 1)[-1]
            text = " ".join(dict.fromkeys(traits)) + f" Task: {task}"
        elif "<generate_cases" in system:
            text = json.dumps([{"input": f"Sample input #{i + 1}"} for i in range(8)])
        elif "<judge>" in system:
            payload = json.loads(user)
            seed = int(hashlib.sha256(user.encode()).hexdigest()[:6], 16) % 11 - 5
            quality = int(re.search(r"quality=(\d+)", payload["answer"]).group(1))
            text = json.dumps({"score": max(0, min(100, quality + seed))})
        else:
            quality = 35 + sum(8 for t in self.TRAITS[:6] if t in system)
            text = f"[demo answer] quality={quality} for: {user[:80]}"
        return Completion(text, len((system + user).split()), len(text.split()))

    async def close(self):
        pass


def make_llm(settings: Settings):
    if settings.provider == "mock":
        return MockLLM()
    if settings.provider == "anthropic":
        return AnthropicLLM(settings.anthropic_key, settings.model, settings.meta_model)
    if settings.provider == "openai":
        return OpenAILLM(settings.openai_key, settings.openai_base_url,
                         settings.model, settings.meta_model)
    raise LLMError(f"Unknown provider: {settings.provider}")
