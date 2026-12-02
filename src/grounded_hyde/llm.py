"""LLM access through a hosted API (API key), plus the relevance judges.

* LLMClient talks to any OpenAI-compatible chat API: OpenAI, DeepInfra, Groq,
  Gemini, OpenRouter, ... (presets in configs/default.yaml). The key is read from
  an environment variable (or a git-ignored `.env` file), never from the config.
  Every call is cached on disk, keyed by the full request including the provider,
  so reruns are free. Token usage, latency and dollar cost are recorded for the
  cost study, also for cached calls, so a rerun reports the same cost.
* Providers differ in what they accept. Per-provider flags say whether to send
  `logprobs`, `seed`, `temperature`, and which max-token parameter name to use;
  `scripts/smoke_llm.py --probe` checks them against the live API.
* APIJudge: P(relevant) from the top_logprobs of the first answer token when the
  provider returns them; otherwise a hard 0/1 read from the answer text.
* HFJudge: exact P(relevant) from a local model's logits. Kept for CPU tests with
  tiny models (e.g. Qwen2.5-0.5B); real experiments use the API judge.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path

import diskcache

from .config import REPO_ROOT, repo_path, resolve_device
from .prompts import judge_batch_messages, judge_messages


class MissingAPIKey(RuntimeError):
    pass


class CacheMiss(RuntimeError):
    """A request was not in the cache while the client was in cache-only mode."""


def load_dotenv(path: str | Path = REPO_ROOT / ".env") -> None:
    """Read KEY=VALUE lines from a .env file into os.environ (existing variables win)."""
    path = Path(path)
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            name, value = line.split("=", 1)
            os.environ.setdefault(name.strip(), value.strip().strip("'\""))


def api_key(env_name: str) -> str:
    load_dotenv()
    key = os.environ.get(env_name, "").strip()
    if not key:
        raise MissingAPIKey(f"No API key: set the environment variable {env_name}, or add "
                            f"'{env_name}=...' to {REPO_ROOT / '.env'} (see README, 'API key').")
    return key


@dataclass
class Usage:
    calls: int = 0
    cached_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_s: float = 0.0  # summed over calls (as originally measured, also when cached)

    def add(self, record: dict, cached: bool) -> None:
        self.calls += 1
        self.cached_calls += int(cached)
        self.prompt_tokens += record.get("prompt_tokens", 0)
        self.completion_tokens += record.get("completion_tokens", 0)
        self.latency_s += record.get("latency_s", 0.0)

    def cost_usd(self, price_per_million: dict | None) -> float | None:
        """Cost at the given {input, output} $ per million tokens; None if a price is unknown."""
        if not price_per_million or price_per_million.get("input") is None or price_per_million.get("output") is None:
            return None
        return (self.prompt_tokens * price_per_million["input"]
                + self.completion_tokens * price_per_million["output"]) / 1e6

    def as_dict(self) -> dict:
        return asdict(self)


def _key(payload: dict) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


class LLMClient:
    def __init__(self, model: str, base_url: str, api_key: str = "EMPTY", cache_dir: str | Path = "cache/llm",
                 workers: int = 8, timeout: float = 120.0, *, max_retries: int = 8, rpm: float | None = None,
                 supports_logprobs: bool = True, send_seed: bool = True, send_temperature: bool = True,
                 native_n: bool = False, max_tokens_param: str = "max_tokens", extra_body: dict | None = None,
                 price_per_million: dict | None = None, rate_limit_patience: float = 1800.0):
        """rpm: client-side cap on requests per minute (free tiers).
        native_n: the API returns n samples from one request (saves requests under a rate limit).
        HTTP 429s pause every thread (Retry-After, else exponential backoff up to 2 min) and slow the
        rate by 25%; it recovers gradually. A request fails only after `rate_limit_patience` seconds of 429s."""
        from openai import OpenAI

        self.model, self.base_url, self.workers = model, base_url, workers
        self.supports_logprobs, self.send_seed, self.send_temperature = supports_logprobs, send_seed, send_temperature
        self.native_n = native_n
        self.max_tokens_param, self.extra_body = max_tokens_param, extra_body or None
        self.price_per_million = price_per_million
        # 429s are handled in _create; the SDK only retries connection errors and 5xx a few times.
        self.client = OpenAI(base_url=base_url, api_key=api_key, timeout=timeout, max_retries=min(max_retries, 2))
        self.cache = diskcache.Cache(str(cache_dir))
        self.usage = Usage()
        self.rate_limit_hits = 0
        self.transient_errors = 0  # timeouts, dropped connections, 5xx (retried)
        self.rate_limit_patience = rate_limit_patience
        self._lock = threading.Lock()
        self._base_interval = 60.0 / rpm if rpm else 0.0
        self._interval = self._base_interval
        self._next_slot = 0.0
        self._pause_until = 0.0
        self._ok_since_slowdown = 0
        self._cache_only = False

    @contextmanager
    def cache_only(self):
        """Within this block a request missing from the cache raises CacheMiss instead of calling the API
        (e.g. to replay judgments that must already be cached)."""
        previous, self._cache_only = self._cache_only, True
        try:
            yield self
        finally:
            self._cache_only = previous

    def _throttle(self) -> None:
        with self._lock:
            now = time.monotonic()
            start = max(now, self._next_slot, self._pause_until)
            self._next_slot = start + self._interval
        if start > now:
            time.sleep(start - now)

    def _create(self, params: dict):
        """chat.completions.create with client-side pacing and patient, adaptive handling of HTTP 429.

        Timeouts, dropped connections and 5xx errors are retried with the same backoff and patience,
        but do not slow the rate (they are not a sign of sending too fast)."""
        from openai import APIConnectionError, InternalServerError, RateLimitError

        delay, deadline = 5.0, time.monotonic() + self.rate_limit_patience
        while True:
            self._throttle()
            start = time.perf_counter()
            try:
                resp = self.client.chat.completions.create(**params)
            except (APIConnectionError, InternalServerError):  # APITimeoutError is an APIConnectionError
                if time.monotonic() > deadline:
                    raise
                with self._lock:
                    self.transient_errors += 1
                time.sleep(delay)
                delay = min(delay * 2, 120.0)
                continue
            except RateLimitError as err:
                if time.monotonic() > deadline:
                    raise
                try:
                    wait = float(err.response.headers.get("retry-after"))
                except (AttributeError, TypeError, ValueError):
                    wait = delay
                with self._lock:  # slow down by 25%, at most to 4x the configured interval
                    self.rate_limit_hits += 1
                    self._pause_until = max(self._pause_until, time.monotonic() + wait)
                    cap = max(4 * self._base_interval, 4.0)
                    self._interval = min(max(self._interval, 1.0) * 1.25, cap)
                    self._ok_since_slowdown = 0
                delay = min(delay * 2, 120.0)
                continue
            with self._lock:  # after 10 clean requests, speed back up by 15% (never above rpm)
                if self._interval > self._base_interval:
                    self._ok_since_slowdown += 1
                    if self._ok_since_slowdown >= 10:
                        self._interval = max(self._base_interval, self._interval * 0.85)
                        self._ok_since_slowdown = 0
            return resp, time.perf_counter() - start

    def _prepare(self, messages, temperature, max_tokens, seed, stop, top_logprobs, n, all_positions):
        """(request sent to the API, cache key, whether logprobs are requested)."""
        want_logprobs = bool(top_logprobs) and self.supports_logprobs
        req = {"model": self.model, "messages": messages,
               "temperature": temperature if self.send_temperature else None,
               self.max_tokens_param: max_tokens,
               "seed": seed if self.send_seed else None, "stop": stop, "n": n if n > 1 else None}
        if want_logprobs:
            req.update(logprobs=True, top_logprobs=top_logprobs)
        key_payload = {**req, "base_url": self.base_url, "extra_body": self.extra_body, "seed": seed}
        if all_positions:
            key_payload["all_positions"] = True
        return req, _key(key_payload), want_logprobs

    def cached(self, messages: list[dict], *, temperature: float = 0.0, max_tokens: int = 512,
               seed: int | None = None, stop: list[str] | None = None, top_logprobs: int | None = None,
               n: int = 1, all_positions: bool = False) -> dict | None:
        """The cached record for this exact request, or None; never calls the API."""
        _, key, _ = self._prepare(messages, temperature, max_tokens, seed, stop, top_logprobs, n, all_positions)
        return self.cache.get(key)

    def chat(self, messages: list[dict], *, temperature: float = 0.0, max_tokens: int = 512,
             seed: int | None = None, stop: list[str] | None = None, top_logprobs: int | None = None,
             n: int = 1, all_positions: bool = False) -> dict:
        """One request. Returns {"text", "texts", "prompt_tokens", "completion_tokens", "latency_s", "top_logprobs"};
        "texts" holds all n samples (n > 1 needs a provider with native_n). "top_logprobs" is for the first
        output token; with all_positions, "positions" lists {"token", "top"} for every output token.

        `seed` is part of the cache key even when the provider is not sent it, so it also
        works as the sample index that makes cached HyDE samples reproducible.
        """
        req, key, want_logprobs = self._prepare(messages, temperature, max_tokens, seed, stop, top_logprobs, n,
                                                all_positions)
        record = self.cache.get(key)
        cached = record is not None
        if not cached and self._cache_only:
            raise CacheMiss(f"{self.model}: request not in the cache (cache-only mode)")
        if not cached:
            params = {k: v for k, v in req.items() if v is not None}
            if self.extra_body:
                params["extra_body"] = self.extra_body
            resp, latency = self._create(params)
            choice = resp.choices[0]
            first, positions = None, None
            if want_logprobs and choice.logprobs and choice.logprobs.content:
                first = {t.token: t.logprob for t in choice.logprobs.content[0].top_logprobs}
                if all_positions:
                    positions = [{"token": p.token, "top": {t.token: t.logprob for t in p.top_logprobs}}
                                 for p in choice.logprobs.content]
            texts = [c.message.content or "" for c in resp.choices]
            record = {
                "text": texts[0],
                "texts": texts,
                "prompt_tokens": getattr(resp.usage, "prompt_tokens", 0) or 0,
                "completion_tokens": getattr(resp.usage, "completion_tokens", 0) or 0,
                "latency_s": latency,
                "top_logprobs": first,
                "positions": positions,
            }
            self.cache.set(key, record)
        with self._lock:
            self.usage.add(record, cached)
        return record

    def map(self, requests: list[dict]) -> list[dict]:
        """Run many chat() calls concurrently (`workers` threads; keep it under the provider's limits)."""
        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            return list(pool.map(lambda r: self.chat(**r), requests))

    def sample(self, prompt: str | list[dict], n: int, *, temperature: float = 0.7, max_tokens: int = 512,
               seed: int = 0) -> list[str]:
        """n samples: one request with `n` when the provider supports it, else one request per sample
        with seeds seed, seed+1, ... A short multi-sample answer is topped up with single requests."""
        return self.sample_many([prompt], n, temperature=temperature, max_tokens=max_tokens, seed=seed)[0]

    def sample_many(self, prompts: list[str | list[dict]], n: int, *, temperature: float = 0.7,
                    max_tokens: int = 512, seed: int = 0) -> list[list[str]]:
        """sample() for many prompts through one concurrent pool. A prompt is a string or a message list."""
        msgs = [[{"role": "user", "content": p}] if isinstance(p, str) else p for p in prompts]
        opts = dict(temperature=temperature, max_tokens=max_tokens)
        if self.native_n and n > 1:
            out = [r["texts"][:n] for r in self.map([dict(messages=m, seed=seed, n=n, **opts) for m in msgs])]
            short = [(i, j) for i, texts in enumerate(out) for j in range(len(texts), n)]
            extra = self.map([dict(messages=msgs[i], seed=seed + 1000 + j, **opts) for i, j in short])
            for (i, _), r in zip(short, extra):
                out[i].append(r["text"])
            return out
        reqs = [dict(messages=m, seed=seed + j, **opts) for m in msgs for j in range(n)]
        flat = [r["text"] for r in self.map(reqs)]
        return [flat[i * n : (i + 1) * n] for i in range(len(msgs))]

    def report(self) -> dict:
        """Usage plus provider, model and (when prices are configured) dollar cost."""
        return {"provider_url": self.base_url, "model": self.model, **self.usage.as_dict(),
                "cost_usd": self.usage.cost_usd(self.price_per_million), "rate_limit_hits": self.rate_limit_hits,
                "transient_errors": self.transient_errors}


def provider_settings(cfg: dict, provider: str | None = None) -> tuple[str, dict]:
    name = provider or cfg["llm"]["provider"]
    try:
        return name, cfg["llm"]["providers"][name]
    except KeyError:
        raise ValueError(f"unknown provider {name!r}; choose one of {sorted(cfg['llm']['providers'])}") from None


def make_client(cfg: dict, model: str | None = None, provider: str | None = None) -> LLMClient:
    """LLMClient for the configured provider. Model: argument > llm.model > the provider's default."""
    lcfg = cfg["llm"]
    _, p = provider_settings(cfg, provider)
    model = model or lcfg.get("model") or p["model"]
    rpm = (p.get("model_rpm") or {}).get(model) or lcfg.get("rpm") or p.get("rpm")  # per-model limits differ
    return LLMClient(
        model, p["base_url"], api_key(p["api_key_env"]),
        cache_dir=repo_path(cfg["paths"]["cache"], "llm"), workers=lcfg["workers"], timeout=lcfg["timeout"],
        max_retries=lcfg["max_retries"], rpm=rpm,
        supports_logprobs=p.get("logprobs", False), send_seed=p.get("seed", True),
        send_temperature=p.get("temperature", True), native_n=p.get("native_n", False),
        max_tokens_param=p.get("max_tokens_param", "max_tokens"),
        extra_body=p.get("extra_body"), price_per_million=p.get("price_per_million"),
    )


def _prob_from_logprobs(top: dict[str, float] | None, text: str) -> float:
    if top:
        yes = max((lp for t, lp in top.items() if t.strip() == "1"), default=None)
        no = max((lp for t, lp in top.items() if t.strip() == "0"), default=None)
        if yes is not None or no is not None:
            py = math.exp(yes) if yes is not None else 0.0
            pn = math.exp(no) if no is not None else 0.0
            return py / (py + pn)
    match = re.search(r"[01]", text)  # tolerate answers like "**1**" or "1."
    return float(match.group()) if match else 0.5


def truncate_words(text: str, max_words: int | None) -> str:
    if not max_words:
        return text
    words = text.split()
    return text if len(words) <= max_words else " ".join(words[:max_words])


class APIJudge:
    """P(relevant) from the first answer token's top_logprobs, or a hard 0/1 from the text without them."""

    def __init__(self, client: LLMClient, task: str, max_doc_words: int | None = 100):
        """max_doc_words: ~100 words is about the 128 tokens ReDE-RF keeps per document."""
        self.client, self.task, self.max_doc_words = client, task, max_doc_words
        self.usage, self.model_name = client.usage, client.model

    def _requests(self, query: str, passages: list[str]) -> list[dict]:
        if self.client.supports_logprobs:
            opts = dict(temperature=0.0, max_tokens=1, top_logprobs=5)
        else:
            opts = dict(temperature=0.0, max_tokens=4)
        return [dict(messages=judge_messages(self.task, query, truncate_words(p, self.max_doc_words)), **opts)
                for p in passages]

    def __call__(self, query: str, passages: list[str]) -> list[float]:
        return [_prob_from_logprobs(r["top_logprobs"], r["text"])
                for r in self.client.map(self._requests(query, passages))]

    def from_cache(self, query: str, passages: list[str]) -> list[float] | None:
        """The judgments if every one is already cached, else None (no API calls)."""
        records = [self.client.cached(**r) for r in self._requests(query, passages)]
        if any(r is None for r in records):
            return None
        return [_prob_from_logprobs(r["top_logprobs"], r["text"]) for r in records]


def _batch_probs(record: dict, n: int) -> list[float] | None:
    """Per-passage P(relevant) from a batched answer like "1 0 0 1"; None if it does not hold n digits."""
    if record.get("positions"):
        digits = [p for p in record["positions"] if p["token"].strip() in ("0", "1")]
        probs = [_prob_from_logprobs(p["top"], p["token"]) for p in digits]
    else:
        probs = [float(d) for d in re.findall(r"[01]", record["text"])]
    return probs if len(probs) == n else None


class APIBatchJudge:
    """All passages of a query in one request (one digit each), so k judgments cost 1 request, not k.

    Per-passage P(relevant) comes from the logprobs at each digit position, as in APIJudge. If an answer
    does not contain exactly one digit per passage, that batch falls back to pointwise APIJudge.
    """

    def __init__(self, client: LLMClient, task: str, max_doc_words: int | None = 100, batch_docs: int = 20):
        self.client, self.task, self.max_doc_words, self.batch_docs = client, task, max_doc_words, batch_docs
        self.usage, self.model_name = client.usage, client.model
        self.pointwise = APIJudge(client, task, max_doc_words)
        self.fallbacks = 0  # batches that had to be judged pointwise

    def __call__(self, query: str, passages: list[str]) -> list[float]:
        chunks = [passages[i : i + self.batch_docs] for i in range(0, len(passages), self.batch_docs)]
        reqs = [dict(messages=judge_batch_messages(self.task, query, [truncate_words(p, self.max_doc_words)
                                                                     for p in chunk]),
                     temperature=0.0, max_tokens=2 * len(chunk) + 8,
                     top_logprobs=5 if self.client.supports_logprobs else None, all_positions=True)
                for chunk in chunks]
        out: list[float] = []
        for chunk, record in zip(chunks, self.client.map(reqs)):
            probs = _batch_probs(record, len(chunk))
            if probs is None:
                self.fallbacks += 1
                probs = self.pointwise(query, chunk)
            out.extend(probs)
        return out


class HFJudge:
    """P(relevant) = softmax over the logits of "1" and "0" at the first answer position (local model)."""

    def __init__(self, model_name: str, task: str, device: str = "cpu", load_in_4bit: bool = False,
                 max_doc_tokens: int = 128, batch_size: int = 8, cache_dir: str | Path | None = "cache/judge",
                 chat_template_kwargs: dict | None = None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.model_name, self.task, self.device = model_name, task, device
        self.max_doc_tokens, self.batch_size = max_doc_tokens, batch_size
        self.chat_template_kwargs = chat_template_kwargs or {}
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        if load_in_4bit:  # needs CUDA + bitsandbytes; not available on the AMD laptop
            from transformers import BitsAndBytesConfig

            quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                       bnb_4bit_compute_dtype=torch.float16)
            self.model = AutoModelForCausalLM.from_pretrained(model_name, quantization_config=quant,
                                                              device_map=device)
        else:
            dtype = torch.float16 if device.startswith("cuda") else torch.float32
            self.model = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype).to(device)
        self.model.eval()

        self.yes_id = self.tokenizer.encode("1", add_special_tokens=False)[-1]
        self.no_id = self.tokenizer.encode("0", add_special_tokens=False)[-1]
        self.cache = diskcache.Cache(str(cache_dir)) if cache_dir else None
        self.usage = Usage()

    def _prompt(self, query: str, passage: str) -> str:
        ids = self.tokenizer.encode(passage, add_special_tokens=False)[: self.max_doc_tokens]
        passage = self.tokenizer.decode(ids)
        return self.tokenizer.apply_chat_template(judge_messages(self.task, query, passage), tokenize=False,
                                                  add_generation_prompt=True, **self.chat_template_kwargs)

    def __call__(self, query: str, passages: list[str]) -> list[float]:
        import torch

        prompts = [self._prompt(query, p) for p in passages]
        keys = [_key({"model": self.model_name, "prompt": p}) for p in prompts]
        records: list[dict | None] = [self.cache.get(k) if self.cache is not None else None for k in keys]
        for r in records:
            if r is not None:
                self.usage.add(r, cached=True)
        todo = [i for i, r in enumerate(records) if r is None]

        for start in range(0, len(todo), self.batch_size):
            idx = todo[start : start + self.batch_size]
            t0 = time.perf_counter()
            enc = self.tokenizer([prompts[i] for i in idx], return_tensors="pt", padding=True,
                                 add_special_tokens=False).to(self.model.device)
            with torch.inference_mode():
                logits = self.model(**enc).logits[:, -1, :]
            pair = torch.stack([logits[:, self.yes_id], logits[:, self.no_id]], dim=1).float()
            p_yes = torch.softmax(pair, dim=1)[:, 0].tolist()
            lengths = enc["attention_mask"].sum(dim=1).tolist()
            per_doc = (time.perf_counter() - t0) / len(idx)
            for j, i in enumerate(idx):
                records[i] = {"p": p_yes[j], "prompt_tokens": int(lengths[j]), "latency_s": per_doc}
                if self.cache is not None:
                    self.cache.set(keys[i], records[i])
                self.usage.add(records[i], cached=False)
        return [float(r["p"]) for r in records]


def make_judge(cfg: dict, task: str, backend: str | None = None, model: str | None = None,
               provider: str | None = None, mode: str | None = None):
    """Text scorer (query, passages) -> P(relevant), with `.usage` and `.model_name`.

    backend "api" (default): the configured provider; model: argument > judge.model > the generator's model.
      mode "pointwise" (one request per passage) or "batch" (all passages of a query in one request).
    backend "hf": a local HF model on CPU (tests with tiny models); model: argument > judge.hf_model.
    """
    jcfg = cfg["judge"]
    backend = backend or jcfg["backend"]
    mode = mode or jcfg.get("mode", "pointwise")
    if backend == "api":
        client = make_client(cfg, model=model or jcfg.get("model"), provider=provider)
        if mode == "batch":
            return APIBatchJudge(client, task, max_doc_words=jcfg.get("max_doc_words"),
                                 batch_docs=jcfg.get("batch_docs", 20))
        if mode != "pointwise":
            raise ValueError(f"judge mode must be 'pointwise' or 'batch', got {mode!r}")
        return APIJudge(client, task, max_doc_words=jcfg.get("max_doc_words"))
    if backend == "hf":
        return HFJudge(model or jcfg["hf_model"], task, resolve_device(cfg.get("device", "auto")),
                       max_doc_tokens=jcfg["max_doc_tokens"], batch_size=jcfg["batch_size"],
                       cache_dir=repo_path(cfg["paths"]["cache"], "judge"),
                       chat_template_kwargs=jcfg.get("chat_template_kwargs"))
    raise ValueError(f"judge backend must be 'api' or 'hf', got {backend!r}")
