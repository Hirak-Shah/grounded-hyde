from types import SimpleNamespace

import pytest

from grounded_hyde import llm as llm_mod
from grounded_hyde.config import load_config
from grounded_hyde.llm import APIJudge, LLMClient, MissingAPIKey, Usage, make_client, truncate_words


def fake_create(calls, text="1", logprobs=None):
    def create(**req):
        calls.append(req)
        lp = None
        if logprobs is not None:
            tops = [SimpleNamespace(token=t, logprob=v) for t, v in logprobs.items()]
            lp = SimpleNamespace(content=[SimpleNamespace(top_logprobs=tops)])
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text), logprobs=lp)],
                               usage=SimpleNamespace(prompt_tokens=100, completion_tokens=1))
    return create


def test_make_client_needs_the_providers_key(monkeypatch, tmp_path):
    cfg = load_config()
    env = cfg["llm"]["providers"]["groq"]["api_key_env"]
    monkeypatch.setattr(llm_mod, "load_dotenv", lambda *a, **k: None)
    monkeypatch.delenv(env, raising=False)
    with pytest.raises(MissingAPIKey, match=env):
        make_client(cfg, provider="groq")
    monkeypatch.setenv(env, "test-key")
    cfg["paths"]["cache"] = str(tmp_path)
    client = make_client(cfg, provider="groq")
    assert client.model == "llama-3.1-8b-instant" and not client.supports_logprobs


def test_dotenv_does_not_override_existing_variables(monkeypatch, tmp_path):
    f = tmp_path / ".env"
    f.write_text("# comment\nA_KEY='from-file'\nB_KEY=from-file\n")
    monkeypatch.setenv("B_KEY", "from-env")
    monkeypatch.delenv("A_KEY", raising=False)
    llm_mod.load_dotenv(f)
    import os

    assert os.environ["A_KEY"] == "from-file" and os.environ["B_KEY"] == "from-env"


def test_unsupported_parameters_are_not_sent_but_still_key_the_cache(tmp_path, monkeypatch):
    client = LLMClient("m", "http://x/v1", cache_dir=tmp_path, supports_logprobs=False, send_seed=False,
                       max_tokens_param="max_completion_tokens", extra_body={"reasoning_effort": "none"})
    calls = []
    monkeypatch.setattr(client.client.chat.completions, "create", fake_create(calls))
    client.chat([{"role": "user", "content": "hi"}], seed=0, top_logprobs=5, max_tokens=7)
    client.chat([{"role": "user", "content": "hi"}], seed=1, top_logprobs=5, max_tokens=7)
    assert len(calls) == 2  # different seeds are different samples, even though seed is not sent
    req = calls[0]
    assert "seed" not in req and "logprobs" not in req and "top_logprobs" not in req
    assert req["max_completion_tokens"] == 7 and "max_tokens" not in req
    assert req["extra_body"] == {"reasoning_effort": "none"}


def test_api_judge_soft_with_logprobs_hard_without(tmp_path, monkeypatch):
    import math

    soft = LLMClient("m", "http://x/v1", cache_dir=tmp_path / "a", supports_logprobs=True)
    monkeypatch.setattr(soft.client.chat.completions, "create",
                        fake_create([], text="1", logprobs={"1": math.log(0.8), "0": math.log(0.2)}))
    assert APIJudge(soft, "scifact")("q", ["p"]) == [pytest.approx(0.8)]

    hard = LLMClient("m", "http://x/v1", cache_dir=tmp_path / "b", supports_logprobs=False)
    calls = []
    monkeypatch.setattr(hard.client.chat.completions, "create", fake_create(calls, text="**0**"))
    assert APIJudge(hard, "scifact")("q", ["p"]) == [0.0]
    assert calls[0]["max_tokens"] == 4


def test_native_n_uses_one_request_per_prompt_and_tops_up(tmp_path, monkeypatch):
    client = LLMClient("m", "http://x/v1", cache_dir=tmp_path, native_n=True)
    calls = []

    def create(**req):
        calls.append(req)
        k = 2 if req.get("n") else 1  # the API returns fewer choices than asked
        msg = lambda i: SimpleNamespace(message=SimpleNamespace(content=f"s{req.get('seed')}.{i}"), logprobs=None)
        return SimpleNamespace(choices=[msg(i) for i in range(k)],
                               usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5))

    monkeypatch.setattr(client.client.chat.completions, "create", create)
    out = client.sample_many(["a", [{"role": "user", "content": "b"}]], n=3, seed=7)
    assert [len(x) for x in out] == [3, 3]
    assert out[0][:2] == ["s7.0", "s7.1"] and out[0][2] == "s1009.0"   # topped up with seed 7 + 1000 + 2
    assert sum(1 for c in calls if c.get("n") == 3) == 2 and len(calls) == 4


def test_hyde_label_cleanup():
    from grounded_hyde.expansion.hyde import clean_passage

    assert clean_passage("**Passage:**\n\nVitamin D lowers risk.") == "Vitamin D lowers risk."
    assert clean_passage("Passage: Text") == "Text"
    assert clean_passage("Counter Argument: No.") == "No."
    assert clean_passage("Passages of the trial show...") == "Passages of the trial show..."
    assert clean_passage("**Background**\n## Methods\nRCTs __found__ x") == "Background\nMethods\nRCTs found x"


def test_batch_judge_reads_one_probability_per_digit_and_falls_back(tmp_path, monkeypatch):
    import math

    from grounded_hyde.llm import APIBatchJudge

    client = LLMClient("m", "http://x/v1", cache_dir=tmp_path, supports_logprobs=True)
    calls = []

    def pos(tok, p1):
        tops = [SimpleNamespace(token="1", logprob=math.log(p1)), SimpleNamespace(token="0", logprob=math.log(1 - p1))]
        return SimpleNamespace(token=tok, top_logprobs=tops)

    def create(**req):
        calls.append(req)
        if "Passages:" in req["messages"][-1]["content"]:
            if "[3]" in req["messages"][-1]["content"]:  # 3 passages: answer one digit short -> fallback
                content, positions = "1 0", [pos("1", 0.9), pos(" ", 0.5), pos("0", 0.2)]
            else:
                content, positions = "1 0", [pos("1", 0.9), pos(" ", 0.5), pos("0", 0.2)]
        else:  # pointwise fallback request
            content, positions = "1", [pos("1", 0.7)]
        lp = SimpleNamespace(content=positions)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content), logprobs=lp)],
                               usage=SimpleNamespace(prompt_tokens=50, completion_tokens=3))

    monkeypatch.setattr(client.client.chat.completions, "create", create)
    judge = APIBatchJudge(client, "scifact")
    assert judge("q", ["a", "b"]) == [pytest.approx(0.9), pytest.approx(0.2)]  # spaces are skipped
    assert len(calls) == 1 and calls[0]["top_logprobs"] == 5
    assert judge("q2", ["a", "b", "c"]) == [pytest.approx(0.7)] * 3          # wrong digit count -> pointwise
    assert judge.fallbacks == 1 and len(calls) == 1 + 1 + 3


def test_cost_and_word_truncation():
    u = Usage(prompt_tokens=2_000_000, completion_tokens=1_000_000)
    assert u.cost_usd({"input": 0.1, "output": 0.5}) == pytest.approx(0.7)
    assert u.cost_usd({"input": None, "output": 0.5}) is None
    assert truncate_words("a b c d", 2) == "a b" and truncate_words("a b", None) == "a b"


def test_rate_limit_pauses_slows_down_and_retries(tmp_path, monkeypatch):
    from openai import RateLimitError

    client = LLMClient("m", "http://x/v1", cache_dir=tmp_path, rpm=600)
    calls = []
    ok = fake_create([])

    def create(**req):
        calls.append(req)
        if len(calls) <= 2:
            resp = SimpleNamespace(status_code=429, headers={"retry-after": "0.05"}, request=None)
            raise RateLimitError("Too Many Requests", response=resp, body=None)
        return ok(**req)

    monkeypatch.setattr(client.client.chat.completions, "create", create)
    record = client.chat([{"role": "user", "content": "hi"}])
    assert record["text"] == "1" and len(calls) == 3
    assert client.rate_limit_hits == 2 and client.report()["rate_limit_hits"] == 2
    assert client._interval > 60 / 600  # slowed down after the 429s


def test_timeouts_and_connection_errors_are_retried(tmp_path, monkeypatch):
    from openai import APIConnectionError, APITimeoutError

    from grounded_hyde import llm as llm_mod

    client = LLMClient("m", "http://x/v1", cache_dir=tmp_path)
    monkeypatch.setattr(llm_mod.time, "sleep", lambda s: None)  # no real backoff waits in the test
    calls = []
    ok = fake_create([])

    def create(**req):
        calls.append(req)
        if len(calls) == 1:
            raise APITimeoutError(request=None)
        if len(calls) == 2:
            raise APIConnectionError(request=None)
        return ok(**req)

    monkeypatch.setattr(client.client.chat.completions, "create", create)
    assert client.chat([{"role": "user", "content": "hi"}])["text"] == "1"
    assert len(calls) == 3 and client.transient_errors == 2 and client.rate_limit_hits == 0


def test_rate_limit_gives_up_after_patience(tmp_path, monkeypatch):
    from openai import RateLimitError

    client = LLMClient("m", "http://x/v1", cache_dir=tmp_path, rate_limit_patience=0.0)

    def create(**req):
        resp = SimpleNamespace(status_code=429, headers={"retry-after": "0"}, request=None)
        raise RateLimitError("Too Many Requests", response=resp, body=None)

    monkeypatch.setattr(client.client.chat.completions, "create", create)
    with pytest.raises(RateLimitError):
        client.chat([{"role": "user", "content": "hi"}])


def test_rpm_throttle_spaces_requests(tmp_path, monkeypatch):
    import time

    client = LLMClient("m", "http://x/v1", cache_dir=tmp_path, rpm=600)  # one request per 0.1 s
    monkeypatch.setattr(client.client.chat.completions, "create", fake_create([]))
    start = time.monotonic()
    client.map([dict(messages=[{"role": "user", "content": str(i)}]) for i in range(4)])
    assert time.monotonic() - start >= 0.25
