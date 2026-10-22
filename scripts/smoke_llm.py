"""Check the LLM API setup before long runs (a few requests, a fraction of a cent).

1. Generator: one HyDE passage from the configured provider.
2. Judge: P(relevant) for one relevant and one unrelated passage (should be high, then low).
3. --probe: which optional parameters the provider accepts (logprobs, seed, temperature),
   so you can set the provider's flags in configs/default.yaml.

    python scripts/smoke_llm.py
    python scripts/smoke_llm.py --probe
    python scripts/smoke_llm.py --provider groq --model llama-3.1-8b-instant
    python scripts/smoke_llm.py --judge-backend hf      # local tiny judge on CPU, no API key for the judge
"""

from __future__ import annotations

import argparse
import time

from grounded_hyde.config import load_config
from grounded_hyde.llm import MissingAPIKey, api_key, make_client, make_judge, provider_settings
from grounded_hyde.prompts import hyde_prompt, judge_messages

QUERY = "Vitamin D supplementation reduces the risk of respiratory infections."
RELEVANT = ("Randomised controlled trials found that vitamin D supplementation lowered the risk of acute "
            "respiratory tract infection, with the largest benefit in people with low baseline levels.")
UNRELATED = "The Eiffel Tower was completed in 1889 for the World's Fair in Paris."


def probe(cfg: dict, provider: str | None, model: str | None) -> None:
    """Send one tiny request per optional parameter and report which ones the API accepts."""
    from openai import OpenAI

    name, p = provider_settings(cfg, provider)
    client = OpenAI(base_url=p["base_url"], api_key=api_key(p["api_key_env"]), max_retries=2, timeout=60)
    model = model or cfg["llm"].get("model") or p["model"]
    mt = p.get("max_tokens_param", "max_tokens")
    base = {"model": model, "messages": judge_messages("scifact", QUERY, RELEVANT), mt: 1}
    if p.get("extra_body"):
        base["extra_body"] = p["extra_body"]
    tests = {
        "plain": {},
        "temperature": {"temperature": 0.7},
        "seed": {"seed": 1},
        "logprobs": {"logprobs": True, "top_logprobs": 5},
    }
    print(f"[probe] provider={name} model={model}")
    for label, extra in tests.items():
        try:
            resp = client.chat.completions.create(**base, **extra)
            note = ""
            if label == "logprobs":
                lp = resp.choices[0].logprobs
                note = "returned" if lp and lp.content else "accepted but none returned (set logprobs: false)"
            print(f"  {label:<12} ok {note}")
        except Exception as e:  # report the API's own error message
            print(f"  {label:<12} REJECTED: {type(e).__name__}: {str(e)[:160]}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--provider", default=None, help="override llm.provider")
    ap.add_argument("--model", default=None, help="override the model")
    ap.add_argument("--judge-backend", choices=["api", "hf"], default=None)
    ap.add_argument("--probe", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config)

    try:
        if args.probe:
            probe(cfg, args.provider, args.model)
            print()
        llm = make_client(cfg, model=args.model, provider=args.provider)
    except MissingAPIKey as e:
        raise SystemExit(str(e))

    t0 = time.time()
    doc = llm.sample(hyde_prompt("scifact", QUERY), n=1, max_tokens=256, seed=123)[0]
    print(f"[generator] {llm.model} @ {llm.base_url}: {time.time() - t0:.1f}s\n{doc[:500]}\n")

    judge = make_judge(cfg, "scifact", backend=args.judge_backend, model=args.model, provider=args.provider)
    t0 = time.time()
    p_rel, p_unrel = judge(QUERY, [RELEVANT, UNRELATED])
    soft = "soft, from logprobs" if getattr(getattr(judge, "client", None), "supports_logprobs", True) else "hard 0/1"
    print(f"[judge] {judge.model_name} ({soft}): P(relevant) = {p_rel:.3f} (relevant passage), "
          f"{p_unrel:.3f} (unrelated) in {time.time() - t0:.1f}s")
    if not p_rel > 0.5 > p_unrel:
        print("WARNING: the judge did not separate the two passages; check the model and the provider flags.")
    print(f"[usage] {llm.report()}")


if __name__ == "__main__":
    main()
