"""agents-lab, Day 1: a minimal LLM call wrapper that logs every call.

Every later apply step (tools, ReAct, memory, traces, evals) builds on call().
"""
import json
import time
from dataclasses import dataclass, asdict
from pathlib import Path

from anthropic import Anthropic
from dotenv import load_dotenv

load_dotenv()  # reads ANTHROPIC_API_KEY from .env
client = Anthropic()

LOG_PATH = Path("logs/calls.jsonl")

# USD per 1M tokens, taken from the provider's pricing page.
PRICES = {
    "claude-haiku-5-5": {"input": 0.1, "output": 0.5},
}


@dataclass
class CallRecord:
    ts: float                # unix time of the call
    model: str
    input_tokens: int
    output_tokens: int
    latency_s: float
    cost_usd: float | None   # None when the price is unknown
    prompt_preview: str      # first 80 chars, so logs stay readable


def cost(model: str, input_tokens: int, output_tokens: int) -> float | None:
    """cost = (n_in * p_in + n_out * p_out) / 1e6"""
    p = PRICES.get(model)
    if p is None or p["input"] is None or p["output"] is None:
        return None
    return (input_tokens * p["input"] + output_tokens * p["output"]) / 1e6


def log(record: CallRecord) -> None:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG_PATH, "a") as f:
        f.write(json.dumps(asdict(record)) + "\n")


def call(prompt: str, model: str = "claude-haiku-5-5",
         system: str | None = None, max_tokens: int = 512) -> str:
    t0 = time.perf_counter()

    if system is None:
        response = client.messages.create(model=model, max_tokens=max_tokens, messages=[{"role": "user", "content": prompt}])
    else:
        response = client.messages.create(model=model, max_tokens=max_tokens, messages=[{"role": "user", "content": prompt}], system=system)

    latency = time.perf_counter() - t0
    input_tokens = response.usage.input_tokens
    output_tokens = response.usage.output_tokens

    record = CallRecord(
        ts=time.time(),
        model=model,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        latency_s=latency,
        cost_usd=cost(model, input_tokens, output_tokens),
        prompt_preview=prompt[:80],
    )
    log(record)
    return response.content[0].text


if __name__ == "__main__":
    print(call("In one sentence, what is an AI agent?"))
