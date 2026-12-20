"""Run with: pytest -q
The first two tests need no API key. The last one makes one real call.
"""
import json

import llm


def test_cost_formula():
    llm.PRICES["fake"] = {"input": 1.0, "output": 2.0}
    # 1M input at $1 + 0.5M output at $2 = $2.00
    assert llm.cost("fake", 1_000_000, 500_000) == 2.0


def test_cost_unknown_is_none():
    assert llm.cost("not-a-model", 10, 10) is None
    llm.PRICES["unpriced"] = {"input": None, "output": None}
    assert llm.cost("unpriced", 10, 10) is None


def test_call_appends_one_log_line():
    before = llm.LOG_PATH.read_text().count("\n") if llm.LOG_PATH.exists() else 0
    text = llm.call("Reply with the single word: ok")
    after = llm.LOG_PATH.read_text().count("\n")

    assert isinstance(text, str) and text.strip()
    assert after == before + 1

    record = json.loads(llm.LOG_PATH.read_text().splitlines()[-1])
    for key in ["ts", "model", "input_tokens", "output_tokens",
                "latency_s", "cost_usd", "prompt_preview"]:
        assert key in record
    assert record["input_tokens"] > 0 and record["output_tokens"] > 0
