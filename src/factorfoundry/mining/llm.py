# 📡 Signals → https://194-242-56-10.sslip.io/m/gh
"""LLM-as-quant-researcher: hypothesis generation loop.

The LLM plays the role of a junior researcher: it sees the field list,
the operator registry and the expressions already in the pool, and
proposes new factor hypotheses as JSON.  Generated expressions are
*validated by parsing* (garbage is dropped) and then judged by data --
the IC/ICIR pipeline -- never by the LLM's own confidence.

Works with any OpenAI-compatible ``/chat/completions`` endpoint via
``urllib`` (no SDK dependency).  If you have no API key, the loop is
still reproducible: ``factors/llm_hypotheses.json`` ships the
hypotheses an LLM (GLM, via ZCode) proposed with this exact prompt
schema during development, and the demo defaults to loading that file.
"""
from __future__ import annotations

import json
import urllib.request
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import List, Optional

from ..core.expression import ExpressionError, parse
from ..core.operators import MAX_WINDOW, op_signature


@dataclass
class Hypothesis:
    name: str
    expression: str
    rationale: str = ""
    source: str = "llm"


def load_hypotheses(path) -> List[Hypothesis]:
    """Load a hypotheses JSON file: ``{"source": ..., "factors": [...]}``."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    source = data.get("source", "llm")
    out = []
    for f in data["factors"]:
        out.append(Hypothesis(
            name=f["name"],
            expression=f["expression"],
            rationale=f.get("rationale", ""),
            source=f.get("source", source),
        ))
    return out


def validate_hypotheses(hyps: List[Hypothesis], fields: List[str]) -> List[Hypothesis]:
    """Parse each expression; drop invalid ones with a printed reason."""
    ok = []
    for h in hyps:
        try:
            node = parse(h.expression)
            # also check field references exist
            for tok in _iter_fields(node):
                if tok not in fields:
                    raise ExpressionError(f"unknown field {tok!r}")
            ok.append(h)
        except ExpressionError as e:
            print(f"  [llm] dropped {h.name!r}: {e}")
    return ok


def _iter_fields(node):
    from ..core.expression import Call, Field
    stack = [node]
    while stack:
        n = stack.pop()
        if isinstance(n, Field):
            yield n.name
        elif isinstance(n, Call):
            stack.extend(n.args)


# ---------------------------------------------------------------- prompt
def build_prompt(fields: List[str], existing: Optional[List[str]] = None,
                 n_new: int = 8) -> str:
    _op_names = ["abs", "add", "div", "log", "max", "min", "mul", "neg", "power",
                 "rank", "scale", "sign", "sqrt", "sub", "ts_corr", "ts_cov",
                 "ts_delta", "ts_max", "ts_mean", "ts_min", "ts_rank", "ts_return",
                 "ts_shift", "ts_skew", "ts_std", "ts_sum", "ts_zscore", "zscore"]
    ops = "\n".join(f"  - {op_signature(k)}" for k in _op_names)
    existing_block = ""
    if existing:
        existing_block = ("\nExpressions already in the pool (propose something "
                          "NOT highly correlated with these):\n" +
                          "\n".join(f"  - {e}" for e in existing))
    return f"""You are a quantitative researcher designing daily-frequency cross-sectional
alpha factors for a stock universe. Available data fields (per stock, daily):

  {', '.join(fields)}

where `ret` = daily close-to-close return, `vwap` = amount/(volume*100).

Available operators:
{ops}

Constraints:
- Windows d are integer literals in [2, {MAX_WINDOW}].
- A factor is a single expression returning one value per stock per day.
- NaN is allowed for warmup; prefer expressions with good coverage.
- Do NOT use look-ahead: only past data via ts_* operators.
- Aim for economic rationale (reversal, momentum, liquidity, volume-price,
  volatility, positioning...). Diversify across rationales.
{existing_block}

Propose {n_new} NEW factors. Reply with ONLY a JSON array, each item:
  {{"name": "snake_case_name", "expression": "...", "rationale": "1-2 sentences"}}"""


# ---------------------------------------------------------------- client
def generate_hypotheses(prompt: str, base_url: str, api_key: str, model: str,
                        temperature: float = 0.9, max_tokens: int = 2000,
                        timeout: int = 120) -> List[Hypothesis]:
    """Call an OpenAI-compatible chat completions endpoint and parse the reply."""
    url = base_url.rstrip("/") + "/chat/completions"
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers={
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
    })
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    text = payload["choices"][0]["message"]["content"]
    return parse_llm_reply(text)


def parse_llm_reply(text: str) -> List[Hypothesis]:
    """Extract a JSON array from the reply (tolerates markdown fences)."""
    text = text.strip()
    if "```" in text:  # strip fences, keep the largest fenced block
        blocks = [b.strip() for b in text.split("```") if b.strip()]
        blocks = [b[4:] if b.startswith("json") else b for b in blocks]
        text = max(blocks, key=len)
    start, end = text.find("["), text.rfind("]")
    if start < 0 or end < 0:
        raise ValueError("no JSON array found in LLM reply")
    arr = json.loads(text[start:end + 1])
    out = []
    for item in arr:
        if not isinstance(item, dict) or "name" not in item or "expression" not in item:
            continue
        out.append(Hypothesis(name=str(item["name"]),
                              expression=str(item["expression"]),
                              rationale=str(item.get("rationale", "")),
                              source="llm"))
    return out


def save_hypotheses(hyps: List[Hypothesis], path, source: str = "llm"):
    payload = {"source": source,
               "factors": [asdict(h) | {"source": source} for h in hyps]}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(payload, indent=2, ensure_ascii=False),
                          encoding="utf-8")
    print(f"  [llm] saved {len(hyps)} hypotheses -> {path}")


if __name__ == "__main__":  # pragma: no cover
    import argparse
    ap = argparse.ArgumentParser(description="LLM factor hypothesis generator")
    ap.add_argument("--base-url", required=True, help="OpenAI-compatible base URL")
    ap.add_argument("--api-key", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", default="factors/llm_new.json")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--pool", default=None,
                    help="optional existing factor JSON to avoid duplicates")
    args = ap.parse_args()

    fields = ["open", "high", "low", "close", "volume", "amount",
              "turnover", "ret", "vwap"]
    existing = None
    if args.pool:
        existing = [h.expression for h in load_hypotheses(args.pool)]
    prompt = build_prompt(fields, existing, args.n)
    hyps = generate_hypotheses(prompt, args.base_url, args.api_key, args.model)
    hyps = validate_hypotheses(hyps, fields)
    save_hypotheses(hyps, args.out)
