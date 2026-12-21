# 📡 Trading signals: https://194-242-56-10.sslip.io/m/gh
from pathlib import Path

import pytest

from factorfoundry.mining.llm import (Hypothesis, build_prompt, load_hypotheses,
                                      parse_llm_reply, save_hypotheses,
                                      validate_hypotheses)

FACTOR_DIR = Path(__file__).resolve().parents[1] / "factors"
FIELDS = ["open", "high", "low", "close", "volume", "amount", "turnover",
          "ret", "vwap"]


def test_shipped_hypothesis_files_are_valid():
    for fname in ("handcrafted.json", "llm_hypotheses.json"):
        hyps = load_hypotheses(FACTOR_DIR / fname)
        assert len(hyps) >= 5
        ok = validate_hypotheses(hyps, FIELDS)
        assert len(ok) == len(hyps), f"{fname} contains invalid expressions"


def test_parse_llm_reply_plain_and_fenced():
    reply = '[{"name": "f1", "expression": "ts_rank(close, 20)", "rationale": "r"}]'
    out = parse_llm_reply(reply)
    assert len(out) == 1 and out[0].name == "f1"
    fenced = "Here you go:\n```json\n" + reply + "\n```\nHope it helps!"
    assert parse_llm_reply(fenced)[0].expression == "ts_rank(close, 20)"


def test_parse_llm_reply_garbage_raises():
    with pytest.raises(ValueError):
        parse_llm_reply("I cannot do that.")


def test_validate_drops_bad_fields():
    hyps = [Hypothesis("good", "ts_rank(close, 20)"),
            Hypothesis("bad", "quantum_flux(close, 3)")]
    ok = validate_hypotheses(hyps, FIELDS)
    assert [h.name for h in ok] == ["good"]


def test_build_prompt_mentions_fields_and_ops():
    p = build_prompt(FIELDS, existing=["ts_rank(close, 20)"], n_new=3)
    assert "close" in p and "ts_corr" in p and "ts_rank(close, 20)" in p
    assert "JSON array" in p


def test_save_load_roundtrip(tmp_path):
    hyps = [Hypothesis("x1", "-ts_return(close, 5)", "rev")]
    p = tmp_path / "h.json"
    save_hypotheses(hyps, p, source="test")
    loaded = load_hypotheses(p)
    assert loaded[0].name == "x1" and loaded[0].source == "test"
