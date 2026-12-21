import numpy as np
import pandas as pd
import pytest

from factorfoundry.core.expression import ExpressionError, evaluate, parse


def _panel():
    idx = pd.date_range("2024-01-01", periods=5)
    cols = ["A", "B", "C"]
    return {
        "close": pd.DataFrame(np.array([[1.0, 4, 9], [2, 5, 12], [3, 6, 15],
                                        [4, 7, 18], [5, 8, 21]]), index=idx, columns=cols),
        "volume": pd.DataFrame(10.0, index=idx, columns=cols),
        "zero": pd.DataFrame(0.0, index=idx, columns=cols),
    }


def test_precedence_unary_power():
    # -2**2 == -(2**2)
    assert parse("-2**2").to_string() == "(-(2 ** 2))"


def test_arithmetic_evaluation():
    p = _panel()
    out = evaluate("close * 2 + 1", p)
    pd.testing.assert_frame_equal(out, p["close"] * 2 + 1)


def test_division_by_zero_becomes_nan():
    out = evaluate("close / zero", _panel())
    assert out.isna().all().all()


def test_unknown_function_rejected():
    with pytest.raises(ExpressionError, match="unknown function"):
        parse("fancy_op(close)")


def test_unknown_field_at_eval_time():
    with pytest.raises(KeyError, match="unknown field"):
        evaluate("nope_field * 2", _panel())


def test_window_must_be_int_literal():
    with pytest.raises(ExpressionError, match="integer literal"):
        parse("ts_mean(close, 10 + 1)")
    with pytest.raises(ExpressionError, match="integer literal"):
        parse("ts_mean(close, window_var)")


def test_window_range_checked():
    with pytest.raises(ExpressionError, match="window must be in"):
        parse("ts_mean(close, 999)")
    with pytest.raises(ExpressionError, match="window must be in"):
        parse("ts_mean(close, 0)")


def test_arity_checked():
    with pytest.raises(ExpressionError, match="expects"):
        parse("ts_corr(close, 20)")
    with pytest.raises(ExpressionError, match="expects"):
        parse("abs(close, close)")


def test_nested_expression_roundtrip():
    src = "zscore(-ts_corr(close, volume, 20) + ts_return(close, 10) / 2)"
    node = parse(src)
    again = parse(node.to_string())
    assert node.to_string() == again.to_string()


def test_shift_by_one_day_allowed():
    out = evaluate("ts_shift(close, 1)", _panel())
    assert out.iloc[1, 0] == 1.0
    assert np.isnan(out.iloc[0, 0])


def test_trailing_garbage_rejected():
    with pytest.raises(ExpressionError):
        parse("close close")
    with pytest.raises(ExpressionError):
        parse("close )")
